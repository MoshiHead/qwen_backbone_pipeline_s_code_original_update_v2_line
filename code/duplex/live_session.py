"""Single-user duplex demo: independent receive, floor, thinker and TTS work."""
from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import hmac
import io
import json
import logging
import math
import operator
import os
import re
import struct
import threading
import time
import traceback
import wave
from collections import deque
from datetime import datetime
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import numpy as np
import aiohttp
from aiohttp import WSMsgType, web

from avatar_sink import AvatarSink
from convo_log import open_log, NullLog

LOG = logging.getLogger(__name__)
RATE = 16000
ACCESS_COOKIE = '__Host-aiden_access'
LOGIN = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Aiden · private demo</title></head>
<body style="max-width:36rem;margin:3rem auto;padding:1rem;font:1rem system-ui">
<h1>Aiden · live demo</h1><form method="post" action="/access">
<label>Access code <input type="password" name="code" required autofocus></label>
<button>Open demo</button></form></body></html>'''
PLAYBACK_TAIL = .45
# First audio: the first spoken chunk is cut after about this many words (or at an
# earlier comma), in browser and avatar mode alike. TTS time scales with audio length,
# so a ~1.5 s lead-in plays while the rest of the sentence is synthesised. 0 = off.
LEAD_WORDS = int(os.environ.get('AIDEN_LEAD_WORDS', '6'))
# Browser mode: synthesised-but-unplayed clauses allowed before TTS waits for playback.
AHEAD_CLAUSES = int(os.environ.get('AIDEN_TTS_AHEAD', '3'))
# Thinker waits while TTS is busy and this many clauses are already queued for speech.
THINKER_YIELD = int(os.environ.get('AIDEN_THINKER_YIELD', '2'))
# Barge-in: overlap checks every FLOOR_STEP voiced samples (0.2 s), up to FLOOR_CHECKS;
# a transcript is read from TRANSCRIPT_FROM voiced samples (0.4 s) on.
FLOOR_STEP, FLOOR_CHECKS, TRANSCRIPT_FROM = 3200, 8, 6400
# A short interruption ("Wait." + pause) has under 0.4 s of voice, so the checks above
# never read it and Aiden stopped only at the 560 ms endpoint. During an overlap, a
# PAUSE_READ pause after >= PAUSE_MIN_VOICE of new voice reads the transcript early.
PAUSE_READ, PAUSE_MIN_VOICE = int(.25 * RATE), int(.11 * RATE)
ACK_WORD = r'(?:ok(?:ay)?|(?:m+\s*h+m+|m{2,})|uh\s*huh|yeah|yep|yup|right|sure|thanks|thank you|got it|I see)'
BACKCHANNEL = re.compile(rf'{ACK_WORD}(?:\s+{ACK_WORD})*', re.I)
STOP_REQUEST = re.compile(r'(?:stop|wait|hold on|one second|just a second)', re.I)
# A phrase that can only mean "be quiet", never the start of a new request. "Wait." is
# excluded on purpose: it usually opens "Wait, actually, tell me about Rome".
DECISIVE_STOP = re.compile(r'(?:stop(?:\s+(?:it|that|there|talking|speaking|please))?|'
                           r'be\s+quiet|quiet|shut\s+up|hold\s+on|one\s+second|'
                           r'just\s+a\s+second)', re.I)
# Words that open a floor grab: "wait, ...", "no, Paris", "actually, ...", "sorry, ...".
INTERRUPT_LEAD = re.compile(r'^(?:wait|stop|hold on|hang on|sorry|excuse me|no|nope|actually|'
                            r'but|instead|let me|can you|could you|what about|how about)\b', re.I)
# A pause inside "Wait, actually, ‖ tell me about Rome" ends the turn at the 560 ms
# endpoint. A transcript made only of these words is held, not answered, and joined
# with the continuation; alone, it is dropped unless it is an answer ("no", "okay").
FILLER = frozenset('wait actually hold on hang sorry um umm uh uhh so well ok okay no nope hmm '
                   'hey excuse me just a second one oh and but stop like i mean'.split())
ANSWER_WORDS = frozenset('no nope ok okay yes'.split())
FRAGMENT_HOLD, FRAGMENT_MAX = 1.2, 4.0
FUNCTION_WORDS = frozenset(
    'a an the of to in on at by for from with and or but so as than that which who whose '
    'is are was were be been being am it its this these those there their his her my your '
    'our not no into onto about over under after before during if when while because '
    'very more most much quite really just also too such'.split())
BLOCK = re.compile(r'<tool_call>\s*<function=(\w+)>\s*(.*?)\s*</function>\s*</tool_call>', re.S)
PARAM = re.compile(r'<parameter=(\w+)>\s*(.*?)\s*</parameter>', re.S)
WEATHER = re.compile(r'\b(?:weather|forecast|temperature\s+(?:in|for)|chance of rain|will it rain)\b', re.I)
WEATHER_FOLLOWUP = re.compile(
    r'^\s*(?:and (?:in|for)|what about|how about|no[,.]?\s+|ok(?:ay)?[,.]?\s+but\s+)\b', re.I)
STORE_RETURNS = re.compile(
    r'\b(?:returns?|refunds?)\s+(?:policy|rules|window|period)|'
    r'\b(?:store|product|laptop)\s+returns?\b|\b(?:can|may|how (?:do|can)) I return\b|'
    r'\breturns?\s+for\s+(?:a |the )?(?:laptops?|products?|orders?)\b', re.I)
ARITHMETIC = re.compile(r'\b(?:calculate|compute)\b|\d\s*(?:[%+*/×÷−=-]|plus\b|minus\b|times\b)|'
                        r'\b(?:tip|total|percent)\b.*\d|\d.*\b(?:tip|total|percent)\b', re.I)
WEB_PREFIX = re.compile(r'^\s*(?:please\s+)?(?:/search\s+|(?:search|check) (?:the )?(?:web|internet)\b|'
                        r'search online\b|look up online\b|find online\b|google\b)\s*(?:for\s+)?', re.I)
SEARCH_VERB = re.compile(r'\b(?:search|look\s*up|find|check|google|browse)\b', re.I)
SEARCH_NOUN = re.compile(r'\b(?:web|net|internet|online)\b', re.I)
# A bare imperative search verb is already an explicit request: "search up the movie
# obsession", "search for X", "look up X", "google X". These used to need a web noun,
# and when the noun was missing no tool was offered, so the no-tool prompt made Aiden
# answer "I can't search". Missing the verb is far worse than an extra search.
SEARCH_IMPERATIVE = re.compile(
    r'^\s*(?:(?:ok(?:ay)?|now|hey|please|so|and|but|um+|uh+)[,.]?\s+)*'
    r'(?:search|look\s*up|google|browse|find\s+out)\b', re.I)
# ...but "search results", "search history" name a thing, they are not requests.
SEARCH_META = re.compile(r'^\s*(?:results?|history|bar|box|engine|settings?|terms?)\b', re.I)
SEARCH_FILLER = re.compile(r'^\s*(?:(?:up|around|for|about|on|at|of|the|a|an|'
                           r'web|net|internet|online|please)\s+)+', re.I)
# Leading conversational scaffolding stripped from a query before it reaches Tavily.
QUERY_LEAD = re.compile(
    r'^(?:(?:ok(?:ay)?|now|so|and|hey|please|um+|uh+|well)[,.]?\s+|'
    r'tell\s+me\s+(?:about|of|the)?\s*|what\s+about\s+|how\s+about\s+|'
    # v2 run: "Can you tell me what is the closing price of Tesla" was sent to Tavily as
    # "me what is the actual closing price of tesla": the "you tell" alternative left "me".
    r'(?:do|can|could|would|will)\s+you\s+(?:(?:please\s+)?(?:tell|give|show|find|get)\s+me|'
    r'(?:please\s+)?(?:tell|know|find|say|give|show|get))\s+|'
    r'i\s+(?:want|need)\s+to\s+know\s+(?:about\s+)?)+', re.I)
FRESH_EXTRA = re.compile(r'\b(?:stock|share)\s+prices?\b|\bstocks?\b|\bshare\s+prices?\b|'
                         r'\bexchange\s+rates?\b|\bworld\s+cup\b|\bprice\s+of\b|'
                         r'\belections?\b|\bbreaking\s+news\b|\bcurrent\s+(?:price|value)\b|'
                         r'\b(?:dow\s+jones|nasdaq|s&p\s*500)\b', re.I)
FRESH_INFO = re.compile(r'\b(?:latest (?:news|updates?|price|version)|current (?:price|exchange rate|weather)|'
                        r'(?:price|exchange rate|news) (?:now|today)|announced today)\b', re.I)
REFERENCE = re.compile(r'\b(?:it|that|this|there|its|their|the same|both)\b', re.I)
# A follow-up that only changes the date: "but what about December 4th?", "and yesterday?".
MONTH = (r'(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|'
         r'sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)')
DATE_FOLLOWUP = re.compile(
    rf'\b(?:but\s+|and\s+)?(?:what|how)\s+about\s+(?:the\s+)?(?:{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?|'
    rf'\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH}|yesterday|last\s+(?:week|month|year|friday|monday)|'
    r'the\s+(?:day|week|month)\s+before|tomorrow)\b', re.I)
# Pointing words that make a search query meaningless on its own ("this company").
DEICTIC = re.compile(r'\b(?:this|that|these|those|it|its|them|they|their)\b', re.I)
NO_WEB = re.compile(r"\b(?:(?:do not|don['’]t|no)\s+(?:new\s+)?(?:search|look up|use the web)|"
                    r'without (?:searching|looking it up))\b', re.I)
# v1 run: the same question ("today's exchange rate of US dollar to BDT") was asked twice
# and searched twice; the second Tavily call returned the identical answer from their own
# cache in 73 ms, but it still cost credits and still spoke "I'll check the web." again.
# An explicit re-check must still be possible, so these phrases bypass the session cache.
FORCE_REFRESH = re.compile(
    r'\b(?:search|check|look(?:\s+it)?\s*up|try)\s+(?:it\s+|that\s+|them\s+|this\s+)?again\b|'
    r'\b(?:again|re)[-\s]?(?:search|check)\b|\brefresh\b|\bre-?run\s+the\s+search\b|'
    r'\b(?:new|another|fresh)\s+search\b|\bup[-\s]?to[-\s]?the[-\s]?(?:minute|second)\b|'
    r'\b(?:check|search)\s+(?:it\s+)?(?:one\s+more\s+time|once\s+more)\b', re.I)
# "check again the dollar rate" must search for "the dollar rate", and must land on the
# same cache key as the first ask, so the refreshed answer replaces the stale one.
REFRESH_WORDS = re.compile(
    r'\b(?:again|re-?search|re-?check|refresh|re-?run|one\s+more\s+time|once\s+more|'
    r'(?:new|another|fresh)\s+search)\b', re.I)

# ---- Live data -----------------------------------------------------------------------
# Regression: "What is the today's dollar rate in Bangladesh?" matched none of the fresh
# phrases above, so no tool was offered and the no-tool prompt ("speak as if you simply
# know") produced a confident, months-old rate. A question about something that changes
# by the hour or day (rates, prices, markets, scores, news, office holders) is searched.
CURRENCY = (r'(?:dollars?|usd|us\$|euros?|eur|pounds?(?:\s+sterling)?|gbp|yen|jpy|yuan|rmb|cny|'
            r'taka|bdt|rupees?|inr|pkr|lkr|npr|riyals?|sar|dirhams?|aed|ringgits?|myr|'
            r'francs?|chf|rubles?|roubles?|lira|krw|pesos?|baht|thb|dinars?|kwd|'
            r'cad|aud|sgd|hkd|bitcoins?|btc|ethereum|eth|usdt)')
AMOUNT = r'(?:an?|one|\d[\d,.]*)\s*'
# Always live, no time word needed: exchange rates, conversions, commodity/crypto prices,
# headlines, results of contests.
LIVE_ALWAYS = re.compile(
    rf'\b(?:(?:exchange|conversion|forex|currency)\s+rates?|{CURRENCY}\s+(?:exchange\s+)?rates?|'
    rf'rates?\s+(?:of|for)\s+(?:the\s+|one\s+)?{CURRENCY}|'
    rf'{AMOUNT}{CURRENCY}\s+(?:to|in|into|equals?)\s+{CURRENCY}|'
    rf'{CURRENCY}\s+(?:to|vs\.?|versus|against)\s+{CURRENCY}|'
    rf'(?:convert|conversion\s+of)\s+(?:{AMOUNT})?{CURRENCY}|'
    r'(?:bitcoin|btc|ethereum|crypto(?:currency)?|gold|silver|oil|crude|petrol|diesel|fuel|gas|'
    r'share|stock|market)\s+(?:prices?|rates?|values?)|'
    r'headlines?|breaking\s+news|who\s+(?:won|is\s+winning|is\s+leading)|'
    r'(?:live|final)\s+scores?|(?<!my )(?<!our )(?<!your )(?<!his )(?<!her )'
    r'scores?\s+(?:of|in|for)\s+(?:the|today|yesterday|last)|'
    r"what(?:['’]s|\s+is)\s+the\s+score)\b", re.I)
# A time word plus a changeable topic: "today's price", "current president", "news now".
LIVE_TIME = re.compile(
    r"\b(?:today(?:['’]s)?|tonight(?:['’]s)?|right\s+now|currently|current|live|at\s+the\s+moment|"
    r"this\s+(?:morning|afternoon|evening|week|month|year|season)(?:['’]s)?|yesterday(?:['’]s)?|"
    r"recent(?:ly)?|latest|newest|up[-\s]to[-\s]date|so\s+far|as\s+of|nowadays|these\s+days)\b|"
    r"\bnow\s*[?.!]*\s*$", re.I)
LIVE_TOPIC = re.compile(
    rf'\b(?:{CURRENCY}|rates?|prices?|costs?|value|worth|trading|quotes?|stocks?|shares?|markets?|'
    r'index|indices|crypto\w*|gold|silver|oil|petrol|fuel|inflation|interest|gdp|unemployment|'
    r'news|headlines?|updates?|events?|scores?|match(?:es)?|games?|results?|standings|'
    r'fixtures?|tournament|league|cup|winners?|champions?|election|elections|polls?|votes?|'
    r'president|prime\s+minister|minister|chancellor|king|queen|pope|ceo|leader|governor|mayor|'
    r'release|version|model|iphone|android|ios|windows|traffic|flights?|box\s+office|trending|'
    r'population|ranking|rankings|record|status|situation|happening)\b', re.I)
# "latest"/"newest"/"breaking" are live on their own: "what's the latest iPhone".
LIVE_STRONG = re.compile(r'\b(?:latest|newest|breaking|most\s+recent)\b', re.I)
# Answered from the prompt's own date, not the web.
DATE_QUESTION = re.compile(
    r"\b(?:what(?:['’]s|\s+is)\s+(?:the\s+|today['’]s\s+)?(?:date|day|time)\b|"
    r"what\s+(?:day|date|time)\s+is\s+it|what\s+year\s+is\s+it)", re.I)
# "And in India?", "What about the euro?" after a live question repeat the search.
LIVE_FOLLOWUP = re.compile(
    r"^\s*(?:(?:ok(?:ay)?|so|and|now|also)[,.]?\s+)*"
    r"(?:and|what\s+about|how\s+about|in|for|against|versus|vs\.?|same\s+for|now\s+for)\b", re.I)


def needs_live_data(text):
    """True for questions whose answer changes by the hour or day (rates, prices,
    markets, scores, news, current office holders). Weather keeps its own tool."""
    if not text or NO_WEB.search(text) or WEATHER.search(text) or DATE_QUESTION.search(text):
        return False
    if LIVE_ALWAYS.search(text) or LIVE_STRONG.search(text):
        return True
    return bool(LIVE_TIME.search(text) and LIVE_TOPIC.search(text))


def utterance_text(text):
    words = ' '.join(re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.lower()))
    return re.sub(r'\bo k\b', 'ok', words)


def is_backchannel(text):
    return BACKCHANNEL.fullmatch(utterance_text(text)) is not None


def stop_only(text):
    """True for an unambiguous stop request, with or without leading politeness.

    v1 run: "Okay, stop." was not recognised (the leading "okay" broke the fullmatch),
    so the fast path let Aiden talk on; the words were then held as filler and, because
    "okay" is an answer word, answered with "Got it. I'll stop there."

    "Wait." is deliberately NOT included: it is usually the opening of "Wait, actually,
    tell me about Rome", which the fragment hold joins. Only phrases that cannot start
    a request count here.
    """
    normalized = utterance_text(text)
    content = re.sub(rf'^(?:(?:please|just|can you|could you|{ACK_WORD})\s+)+', '',
                     normalized, flags=re.I).strip()
    return bool(DECISIVE_STOP.fullmatch(content))


def confirms_interruption(text):
    """Require lexical evidence before turning a speculative YIELD into a stop."""
    normalized = utterance_text(text)
    if STOP_REQUEST.fullmatch(normalized) or stop_only(text):
        return True
    if not normalized or BACKCHANNEL.fullmatch(normalized):
        return False
    content = re.sub(rf'^(?:{ACK_WORD}\s+)+', '', normalized, flags=re.I)
    return len(content.split()) >= 2 and content.split()[-1] not in ('but', 'and', 'so')


def is_fragment(text):
    """Only floor-taking filler, no request yet: "Wait, actually," / "Um, so" / "Sorry,"."""
    words = utterance_text(text).split()
    return 0 < len(words) <= 5 and all(w in FILLER for w in words)


# Whisper invents a few stock phrases on clicks, breaths and room noise. The v1 run on a
# RunPod 5090 produced five phantom "Thank you." and one "You" from non-speech sounds;
# each one either started a reply the user never asked for or cancelled a reply that was
# about to play. They are real phrases, so a clearly spoken one must still get through:
# a phantom is only dropped when it is short (a click or breath) or low-confidence.
# (no_speech_prob was 0.0 on every transcript of that run, so it cannot be used.)
PHANTOM_PHRASES = frozenset({
    'you', 'thank you', 'thanks', 'thank you very much', 'thanks for watching',
    'thank you for watching', 'bye', 'bye bye', 'goodbye'})
PHANTOM_MAX_VOICED = 0.7      # seconds of voice; real speech in the run had >= 1.1 s
PHANTOM_MIN_LOGPROB = -0.6    # avg log-prob; the phantoms scored -0.64 to -0.96


def is_phantom(text, voiced_s=None, avg_logprob=None):
    """True for a stock Whisper phrase heard on too little voice or with low confidence.

    `voiced_s` 0/None and `avg_logprob` None mean "unknown" and never count as evidence.
    """
    if utterance_text(text) not in PHANTOM_PHRASES:
        return False
    short = voiced_s is not None and 0 < voiced_s < PHANTOM_MAX_VOICED
    unsure = avg_logprob is not None and avg_logprob < PHANTOM_MIN_LOGPROB
    return short or unsure


def should_interrupt(text, control=None):
    """Decide a barge-in from a partial transcript (plus prosody when available).

    The prosody head alone proved unreliable at onset, so a clear transcript may stop
    Aiden without a YIELD, but the bar rises when prosody says CONTINUE. Backchannels
    and incomplete fragments ("okay but") never stop him; echo is checked by the caller.
    """
    normalized = utterance_text(text)
    if not normalized or BACKCHANNEL.fullmatch(normalized):
        return False
    if STOP_REQUEST.fullmatch(normalized) or stop_only(text):
        return True
    if not confirms_interruption(text):
        return False
    content = re.sub(rf'^(?:{ACK_WORD}\s+)+', '', normalized, flags=re.I)
    words = len(content.split())
    if control == '<|yield|>' or INTERRUPT_LEAD.match(content):
        return True
    if control == '<|continue|>':
        return words >= 6
    if control is None:          # prosody not in yet: a little stricter than respond/hold
        return words >= 4
    return words >= 3


def lead_cut(text, max_words):
    """End of a short first chunk in a growing text, or 0 to wait for more.

    Prefers an early clause mark; otherwise cuts after `max_words` complete words,
    extended by up to three words so the chunk does not end on "the"/"for"/"was",
    which TTS would read with a falling, sentence-final pitch.
    """
    words = list(re.finditer(r'\S+(?=\s)', text))   # only words already followed by a space
    for m in words[:max_words]:
        if re.search(r'[A-Za-z][,;:.!?]["”’)]*$', m.group()):
            return m.end()
    if len(words) < max_words:
        return 0
    for j in range(max_words - 1, min(max_words + 3, len(words))):
        word = words[j].group().lower().strip('"“”‘’()')
        if word not in FUNCTION_WORDS and not word.endswith('ly'):   # "partly | cloudy"
            return words[j].end()
    return words[max_words - 1].end() if len(words) >= max_words + 3 else 0


def split_lead(text, max_words=8):
    """Short first clause: TTS cost scales with audio length, so a ~1 s lead-in
    gets the avatar moving while the rest of the sentence synthesises."""
    words = text.split()
    if len(words) <= max_words:
        return text, ''
    cut = text.find(',')
    if 0 < cut < len(text) - 1 and len(text[:cut].split()) <= max_words:
        return text[:cut + 1].strip(), text[cut + 1:].strip()
    return ' '.join(words[:max_words]), ' '.join(words[max_words:])


def clean_query(text, limit=256):
    """Strip spoken scaffolding so the search box gets the topic, not the sentence."""
    query = text.strip(' .,:?!')
    for _ in range(4):
        stripped = QUERY_LEAD.sub('', query, count=1).strip(' .,:?!')
        if stripped == query:
            break
        query = stripped
    return query[:limit].strip()


def strip_refresh(query):
    """Drop "again"/"refresh" scaffolding from a query before it is sent or keyed.

    "can you check again the dollar rate to taka" must search for "dollar rate to taka"
    and land on the SAME key as the first ask, so the fresh result replaces the stale
    entry instead of creating a second one under "again ...".
    """
    original = str(query or '').strip()
    cleaned = re.sub(r'\s{2,}', ' ', REFRESH_WORDS.sub(' ', original)).strip(' .,:?!')
    # Removing "again" strands the verb it belonged to: "check again the rate" -> "check
    # the rate". A leading bare search verb is scaffolding, not part of the topic.
    cleaned = re.sub(r'^\s*(?:(?:can|could|would|will)\s+you\s+)?'
                     r'(?:please\s+)?(?:search|check|look\s*up|look|find|google|do|run)\b'
                     r'(?:\s+(?:for|up|on|at|me|it|that|this))*\s*', '', cleaned, flags=re.I)
    cleaned = re.sub(r'^\s*(?:the|a|an)\s+', '', cleaned, flags=re.I).strip(' .,:?!')
    return clean_query(cleaned) if cleaned else original


def requested_search(text, history=()):
    """Return a query for explicit searches and narrowly recognized fresh facts.

    Deliberately tolerant about phrasing: people say "Now, we'll search the web
    for X", "search the net for X", "look up X online", "search up X". Missing the
    verb phrase is worse than an extra search, because the fallback prompt then
    refuses the request outright.
    """
    if NO_WEB.search(text):
        return None
    verb = SEARCH_VERB.search(text)
    if verb and SEARCH_NOUN.search(text[verb.end():]):
        tail = text[verb.end():]
        m = re.search(r'\bfor\b\s*(.+)', tail, re.I)
        query = m.group(1) if m else SEARCH_NOUN.sub(' ', tail)
        query = query.strip(' .,:?!')
        if not query:
            query = next((x['content'] for x in reversed(history)
                          if x['role'] == 'user'), '')
        elif DEICTIC.search(query):
            # v1 run: "search online about this company and give me the details on it"
            # went to Tavily without the company name (it was in the previous message),
            # and the answer was about "Give Me Lemons Ltd". Name the topic.
            topic = next((x['content'] for x in reversed(history) if x['role'] == 'user'), '')
            if topic and not WEB_PREFIX.fullmatch(topic) and not SEARCH_VERB.search(topic):
                query = (f'{SEARCH_FILLER.sub("", query).strip(" .,:?!") or query}'
                         f' — topic: {clean_query(topic)[:115]}')
        return query[:256].strip() or None
    bare = SEARCH_IMPERATIVE.match(text)
    if bare:
        rest = text[bare.end():].strip(' .,:?!')
        if rest and not SEARCH_META.match(rest):
            query = SEARCH_FILLER.sub('', rest).strip(' .,:?!')
            if query:
                return clean_query(query)
    previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    date_part = DATE_FOLLOWUP.search(text)
    if date_part and previous and not WEATHER.search(text):
        # v2 run: after a Tesla price search, "give me the price of December 3rd but what
        # about December 4th?" went to Tavily without "Tesla" and returned Bitcoin 2023 and an
        # art auction. A follow-up that only changes the date keeps the earlier search topic.
        cut = max(i for i, m in enumerate(history) if m['role'] == 'user')   # drop `previous` onward
        earlier = requested_search(previous, list(history)[:cut])
        if earlier:
            topic = live_head(earlier.partition(' — topic: ')[0])
            when = re.sub(r'^(?:but\s+|and\s+)?(?:what|how)\s+about\s+(?:the\s+)?', '',
                          date_part.group(0), flags=re.I)
            return f'{when} — topic: {topic[:115]}'[:256].strip()
    if FRESH_EXTRA.search(text) or FRESH_INFO.search(text) or needs_live_data(text):
        # "Now tell me about stocks." is a request for current facts but carries no
        # URL-shaped query, so it still needs the pronoun/topic resolution below.
        query = clean_query(text)
    elif (previous and len(text.split()) <= 8 and not WEATHER.search(text)
          and (LIVE_FOLLOWUP.match(text) or REFERENCE.search(text))
          and needs_live_data(previous)):
        # "And in India?" right after "today's dollar rate in Bangladesh": same live
        # question, new detail. Without this the follow-up was answered from memory.
        return f'{clean_query(text)} — topic: {live_head(clean_query(previous))[:115]}'[:256].strip()
    else:
        match = WEB_PREFIX.match(text)
        if not match:
            return None
        query = clean_query(text[match.end():].strip(' :?.'))
    if REFERENCE.search(query) and len(query.split()) <= 8:
        # Use only the immediately preceding user topic, never the whole history.
        topic = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
        if topic and not WEB_PREFIX.fullmatch(topic):
            query = f'{query} — topic: {clean_query(topic)[:115]}'
    return query[:256].strip() or None



LIVE_QUERY_LEAD = re.compile(
    r"^(?:(?:what|how\s+much|how\s+many)(?:['’]s|\s+is|\s+are|\s+was|"
    r"\s+were|\s+does|\s+do)?\s+(?:the\s+|a\s+|an\s+)?|(?:can|could)\s+you\s+(?:tell\s+me|check|"
    r"find)\s+(?:the\s+)?|tell\s+me\s+(?:the\s+)?|give\s+me\s+(?:the\s+)?|i\s+want\s+(?:the\s+)?)+", re.I)
LIVE_QUERY_TIME = re.compile(r"\b(?:today(?:['’]s)?|right\s+now|currently|at\s+the\s+moment|now)\b\s*", re.I)


def live_head(text):
    """A live question without its scaffolding: "What is the today's dollar rate in
    Bangladesh?" -> "dollar rate in Bangladesh"."""
    original = text.strip(' .,:?!')
    head = LIVE_QUERY_TIME.sub('', LIVE_QUERY_LEAD.sub('', original)).strip(' .,:?!')
    return re.sub(r'^(?:the|a|an)\s+', '', head, flags=re.I) or original


# A date the user named themselves ("on 4th December", "December 4th", "3 Dec 2026").
NAMED_DATE = re.compile(rf'\b(?:\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{MONTH}|'
                        rf'{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?)\b', re.I)
SPOKEN_DATE = re.compile(
    r'\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|'
    r'twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|'
    rf'nineteenth|twentieth|thirtieth)\s+(?:of\s+)?{MONTH}\b|'
    rf'\b{MONTH}\s+(?:the\s+)?(?:first|second|third|fourth|fifth|sixth|seventh|eighth|'
    r'ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|'
    r'seventeenth|eighteenth|nineteenth|twentieth|thirtieth)\b', re.I)


def dated_question(text):
    """True when the question already names the day it is about."""
    return bool(NAMED_DATE.search(text or '') or SPOKEN_DATE.search(text or ''))


def live_query(query, today):
    """Search-engine form of a live question: no scaffolding and an explicit date, so
    a stale page from an earlier year does not rank first. "What is the today's dollar
    rate in Bangladesh" -> "dollar rate in Bangladesh 5 December 2026".

    v1 run: "the exchange rate of Bitcoin in US dollar on 4th December" was sent as
    "... on 4th December 6 December 2026". Tavily then answered "no source gives a
    price for 6 December", and Aiden said he had no rate for a day nobody asked about.
    A question that names its own date keeps it and only gains the year.
    """
    head, sep, topic = query.partition(' — topic: ')
    body = f'{live_head(head)}{sep}{topic}'.strip()
    if dated_question(body):
        year = str(today.year)
        return (body if re.search(r'\b(?:19|20)\d{2}\b', body) else f'{body} {year}')[:256].strip()
    return f'{body} {today.day} {today:%B %Y}'[:256].strip()


# ---- Session search cache ------------------------------------------------------------
# One conversation asks the same live question in several wordings ("Can you tell me what
# is the today's exchange rate of US dollar to BDT?" / "okay what is the today's exchange
# rate of us dollar to bdt"). Those must reach the same cache entry, so a query is reduced
# to a canonical key: spoken scaffolding and filler removed, currencies folded onto their
# code, spoken dates onto one form. Word ORDER is kept, because "usd to bdt" and
# "bdt to usd" are different questions.
CURRENCY_ALIASES = {
    'usd': 'usd', 'us dollar': 'usd', 'u s dollar': 'usd', 'american dollar': 'usd',
    'us$': 'usd', 'dollar': 'usd', 'dollars': 'usd', 'bucks': 'usd',
    'bdt': 'bdt', 'taka': 'bdt', 'takas': 'bdt', 'bangladeshi taka': 'bdt',
    'eur': 'eur', 'euro': 'eur', 'euros': 'eur',
    'gbp': 'gbp', 'pound': 'gbp', 'pounds': 'gbp', 'pound sterling': 'gbp',
    'jpy': 'jpy', 'yen': 'jpy', 'cny': 'cny', 'yuan': 'cny', 'rmb': 'cny',
    'inr': 'inr', 'rupee': 'inr', 'rupees': 'inr', 'indian rupee': 'inr',
    'pkr': 'pkr', 'lkr': 'lkr', 'npr': 'npr',
    'php': 'php', 'peso': 'php', 'pesos': 'php', 'philippine peso': 'php',
    'sar': 'sar', 'riyal': 'sar', 'riyals': 'sar',
    'aed': 'aed', 'dirham': 'aed', 'dirhams': 'aed',
    'btc': 'btc', 'bitcoin': 'btc', 'bitcoins': 'btc',
    'eth': 'eth', 'ethereum': 'eth', 'usdt': 'usdt', 'tether': 'usdt',
    'cad': 'cad', 'aud': 'aud', 'sgd': 'sgd', 'hkd': 'hkd', 'chf': 'chf',
    'krw': 'krw', 'thb': 'thb', 'baht': 'thb', 'myr': 'myr', 'ringgit': 'myr',
}
# Longest alias first, so "us dollar" wins over "dollar".
_CURRENCY_RE = re.compile(
    r'\b(?:' + '|'.join(re.escape(k) for k in
                        sorted(CURRENCY_ALIASES, key=len, reverse=True)) + r')\b', re.I)
MONTH_NUMBER = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}
ORDINAL_WORDS = {
    'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6,
    'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12,
    'thirteenth': 13, 'fourteenth': 14, 'fifteenth': 15, 'sixteenth': 16,
    'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19, 'twentieth': 20,
    'twenty first': 21, 'twenty second': 22, 'twenty third': 23, 'twenty fourth': 24,
    'twenty fifth': 25, 'twenty sixth': 26, 'twenty seventh': 27, 'twenty eighth': 28,
    'twenty ninth': 29, 'thirtieth': 30, 'thirty first': 31}
_ORDINAL_RE = re.compile(r'\b(' + '|'.join(sorted(ORDINAL_WORDS, key=len, reverse=True))
                         + r')\b', re.I)
# "4th December" / "December 4th" / "december 4 2026" -> "date:4-12".
_DAY_MONTH = re.compile(rf'\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH})\b', re.I)
_MONTH_DAY = re.compile(rf'\b({MONTH})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b', re.I)
# Noise that differs between two spoken versions of one question but means nothing.
KEY_STOPWORDS = frozenset(
    'a an the of for in on at to into is are was were be been am do does did '
    'what whats which who whose how much many me my you your i we us it its this that '
    'can could would will shall should please tell give show find get know say about '
    'okay ok now so and or but um umm uh uhh well hey today todays current currently '
    'right just actually really latest value values rate rates price prices exchange '
    'conversion convert worth cost costs quote quotes'.split())


def _shifted_day(today, delta):
    from datetime import date, timedelta
    day = date(today.year, today.month, today.day) + timedelta(days=delta)
    return f'{day.day} {day:%B}'.lower()      # the key is built from lowercased text


def search_key(query, today=None):
    """Canonical identity of a search query, for the per-session cache.

    Two spoken wordings of one question must produce the same key, while a genuinely
    different question must not. Currencies are folded onto their code, dates onto
    `date:<day>-<month>`, and pure scaffolding is dropped; the remaining order is kept,
    because "usd to bdt" and "bdt to usd" are different questions.
    """
    head, _sep, topic = str(query or '').lower().partition(' — topic: ')
    text = f'{head} {topic}'
    if today is not None:
        # "today", "right now", "at the moment" and "currently" all ask about the same
        # day, so "bitcoin price today" and "the bitcoin price right now" are one
        # question and must not be searched twice.
        text = re.sub(r"\b(?:today(?:'s|’s)?|right\s+now|at\s+the\s+moment|now|"
                      r"currently|current|at\s+present|this\s+moment)\b",
                      _shifted_day(today, 0), text)
        text = re.sub(r"\byesterday(?:'s|’s)?\b", _shifted_day(today, -1), text)
    text = _ORDINAL_RE.sub(lambda m: str(ORDINAL_WORDS[m.group(1).lower()]), text)

    def day_month(m):
        return f' date:{int(m.group(1))}-{MONTH_NUMBER.get(m.group(2)[:3].lower(), 0)} '

    def month_day(m):
        return f' date:{int(m.group(2))}-{MONTH_NUMBER.get(m.group(1)[:3].lower(), 0)} '

    text = _DAY_MONTH.sub(day_month, text)
    text = _MONTH_DAY.sub(month_day, text)
    text = _CURRENCY_RE.sub(lambda m: f' {CURRENCY_ALIASES[m.group(0).lower()]} ', text)
    tokens = re.findall(r"date:\d+-\d+|[^\W_]+(?:['’][^\W_]+)?", text)
    dates = sorted({t for t in tokens if t.startswith('date:')})
    words = []
    for token in tokens:
        if token.startswith('date:'):
            continue            # dates are appended last, so their position cannot matter
        # "what's" / "today’s" must reduce to the same stopword as "whats" / "todays".
        word = re.sub(r"['’]s\b", 's', token).replace('’', "'").replace("'", '')
        if word in KEY_STOPWORDS:
            continue
        # A bare year next to an explicit date is noise ("4 December 2026").
        if dates and re.fullmatch(r'(?:19|20)\d{2}', word):
            continue
        if not words or words[-1] != word:   # "dollar rate ... dollar" collapses
            words.append(word)
    return ' '.join(words + dates)


# 0 = keep a result for the whole conversation (what the demo asks for); >0 = seconds.
SEARCH_CACHE_TTL = float(os.environ.get('AIDEN_SEARCH_CACHE_TTL', '0'))
SEARCH_CACHE_MAX = int(os.environ.get('AIDEN_SEARCH_CACHE_MAX', '32'))


class SearchCache:
    """Successful web-search results for one conversation, keyed by `search_key`.

    Only `status == 'ok'` results are stored: an error or an empty result must be
    retried, never remembered. Entries expire after `ttl` seconds (0 = never, i.e. for
    the lifetime of the session) and the oldest is evicted past `limit`.
    """

    def __init__(self, ttl=None, limit=None, clock=time.monotonic):
        self.ttl = SEARCH_CACHE_TTL if ttl is None else float(ttl)
        self.limit = SEARCH_CACHE_MAX if limit is None else int(limit)
        self.clock = clock
        self.entries = {}          # key -> {'query', 'result', 'at'}
        self.hits = self.misses = 0

    def get(self, query, today=None):
        """(entry, key) for a usable hit, else (None, key)."""
        key = search_key(query, today)
        entry = self.entries.get(key) if key else None
        if entry is not None and self.ttl > 0 and self.clock() - entry['at'] > self.ttl:
            self.entries.pop(key, None)
            entry = None
        if entry is None:
            self.misses += 1
            return None, key
        self.hits += 1
        return entry, key

    def put(self, key, query, result):
        if not key or not isinstance(result, dict) or result.get('status') != 'ok':
            return None
        self.entries.pop(key, None)
        self.entries[key] = {'query': query, 'result': result, 'at': self.clock()}
        while len(self.entries) > max(1, self.limit):
            self.entries.pop(next(iter(self.entries)))
        return key

    def age(self, entry):
        return round(self.clock() - entry['at'], 1)


def tools_for_turn(tools, text, history=()):
    """Offer only native tools relevant to the latest utterance."""
    if requested_search(text, history):
        web = [t for t in tools if t['function']['name'] == 'web_search']
        if web:
            return web
    wanted = set()
    previous = next((m['content'] for m in reversed(history) if m['role'] == 'user'), '')
    if WEATHER.search(text) or (WEATHER.search(previous) and WEATHER_FOLLOWUP.match(text)
                                and len(text.split()) <= 7 and not STORE_RETURNS.search(text)
                                and not ARITHMETIC.search(text)):
        wanted.add('get_weather')
    if STORE_RETURNS.search(text):
        wanted.add('search_local_docs')
    if ARITHMETIC.search(text):
        wanted.add('calculate')
    return [t for t in tools if t['function']['name'] in wanted]


class PublicSpeech:
    """Never send markup or reasoning to TTS, even across token boundaries."""

    def __init__(self, lead_words=0):
        self.offset = 0
        self.lead_words = lead_words

    @staticmethod
    def public(raw):
        raw = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
        return raw.split('<', 1)[0]

    @staticmethod
    def in_tool(raw):
        return raw.rfind('<tool_call>') > raw.rfind('</tool_call>')

    def feed(self, raw, final=False):
        text = self.public(raw)
        out = []
        while rest := text[self.offset:]:
            # Wait for following whitespace so decimal points do not split numbers.
            boundary = re.search(r'[.!?](?=\s)|[,;](?=\s)', rest)
            end = boundary.end() if boundary and boundary.end() >= 18 else 0
            if not end:
                phrase = re.search(r'[.!?](?=\s)', rest[18:])
                end = 18 + phrase.end() if phrase else 0
            if not end and len(rest) > 75:
                end = rest.rfind(' ', 24, 76)
            if self.offset == 0 and self.lead_words and not final:
                # First chunk only: start speaking on a short lead-in, not a full clause.
                lead = lead_cut(rest, self.lead_words)
                if lead and (end <= 0 or lead < end):
                    end = lead
            if end <= 0 and (final or text != raw and '<tool_call>' in raw):
                end = len(rest)
            if end <= 0:
                break
            if rest[:end].strip():
                out.append(rest[:end].strip())
            self.offset += end
        return out


def tool_calls(raw, tools):
    schema = {t['function']['name']: t['function']['parameters'] for t in tools}
    tail = re.sub(r'^\s*<think>.*?</think>\s*', '', raw, flags=re.S)
    if '<' not in tail:
        return []
    tail = tail[tail.index('<'):].strip()
    calls = []
    while tail:
        match = BLOCK.match(tail)
        if not match:
            raise ValueError('Incomplete or invalid tool block; nothing executed')
        name, body = match.groups()
        args = {}
        while body:
            arg = PARAM.match(body)
            if not arg or arg[1] in args or not 0 < len(arg[2].strip()) <= 256 or '<' in arg[2]:
                raise ValueError('Invalid tool arguments; nothing executed')
            args[arg[1]] = arg[2].strip()
            body = body[arg.end():].strip()
        spec = schema.get(name, {})
        if name == 'get_weather' and 'date' in spec.get('properties', {}):
            args.setdefault('date', 'today')
        if not spec or not set(spec.get('required', ())) <= args.keys() <= spec['properties'].keys():
            raise ValueError('Unknown tool or invalid arguments; nothing executed')
        calls.append({'type': 'function', 'function': {'name': name, 'arguments': args}})
        if len(calls) > 4:
            raise ValueError('Too many calls; nothing executed')
        tail = tail[match.end():].strip()
    return calls


def demo_tool(call):
    name, args = call['function']['name'], call['function']['arguments']
    if name == 'get_weather':
        k = hashlib.sha256(args['city'].lower().encode()).digest()[0]
        return {'status': 'ok', 'mock': True, **args, 'condition': 'partly cloudy',
                'temperature_c': 10 + k % 15, 'precipitation_chance_percent': 20 + k % 20,
                'wind_kph': 8 + k % 12}
    if name == 'search_local_docs':
        if not STORE_RETURNS.search(args['query']):
            return {'status': 'no_match', 'mock': True,
                    'message': 'No matching store-return document.'}
        return {'status': 'ok', 'mock': True, **args,
                'policy': 'Returns are accepted within 30 days with the original receipt.'}
    if name == 'calculate':
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow}

        def number(node, depth=0):
            if depth > 12:
                raise ValueError('expression too deep')
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                v = float(node.value)
            elif isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                v = number(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
            elif isinstance(node, ast.BinOp) and type(node.op) in ops:
                x, y = number(node.left, depth + 1), number(node.right, depth + 1)
                if isinstance(node.op, ast.Pow) and (abs(y) > 10 or x < 0 and not y.is_integer()):
                    raise ValueError('power out of range')
                v = ops[type(node.op)](x, y)
            else:
                raise ValueError('not arithmetic')
            if not math.isfinite(v) or abs(v) > 1e15:
                raise ValueError('number out of range')
            return v

        try:
            expr = args['expression'].replace('×', '*').replace('÷', '/')
            result = number(ast.parse(expr, mode='eval').body)
            return {'status': 'ok', 'expression': args['expression'], 'result': result}
        except (ValueError, SyntaxError, ArithmeticError):
            return {'status': 'error', 'message': 'Unsupported arithmetic expression.'}
    return {'status': 'error', 'message': 'Tool not available in this demo.'}


def audio_payload(pcm, op):
    f = io.BytesIO()
    with wave.open(f, 'wb') as w:
        w.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
        w.writeframes(pcm)
    return {'op': op, 'wav_b64': base64.b64encode(f.getvalue()).decode()}


@dataclass
class Prompt:
    events: list
    history: list = field(default_factory=list)
    played: str = ''
    tools_ctx: list = field(default_factory=list)
    available_tools: list | None = None


@dataclass
class Reply:
    epoch: int
    text: str
    cancelled: threading.Event = field(default_factory=threading.Event)
    speech: asyncio.Queue = field(default_factory=asyncio.Queue)
    chunks: dict = field(default_factory=dict)
    heard: dict = field(default_factory=dict)
    playing: set = field(default_factory=set)
    playback: asyncio.Event = field(default_factory=asyncio.Event)
    messages: list = field(default_factory=list)
    holding: bool = False
    generated: bool = False
    task: asyncio.Task | None = None

    @property
    def played(self):
        return ' '.join(self.heard[k] for k in sorted(self.heard))


@dataclass
class MicTurn:
    onset_at: float
    overlap: Reply | None
    prosody_control: str | None = None
    checks: int = 0
    floor_job: asyncio.Task | None = None
    prosody_job: asyncio.Task | None = None
    read_voiced: int = 0    # voiced samples covered by the last transcript read
    # --- logging only: identifies the utterance and describes its loudness
    index: int = 0
    voiced_s: float = 0.0     # seconds of voice in the finished utterance (0 = unknown)
    rms_max: float = 0.0
    rms_sum: float = 0.0
    frames: int = 0

    @property
    def name(self):
        return f'utt_{self.index:04d}'

    @property
    def rms_mean(self):
        return self.rms_sum / self.frames if self.frames else 0.0


class Connection:
    def __init__(self, demo, ws):
        self.demo, self.ws = demo, ws
        # The tests build a Connection from bare namespaces; a missing log must not fail.
        self.log = getattr(demo, 'log', None) or NullLog()
        self.utterances = 0        # microphone utterances seen in this session
        self.mic_wav = None        # file name of the last saved utterance audio
        self.history = deque(maxlen=6)
        self.epoch, self.reply = 0, None
        self.pre = deque(maxlen=6)
        self.pcm, self.quiet, self.voiced = bytearray(), 0, 0
        self.mic: MicTurn | None = None
        self.recent_playback: tuple[float, Reply] | None = None
        self.input_jobs = set()
        self.input_clear = asyncio.Event()
        self.input_clear.set()
        self.end_lock = asyncio.Lock()
        self.send_lock = asyncio.Lock()
        self.asr_revision = 0
        self.finishing = set()
        self.fragment = None   # held "Wait, actually," awaiting the rest of the sentence
        # Answers to live questions already searched in this conversation. Asking the
        # same thing again is answered from the first result instead of a new search.
        self.searches = SearchCache()

    async def send(self, kind, **payload):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_json({'type': kind, **payload})

    async def send_raw(self, data: bytes):
        if not self.ws.closed:
            async with self.send_lock:
                await self.ws.send_bytes(data)

    def spawn(self, coro):
        async def observe():
            try:
                await coro
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOG.exception('Live demo task failed')
                self.log.event('ERROR', repr(exc)[:400],
                               traceback=traceback.format_exc()[-2000:])
                await self.send('error', message='A live worker failed. Check the server log.')
        task = asyncio.create_task(observe())
        self.finishing.add(task)
        task.add_done_callback(self.finishing.discard)
        return task

    async def cancel(self, reason):
        r = self.reply
        if not r:
            return
        unheard = [r.chunks[k] for k in sorted(r.chunks) if k not in r.heard]
        self.log.event('CANCEL', f'cut reply to {r.text!r}', epoch=r.epoch, reason=reason,
                       clauses_sent=len(r.chunks), clauses_heard=len(r.heard),
                       generated=r.generated, heard_text=r.played,
                       unheard_text=' '.join(unheard) or None)
        if r.playing:
            self.recent_playback = (time.monotonic(), r)
        r.cancelled.set()
        if r.task:
            r.task.cancel()
        self.history.append([{'role': 'user', 'content': r.text.replace('<', '‹').replace('>', '›')}] +
                            ([{'role': 'assistant', 'content': r.played}] if r.played else []))
        self.reply = None
        await self.send('cancel', epoch=r.epoch, reason=reason)
        await self.send('state', state='listening')

    async def begin(self, text, words=(), *, reason='new request', source='unknown'):
        await self.cancel(reason)
        self.epoch += 1
        r = self.reply = Reply(self.epoch, text)
        self.log.event('USER', text, epoch=r.epoch, source=source, words=len(words))
        await self.send('state', state='thinking', epoch=r.epoch)
        events = [{'text': w['w'], 'vec': w.get('vec_b64')} for w in words]
        r.task = self.spawn(self.generate(r, events or [{'text': text}]))

    def history_messages(self):
        return [m for turn in self.history for m in turn]

    async def generate(self, r, events):
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()

        def emit(kind, **payload):
            loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

        audio = self.spawn(self.speak(r))
        public = []
        seen = set()
        history = self.history_messages()
        available = tools_for_turn(self.demo.brain.tools, r.text, history)
        try:
            today = datetime.now().astimezone().date()
            raw_query = requested_search(r.text, history)
            search_query = raw_query
            forced = bool(search_query and FORCE_REFRESH.search(r.text))
            if forced:
                # "check again the dollar rate" searches for the rate, not for "again".
                search_query = strip_refresh(search_query) or search_query
            if search_query and (needs_live_data(r.text) or needs_live_data(search_query)):
                search_query = live_query(search_query, today)
            offered = [t['function']['name'] for t in available]
            # A forced refresh still computes the key, so the new result REPLACES the
            # stale entry instead of leaving it to be served to the next question.
            cached, cache_key = ((None, search_key(search_query, today)) if forced
                                 else (None, None) if not search_query
                                 else self.searches.get(search_query, today))
            self.log.event('ROUTE', r.text, epoch=r.epoch, tools=offered,
                           live_data=needs_live_data(r.text), raw_query=raw_query,
                           search_query=search_query, cache_key=cache_key or None,
                           cache=('hit' if cached else 'refresh requested' if forced
                                  else 'miss' if search_query else None),
                           web_search_configured=bool(getattr(self.demo, 'web_search', None)),
                           history_turns=len(self.history))
            if search_query and any(t['function']['name'] == 'web_search' for t in available):
                call = {'type': 'function', 'function': {'name': 'web_search',
                                                         'arguments': {'query': search_query}}}
                if cached is not None:
                    # Same question, already answered in this conversation: reuse the
                    # first result instead of paying for (and waiting on) a new search.
                    if await self.reuse_search(r, call, cached) is None:
                        return
                    available = []
                else:
                    print(f'[search {r.epoch}] query={search_query!r}', flush=True)
                    ack = 'I’ll check the web.'
                    public.append(ack)
                    r.speech.put_nowait(ack)
                    results = await self.resolve_tools(r, [call])
                    if results is None:
                        return
                    available = []  # summarize the result; never start a second search here
                    self.searches.put(cache_key, search_query, results[0])
                    if results[0]['status'] != 'ok':
                        notice = 'I couldn’t verify that with web search right now.'
                        public.append(notice)
                        r.speech.put_nowait(notice)
                        await self.complete(r, audio, public)
                        return
            tts = getattr(self.demo, 'tts', None)

            def pause():
                # Read from the thinker thread: two plain attribute/len reads, no await.
                return bool(getattr(tts, 'busy', False)) and r.speech.qsize() >= THINKER_YIELD

            for attempt in range(3):
                prompt = Prompt(events, history, tools_ctx=list(r.messages), available_tools=available)

                async def inference():
                    try:
                        return await asyncio.to_thread(self.demo.brain.turn, prompt, emit, r.cancelled,
                                                       pause if THINKER_YIELD > 0 else None)
                    finally:
                        queue.put_nowait((None, {}))

                task = asyncio.create_task(inference())
                try:
                    while True:
                        kind, payload = await queue.get()
                        if kind is None:
                            break
                        if kind == 'trace':
                            # Thinker internals: prompt, stop reason, raw output. Never
                            # forwarded to the browser, only written to the log.
                            self.log.event('THINK', payload.pop('raw', ''), epoch=r.epoch,
                                           attempt=attempt, **payload)
                            continue
                        if kind == 'sentence':
                            text = payload['text']
                            # The thinker already cuts a LEAD_WORDS lead-in; this catches a
                            # long first clause (lead disabled, or avatar's historic 8-word cut).
                            # It used to run only with an avatar, so browser mode synthesised
                            # a whole first clause before any audio could play.
                            if not public and (LEAD_WORDS or self.demo.avatar):
                                head, tail = split_lead(text, LEAD_WORDS + 3 if LEAD_WORDS else 8)
                                if tail:
                                    r.speech.put_nowait(head)
                                    r.speech.put_nowait(tail)
                                    public.append(text)
                                    continue
                            public.append(text)
                            r.speech.put_nowait(text)
                        else:
                            await self.send(kind, epoch=r.epoch, **payload)
                    raw = await task
                    print(f'[turn {r.epoch}] inference done chars={len(raw)}', flush=True)
                finally:
                    if not task.done():
                        task.cancel()
                try:
                    calls = tool_calls(raw, available)
                except ValueError as exc:
                    await self.send('error', message=str(exc))
                    # v2 run: after the one allowed web search the model asked for a second
                    # one (the first returned the wrong topic) and the user was told to
                    # "rephrase" a request that was fine. Say what actually happened.
                    message = ('The search didn’t turn up a clear answer for that. '
                               'Could you tell me a bit more about what you want to know?'
                               if any(m.get('role') == 'tool' for m in r.messages) else
                               'I couldn’t complete that lookup. Could you rephrase the request?')
                    self.log.event('ROUTE', str(exc), epoch=r.epoch, decision='tool call rejected',
                                   searched_already=any(m.get('role') == 'tool' for m in r.messages))
                    public.append(message)
                    r.speech.put_nowait(message)
                    break
                if not calls:
                    break
                keys = [json.dumps(c, sort_keys=True) for c in calls]
                if attempt == 2 or len(set(keys)) != len(keys) or seen.intersection(keys):
                    await self.send('error', message='Repeated tool call suppressed.')
                    break
                seen.update(keys)
                if await self.resolve_tools(r, calls) is None:
                    return
                if any(c['function']['name'] == 'get_weather' for c in calls):
                    notice = 'This is a demo forecast, not live weather.'
                    public.append(notice)
                    r.speech.put_nowait(notice)
            print(f'[turn {r.epoch}] complete', flush=True)
            await self.complete(r, audio, public)
        finally:
            audio.cancel()

    async def reuse_search(self, r, call, entry):
        """Answer from a search this conversation already ran.

        The cached call and result are put into the turn exactly as a live search
        would, so the thinker sees the same sources and cannot contradict what it
        said the first time. No Tavily request, no "I'll check the web." preamble.
        """
        result = entry['result']
        age = self.searches.age(entry)
        self.log.event('TOOL', 'web_search cache hit', epoch=r.epoch,
                       args=call['function']['arguments'], age_s=age,
                       first_query=entry['query'], status=result.get('status'))
        print(f'[search {r.epoch}] cache hit age={age}s '
              f'query={call["function"]["arguments"]["query"]!r}', flush=True)
        await self.send('tool', stage='pending', name='web_search',
                        args=call['function']['arguments'], epoch=r.epoch, cached=True)
        await self.input_clear.wait()
        if self.reply is not r:
            return None
        r.messages.append({'role': 'assistant', 'content': r.played if not r.messages else '',
                           'tool_calls': [call]})
        r.messages.append({'role': 'tool', 'content': json.dumps(result, ensure_ascii=False)})
        await self.send('tool', stage='ready', name='web_search', result=result,
                        epoch=r.epoch, cached=True, age_s=age)
        await self.send('state', state='thinking', epoch=r.epoch)
        return [result]

    async def resolve_tools(self, r, calls):
        r.holding = True
        await self.send('state', state='hold', epoch=r.epoch)
        for call in calls:
            f = call['function']
            await self.send('tool', stage='pending', name=f['name'], args=f['arguments'], epoch=r.epoch)

        async def run(call):
            f = call['function']
            t0 = time.monotonic()
            self.log.event('TOOL', f"{f['name']} called", epoch=r.epoch, args=f['arguments'])
            if f['name'] == 'web_search' and self.demo.web_search:
                # The model can also ask for a search itself; the same question must
                # not be bought twice just because it arrived by this path.
                query = f['arguments']['query']
                # Same date context as generate(), so one question cannot end up
                # stored under two keys depending on which path issued it.
                entry, key = self.searches.get(query, datetime.now().astimezone().date())
                if entry is not None:
                    self.log.event('TOOL', 'web_search cache hit', epoch=r.epoch,
                                   args=f['arguments'], age_s=self.searches.age(entry),
                                   first_query=entry['query'], source='model tool call')
                    return entry['result']
                result = await self.demo.web_search(query)
                self.searches.put(key, query, result)
            else:
                await asyncio.sleep(self.demo.tool_delay)
                result = demo_tool(call)
            # A tool result is arbitrary data, so it is nested rather than spread into
            # the event fields, where a key like "ms" would collide.
            summary = dict(result) if isinstance(result, dict) else {'result': result}
            sources = summary.pop('results', None)
            self.log.event('TOOL', f"{f['name']} returned", epoch=r.epoch,
                           ms=round((time.monotonic() - t0) * 1000),
                           status=summary.get('status'), result=summary,
                           sources=[{'title': s.get('title'), 'url': s.get('url'),
                                     'excerpt': s.get('excerpt')} for s in sources]
                           if isinstance(sources, list) else None)
            return result

        results = await asyncio.gather(*(run(c) for c in calls))
        # If user audio is being resolved, do not let an old result race it.
        await self.input_clear.wait()
        if self.reply is not r:
            return None
        r.messages.append({'role': 'assistant', 'content': r.played if not r.messages else '',
                           'tool_calls': calls})
        for call, result in zip(calls, results):
            name = call['function']['name']
            r.messages.append({'role': 'tool', 'content': json.dumps(result, ensure_ascii=False)})
            await self.send('tool', stage='ready', name=name, result=result, epoch=r.epoch)
        r.holding = False
        await self.send('state', state='thinking', epoch=r.epoch)
        return results

    async def complete(self, r, audio, public):
        print(f'[complete {r.epoch}] sentinel, awaiting audio', flush=True)
        r.speech.put_nowait(None)
        await audio
        print(f'[complete {r.epoch}] audio done sentences={len(r.chunks)} heard={len(r.heard)}', flush=True)
        if self.reply is r:
            r.generated = True
            self.log.event('AIDEN', ' '.join(public), epoch=r.epoch,
                           clauses=len(r.chunks), heard=len(r.heard), user=r.text)
            await self.send('reply', text=' '.join(public), epoch=r.epoch)
            # The avatar keeps emitting frames after the text is done; the UI must
            # not wait for the frame clock to accept input again.
            await self.send('state', state='listening')
            await self.finish(r)

    async def speak(self, r):
        done = False
        while not done:
            while not self.demo.avatar and len(r.chunks) - len(r.heard) >= max(2, AHEAD_CLAUSES):
                # The avatar's own PCM return stream is the pacing clock in avatar
                # mode; only the browser-audio path needs this client-ack gate.
                r.playback.clear()
                try:
                    await asyncio.wait_for(r.playback.wait(), 10)
                except asyncio.TimeoutError:
                    # A client that never acknowledges (headless test, flaky tab)
                    # must degrade, not kill the turn: assume the oldest clause played.
                    for seq in sorted(r.chunks):
                        if seq not in r.heard:
                            r.heard[seq] = r.chunks[seq]
                            break
                    r.playback.set()
            # Serial synthesis is measurably faster than the model's list path
            # (4.6 s vs 2.3 s for the first sentence), so one clause at a time.
            batch = []
            item = await r.speech.get()
            if item is None:
                done = True
            else:
                batch.append(item)
            if not batch:
                break
            # Two clauses per synthesis call: the TTS model runs at ~1x real time
            # per sentence, so batching is what lets it feed ahead of playback.
            result = await self.demo.tts.call({'op': 'tts', 'texts': batch})
            if self.reply is not r:
                return
            audios = result.get('audios') or [{
                'audio_b64': result['audio_b64'], 'dur': result.get('dur')}]
            for text, audio in zip(batch, audios):
                seq = len(r.chunks) + 1
                r.chunks[seq] = text
                self.log.event('TTS', text, epoch=r.epoch, seq=seq,
                               dur_s=audio.get('dur'), ms=result.get('ms'),
                               rtf=result.get('rtf'))
                if self.demo.avatar:
                    await self.demo.avatar.speak_wav(audio['audio_b64'], r.epoch, seq)
                else:
                    await self.send('audio', epoch=r.epoch, seq=seq, text=text,
                                    b64=audio['audio_b64'], ms=result.get('ms'),
                                    dur=audio.get('dur'), rtf=result.get('rtf'))
            print(f'[speak {r.epoch}] batch={len(batch)} tts={result.get("ms")}ms '
                  f'rtf={result.get("rtf")} words={sum(len(t.split()) for t in batch)}', flush=True)
        if self.demo.avatar:
            await self.demo.avatar.end_reply()
            print(f'[speak {r.epoch}] end_reply done', flush=True)

    async def mark_played(self, seq):
        r = self.reply
        if r and seq in r.chunks and seq not in r.heard:
            r.heard[seq] = r.chunks[seq]
            r.playback.set()
            await self.finish(r)

    async def finish(self, r):
        if self.reply is r and r.generated and len(r.chunks) == len(r.heard):
            turn = [{'role': 'user', 'content': r.text.replace('<', '‹').replace('>', '›')}]
            # The final played transcript already contains the audible preamble.
            turn.extend({**m, 'content': ''} if m.get('tool_calls') else m for m in r.messages)
            if r.played:
                turn.append({'role': 'assistant', 'content': r.played})
            self.history.append(turn)
            self.reply = None
            await self.send('state', state='listening')

    def overlap_at(self, now):
        r = self.reply
        # Keep the context during synthesis gaps and between queued audio chunks.
        if r and (r.holding or r.chunks):
            return r
        if self.recent_playback and now - self.recent_playback[0] <= PLAYBACK_TAIL:
            return self.recent_playback[1]
        return None

    def pcm_frame(self, pcm):
        if not 0 < len(pcm) <= 8192 or len(pcm) % 2:
            return
        x = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
        rms = float(np.sqrt(np.mean(x * x)))
        voiced = rms > 360
        if not self.pcm and not voiced:
            self.pre.append(pcm)
            return
        if not self.pcm:
            self.pcm.extend(b''.join(self.pre))
            self.pre.clear()
            at = time.monotonic()
            self.utterances += 1
            overlap = self.overlap_at(at)
            self.mic = MicTurn(at, overlap, index=self.utterances)
            self.input_clear.clear()
            self.log.event('MIC', f'{self.mic.name} onset', rms=round(rms),
                           overlap_epoch=overlap.epoch if overlap else None,
                           aiden_speaking=bool(overlap))
        mic = self.mic
        assert mic is not None
        mic.frames += 1
        mic.rms_sum += rms
        mic.rms_max = max(mic.rms_max, rms)
        self.pcm.extend(pcm)
        self.voiced += len(x) if voiced else 0
        self.quiet = 0 if voiced else self.quiet + len(x)
        # Overlap checks every 0.2 s of voiced speech (previously only two, at 0.2 s and
        # 0.6 s, and the second could stop Aiden only if prosody said YIELD at that
        # instant; otherwise the stop waited for the 560 ms endpoint plus full ASR).
        if (voiced and mic.overlap and self.reply is mic.overlap and mic.checks < FLOOR_CHECKS
                and self.voiced >= FLOOR_STEP * (mic.checks + 1)
                and (not mic.floor_job or mic.floor_job.done())):
            mic.checks += 1
            pcm = bytes(self.pcm)
            read = self.voiced >= TRANSCRIPT_FROM
            # Prosody keeps the trained 0.8 s onset window; the transcript gets up to 3 s.
            if read:
                mic.read_voiced = self.voiced
            mic.floor_job = self.spawn(self.floor(mic, pcm[-25600:], read,
                                                  pcm[-96000:] if read else None))
        elif (not voiced and mic.overlap and self.reply is mic.overlap
              and self.quiet >= PAUSE_READ and self.voiced >= PAUSE_MIN_VOICE
              and self.voiced - mic.read_voiced >= PAUSE_MIN_VOICE
              and (not mic.floor_job or mic.floor_job.done())):
            # Pause after new speech: read it now instead of at the endpoint. The
            # endpoint transcribes the same audio ~0.3 s later anyway, so this adds no
            # new way to stop Aiden; it only stops him sooner.
            mic.read_voiced = self.voiced
            pcm = bytes(self.pcm)
            mic.floor_job = self.spawn(self.floor(mic, pcm[-25600:], True, pcm[-96000:]))
        if self.quiet >= int(.56 * RATE) or len(self.pcm) >= 28 * RATE:
            self.endpoint()

    async def floor(self, mic, pcm, confirmed, text_pcm=None):
        """Overlap check: a prosody decision and (if `confirmed`) a partial transcript.

        Prosody runs as its own task (one at a time) and never holds up the transcript:
        a slow thinker decision (GPU lock, kernel compile) used to block every later
        check, so a clear "Wait, ..." waited for the 560 ms endpoint. The transcript
        decision uses the latest prosody result available. Echo never stops Aiden.
        """
        r = mic.overlap
        if not r or self.mic is not mic or self.reply is not r:
            return
        if not mic.prosody_job or mic.prosody_job.done():
            mic.prosody_job = self.spawn(self.prosody(mic, r, pcm))
        if not confirmed:
            return
        t0 = time.monotonic()
        res = await self.demo.input.call(audio_payload(text_pcm or pcm, 'partial'))
        text = res.get('text', '')
        if self.mic is not mic or self.reply is not r:
            return
        echo = bool(text) and self._looks_like_echo(text, r)
        stop = bool(text) and should_interrupt(text, mic.prosody_control) and not echo
        self.log.event('PROBE', text or '(empty)', utt=mic.name, epoch=r.epoch,
                       prosody=mic.prosody_control, echo=echo, stop=stop,
                       asr_ms=round((time.monotonic() - t0) * 1000),
                       onset_ms=round((time.monotonic() - mic.onset_at) * 1000))
        print(f'[floor {r.epoch}] partial={text!r} prosody={mic.prosody_control} '
              f'asr={(time.monotonic() - t0) * 1000:.0f}ms '
              f'onset+{(time.monotonic() - mic.onset_at) * 1000:.0f}ms stop={stop}', flush=True)
        await self.send('probe', epoch=r.epoch, text=text, prosody=mic.prosody_control,
                        asr_ms=round((time.monotonic() - t0) * 1000),
                        ms=round((time.monotonic() - mic.onset_at) * 1000), stop=stop)
        if stop:
            await self.send('floor', control='<|yield|>', source='confirmed interruption',
                            text=text, prosody_control=mic.prosody_control,
                            epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))
            await self.cancel('voice interruption')

    async def prosody(self, mic, r, pcm):
        """Onset prosody -> thinker floor decision; reported as a provisional event."""
        t0 = time.monotonic()
        v = (await self.demo.input.call(audio_payload(pcm, 'onset')))['vec']
        if not v or self.mic is not mic or self.reply is not r:
            return
        ctrl, _ = await asyncio.to_thread(self.demo.brain.decide,
                                          Prompt([{'vec': v}], played=r.played))
        print(f'[floor {r.epoch}] prosody={ctrl} {(time.monotonic() - t0) * 1000:.0f}ms', flush=True)
        self.log.event('PROSODY', ctrl, utt=mic.name, epoch=r.epoch,
                       ms=round((time.monotonic() - t0) * 1000))
        if self.mic is not mic or self.reply is not r or ctrl == mic.prosody_control:
            return
        mic.prosody_control = ctrl
        await self.send('floor', control=ctrl, source='prosody', provisional=True,
                        epoch=r.epoch, ms=round((time.monotonic()-mic.onset_at)*1000))

    def endpoint(self):
        pcm, mic, voice = bytes(self.pcm), self.mic, self.voiced
        reason = 'silence' if self.quiet >= int(.56 * RATE) else 'max length'
        self.pcm.clear()
        self.voiced = self.quiet = 0
        self.mic = None
        accepted = mic is not None and voice >= .11 * RATE
        if mic is not None:
            mic.voiced_s = voice / RATE
            self.mic_wav = self.log.wav(mic.name, pcm)
            self.log.event('MIC', f'{mic.name} end',
                           dur_s=round(len(pcm) / 2 / RATE, 2),
                           voiced_s=round(voice / RATE, 2),
                           rms_max=round(mic.rms_max), rms_mean=round(mic.rms_mean),
                           reason=reason, accepted=accepted,
                           overlap_epoch=mic.overlap.epoch if mic.overlap else None,
                           wav=self.mic_wav)
        if accepted:
            task = self.spawn(self.transcribe(pcm, mic, self.asr_revision))
            self.input_jobs.add(task)
            task.add_done_callback(self.input_done)
        else:
            self.input_done(None)

    def input_done(self, task):
        self.input_jobs.discard(task)
        if not self.pcm and not self.input_jobs:
            self.input_clear.set()

    @staticmethod
    def _looks_like_echo(text, r):
        """Ignore the mic hearing Aiden: words already in his own output.

        Speaker bleed arrives as one or two half-recognised words, so a short
        transcript must be entirely his, while a longer one only needs half. The
        flat 0.6 threshold let a two-word echo become a "voice interruption".
        """
        words = re.findall(r"[a-z0-9']+", text.lower())
        if not words:
            return False
        own = set(re.findall(r"[a-z0-9']+", ' '.join(r.chunks.values()).lower()))
        if not own:
            return False
        hit = sum(1 for w in words if w in own)
        if len(words) <= 2:
            return hit == len(words)
        return hit / len(words) >= 0.5

    async def transcribe(self, pcm, mic, revision):
        async with self.end_lock:
            if revision != self.asr_revision:
                return
            res = await self.demo.input.call(audio_payload(pcm, 'asr'))
            text = res['text'].strip()
            segments = res.get('segments') or []
            self.log.event('ASR', text or '(empty)', utt=mic.name,
                           ms=res.get('ms'), words=len(res.get('words') or []),
                           no_speech=max((s.get('no_speech_prob') for s in segments),
                                         default=None),
                           avg_logprob=min((s.get('avg_logprob') for s in segments),
                                           default=None),
                           compression=max((s.get('compression_ratio') for s in segments),
                                           default=None),
                           overlap_epoch=mic.overlap.epoch if mic.overlap else None,
                           vad=res.get('vad'), wav=self.mic_wav)
            if not text or revision != self.asr_revision:
                vad = res.get('vad') or {}
                gated = bool(vad) and not vad.get('speech', True)
                self.log.event('DROP', text or '(empty)', utt=mic.name,
                               why=('no speech (vad gate)' if gated else
                                    'empty transcript' if not text else 'superseded'),
                               voiced_s=round(mic.voiced_s, 2), vad=vad or None)
                return
            overlap = mic.overlap
            # A stock Whisper phrase on a click or breath must not start or cancel a reply.
            # Checked before everything else, and only against this utterance's own
            # confidence: a held "wait," fragment joined below is real speech.
            if is_phantom(text, mic.voiced_s,
                          min((s.get('avg_logprob') for s in segments
                               if s.get('avg_logprob') is not None), default=None)):
                self.log.event('DROP', text, utt=mic.name, why='phantom phrase',
                               voiced_s=round(mic.voiced_s, 2),
                               epoch=overlap.epoch if overlap else None)
                return
            if overlap and self._looks_like_echo(text, overlap):
                self.log.event('ROUTE', text, utt=mic.name, decision='ignored',
                               why='echo of own speech', epoch=overlap.epoch)
                await self.send('floor', control='<|continue|>', source='echo of own speech',
                                text=text, epoch=overlap.epoch)
                return
            if overlap and is_backchannel(text):
                self.log.event('ROUTE', text, utt=mic.name, decision='ignored',
                               why='backchannel', epoch=overlap.epoch)
                await self.send('floor', control='<|continue|>', source='acknowledgment only',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000), asr_ms=res.get('ms'))
                return
            words = res.get('words') or []
            held, self.fragment = self.fragment, None
            if held and time.monotonic() - held['t'] <= FRAGMENT_MAX:
                text, words = f"{held['text']} {text}", held['words'] + words
                self.log.event('JOIN', text, utt=mic.name, held=held['text'])
            if stop_only(text):
                # "Okay, stop." / "Please wait." is only ever a stop: cut the reply if
                # one is running and say nothing. It used to be held as filler and then
                # answered ("Got it. I'll stop there.") once the hold expired.
                self.log.event('ROUTE', text, utt=mic.name, decision='stop request',
                               epoch=overlap.epoch if overlap else None)
                if overlap and self.reply is overlap:
                    await self.cancel('voice stop request')
                await self.send('floor', control='<|yield|>', source='stop request', text=text,
                                epoch=overlap.epoch if overlap else None)
                return
            if is_fragment(text):
                self.log.event('ROUTE', text, utt=mic.name, decision='held fragment',
                               why='filler only, waiting for the rest')
                if overlap and self.reply is overlap:
                    await self.cancel('voice interruption')   # "wait," still stops him at once
                frag = self.fragment = {'text': text, 'words': words, 't': time.monotonic()}
                await self.send('floor', control='<|wait|>', source='holding for the rest', text=text)
                self.spawn(self.flush_fragment(frag))
                return
            interrupts = bool(overlap and self.reply is overlap)
            self.log.event('ROUTE', text, utt=mic.name,
                           decision='interrupts Aiden' if interrupts else 'new turn',
                           epoch=overlap.epoch if overlap else None,
                           prosody=mic.prosody_control)
            if interrupts:
                await self.send('floor', control='<|yield|>', source='finalized spoken request',
                                epoch=overlap.epoch, prosody_control=mic.prosody_control,
                                ms=round((time.monotonic()-mic.onset_at)*1000))
            await self.send('user', text=text, asr_ms=res.get('ms'))
            await self.begin(text, words, source=f'voice {mic.name}',
                             reason='voice interruption' if overlap else 'new request')

    async def flush_fragment(self, frag):
        """No continuation followed a held fragment: drop "wait", answer "no"/"okay"."""
        await asyncio.sleep(FRAGMENT_HOLD)
        if self.fragment is not frag or self.mic is not None or self.input_jobs:
            return   # consumed, or the user is still talking (that transcript will join it)
        self.fragment = None
        answers = bool(ANSWER_WORDS.intersection(utterance_text(frag['text']).split()))
        self.log.event('ROUTE', frag['text'], decision='new turn' if answers else 'dropped',
                       why='held fragment expired')
        if answers:
            await self.send('user', text=frag['text'])
            await self.begin(frag['text'], frag['words'], source='fragment')

    async def message(self, data):
        kind = data.get('type')
        r = self.reply
        if kind in ('stop', 'text'):
            self.fragment = None
            self.asr_revision += 1
            self.pcm.clear()
            self.mic = None
            self.pre.clear()
            self.voiced = self.quiet = 0
            self.input_done(None)
        if kind == 'stop':
            self.log.event('CLIENT', 'stop button')
            await self.cancel('Stop button')
        elif kind == 'text' and isinstance(data.get('text'), str):
            text = data['text'][:1500].strip()
            if text:
                await self.begin(text, source='typed')
        elif kind == 'client':
            # Browser-side breadcrumbs (mic on/off, tab hidden, audio errors). Logged only.
            self.log.event('CLIENT', str(data.get('event') or '')[:200],
                           detail=str(data.get('detail') or '')[:400] or None)
        elif kind in ('playing', 'played') and r and data.get('epoch') == r.epoch:
            seq = data.get('seq')
            if type(seq) is int and seq in r.chunks:
                if kind == 'playing':
                    r.playing.add(seq)
                    self.log.event('PLAY', r.chunks[seq], epoch=r.epoch, seq=seq, state='playing')
                    if self.mic and not self.mic.overlap:
                        self.mic.overlap = r
                elif seq not in r.heard:
                    self.log.event('PLAY', r.chunks[seq], epoch=r.epoch, seq=seq, state='played')
                    r.playing.discard(seq)
                    r.heard[seq] = r.chunks[seq]
                    self.recent_playback = (time.monotonic(), r)
                    r.playback.set()
                    await self.finish(r)


class Demo:
    def __init__(self, page, ckpt, tool_delay, *, public_origin=None, access_code=None,
                 web_search=None, avatar_origin=None):
        self.page, self.ckpt, self.tool_delay = page, ckpt, tool_delay
        self.connection = None
        self.log = NullLog()           # replaced by a per-session log in ws()
        self.public_origin = public_origin
        self.access_code = access_code
        self.web_search = web_search
        self.session_key = (hmac.new(access_code.encode(), b'aiden-demo-cookie-v1', 'sha256').hexdigest()
                            if access_code else None)
        self.avatar = (AvatarSink(avatar_origin, self._avatar_relay, self._avatar_played)
                       if avatar_origin else None)

    async def _avatar_relay(self, packet, epoch):
        conn = self.connection
        if conn is None:
            return
        try:
            await conn.send_raw(struct.pack('<4sI', b'ADAV', epoch) + packet)
        except Exception as exc:
            LOG.warning('avatar relay stopped: %r', exc)

    async def _avatar_played(self, seq):
        conn = self.connection
        if conn:
            await conn.mark_played(seq)

    def authorized(self, request):
        return self.session_key is None or hmac.compare_digest(
            request.cookies.get(ACCESS_COOKIE, '').encode(), self.session_key.encode())

    def valid_origin(self, request):
        origin = request.headers.get('Origin')
        if self.public_origin:
            return origin == self.public_origin
        return not origin or urlsplit(origin).netloc == request.host

    async def health(self, _request):
        ready = all(not w.reader.done() for w in (self.input, self.tts))
        payload = {'ready': ready}
        if not self.public_origin:
            payload.update(ckpt=self.ckpt, warm_ms=self.brain.warm_ms)
        return web.json_response(payload, status=200 if ready else 503)

    async def index(self, request):
        return web.Response(text=self.page if self.authorized(request) else LOGIN,
                            content_type='text/html', headers={'Cache-Control': 'no-store'})

    async def access(self, request):
        if not self.access_code or not self.valid_origin(request):
            raise web.HTTPForbidden()
        data = await request.post()
        code = data.get('code')
        if not isinstance(code, str) or not hmac.compare_digest(
                code.strip().encode(), self.access_code.encode()):
            return web.Response(text=LOGIN.replace('</form>', '</form><p>Incorrect access code.</p>'),
                                status=403, content_type='text/html',
                                headers={'Cache-Control': 'no-store'})
        response = web.HTTPSeeOther('/', headers={'Cache-Control': 'no-store'})
        response.set_cookie(ACCESS_COOKIE, self.session_key, secure=True, httponly=True,
                            samesite='Strict', path='/')
        return response

    async def ws(self, request):
        if not self.authorized(request) or not self.valid_origin(request):
            raise web.HTTPForbidden()
        if self.connection:
            raise web.HTTPServiceUnavailable(text='Aiden already has an active demo session.')
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=16384)
        self.log = open_log()
        brain_info = dict(getattr(getattr(self, 'brain', None), 'info', {}) or {})
        self.log.event('SESSION', 'opened',
                       user_agent=request.headers.get('User-Agent', '')[:200],
                       web_search=bool(self.web_search), avatar=bool(self.avatar),
                       lead_words=LEAD_WORDS, tts_ahead=AHEAD_CLAUSES,
                       thinker_yield=THINKER_YIELD, brain=brain_info)
        if getattr(self.log, 'text_path', None):
            print(f'CONVO_LOG {self.log.text_path}', flush=True)
        conn = self.connection = Connection(self, ws)
        try:
            await ws.prepare(request)
            await conn.send('state', state='listening')
            # Build facts for the page's debug panel (no paths or keys).
            brain = getattr(self, 'brain', None)
            await conn.send('hello', brain=dict(getattr(brain, 'info', {}) or {},
                                                warm_ms=getattr(brain, 'warm_ms', None)),
                            tts=dict(getattr(getattr(self, 'tts', None), 'info', {}) or {}),
                            asr=dict(getattr(getattr(self, 'input', None), 'info', {}) or {}),
                            avatar=bool(self.avatar), web_search=bool(self.web_search),
                            config={'lead_words': LEAD_WORDS, 'tts_ahead': AHEAD_CLAUSES,
                                    'thinker_yield': THINKER_YIELD})
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    conn.pcm_frame(msg.data)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        await conn.message(data)
        finally:
            if self.avatar:
                await self.avatar.cancel()
            if conn.reply:
                conn.reply.cancelled.set()
            pending = list(conn.finishing)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            self.log.close(turns=conn.epoch, utterances=conn.utterances)
            self.log = NullLog()
            self.connection = None
        return ws
