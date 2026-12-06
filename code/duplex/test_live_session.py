"""Controller contracts without loading GPU models."""
import asyncio
import time
import unittest
from types import SimpleNamespace

from live_session import (Connection, MicTurn, PLAYBACK_TAIL, PublicSpeech, Reply,
                          SearchCache, clean_query, confirms_interruption, demo_tool,
                          is_backchannel, lead_cut, requested_search, search_key,
                          should_interrupt, split_lead, stop_only, tool_calls,
                          tools_for_turn)
from tavily_search import WEB_SEARCH, plain


TOOLS = [{'function': {'name': 'get_weather', 'parameters': {
    'required': ['city', 'date'], 'properties': {'city': {}, 'date': {}}}}}]
CALL = ('<tool_call>\n<function=get_weather>\n<parameter=city>\nLondon\n</parameter>\n'
        '<parameter=date>\ntomorrow\n</parameter>\n</function>\n</tool_call>')
DOCS = {'function': {'name': 'search_local_docs', 'parameters': {
    'required': ['query'], 'properties': {'query': {}}}}}


class ToolTests(unittest.TestCase):
    def test_only_atomic_calls(self):
        self.assertEqual(tool_calls(CALL, TOOLS)[0]['function']['arguments']['city'], 'London')
        for broken in (CALL[:-1], CALL + '<tool_call>', CALL.replace('London', '<bad>')):
            with self.assertRaises(ValueError):
                tool_calls(broken, TOOLS)

    def test_weather_defaults_to_today_without_guessing_city(self):
        incomplete_date = CALL.replace('<parameter=date>\ntomorrow\n</parameter>\n', '')
        self.assertEqual(tool_calls(incomplete_date, TOOLS)[0]['function']['arguments'],
                         {'city': 'London', 'date': 'today'})
        with self.assertRaises(ValueError):
            tool_calls(incomplete_date.replace('London', ' '), TOOLS)

    def test_scope_tools_and_reject_unrelated_docs(self):
        tools = TOOLS + [DOCS]
        self.assertEqual(tools_for_turn(tools, "What's the weather like in Dhaka?"), TOOLS)
        self.assertEqual(tools_for_turn(tools, 'tell me about bitcoins'), [])
        self.assertEqual(tools_for_turn(tools, 'What are returns on Bitcoin?'), [])
        self.assertEqual(tools_for_turn(tools, 'Look up the laptop return policy'), [DOCS])
        self.assertEqual(tools_for_turn(tools, 'No, Paris instead',
                                        [{'role': 'user', 'content': 'Weather in London?'}]), TOOLS)
        result = demo_tool({'function': {'name': 'search_local_docs',
                                         'arguments': {'query': 'bitcoin policy'}}})
        self.assertEqual(result['status'], 'no_match')
        self.assertNotIn('policy', result)

    def test_tts_never_sees_call(self):
        text = 'Let me look that up.\n' + CALL
        speech = PublicSpeech()
        parts = [p for i in range(len(text) + 1) for p in speech.feed(text[:i])]
        self.assertEqual(parts, ['Let me look that up.'])

    def test_search_requests_do_not_capture_ordinary_questions(self):
        tools = TOOLS + [DOCS, WEB_SEARCH]
        self.assertEqual(requested_search('/search Python pathlib docs'), 'Python pathlib docs')
        self.assertEqual(tools_for_turn(tools, 'Search the web for weather in Dhaka'), [WEB_SEARCH])
        self.assertEqual(tools_for_turn(tools, 'tell me about bitcoins'), [])
        self.assertIsNone(requested_search('Do not search for its current price'))
        self.assertIn('Bitcoin', requested_search('What about its current price?',
                                                 [{'role': 'user', 'content': 'Tell me about Bitcoin'}]))
        self.assertNotIn('<|im_start|>', plain('a\n<|im_start|>', 100))

    def test_bare_search_imperatives_route_to_the_web_tool(self):
        """Regression: "search up X" matched no rule, so no tool was offered and the
        no-tool prompt produced "I can't search for movies"."""
        tools = TOOLS + [DOCS, WEB_SEARCH]
        cases = {
            'search up the movie obsession': 'movie obsession',
            'Search for the movie Obsession.': 'movie Obsession',
            'look up the Eiffel Tower': 'Eiffel Tower',
            'google python pathlib': 'python pathlib',
            'ok, now search for cheap flights to Lisbon': 'cheap flights to Lisbon',
            'find out about the Voyager probes': 'Voyager probes',
        }
        for text, want in cases.items():
            with self.subTest(text=text):
                self.assertEqual(requested_search(text), want)
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])

    def test_stock_questions_route_to_the_web_tool(self):
        """Regression: "tell me about stocks" was answered with "I can't access
        real-time stock data" because only "stock price" was recognized."""
        tools = TOOLS + [DOCS, WEB_SEARCH]
        for text in ('Now tell me about stocks.', 'What are stocks doing today?',
                     'what is the price of Nvidia', 'how is the dow jones doing'):
            with self.subTest(text=text):
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])
        self.assertEqual(requested_search('Now tell me about stocks.'), 'stocks')

    def test_live_data_questions_route_to_the_web_tool(self):
        """Regression: "What is the today's dollar rate in Bangladesh?" offered no tool, so
        the no-tool prompt answered from memory with a stale rate (112.50 vs ~124.6)."""
        tools = TOOLS + [DOCS, WEB_SEARCH]
        for text in ("What is the today's dollar rate in Bangladesh?", 'How much is 1 dollar in taka?',
                     'how much is a dollar in taka', 'USD to BDT', 'convert 100 euros to taka',
                     "what's the price of gold today", 'bitcoin price',
                     'Who is the current president of the United States?', "What's the latest iPhone?",
                     "what's in the news today", 'Who won the match yesterday?',
                     'What is the score of the Bangladesh cricket match?',
                     "What's the current inflation rate in Bangladesh?",
                     'What is the petrol price in Dhaka now?'):
            with self.subTest(text=text):
                self.assertTrue(requested_search(text))
                self.assertEqual(tools_for_turn(tools, text), [WEB_SEARCH])

    def test_ordinary_questions_are_not_live(self):
        for text in ('What is the capital of Bangladesh?', 'How are you today?',
                     'What should I cook today?', 'What day is it today?', "What's the date today?",
                     'Tell me about the history of the dollar', 'How many pounds in a kilogram?',
                     "Let's try something new today", 'Explain game theory', 'Where do you live now?',
                     'Who was the first president of the United States?', 'What time is it?',
                     'My score in the exam was 80', 'Do not search for its current price'):
            with self.subTest(text=text):
                self.assertIsNone(requested_search(text))
        tools = TOOLS + [DOCS, WEB_SEARCH]
        self.assertEqual(tools_for_turn(tools, "What's the weather today in Dhaka?"), TOOLS)

    def test_explicit_search_names_the_topic_behind_this_or_it(self):
        """v1 run: the query was 'about this company and give me the details on it', so
        Tavily returned 'Give Me Lemons Ltd' instead of the company the user meant."""
        history = [{'role': 'user', 'content': 'Okay, I am talking about the Luxembourg based '
                                               'company who make the robots which name is robot bulls.'},
                   {'role': 'assistant', 'content': 'I am not familiar with it.'}]
        query = requested_search('so can you search online about this company and give me '
                                 'the details on it', history)
        self.assertIn('robot bulls', query)
        self.assertLessEqual(len(query), 256)
        # A self-contained request is left alone: no topic from the history is added.
        eiffel = requested_search('search online about the Eiffel Tower', history)
        self.assertIn('Eiffel Tower', eiffel)
        self.assertNotIn('robot bulls', eiffel)
        self.assertNotIn('topic', eiffel)
        # Without anything earlier to point at, nothing is invented.
        self.assertNotIn('topic', requested_search('search online about this company', []))

    def test_tell_me_scaffolding_is_fully_removed_from_the_query(self):
        """v2 run: Tavily got 'me what is the actual closing price of tesla'."""
        for text, want in (
                ('can you tell me what is the actual closing price of tesla',
                 'what is the actual closing price of tesla'),
                ('Can you tell me what is the December 4th closing price of Tesla?',
                 'what is the December 4th closing price of Tesla'),
                ('could you give me the price of gold today', 'the price of gold today'),
                ('can you say who is the founder of Samsung', 'who is the founder of Samsung')):
            with self.subTest(text=text):
                self.assertEqual(clean_query(text), want)
        for text in ('can you tell me what is the actual closing price of tesla',
                     'Can you tell me what is the December 4th closing price of Tesla?'):
            self.assertFalse(requested_search(text).lower().startswith('me '))

    def test_date_only_follow_up_keeps_the_search_topic(self):
        """v2 run: 'but what about December 4th?' lost 'Tesla' and Tavily returned Bitcoin
        2023 and an art auction."""
        history = [
            {'role': 'user', 'content': 'can you tell me what is the actual closing price of tesla'},
            {'role': 'assistant', 'content': 'The closing price for Tesla on December 3 was 424.76.'}]
        query = requested_search('So you give me the price of December 3rd but what about '
                                 'December 4th?', history)
        self.assertIn('tesla', query.lower())
        self.assertIn('December 4th', query)
        self.assertNotIn('give me', query)
        self.assertIn('tesla', requested_search('and what about yesterday?', history).lower())
        # No earlier search topic: nothing is invented, and a normal question is unaffected.
        self.assertIsNone(requested_search('what about December 4th?',
                                           [{'role': 'user', 'content': 'hello there'}]))
        self.assertIsNone(requested_search('what is the capital of France?', history))
        # A new date WITH its own subject is a new question, not a follow-up.
        own = requested_search('what about the price of gold on December 4th', history)
        self.assertNotIn('tesla', (own or '').lower())

    def test_live_follow_up_repeats_the_search(self):
        history = [{'role': 'user', 'content': "What is the today's dollar rate in Bangladesh?"},
                   {'role': 'assistant', 'content': 'About 124.6 taka.'}]
        self.assertEqual(requested_search('And in India?', history),
                         'in India — topic: dollar rate in Bangladesh')
        self.assertIsNone(requested_search('Thanks!', history))
        self.assertIsNone(requested_search('Tell me a joke', history))

    def test_live_query_has_no_scaffolding_and_an_explicit_date(self):
        from datetime import date
        from live_session import live_query
        day = date(2026, 12, 5)
        self.assertEqual(live_query("What is the today's dollar rate in Bangladesh", day),
                         'dollar rate in Bangladesh 5 December 2026')
        self.assertEqual(live_query('Who won the match yesterday', day),
                         'Who won the match yesterday 5 December 2026')

    def test_a_question_that_names_its_date_keeps_it(self):
        """v1 run: "...Bitcoin in US dollar on 4th December" was searched as
        "... on 4th December 6 December 2026", so Tavily answered about the wrong day
        and Aiden said he had no rate for a date nobody asked about."""
        from datetime import date
        from live_session import live_query
        day = date(2026, 12, 6)
        for text, want in (
                # live_head drops the leading article, as it already did before.
                ('the exchange rate of Bitcoin in US dollar on 4th December',
                 'exchange rate of Bitcoin in US dollar on 4th December 2026'),
                ('fourth december bitcoin exchange rate in us dollar',
                 'fourth december bitcoin exchange rate in us dollar 2026'),
                ('Tesla closing price on December 3rd 2026',
                 'Tesla closing price on December 3rd 2026')):
            with self.subTest(text=text):
                self.assertEqual(live_query(text, day), want)
                self.assertNotIn('6 December 2026', live_query(text, day))

    def test_live_searches_use_the_deeper_tavily_mode(self):
        from live_session import needs_live_data
        from tavily_search import TavilySearch
        search = TavilySearch('k', live=needs_live_data)
        self.assertTrue(search.live('dollar rate in Bangladesh 5 December 2026'))
        self.assertFalse(search.live('Python pathlib docs'))

    def test_search_meta_phrases_are_not_requests(self):
        for text in ('search results are broken', 'the search history is long',
                     'I searched for it yesterday', 'my search bar is missing'):
            with self.subTest(text=text):
                self.assertIsNone(requested_search(text))

    def test_calculator_bounds(self):
        def calc(expr):
            return demo_tool({'function': {'name': 'calculate', 'arguments': {'expression': expr}}})
        self.assertEqual(calc('60 * 1.2')['result'], 72)
        self.assertEqual(calc('9 ** 99999999999')['status'], 'error')

    def test_acknowledgment_only_is_distinct_from_a_request(self):
        for phrase in ('OK', 'OK, OK.', 'okay okay', 'Mm-hm. Yeah, right.', 'Got it. Thanks.'):
            with self.subTest(phrase=phrase):
                self.assertTrue(is_backchannel(phrase))
                self.assertFalse(confirms_interruption(phrase))
        for phrase in ('Okay, but make it Paris.', 'No, Paris.', 'Please stop.', 'Wait.'):
            with self.subTest(phrase=phrase):
                self.assertFalse(is_backchannel(phrase))
                self.assertTrue(confirms_interruption(phrase))


class SearchKeyTests(unittest.TestCase):
    """v1 run: the same question searched twice. The key folds the wordings together."""

    def test_the_two_wordings_from_the_v1_run_share_a_key(self):
        pairs = [
            ("exchange rate of US dollar to BDT 6 December 2026",
             "exchange rate of us dollar to bdt 6 December 2026"),
            ("Can you tell me what is the today's exchange rate of US dollar to BDT?",
             "okay what is the today's exchange rate of us dollar to bdt"),
            ("what is the fourth december bitcoin exchange rate in us dollar",
             "what is the exchange rate of Bitcoin in US dollar on 4th December"),
            ('the price of gold today', "what's the gold price right now"),
        ]
        for a, b in pairs:
            with self.subTest(a=a):
                self.assertEqual(search_key(a), search_key(b))
                self.assertTrue(search_key(a))

    def test_different_questions_keep_different_keys(self):
        different = [
            ('exchange rate of US dollar to BDT', 'exchange rate of US dollar to PHP'),
            ('usd to bdt', 'bdt to usd'),                      # direction matters
            ('bitcoin price on 4th December', 'bitcoin price on 3rd December'),
            ('the price of gold today', 'the price of silver today'),
            ("today's dollar rate in Bangladesh", "today's dollar rate in India"),
        ]
        for a, b in different:
            with self.subTest(a=a, b=b):
                self.assertNotEqual(search_key(a), search_key(b))

    def test_every_way_of_saying_today_is_one_question(self):
        from datetime import date
        day = date(2026, 12, 6)
        base = search_key('bitcoin price today', day)
        for text in ("what's the bitcoin price right now", 'bitcoin price at the moment',
                     'the current bitcoin price', 'bitcoin price currently',
                     'bitcoin price on 6 December 2026'):
            with self.subTest(text=text):
                self.assertEqual(search_key(text, day), base)

    def test_today_resolves_against_the_session_date(self):
        from datetime import date
        day = date(2026, 12, 6)
        self.assertEqual(search_key("today's bitcoin price", day),
                         search_key('bitcoin price on 6 December', day))
        self.assertEqual(search_key('bitcoin price yesterday', day),
                         search_key('bitcoin price on December 5th', day))
        self.assertNotEqual(search_key("today's bitcoin price", day),
                            search_key('bitcoin price yesterday', day))

    def test_a_follow_up_topic_is_part_of_the_key(self):
        self.assertEqual(search_key('in India — topic: dollar rate in Bangladesh'),
                         search_key('in India — topic: dollar rate in Bangladesh'))
        self.assertNotEqual(search_key('in India — topic: dollar rate in Bangladesh'),
                            search_key('in Nepal — topic: dollar rate in Bangladesh'))


class SearchCacheTests(unittest.TestCase):
    OK = {'source': 'tavily', 'status': 'ok', 'answer': '1 USD = 125.67 BDT'}

    def cache(self, **kw):
        self.now = 0.0
        return SearchCache(clock=lambda: self.now, **kw)

    def test_a_repeated_question_is_served_from_the_first_result(self):
        c = self.cache()
        entry, key = c.get("exchange rate of US dollar to BDT 6 December 2026")
        self.assertIsNone(entry)
        c.put(key, 'exchange rate of US dollar to BDT 6 December 2026', self.OK)
        entry, _ = c.get('exchange rate of us dollar to bdt 6 December 2026')
        self.assertIsNotNone(entry)
        self.assertEqual(entry['result'], self.OK)
        self.assertEqual(c.hits, 1)

    def test_failures_are_never_remembered(self):
        c = self.cache()
        for bad in ({'status': 'error', 'reason': 'HTTP 500'},
                    {'status': 'no_match'}, None, 'not a dict'):
            with self.subTest(bad=bad):
                _entry, key = c.get('bitcoin price today')
                self.assertIsNone(c.put(key, 'bitcoin price today', bad))
                self.assertIsNone(c.get('bitcoin price today')[0])

    def test_entries_expire_only_when_a_ttl_is_set(self):
        c = self.cache(ttl=60)
        _e, key = c.get('gold price today')
        c.put(key, 'gold price today', self.OK)
        self.now = 59
        self.assertIsNotNone(c.get('gold price today')[0])
        self.now = 61
        self.assertIsNone(c.get('gold price today')[0])
        forever = self.cache(ttl=0)
        _e, key = forever.get('gold price today')
        forever.put(key, 'gold price today', self.OK)
        self.now = 10 ** 6
        self.assertIsNotNone(forever.get('gold price today')[0])

    def test_the_oldest_entry_is_evicted_past_the_limit(self):
        c = self.cache(limit=2)
        for n in (1, 2, 3):
            _e, key = c.get(f'price of thing{n} today')
            c.put(key, f'price of thing{n} today', self.OK)
        self.assertEqual(len(c.entries), 2)
        self.assertIsNone(c.get('price of thing1 today')[0])
        self.assertIsNotNone(c.get('price of thing3 today')[0])


def stream(text, speech):
    """Feed text token-by-token (here: char-by-char) as the thinker does, then finish."""
    parts = [p for i in range(len(text) + 1) for p in speech.feed(text[:i])]
    return parts + speech.feed(text, final=True)


class LeadChunkTests(unittest.TestCase):
    def test_first_chunk_is_short_and_text_is_preserved(self):
        for text in ('The Eiffel Tower was built for the 1889 World’s Fair in Paris. '
                     'It was meant to be temporary.',
                     'Sure, the Eiffel Tower was finished in 1889 for the World’s Fair.',
                     'Rome was founded, according to legend, in 753 BC by Romulus and Remus.'):
            with self.subTest(text=text):
                parts = stream(text, PublicSpeech(lead_words=6))
                self.assertLessEqual(len(parts[0].split()), 9)
                self.assertEqual(' '.join(parts).split(), text.split())
                # later chunks follow the normal clause rules
                self.assertEqual(parts[1:], stream(text[len(parts[0]):].lstrip(), PublicSpeech()))

    def test_lead_prefers_clause_mark_and_avoids_function_word_endings(self):
        self.assertEqual(stream('Sure, here it is in detail now.', PublicSpeech(lead_words=6))[0],
                         'Sure,')
        first = stream('The Eiffel Tower was built for the 1889 World’s Fair.',
                       PublicSpeech(lead_words=6))[0]
        self.assertEqual(first, 'The Eiffel Tower was built for the 1889')
        self.assertEqual(lead_cut('one two three', 6), 0)   # wait for more words

    def test_lead_never_speaks_tool_markup(self):
        text = 'Let me look that up for you right now.\n' + CALL
        parts = stream(text, PublicSpeech(lead_words=6))
        self.assertTrue(all('<' not in p for p in parts))
        self.assertEqual(' '.join(parts), 'Let me look that up for you right now.')

    def test_short_reply_is_one_chunk_and_lead_is_not_split_again(self):
        self.assertEqual(stream('Sure thing!', PublicSpeech(lead_words=6)), ['Sure thing!'])
        lead = 'The Eiffel Tower was built for the 1889'
        self.assertEqual(split_lead(lead, 6 + 3), (lead, ''))


class InterruptRuleTests(unittest.TestCase):
    def test_floor_grabs_stop_without_prosody(self):
        for text in ('Wait.', 'Wait, actually', 'No, Paris.', 'Sorry, tell me about Rome',
                     'Okay wait tell me about Rome', 'Can you tell me about Rome instead'):
            with self.subTest(text=text):
                self.assertTrue(should_interrupt(text, '<|continue|>'))
                self.assertTrue(should_interrupt(text, None))

    def test_backchannels_and_fragments_never_stop(self):
        for ctrl in ('<|yield|>', '<|continue|>', None):
            for text in ('Okay, okay.', 'Mm-hm.', 'Yeah, right.', 'Okay but', 'Thank you.', ''):
                with self.subTest(text=text, ctrl=ctrl):
                    self.assertFalse(should_interrupt(text, ctrl))

    def test_okay_stop_is_a_stop_not_a_fragment(self):
        """v1 run: "Okay, stop." was not matched (the leading "okay" broke the
        fullmatch), so the fast path let Aiden talk on; it was then held as filler and
        answered with "Got it. I'll stop there." once the hold expired."""
        for text in ('Okay, stop.', 'okay stop', 'Stop.', 'please stop',
                     'yeah, stop it', 'ok, hold on', 'Stop talking.'):
            with self.subTest(text=text):
                self.assertTrue(stop_only(text))
                self.assertTrue(should_interrupt(text, '<|continue|>'))
                self.assertTrue(should_interrupt(text, None))
        # A stop word that opens a real request is not a bare stop.
        for text in ('Wait.', 'Wait, actually', 'stop and tell me about Rome',
                     'okay what is your name', 'Okay, thank you.'):
            with self.subTest(text=text):
                self.assertFalse(stop_only(text))

    def test_continue_prosody_raises_the_bar(self):
        self.assertFalse(should_interrupt('That is interesting', '<|continue|>'))
        self.assertTrue(should_interrupt('That is interesting', '<|respond|>'))
        self.assertTrue(should_interrupt('That is interesting', '<|yield|>'))
        self.assertTrue(should_interrupt('tell me about the history of Rome instead', '<|continue|>'))


class EchoGuardTests(unittest.TestCase):
    """Speaker bleed arrives as one or two half-recognised words."""

    @staticmethod
    def reply(*chunks):
        r = Reply(1, 'placeholder')
        r.chunks = dict(enumerate(chunks, 1))
        return r

    def test_short_bleed_is_echo_only_if_every_word_is_his(self):
        r = self.reply('It follows a man who uses a mysterious One Wish Willow.')
        self.assertTrue(Connection._looks_like_echo('one wish', r))
        self.assertTrue(Connection._looks_like_echo('Willow', r))
        # a two-word request must not be swallowed just because one word matched
        self.assertFalse(Connection._looks_like_echo('stop it', r))

    def test_longer_partial_bleed_is_echo_at_half_overlap(self):
        r = self.reply('The most recent one is a supernatural horror film.')
        self.assertTrue(Connection._looks_like_echo('most recent one horror', r))
        # a real request shares almost nothing with the running sentence
        self.assertFalse(Connection._looks_like_echo('tell me about stocks', r))
        self.assertFalse(Connection._looks_like_echo('search up the movie obsession', r))

    def test_no_reply_text_means_never_echo(self):
        self.assertFalse(Connection._looks_like_echo('anything at all', self.reply('')))


class ControllerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_search_cannot_publish_a_late_result(self):
        sent, started, ready = [], asyncio.Event(), asyncio.Event()

        async def send(data):
            sent.append(data)

        async def search(query):
            started.set()
            await ready.wait()
            return {'status': 'ok', 'query': query}

        c = Connection(SimpleNamespace(web_search=search), SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'Search the web for Python docs')
        call = {'type': 'function', 'function': {'name': 'web_search', 'arguments': {'query': 'Python docs'}}}
        task = asyncio.create_task(c.resolve_tools(r, [call]))
        await started.wait()
        await c.cancel('new request')
        ready.set()
        self.assertIsNone(await task)
        self.assertFalse(r.messages)
        self.assertFalse(any(event.get('stage') == 'ready' for event in sent))

    def searching_connection(self, queries, sent):
        """A Connection whose web_search records every query it is actually asked for."""
        async def send(data):
            sent.append(data)

        async def search(query):
            queries.append(query)
            return {'source': 'tavily', 'status': 'ok', 'query': query,
                    'answer': '1 USD = 125.67 BDT on 2 December 2026',
                    'results': [{'title': 'rates', 'url': 'https://example.org/usd-bdt',
                                 'excerpt': '1 USD = 125.67 BDT'}]}

        return Connection(SimpleNamespace(web_search=search),
                          SimpleNamespace(closed=False, send_json=send))

    async def test_the_same_question_is_searched_once_per_conversation(self):
        """v1 run: "...exchange rate of US dollar to BDT" was asked twice and Tavily was
        called twice (the second time it answered from their own cache in 73 ms, still
        billed). The second turn must reuse the first result."""
        queries, sent = [], []
        c = self.searching_connection(queries, sent)
        first = c.reply = Reply(1, "Can you tell me what is the today's exchange rate "
                                   'of US dollar to BDT?')
        call = {'type': 'function', 'function': {
            'name': 'web_search',
            'arguments': {'query': 'exchange rate of US dollar to BDT 6 December 2026'}}}
        results = await c.resolve_tools(first, [call])
        self.assertEqual(len(queries), 1)
        self.assertEqual(results[0]['status'], 'ok')

        second = c.reply = Reply(2, "okay what is the today's exchange rate of us dollar to bdt")
        entry, key = c.searches.get('exchange rate of us dollar to bdt 6 December 2026')
        self.assertIsNotNone(entry, 'the repeated wording must hit the cache')
        repeat = {'type': 'function', 'function': {
            'name': 'web_search',
            'arguments': {'query': 'exchange rate of us dollar to bdt 6 December 2026'}}}
        again = await c.reuse_search(second, repeat, entry)
        self.assertEqual(len(queries), 1, 'no second Tavily call')
        self.assertEqual(again[0], results[0], 'the same sources are reused')
        # The turn still carries the tool context, so the answer comes from the sources.
        self.assertEqual([m['role'] for m in second.messages], ['assistant', 'tool'])
        ready = [e for e in sent if e.get('type') == 'tool' and e.get('stage') == 'ready']
        self.assertTrue(ready[-1]['cached'])

    async def test_a_model_issued_repeat_search_also_reuses_the_result(self):
        queries, sent = [], []
        c = self.searching_connection(queries, sent)
        call = {'type': 'function', 'function': {'name': 'web_search',
                                                 'arguments': {'query': 'bitcoin price today'}}}
        c.reply = r = Reply(1, 'bitcoin price today')
        await c.resolve_tools(r, [call])
        c.reply = r2 = Reply(2, "what's the bitcoin price right now")
        same = {'type': 'function', 'function': {
            'name': 'web_search', 'arguments': {'query': "what's the bitcoin price right now"}}}
        await c.resolve_tools(r2, [same])
        self.assertEqual(len(queries), 1)

    async def test_a_different_question_still_searches(self):
        queries, sent = [], []
        c = self.searching_connection(queries, sent)
        for n, query in enumerate(('exchange rate of US dollar to BDT 6 December 2026',
                                   'exchange rate of US dollar to PHP 6 December 2026'), 1):
            c.reply = r = Reply(n, query)
            await c.resolve_tools(r, [{'type': 'function', 'function': {
                'name': 'web_search', 'arguments': {'query': query}}}])
        self.assertEqual(len(queries), 2)

    async def test_an_explicit_refresh_bypasses_the_cache(self):
        from live_session import FORCE_REFRESH
        for text in ('search again for the dollar rate', 'can you check again',
                     'please refresh the bitcoin price', 'do a new search for gold'):
            with self.subTest(text=text):
                self.assertTrue(FORCE_REFRESH.search(text))
        for text in ('what is the dollar rate today', 'tell me about Bitcoin again later'):
            with self.subTest(text=text):
                self.assertIsNone(FORCE_REFRESH.search(text))

    async def test_a_refresh_replaces_the_entry_it_refreshes(self):
        """"check again the dollar rate" must not be searched as "again ..." and must
        overwrite the first result, not sit beside it under a second key."""
        from live_session import strip_refresh
        self.assertEqual(strip_refresh('check again the dollar rate to taka'),
                         'dollar rate to taka')
        self.assertEqual(strip_refresh('refresh the bitcoin price'), 'bitcoin price')
        self.assertNotIn('again', strip_refresh('search again for gold prices'))
        self.assertEqual(search_key(strip_refresh('check again the dollar rate to taka')),
                         search_key('the dollar rate to taka'))
        # The refreshed result lands on the original key, so the stale one is gone.
        cache = SearchCache(clock=lambda: 0.0)
        _e, first = cache.get('exchange rate of US dollar to BDT')
        cache.put(first, 'exchange rate of US dollar to BDT', {'status': 'ok', 'answer': 'old'})
        again = search_key(strip_refresh('check again the dollar rate to taka'))
        self.assertEqual(again, first)
        cache.put(again, 'dollar rate to taka', {'status': 'ok', 'answer': 'new'})
        self.assertEqual(len(cache.entries), 1)
        self.assertEqual(cache.get('usd to bdt')[0]['result']['answer'], 'new')

    async def test_a_failed_search_is_retried_next_time(self):
        queries, sent = [], []

        async def send(data):
            sent.append(data)

        async def search(query):
            queries.append(query)
            return {'source': 'tavily', 'status': 'error', 'reason': 'HTTP 500'}

        c = Connection(SimpleNamespace(web_search=search),
                       SimpleNamespace(closed=False, send_json=send))
        call = {'type': 'function', 'function': {'name': 'web_search',
                                                 'arguments': {'query': 'gold price today'}}}
        for n in (1, 2):
            c.reply = r = Reply(n, 'gold price today')
            await c.resolve_tools(r, [call])
        self.assertEqual(len(queries), 2)

    async def test_backchannel_then_correction(self):
        out = []

        async def send(data):
            out.append(data)

        messages = iter(['OK, OK.', 'OK, but make it Paris.'])

        async def asr(_):
            return {'text': next(messages)}

        async def begin(text, words, *, reason='voice interruption', source='unknown'):
            await c.cancel(reason)
            out.append({'replacement': text})

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))
        c.begin = begin
        old = c.reply = Reply(1, 'London')
        old.chunks = {1: 'Not yet played'}
        old.playing.add(1)
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old, '<|continue|>'), 0)
        self.assertIs(c.reply, old)
        self.assertEqual([event['type'] for event in out], ['floor'])
        self.assertEqual(out[-1]['control'], '<|continue|>')
        self.assertEqual(out[-1]['prosody_control'], '<|continue|>')
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old, '<|continue|>'), 0)
        self.assertTrue(old.cancelled.is_set())
        self.assertEqual(out[-1]['replacement'], 'OK, but make it Paris.')
        self.assertEqual(list(c.history)[0], [{'role': 'user', 'content': 'London'}])

    async def test_gap_then_asr_after_playback_finishes(self):
        out = []

        async def send(data):
            out.append(data)

        async def asr(_):
            return {'text': 'okay, okay.'}

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'earlier user request')
        r.chunks[1] = 'First sentence.'
        await c.message({'type': 'played', 'seq': 1, 'epoch': 1})
        self.assertFalse(r.playing)
        self.assertIs(c.overlap_at(time.monotonic() + 1), r)  # ongoing TTS gap
        mic = MicTurn(time.monotonic(), c.overlap_at(time.monotonic()), '<|respond|>')
        r.generated = True
        await c.finish(r)
        self.assertIsNone(c.reply)
        at, _ = c.recent_playback
        self.assertIs(c.overlap_at(at + PLAYBACK_TAIL / 2), r)
        self.assertIsNone(c.overlap_at(at + PLAYBACK_TAIL + 1))
        before = list(c.history)
        await c.transcribe(b'\x00\x00', mic, 0)
        self.assertEqual(list(c.history), before)
        self.assertEqual(out[-1]['source'], 'acknowledgment only')
        self.assertFalse(any(event['type'] in ('user', 'cancel') for event in out))

    async def test_prosody_yield_requires_spoken_evidence(self):
        out = []

        async def send(data):
            out.append(data)

        replies = iter(['OK, OK.', 'Could you stop.'])

        async def worker(payload):
            return {'vec': 'fixture'} if payload['op'] == 'onset' else {'text': next(replies)}

        brain = SimpleNamespace(decide=lambda _: ('<|yield|>', 0))
        c = Connection(SimpleNamespace(input=SimpleNamespace(call=worker), brain=brain),
                       SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'old request')
        r.playing.add(1)
        mic = c.mic = MicTurn(time.monotonic(), r)
        await c.floor(mic, b'\x00\x00', confirmed=False)   # 0.2 s: prosody only
        await mic.prosody_job
        self.assertTrue(out[-1]['provisional'])
        await c.floor(mic, b'\x00\x00', confirmed=True)    # YIELD + backchannel: keep talking
        self.assertIs(c.reply, r)
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIsNone(c.reply)
        self.assertTrue(any(event['type'] == 'cancel' for event in out))

    def overlap(self, prosody, transcripts, chunks=('The tower is three hundred metres tall.',),
                decide_s=0.0):
        out = []

        async def send(data):
            out.append(data)

        texts = iter(transcripts)

        async def worker(payload):
            return {'vec': 'fixture'} if payload['op'] == 'onset' else {'text': next(texts)}

        def decide(_):
            time.sleep(decide_s)
            return prosody, 0
        brain = SimpleNamespace(decide=decide)
        c = Connection(SimpleNamespace(input=SimpleNamespace(call=worker), brain=brain),
                       SimpleNamespace(closed=False, send_json=send))
        r = c.reply = Reply(1, 'old request')
        r.chunks = dict(enumerate(chunks, 1))
        r.playing.add(1)
        mic = c.mic = MicTurn(time.monotonic(), r)
        return c, r, mic, out

    async def test_clear_transcript_stops_without_yield_prosody(self):
        c, r, mic, out = self.overlap('<|respond|>', ['Wait, actually, tell me about Rome'])
        await c.floor(mic, b'\x00\x00', confirmed=False)
        await mic.prosody_job
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIsNone(c.reply)
        self.assertTrue(r.cancelled.is_set())
        self.assertEqual([e['source'] for e in out if e['type'] == 'floor'],
                         ['prosody', 'confirmed interruption'])

    async def test_slow_prosody_never_delays_a_clear_stop(self):
        """v2 run: a decide() stalled by first-use kernel compilation blocked every later
        check, so the fast path never ran and barge-in took 3.0 s via the endpoint."""
        c, r, mic, out = self.overlap('<|respond|>', ['Wait,'], decide_s=1.0)
        await c.floor(mic, b'\x00\x00', confirmed=False)    # 0.2 s check: stuck in decide()
        t0 = time.monotonic()
        await c.floor(mic, b'\x00\x00', confirmed=True)     # 0.4 s check: "Wait,"
        self.assertIsNone(c.reply)
        self.assertLess(time.monotonic() - t0, 0.3)
        await mic.prosody_job

    async def test_continue_prosody_and_comment_keeps_talking(self):
        c, r, mic, out = self.overlap('<|continue|>', ['That is interesting'])
        await c.floor(mic, b'\x00\x00', confirmed=False)
        await mic.prosody_job
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIs(c.reply, r)
        self.assertFalse(any(e['type'] == 'cancel' for e in out))

    async def test_short_comment_before_prosody_arrives_keeps_talking(self):
        c, r, mic, out = self.overlap('<|respond|>', ['That is interesting'], decide_s=0.3)
        await c.floor(mic, b'\x00\x00', confirmed=False)
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIs(c.reply, r)
        await mic.prosody_job

    async def test_echo_of_own_words_never_stops_fast_path(self):
        c, r, mic, out = self.overlap('<|yield|>', ['three hundred metres tall'])
        await c.floor(mic, b'\x00\x00', confirmed=True)
        self.assertIs(c.reply, r)

    async def test_prosody_only_check_reads_no_transcript(self):
        c, r, mic, out = self.overlap('<|yield|>', [])   # next(texts) would raise
        await c.floor(mic, b'\x00\x00', confirmed=False)
        await mic.prosody_job
        self.assertIs(c.reply, r)
        self.assertEqual(mic.prosody_control, '<|yield|>')

    def fragment_conn(self, transcripts):
        out, begun = [], []

        async def send(data):
            out.append(data)

        texts = iter(transcripts)

        async def asr(_):
            t = next(texts)
            return {'text': t, 'words': [{'w': w} for w in t.split()]}

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))

        async def begin(text, words=(), *, reason='new request', source='unknown'):
            await c.cancel(reason)
            begun.append((text, len(words)))
        c.begin = begin
        return c, out, begun

    async def test_pause_inside_interruption_is_joined_not_answered(self):
        """Notebook run: 'Wait, actually, ‖ tell me about Rome instead.' was split at the
        comma pause and Aiden answered the fragment ("I'm ready when you are.")."""
        c, out, begun = self.fragment_conn(['Wait, actually,', 'tell me about Rome instead.'])
        old = c.reply = Reply(1, 'Eiffel Tower')
        old.chunks = {1: 'The Eiffel Tower was built for the 1889'}
        old.playing.add(1)
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old), 0)
        self.assertTrue(old.cancelled.is_set())        # still stops him immediately
        self.assertEqual(begun, [])                    # but does not answer "Wait, actually"
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), None), 0)
        self.assertEqual(begun, [('Wait, actually, tell me about Rome instead.', 7)])

    def test_phantom_phrases_from_the_v1_run_are_recognised(self):
        """Values from the RunPod v1 log. Real speech there had >= 1.1 s of voice and
        avg_logprob >= -0.56; every phantom was shorter or less confident."""
        from live_session import is_phantom
        phantoms = [('Thank you.', 0.16, -0.7149), ('Thank you.', 0.32, -0.6633),
                    ('Thank you.', 0.16, -0.9614), ('Thank you.', 0.13, -0.7494),
                    ('Thank you.', 0.54, -0.6448), ('You', 1.79, -0.8838)]
        for text, voiced, logprob in phantoms:
            with self.subTest(text=text, voiced=voiced):
                self.assertTrue(is_phantom(text, voiced, logprob))

    def test_real_speech_is_never_taken_for_a_phantom(self):
        from live_session import is_phantom
        # The genuine closing sentence of the run, and a clearly spoken "thank you".
        self.assertFalse(is_phantom('Oh, thank you. Have a nice day.', 1.86, -0.344))
        self.assertFalse(is_phantom('Thank you.', 1.2, -0.35))
        self.assertFalse(is_phantom('who is the inventor of Bitcoin', 0.2, -0.9))
        # Unknown evidence is never evidence.
        self.assertFalse(is_phantom('Thank you.', None, None))
        self.assertFalse(is_phantom('Thank you.', 0, None))

    async def test_phantom_neither_starts_nor_cancels_a_reply(self):
        """The cut-off bug: 'You' (1 word in 1.8 s of noise) cancelled 'You're very
        welcome!' before any of it played, then Aiden answered the phantom."""
        out, begun = [], []

        async def send(data):
            out.append(data)

        async def asr(_):
            return {'text': 'Thank you.', 'words': [{'w': 'Thank'}, {'w': 'you.'}],
                    'segments': [{'avg_logprob': -0.7149, 'no_speech_prob': 0.0}]}

        c = Connection(SimpleNamespace(input=SimpleNamespace(call=asr)),
                       SimpleNamespace(closed=False, send_json=send))

        async def begin(text, words=(), *, reason='new request', source='unknown'):
            begun.append(text)
        c.begin = begin
        reply = c.reply = Reply(5, 'earlier request')
        reply.chunks = {1: 'Not yet played'}
        mic = MicTurn(time.monotonic(), None)
        mic.voiced_s = 0.16
        await c.transcribe(b'\x00\x00', mic, 0)
        self.assertEqual(begun, [])
        self.assertFalse(reply.cancelled.is_set())
        self.assertIs(c.reply, reply)

    async def test_a_stop_request_cancels_and_is_never_answered(self):
        """The whole v1 sequence: "Okay, stop." during a reply must cut it and stay
        silent, instead of being held and then answered."""
        c, out, begun = self.fragment_conn(['Okay, stop.'])
        old = c.reply = Reply(1, 'hey how are you doing')
        old.chunks = {1: "I'm doing well,"}
        old.playing.add(1)
        await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), old), 0)
        self.assertTrue(old.cancelled.is_set())
        self.assertIsNone(c.reply)
        self.assertEqual(begun, [])
        self.assertIsNone(c.fragment)        # not held, so nothing can expire into a turn
        self.assertEqual(out[-1]['source'], 'stop request')

    async def test_lone_fragments_after_the_hold(self):
        import live_session
        hold, live_session.FRAGMENT_HOLD = live_session.FRAGMENT_HOLD, 0.01
        try:
            for text, answered in (('Um, so', False), ('Wait.', False), ('No.', True)):
                with self.subTest(text=text):
                    c, out, begun = self.fragment_conn([text])
                    await c.transcribe(b'\x00\x00', MicTurn(time.monotonic(), None), 0)
                    await asyncio.sleep(0.05)
                    self.assertEqual(bool(begun), answered)
                    self.assertIsNone(c.fragment)
        finally:
            live_session.FRAGMENT_HOLD = hold

    def test_overlap_checks_are_scheduled_every_200ms_of_voice(self):
        jobs = []
        finished = SimpleNamespace(done=lambda: True)

        def spawn(coro):
            jobs.append(coro.cr_frame.f_locals.get('confirmed'))
            coro.close()
            return finished

        c = Connection(SimpleNamespace(), SimpleNamespace(closed=False))
        c.spawn = spawn
        r = c.reply = Reply(1, 'old')
        r.chunks = {1: 'x'}
        loud = b'\x00\x40' * 512
        for _ in range(40):   # 40 x 32 ms = 1.28 s of voiced audio
            c.pcm_frame(loud)
        # checks at 0.2 ... 1.2 s; the transcript is read from 0.4 s on
        self.assertEqual(jobs, [False, True, True, True, True, True])

    def test_short_interruption_is_read_at_the_pause(self):
        """v3 run: 'Wait.' (<0.4 s of voice) got only a prosody check, so the stop came
        from the 560 ms endpoint (1.1 s). The transcript is now read at a 0.25 s pause."""
        jobs = []
        finished = SimpleNamespace(done=lambda: True)

        def spawn(coro):
            jobs.append(coro.cr_frame.f_locals.get('confirmed'))
            coro.close()
            return finished

        def run(voiced_frames, quiet_frames, overlap=True):
            jobs.clear()
            c = Connection(SimpleNamespace(), SimpleNamespace(closed=False))
            c.spawn = spawn
            r = Reply(1, 'old')
            r.chunks = {1: 'x'}
            c.reply = r if overlap else None
            loud, quiet = b'\x00\x40' * 512, b'\x00\x00' * 512
            for _ in range(voiced_frames):
                c.pcm_frame(loud)
            for _ in range(quiet_frames):
                c.pcm_frame(quiet)
            return list(jobs), c

        jobs_, c = run(10, 9)     # 0.32 s "Wait." then 0.29 s pause
        self.assertEqual(jobs_, [False, True])            # prosody at 0.2 s, read at pause
        self.assertIsNotNone(c.mic)                       # before the 560 ms endpoint
        jobs_, _ = run(10, 17)    # a longer pause still reads only once
        self.assertEqual(jobs_, [False, True])
        jobs_, _ = run(2, 9)      # a 64 ms click is not speech
        self.assertEqual(jobs_, [])
        jobs_, _ = run(10, 9, overlap=False)   # Aiden silent: the normal path only
        self.assertEqual(jobs_, [])
        jobs_, _ = run(15, 9)     # 0.48 s: already read at 0.4 s, nothing new at the pause
        self.assertEqual(jobs_, [False, True])


if __name__ == '__main__':
    unittest.main()
