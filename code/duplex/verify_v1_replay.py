"""Replay the v1 conversation's routing to show the search cache in action.

Not a unit test: it drives the real routing functions over the exact utterances from
logs/version_1 and prints how many Tavily calls each turn would make, before and after.
Run:  python verify_v1_replay.py
"""
from datetime import date

from live_session import (FORCE_REFRESH, SearchCache, live_query, needs_live_data,
                          requested_search, search_key, stop_only, strip_refresh)

TODAY = date(2026, 12, 6)
# The accepted transcripts of logs/version_1/conversation_20261206_023446.log, plus a
# repeat and an explicit refresh at the end to exercise both paths.
TURNS = [
    'hey how are you doing',
    'Okay, stop.',
    'okay what is your name',
    "Can you tell me what is the today's exchange rate of US dollar to BDT?",
    "okay what is the today's exchange rate of us dollar to bdt",
    "Can you tell me what is the today's exchange rate of US dollar to PGT?",
    'uh can you tell me what is the fourth december bitcoin exchange rate in us dollar',
    'Can you tell me what is the exchange rate of Bitcoin in US dollar on 4th December?',
    'can you check again the dollar rate to taka',
    'Okay, thank you. Have a nice day.',
]


def main():
    cache = SearchCache(clock=lambda: 0.0)
    history, calls = [], 0
    for n, text in enumerate(TURNS, 1):
        if stop_only(text):
            print(f'{n:2} STOP     {text!r} -> reply cut, nothing answered')
            continue
        query = requested_search(text, history)
        forced = bool(query and FORCE_REFRESH.search(text))
        if forced:
            query = strip_refresh(query) or query
        if query and (needs_live_data(text) or needs_live_data(query)):
            query = live_query(query, TODAY)
        if not query:
            print(f'{n:2} NO TOOL  {text!r}')
            history.extend([{'role': 'user', 'content': text},
                            {'role': 'assistant', 'content': '(answer)'}])
            continue
        entry, key = (None, search_key(query, TODAY)) if forced else cache.get(query, TODAY)
        if entry is not None:
            print(f'{n:2} CACHED   {query!r}\n            key={key!r}')
        else:
            calls += 1
            cache.put(key, query, {'status': 'ok', 'answer': f'result {calls}'})
            label = 'REFRESH ' if forced else 'SEARCH  '
            print(f'{n:2} {label} {query!r}\n            key={key!r}')
        history.extend([{'role': 'user', 'content': text},
                        {'role': 'assistant', 'content': '(answer)'}])
    print(f'\nTavily calls: {calls}  (the v1 run made 5 for these turns)')


if __name__ == '__main__':
    main()
