"""Brain.build's prompt choice, without importing the GPU-only server module.

server.py pulls in torch, transformers and the training code, so the class body is
extracted and executed against stubs. The point under test is the v1 regression: after
a web search the prompt still said "answer from your own knowledge ... do not mention
searching", with the search instructions bolted underneath, and Aiden opened four
replies in a row with "I don't have a specific rate" while the sources listed figures.
"""
import ast
import re
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SERVER = Path(__file__).resolve().parent / 'server.py'
TRAINED_SYSTEM = ('You are Aiden, a helpful voice assistant with tools. '
                  'Today is 2026-11-21.')


def load_build():
    """`build` and `_finish` from server.py, bound to a stub with a fake tokenizer."""
    tree = ast.parse(SERVER.read_text(encoding='utf-8'))
    brain = next(n for n in tree.body
                 if isinstance(n, ast.ClassDef) and n.name == 'Brain')
    wanted = [n for n in brain.body
              if isinstance(n, ast.FunctionDef) and n.name in ('build', '_finish')]
    module = ast.Module(body=wanted, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {'datetime': datetime, 're': re, 'PROSODY': '<|prosody|>', 'np': np}
    exec(compile(module, str(SERVER), 'exec'), namespace)
    return namespace['build'], namespace['_finish']


class FakeTok:
    """Records the messages build() assembles; returns them as the "prompt"."""

    def __init__(self):
        self.messages = None
        self.tools = None

    def apply_chat_template(self, msgs, tools=None, **_kw):
        self.messages, self.tools = msgs, tools
        return '\n'.join(f"{m['role']}: {m.get('content', '')}" for m in msgs)

    def __call__(self, text, **_kw):
        return {'input_ids': list(range(len(text.split())))}


class SearchPromptTests(unittest.TestCase):
    def setUp(self):
        build, finish = load_build()
        self.tok = FakeTok()
        self.brain = SimpleNamespace(system=TRAINED_SYSTEM, tools=[], tok=self.tok, pid=-1,
                                     _vector=lambda _e: [0.0] * 512)
        self.brain.build = build.__get__(self.brain)
        self.brain._finish = finish.__get__(self.brain)

    @staticmethod
    def session(**kw):
        base = {'events': [{'text': 'what is the rate'}], 'history': [], 'played': '',
                'tools_ctx': [], 'available_tools': []}
        return SimpleNamespace(**{**base, **kw})

    def searched(self, **kw):
        return self.session(tools_ctx=[
            {'role': 'assistant', 'content': '',
             'tool_calls': [{'type': 'function',
                             'function': {'name': 'web_search',
                                          'arguments': {'query': 'usd to bdt'}}}]},
            {'role': 'tool', 'content': '{"status": "ok", "answer": "125.67 BDT"}'}], **kw)

    def system_of(self, sess):
        self.brain.build(sess)
        return self.tok.messages[0]['content']

    def test_a_search_turn_does_not_also_say_answer_from_your_own_knowledge(self):
        system = self.system_of(self.searched())
        self.assertNotIn('from your own knowledge', system)
        self.assertNotIn('do not mention tools, searching', system)
        self.assertIn('web search has already been run', system)

    def test_a_search_turn_is_told_to_lead_with_the_figure(self):
        system = self.system_of(self.searched())
        self.assertIn('Lead with the most useful figure', system)
        self.assertIn('Never open with what you do not have', system)
        self.assertIn('never replace a reported number with one from memory', system)

    def test_a_search_turn_keeps_the_tool_context_and_the_spoken_history(self):
        sess = self.searched(history=[
            {'role': 'user', 'content': 'hello'},
            {'role': 'assistant', 'content': 'hi there'},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'x': 1}]}])
        self.brain.build(sess)
        roles = [m['role'] for m in self.tok.messages]
        # system, the two spoken turns, the live user turn, then the tool protocol
        self.assertEqual(roles, ['system', 'user', 'assistant', 'user', 'assistant', 'tool'])
        self.assertEqual(self.tok.messages[-1]['content'],
                         '{"status": "ok", "answer": "125.67 BDT"}')

    def test_a_plain_turn_still_uses_the_own_knowledge_prompt(self):
        system = self.system_of(self.session())
        self.assertIn('from your own knowledge', system)
        self.assertNotIn('web search has already been run', system)

    def test_a_tool_offering_turn_still_uses_the_trained_prompt(self):
        system = self.system_of(self.session(available_tools=None))
        self.assertIn('helpful voice assistant with tools', system)
        self.assertIn('Today is', system)
        self.assertNotIn('2026-11-21', system)      # the real date replaces the trained one

    def test_the_date_is_todays_date_on_a_search_turn(self):
        system = self.system_of(self.searched())
        self.assertIn(f'{datetime.now().astimezone().date():%d %B %Y}', system)


if __name__ == '__main__':
    unittest.main()
