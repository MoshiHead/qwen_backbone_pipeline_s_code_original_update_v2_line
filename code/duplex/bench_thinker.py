"""Thinker benchmark: prefill and decode ms/token (run with the thinker venv, GPU idle).

    PYTHONPATH=code:code/stage1:code/duplex python code/duplex/bench_thinker.py
    ... --configs unmerged,merged --tokens 96

Each config runs in a fresh process: 'unmerged' = AIDEN_MERGE_LORA=0 (original
behaviour), 'merged' = the validated LoRA merge. Both use the server's own Brain.turn
on the trained system prompt, so the numbers are what the live server sees without TTS
competing for the GPU. Run it while the server is stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading

PROMPTS = ['Tell me a little about the history of the Eiffel Tower.',
           'Explain how a refrigerator works, step by step.',
           'What should I pack for a week of hiking in Scotland?']


def child(config, tokens):
    os.environ['AIDEN_MERGE_LORA'] = '0' if config == 'unmerged' else '1'
    import server
    server.MAX_NEW = tokens
    from live_session import Prompt
    system, tools = server.corpus_prompts()
    brain = server.Brain(server.DEFAULT_CKPT, system, tools)
    stats = []
    for text in PROMPTS * 2:
        got = {}

        def emit(kind, **payload):
            if kind in ('latency', 'ctrl'):
                got.update(payload)
        brain.turn(Prompt([{'text': text}], available_tools=[]), emit, threading.Event())
        stats.append(got)
    stats = stats[len(PROMPTS):]                  # first pass is warm-up
    out = {'config': config, **brain.info,
           'prefill_ms': round(statistics.median(s['prefill_ms'] for s in stats), 1),
           'ttft_ms': round(statistics.median(s['ttft_ms'] for s in stats), 1),
           'decode_ms_per_token': round(statistics.median(s['decode_p50'] for s in stats), 2),
           'tokens': [s['tokens'] for s in stats], 'prompt_tokens': [s['prompt_tokens'] for s in stats]}
    print('RESULT ' + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', default='unmerged,merged')
    ap.add_argument('--tokens', type=int, default=96)
    ap.add_argument('--child')
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.tokens)
    for config in a.configs.split(','):
        proc = subprocess.run([sys.executable, __file__, '--child', config, '--tokens', str(a.tokens)],
                              capture_output=True, text=True)
        line = next((l for l in proc.stdout.splitlines() if l.startswith('RESULT ')), None)
        print(line[7:] if line else f'{config}: FAILED\n{proc.stdout[-1500:]}\n{proc.stderr[-3000:]}',
              flush=True)


if __name__ == '__main__':
    main()
