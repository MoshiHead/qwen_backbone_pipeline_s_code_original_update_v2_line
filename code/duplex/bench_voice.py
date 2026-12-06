"""TTS benchmark: real-time factor per code-predictor mode (run with the voice venv).

    python code/duplex/bench_voice.py                 # off, eager, graph
    python code/duplex/bench_voice.py --modes graph --repeats 5

Each mode runs in a fresh process (the patch is per model instance), loads Qwen3-TTS
exactly as voice_worker.py does, warms up, then synthesises the same phrases. Prints one
JSON line per mode and a comparison table. RTF = synthesis time / audio duration
(< 1 means faster than real time). 'lead' is a 6-word first chunk, the first-audio case.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PHRASES = {
    'lead': 'The Eiffel Tower was built for',
    'clause': 'It was finished in 1889 for the World’s Fair in Paris.',
    'long': ('Gustave Eiffel’s company designed and built it, and at the time many artists '
             'protested that it would ruin the city’s skyline.'),
}


def child(mode, repeats):
    os.environ['AIDEN_TTS_FAST'] = mode
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import torch
    import tts_engine
    from voice_worker import TTS_MODEL
    # Same loader as the voice worker (AIDEN_TTS_MODEL, i.e. the 0.6B by default; no
    # fallback here, so the numbers are for exactly that model).
    engine = tts_engine.TTSEngine([(tts_engine.describe(TTS_MODEL), TTS_MODEL)], fast_mode=mode,
                                  log=lambda m: print(m, file=sys.stderr, flush=True))
    loaded = engine.load()
    synth = engine.synthesize
    report = loaded.get('tts_fast_report') or {}
    out = {'mode': mode, 'model': loaded.get('tts_model'), 'active': report.get('mode'),
           'instruct': loaded.get('instruct'), 'phrases': {}}
    for name, text in PHRASES.items():
        runs = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            wavs, sr = synth(text)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            dur = len(wavs[0].reshape(-1)) / sr
            runs.append((ms, dur))
        ms = statistics.median(r[0] for r in runs)
        dur = statistics.median(r[1] for r in runs)
        out['phrases'][name] = {'ms': round(ms), 'audio_s': round(dur, 2), 'rtf': round(ms / 1000 / dur, 3)}
    out['gpu_mem_gb'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print('RESULT ' + json.dumps(out), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modes', default='off,eager,graph')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--child')
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.repeats)
    results = []
    for mode in a.modes.split(','):
        proc = subprocess.run([sys.executable, __file__, '--child', mode, '--repeats', str(a.repeats)],
                              capture_output=True, text=True)
        line = next((l for l in proc.stdout.splitlines() if l.startswith('RESULT ')), None)
        if not line:
            print(f'{mode}: FAILED\n{proc.stderr[-3000:]}')
            continue
        r = json.loads(line[7:])
        results.append(r)
        print(json.dumps(r), flush=True)
    print(f"\n{'mode':<7}{'active':<8}" + ''.join(f'{n + " ms/rtf":>20}' for n in PHRASES))
    for r in results:
        cells = ''.join(f"{r['phrases'][n]['ms']:>12} / {r['phrases'][n]['rtf']:<5}" for n in PHRASES)
        print(f"{r['mode']:<7}{str(r['active']):<8}{cells}")


if __name__ == '__main__':
    main()
