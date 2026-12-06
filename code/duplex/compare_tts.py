"""Side-by-side check of Qwen3-TTS models for the voice worker (run with the voice venv).

    python code/duplex/compare_tts.py --model 1.7b=models/qwen3-tts \\
        --model 0.6b=models/qwen3-tts-0.6b --whisper models/whisper --out /tmp/tts_cmp

Each model runs in its own fresh process, loaded exactly as voice_worker.py loads it
(tts_engine.TTSEngine + tts_fast), with nothing else on the GPU (stop the server first).
Measured per model:

  VRAM        torch allocated / reserved / peak, and the whole process on the device
              (nvidia-smi used before vs. after, so the CUDA context is included)
  speed       per-phrase synthesis time, audio length and RTF (median of --repeats);
              first audio = the 6-word lead clause the server sends first
  streaming   the server's batched call (several clauses in one request) works
  barge-in    time from a cancel to the synthesis actually stopping (tts_fast checks once
              per 80 ms frame)
  determinism two runs of the same phrase with the same seed give identical audio (the
              code predictor samples, so unseeded runs always differ)
  instruct    whether the style instruction changes the audio on this model
  accuracy    Whisper (same model and settings as the input lane) transcribes every
              clip; word error rate against the text (pronunciation / intelligibility)

Voice similarity cannot be measured objectively here: the WAVs are saved side by side
for listening. Output: <out>/report.json, <out>/report.md, <out>/<label>/<phrase>.wav.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

PHRASES = {
    'lead': 'The Eiffel Tower was built for',
    'clause': 'It was finished in 1889 for the World’s Fair in Paris.',
    'long': ('Gustave Eiffel’s company designed and built it, and at the time many artists '
             'protested that it would ruin the city’s skyline.'),
    'question': 'Would you like me to check the weather in Berlin for tomorrow?',
    'numbers': 'Your total comes to 1,250 dollars and 50 cents, about 15 percent more than last March.',
    'names': 'Siobhan and Nguyen met Doctor Okafor in Worcester on Wednesday.',
    'backchannel': 'Mm-hm, sure.',
}
BATCH = ['Sure, let me check that for you.', 'It should only take a moment.']
CANCEL_TEXT = PHRASES['long'] + ' ' + PHRASES['numbers']

# Acceptance thresholds for the smaller model, relative to the reference (1.7B).
MIN_SAVING_MB = 1000
MAX_CANCEL_MS = 250
MAX_WER_INCREASE = 0.03
MAX_RTF_RATIO = 1.10


# ---------------------------------------------------------------------- pure helpers
def normalize(text):
    text = text.lower().replace('’', "'").replace('-', ' ')
    return re.findall(r"[a-z0-9']+", text)


def wer(reference, hypothesis):
    """Word error rate (Levenshtein over normalized words)."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def verdict(ref, cand):
    """Checks for `cand` (smaller model) against `ref` (1.7B). Returns [(name, status, detail)]."""
    out = []

    def add(name, good, detail, warn_only=False):
        out.append((name, 'PASS' if good else ('WARN' if warn_only else 'FAIL'), detail))

    if cand.get('error'):
        return [('load', 'FAIL', cand['error'])]
    add('speaker', not cand.get('speakers') or 'aiden' in [s.lower() for s in cand['speakers']],
        f'speakers offered: {cand.get("speakers") or "not listed"}')
    add('fast path', cand.get('tts_fast') == 'graph',
        f'tts_fast={cand.get("tts_fast")} (graph = CUDA graph + per-frame cancel)', warn_only=True)
    a, b = ref['vram'].get('process_peak_mb'), cand['vram'].get('process_peak_mb')
    if a is None or b is None:
        a, b = ref['vram']['torch_peak_reserved_mb'], cand['vram']['torch_peak_reserved_mb']
        basis = 'torch reserved peak; nvidia-smi unavailable'
    else:
        basis = 'whole process peak'
    saving = a - b
    add('VRAM', saving >= MIN_SAVING_MB, f'{saving:+.0f} MB saved ({basis})')
    add('real time', cand['speed']['rtf_mean'] < 1.0 and
        cand['speed']['rtf_mean'] <= ref['speed']['rtf_mean'] * MAX_RTF_RATIO,
        f'RTF {cand["speed"]["rtf_mean"]:.2f} vs {ref["speed"]["rtf_mean"]:.2f}')
    add('first audio', cand['speed']['first_audio_ms'] <= ref['speed']['first_audio_ms'] * MAX_RTF_RATIO,
        f'{cand["speed"]["first_audio_ms"]:.0f} ms vs {ref["speed"]["first_audio_ms"]:.0f} ms', warn_only=True)
    worst = max(cand['cancel']['ms'] or [1e9])
    add('barge-in cancel', cand['cancel']['all_cancelled'] and worst <= MAX_CANCEL_MS,
        f'stops within {worst:.0f} ms (limit {MAX_CANCEL_MS})')
    add('batched clauses', cand['batch_ok'], 'server-style multi-clause request')
    add('reproducible', cand['deterministic'], 'same seed gives identical audio (needed for the '
        'style-instruction check)', warn_only=True)
    if cand.get('wer_mean') is not None and ref.get('wer_mean') is not None:
        add('pronunciation (WER)', cand['wer_mean'] <= ref['wer_mean'] + MAX_WER_INCREASE,
            f'{cand["wer_mean"]:.1%} vs {ref["wer_mean"]:.1%}')
    add('style instruction', cand.get('instruct') == 'used', f'instruct: {cand.get("instruct")}',
        warn_only=True)
    return out


# ---------------------------------------------------------------------- device memory
def _gpu_index():
    v = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0].strip()
    return v if v.isdigit() else '0'


def device_used_mb():
    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits',
                            '-i', _gpu_index()], capture_output=True, text=True, timeout=10)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None


class PeakSampler:
    def __init__(self, every=0.2):
        self.peak, self.stop = 0.0, threading.Event()
        self.t = threading.Thread(target=self._run, args=(every,), daemon=True)
        self.t.start()

    def _run(self, every):
        while not self.stop.wait(every):
            v = device_used_mb()
            if v is not None:
                self.peak = max(self.peak, v)

    def close(self):
        self.stop.set()
        self.t.join(2)
        return self.peak


# ---------------------------------------------------------------------- child: one model
def child_model(label, path, out_dir, repeats):
    import numpy as np
    import soundfile as sf
    import torch
    sys.path.insert(0, str(HERE))
    import tts_engine

    before = device_used_mb()
    sampler = PeakSampler()
    flag = threading.Event()
    engine = tts_engine.TTSEngine([(label, path)], speaker=os.environ.get('AIDEN_TTS_SPEAKER', 'Aiden'),
                                  fast_mode=os.environ.get('AIDEN_TTS_FAST', 'graph'),
                                  is_cancelled=flag.is_set,
                                  log=lambda m: print(m, file=sys.stderr, flush=True))
    t0 = time.time()
    rep = engine.load()
    load_s = time.time() - t0
    torch.cuda.synchronize()
    after_load = device_used_mb()
    res = {'label': label, 'path': str(path), 'load_s': round(load_s, 1),
           'tts_fast': rep.get('tts_fast'), 'instruct': rep.get('instruct'),
           'speakers': rep.get('speakers')}
    alloc_after_load = torch.cuda.memory_allocated() / 2**20

    dest = Path(out_dir) / label
    dest.mkdir(parents=True, exist_ok=True)
    phrases, first_wavs = {}, {}
    for name, text in PHRASES.items():
        runs = []
        for i in range(repeats):
            # Qwen3-TTS samples the code predictor's codebooks, so runs are random unless
            # seeded. Run 0 and run 1 share a seed (the reproducibility check); later
            # runs vary it, so the median covers more than one sample.
            engine.seed(1000 + (0 if i < 2 else i))
            torch.cuda.synchronize()
            t = time.perf_counter()
            wavs, sr = engine.synthesize(text)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t) * 1000
            w = np.asarray(wavs[0], dtype=np.float32).reshape(-1)
            runs.append((ms, len(w) / sr))
            if i == 0:
                first_wavs[name] = w
                sf.write(dest / f'{name}.wav', w, sr)
            elif i == 1 and name == 'clause':
                res['deterministic'] = bool(np.array_equal(first_wavs[name], w))
        ms = statistics.median(r[0] for r in runs)
        dur = statistics.median(r[1] for r in runs)
        phrases[name] = {'text': text, 'ms': round(ms, 1), 'audio_s': round(dur, 2),
                         'rtf': round(ms / 1000 / dur, 3) if dur else None, 'sr': sr}
    res.setdefault('deterministic', None)
    res['phrases'] = phrases

    # The server's batched request: several clauses in one call.
    try:
        wavs, sr = engine.synth_batch(BATCH)
        res['batch_ok'] = len(wavs) == len(BATCH) and all(np.asarray(w).size > sr * 0.3 for w in wavs)
    except Exception as exc:
        res['batch_ok'] = False
        res['batch_error'] = repr(exc)[:300]

    # Barge-in: cancel mid-synthesis, measure how long the GPU keeps working.
    cancel_ms, all_cancelled = [], True
    for delay in (0.3, 0.6, 0.9):
        flag.clear()
        fired = {}

        def fire(d=delay):
            time.sleep(d)
            fired['t'] = time.perf_counter()
            flag.set()
        th = threading.Thread(target=fire, daemon=True)
        th.start()
        try:
            engine.synthesize(CANCEL_TEXT)
            all_cancelled = False                    # finished before/without cancelling
        except engine.Cancelled:
            torch.cuda.synchronize()
            cancel_ms.append(round((time.perf_counter() - fired['t']) * 1000, 1))
        th.join()
    flag.clear()
    res['cancel'] = {'ms': cancel_ms, 'all_cancelled': all_cancelled and len(cancel_ms) == 3}

    torch.cuda.synchronize()
    peak = sampler.close()
    res['vram'] = {
        'device_before_mb': before,
        'process_after_load_mb': round(after_load - before, 1) if None not in (after_load, before) else None,
        'process_peak_mb': round(peak - before, 1) if peak and before is not None else None,
        'torch_allocated_after_load_mb': round(alloc_after_load, 1),
        'torch_peak_allocated_mb': round(torch.cuda.max_memory_allocated() / 2**20, 1),
        'torch_peak_reserved_mb': round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }
    rtfs = [p['rtf'] for p in phrases.values() if p['rtf']]
    res['speed'] = {'rtf_mean': round(statistics.mean(rtfs), 3),
                    'first_audio_ms': phrases['lead']['ms'],
                    'clause_ms': phrases['clause']['ms']}
    print('RESULT ' + json.dumps(res), flush=True)


# ---------------------------------------------------------------------- child: Whisper
def child_asr(whisper, out_dir, labels):
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    asr = WhisperModel(whisper, device='cuda', compute_type='float16')
    out = {}
    for label in labels:
        out[label] = {}
        for name, text in PHRASES.items():
            f = Path(out_dir) / label / f'{name}.wav'
            if not f.is_file():
                continue
            w, sr = sf.read(f, dtype='float32')
            if sr != 16000:
                import librosa
                w = librosa.resample(w, orig_sr=sr, target_sr=16000)
            segs, _ = asr.transcribe(np.ascontiguousarray(w, dtype=np.float32), beam_size=1,
                                     language='en', vad_filter=False, condition_on_previous_text=False)
            hyp = ' '.join(s.text.strip() for s in segs)
            out[label][name] = {'transcript': hyp, 'wer': round(wer(text, hyp), 4)}
    print('ASR ' + json.dumps(out), flush=True)


# ---------------------------------------------------------------------- parent
def run_child(argv, prefix, timeout):
    r = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), *argv],
                       capture_output=True, text=True, timeout=timeout)
    for line in reversed(r.stdout.splitlines()):
        if line.startswith(prefix):
            return json.loads(line[len(prefix):]), r.stderr
    return None, (r.stdout + r.stderr)[-3000:]


def render(report):
    models = report['models']
    labels = [m['label'] for m in models]
    ok = [m for m in models if not m.get('error')]
    lines = ['# TTS comparison', '', f'GPU index {report["gpu"]} · {report["written"]}', '',
             '| | ' + ' | '.join(labels) + ' |', '|---|' + '---|' * len(labels)]

    def row(title, fn):
        cells = []
        for m in models:
            try:
                cells.append('error' if m.get('error') else fn(m))
            except Exception:
                cells.append('n/a')
        lines.append(f'| {title} | ' + ' | '.join(cells) + ' |')
    row('process VRAM, after load', lambda m: f'{m["vram"]["process_after_load_mb"]:.0f} MB')
    row('process VRAM, peak', lambda m: f'{m["vram"]["process_peak_mb"]:.0f} MB')
    row('torch allocated after load', lambda m: f'{m["vram"]["torch_allocated_after_load_mb"]:.0f} MB')
    row('torch peak reserved', lambda m: f'{m["vram"]["torch_peak_reserved_mb"]:.0f} MB')
    row('load time', lambda m: f'{m["load_s"]:.1f} s')
    row('first audio (6-word lead)', lambda m: f'{m["speed"]["first_audio_ms"]:.0f} ms')
    row('mean RTF', lambda m: f'{m["speed"]["rtf_mean"]:.2f}')
    for name in PHRASES:
        row(f'  {name}', lambda m, n=name: f'{m["phrases"][n]["ms"]:.0f} ms / {m["phrases"][n]["audio_s"]:.1f} s '
                                           f'(RTF {m["phrases"][n]["rtf"]:.2f})')
    row('barge-in cancel', lambda m: ', '.join(f'{x:.0f}' for x in m['cancel']['ms']) + ' ms'
        + ('' if m['cancel']['all_cancelled'] else ' (NOT all cancelled)'))
    row('batched clauses', lambda m: 'ok' if m['batch_ok'] else 'FAILED')
    row('reproducible (same seed)', lambda m: str(m['deterministic']))
    row('tts_fast', lambda m: str(m['tts_fast']))
    row('style instruction', lambda m: str(m['instruct']))
    row('Whisper WER (mean)', lambda m: f'{m["wer_mean"]:.1%}' if m.get('wer_mean') is not None else 'n/a')
    for m in models:
        if m.get('error'):
            lines += ['', f'**{m["label"]} failed:** {m["error"][:600]}']
    if len(ok) >= 2 and report.get('checks'):
        lines += ['', f'## {ok[-1]["label"]} vs {ok[0]["label"]}', '', '| check | result | detail |',
                  '|---|---|---|']
        lines += [f'| {n} | {s} | {d} |' for n, s, d in report['checks']]
        lines += ['', f'**Verdict: {report["verdict"]}**']
    if any(m.get('asr') for m in ok):
        lines += ['', '## Transcripts', '']
        for m in ok:
            for name, a in (m.get('asr') or {}).items():
                lines.append(f'* {m["label"]} / {name} (WER {a["wer"]:.0%}): {a["transcript"]}')
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', action='append', default=[],
                    help='label=path; the first is the reference (the original 1.7B)')
    ap.add_argument('--whisper', default=os.environ.get('AIDEN_ASR_MODEL', ''))
    ap.add_argument('--out', default='tts_comparison')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--child', choices=('model', 'asr'))
    ap.add_argument('--label')
    ap.add_argument('--path')
    ap.add_argument('--labels', default='')
    args = ap.parse_args()

    if args.child == 'model':
        return child_model(args.label, args.path, args.out, args.repeats)
    if args.child == 'asr':
        return child_asr(args.whisper, args.out, [x for x in args.labels.split(',') if x])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = []
    for spec in args.model:
        label, _, path = spec.partition('=')
        print(f'== {label}: {path}', flush=True)
        res, log = run_child(['--child', 'model', '--label', label, '--path', path, '--out', str(out),
                              '--repeats', str(args.repeats)], 'RESULT ', timeout=1800)
        if res is None:
            res = {'label': label, 'path': path, 'error': log[-1500:]}
            print(f'   FAILED: {log[-800:]}', flush=True)
        else:
            print(f'   VRAM peak {res["vram"]["process_peak_mb"]} MB · RTF {res["speed"]["rtf_mean"]} · '
                  f'first audio {res["speed"]["first_audio_ms"]} ms · cancel {res["cancel"]["ms"]} ms', flush=True)
        models.append(res)

    ok = [m for m in models if not m.get('error')]
    if args.whisper and ok:
        asr, log = run_child(['--child', 'asr', '--whisper', args.whisper, '--out', str(out),
                              '--labels', ','.join(m['label'] for m in ok)], 'ASR ', timeout=1200)
        if asr is None:
            print(f'Whisper scoring failed: {log[-800:]}', flush=True)
        else:
            for m in ok:
                m['asr'] = asr.get(m['label'], {})
                w = [a['wer'] for a in m['asr'].values()]
                m['wer_mean'] = round(statistics.mean(w), 4) if w else None

    report = {'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'gpu': _gpu_index(), 'models': models}
    if len(models) >= 2 and not models[0].get('error'):
        checks = verdict(models[0], models[-1])
        report['checks'] = checks
        report['verdict'] = ('FAIL' if any(s == 'FAIL' for _n, s, _d in checks) else
                             'PASS with warnings' if any(s == 'WARN' for _n, s, _d in checks) else 'PASS')
    (out / 'report.json').write_text(json.dumps(report, indent=2))
    (out / 'report.md').write_text(render(report))
    print(render(report))
    print('REPORT ' + json.dumps({'verdict': report.get('verdict'), 'path': str(out / 'report.json')}))


if __name__ == '__main__':
    main()
