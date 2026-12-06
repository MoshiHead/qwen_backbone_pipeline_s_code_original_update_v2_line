"""Qwen3-TTS loading for the voice worker: a smaller model first, the 1.7B as fallback.

Default: Qwen3-TTS-12Hz-0.6B-CustomVoice. It belongs to the same family as the original
1.7B CustomVoice: same preset speakers ("Aiden"), same `generate_custom_voice` API, same
12 Hz speech tokenizer and 24 kHz output, and the same talker / code-predictor design, so
`tts_fast` (CUDA-graph code predictor + per-frame cancellation) applies unchanged. Its
weights need about 2 GB less VRAM.

What is NOT identical, and is reported instead of hidden:
  * the audio: a smaller model renders the same speaker slightly differently;
  * the style instruction ("Lively, warm, ..."): the 0.6B CustomVoice may ignore it. At
    start-up the engine synthesises one phrase with and without it from the same random
    seed (the code predictor samples, so unseeded runs always differ) and reports
    `instruct: used | ignored by model | unsupported | sent (effect not measurable ...)`.

Fallback (nothing is retrained; the 1.7B stays on disk until the 0.6B is verified):
each candidate must load, offer the speaker and synthesise a warm-up phrase. Any failure
(missing download, out of memory, unknown speaker, API error) releases it and tries the
next one. The reasons are returned in the worker's ready message.

Environment:
  AIDEN_TTS_MODEL           primary model directory
  AIDEN_TTS_FALLBACK_MODEL  fallback directory ("" disables the fallback)
  AIDEN_TTS_SPEAKER         preset speaker (default Aiden)
  AIDEN_TTS_INSTRUCT        "0" never sends the style instruction (default 1)
  AIDEN_TTS_FAST            tts_fast mode (graph | eager | off | force-*)
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import numpy as np

import gpu_monitor

INSTRUCT = ('Lively, warm, conversational American English. Natural pacing, '
            'a slight smile in the voice, clear articulation.')
# Speech tokens are emitted at 12 Hz, so 256 tokens is ~21 s of audio for ANY clause.
# v1 run: the five words "you need. How about you?" ran to that cap and produced a
# 20.4 s clip that took 9.7 s to synthesise, which the client logged as a 4.1 s
# playback gap. The cap is now sized from the text instead of being a flat maximum.
MAX_NEW_TOKENS = 256
MIN_NEW_TOKENS = 48
FRAMES_PER_SECOND = 12.0
# Measured on the v1 clauses: ~0.40 s per spoken word, plus 0.25 s for each digit
# ("45,339.57" is read out far slower than one word), plus 0.8 s of head/tail room.
SECONDS_PER_WORD = 0.40
SECONDS_PER_DIGIT = 0.25
SECONDS_FIXED = 0.8
SAFETY = 1.6                 # generous: the budget must never clip real speech
PROBE_TEXT = 'Hello there, how are you today?'
PROBE_SEED = 1234


def token_budget(text):
    """Upper bound of speech tokens for one clause, in [MIN_NEW_TOKENS, MAX_NEW_TOKENS].

    Sized so a normal clause is never clipped (the longest real clause in the v1 run,
    "ranging from about 124.27 to 125.73 BDT per USD" at 8.9 s, stays well inside)
    while a degenerate repeat loop stops instead of filling the whole 21 s window.
    """
    words = len(str(text or '').split())
    digits = sum(c.isdigit() for c in str(text or ''))
    seconds = SECONDS_FIXED + words * SECONDS_PER_WORD + digits * SECONDS_PER_DIGIT
    tokens = int(seconds * SAFETY * FRAMES_PER_SECOND)
    return max(MIN_NEW_TOKENS, min(MAX_NEW_TOKENS, tokens))


class CandidateRejected(Exception):
    """This model cannot serve; try the next one."""


def describe(path):
    """Short label from the directory and its config (e.g. 'qwen3-tts-0.6b (0.6B)')."""
    p = Path(path)
    size = '0.6B' if '0.6' in p.name.lower() or '0b6' in p.name.lower() else None
    try:
        import json
        cfg = json.loads((p / 'config.json').read_text())
        size = cfg.get('tts_model_size') or size
    except Exception:
        pass
    return f'{p.name} ({size})' if size else p.name


def candidates_from_env():
    """[(label, path)]: AIDEN_TTS_MODEL, then AIDEN_TTS_FALLBACK_MODEL if different."""
    primary = os.environ.get('AIDEN_TTS_MODEL', '').strip()
    fallback = os.environ.get('AIDEN_TTS_FALLBACK_MODEL', '').strip()
    out = []
    for path in (primary, fallback):
        if path and all(Path(path) != Path(p) for _l, p in out):
            out.append((describe(path), path))
    return out


def _same_audio(a, b):
    try:
        x = np.asarray(a, dtype=np.float32).reshape(-1)
        y = np.asarray(b, dtype=np.float32).reshape(-1)
        return x.shape == y.shape and bool(np.array_equal(x, y))
    except Exception:
        return False


class TTSEngine:
    """One loaded Qwen3-TTS model with the worker's synthesis calls."""

    def __init__(self, candidates, speaker='Aiden', use_instruct=True, fast_mode='graph',
                 is_cancelled=lambda: False, log=print):
        self.candidates = list(candidates)
        self.speaker = speaker
        self.want_instruct = use_instruct
        self.instruct = INSTRUCT if use_instruct else None
        self.fast_mode = fast_mode
        self.is_cancelled = is_cancelled
        self.log = log
        self.tts = None
        self.Cancelled = type('NeverRaised', (Exception,), {})
        self.report = {}

    # ------------------------------------------------------------------ synthesis
    def _kwargs(self, n=None, max_new_tokens=None):
        kw = {'language': 'English' if n is None else ['English'] * n,
              'speaker': self.speaker if n is None else [self.speaker] * n,
              'max_new_tokens': max_new_tokens or MAX_NEW_TOKENS, 'do_sample': False}
        if self.instruct is not None:
            kw['instruct'] = self.instruct if n is None else [self.instruct] * n
        return kw

    def synthesize(self, text):
        return self.tts.generate_custom_voice(text=text,
                                              **self._kwargs(max_new_tokens=token_budget(text)))

    def synth_batch(self, texts):
        texts = list(texts)
        # One call, one cap: the longest clause in the batch sets it.
        budget = max((token_budget(t) for t in texts), default=MAX_NEW_TOKENS)
        return self.tts.generate_custom_voice(text=texts,
                                              **self._kwargs(len(texts), max_new_tokens=budget))

    # ------------------------------------------------------------------ loading
    def load(self):
        """Load the first candidate that passes; raise RuntimeError if none does."""
        import torch
        import tts_fast
        self.Cancelled = tts_fast.Cancelled
        rejected = []
        for label, path in self.candidates:
            t0 = time.time()
            try:
                self._try(label, path, torch, tts_fast)
            except Exception as exc:
                reason = str(exc) if isinstance(exc, CandidateRejected) else repr(exc)
                rejected.append({'model': label, 'reason': reason[:300]})
                self.log(f'TTS candidate {label} rejected: {reason[:300]}')
                self._release(torch)
                continue
            self.report.update(tts_model=label, tts_path=str(path), speaker=self.speaker,
                               load_s=round(time.time() - t0, 2), rejected=rejected,
                               fallback_used=bool(rejected))
            return self.report
        raise RuntimeError('no TTS model could be loaded: ' +
                           '; '.join(f'{r["model"]}: {r["reason"]}' for r in rejected))

    def _try(self, label, path, torch, tts_fast):
        if not (Path(path) / 'config.json').is_file():
            raise CandidateRejected(f'not downloaded ({path}/config.json missing)')
        from qwen_tts import Qwen3TTSModel
        mon = gpu_monitor.get()
        with mon.phase('load', f'tts: {label}', path=str(path)):
            self.tts = Qwen3TTSModel.from_pretrained(path, device_map='cuda:0', dtype=torch.bfloat16,
                                                     attn_implementation='sdpa',
                                                     local_files_only=True)
        mon.register_modules('after load', {label: self.tts})
        speakers = self._speakers()
        self.report['speakers'] = speakers
        if speakers and self.speaker.lower() not in {s.lower() for s in speakers}:
            raise CandidateRejected(f'speaker {self.speaker!r} not offered (has {speakers})')
        self._check_instruct()
        with mon.phase('warmup', f'tts: {label} fast path') as info:
            fast = tts_fast.install(self.tts, lambda: self.synthesize('Hello.'), self.fast_mode,
                                    self.is_cancelled)
            info['mode'] = (fast or {}).get('mode')
        self.report['tts_fast'] = (fast or {}).get('mode')
        self.report['tts_fast_report'] = fast

    def _speakers(self):
        for name in ('get_supported_speakers', 'supported_speakers'):
            attr = getattr(self.tts, name, None)
            try:
                value = attr() if callable(attr) else attr
            except Exception:
                continue
            if value:
                return sorted(str(s) for s in value)
        return []

    @staticmethod
    def seed(value=PROBE_SEED):
        """Same random stream for both probes.

        The talker decodes greedily, but Qwen3-TTS samples the code predictor's 15 extra
        codebooks per frame by default, so two unseeded runs of the same text always
        differ. Without a fixed seed the instruction check below reported 'used' for any
        model (RunPod v2: both 0.6B and 1.7B were "non-deterministic").
        """
        try:
            import torch
            torch.manual_seed(value)          # seeds CPU and every CUDA device
        except Exception:
            pass

    def _check_instruct(self):
        """Does the style instruction change the audio? (Same seed: exact comparison.)"""
        if not self.want_instruct:
            self.instruct = None
            self.report['instruct'] = 'off (AIDEN_TTS_INSTRUCT=0)'
            self.synthesize(PROBE_TEXT)          # still proves the model can synthesise
            return
        self.instruct = INSTRUCT
        try:
            self.seed()
            with_style = self.synthesize(PROBE_TEXT)[0][0]
        except self.Cancelled:
            raise
        except Exception as exc:
            # Some checkpoints reject the argument instead of ignoring it.
            self.instruct = None
            self.synthesize(PROBE_TEXT)
            self.report['instruct'] = f'unsupported, not sent ({type(exc).__name__})'
            return
        self.instruct = None
        self.seed()
        plain = self.synthesize(PROBE_TEXT)[0][0]
        self.seed()
        repeat = self.synthesize(PROBE_TEXT)[0][0]
        if not _same_audio(plain, repeat):
            # Seeding did not make synthesis reproducible, so no conclusion is possible.
            self.report['instruct'] = 'sent (effect not measurable: synthesis not reproducible)'
            self.instruct = INSTRUCT
            return
        if _same_audio(with_style, plain):
            # Kept as sent (harmless), but the speaking style is the model's default.
            self.report['instruct'] = 'ignored by model'
        else:
            self.report['instruct'] = 'used'
        self.instruct = INSTRUCT

    # ------------------------------------------------------------------ teardown
    def _release(self, torch=None):
        self.tts = None
        gc.collect()
        try:
            torch = torch or __import__('torch')
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def release(self):
        self._release()
