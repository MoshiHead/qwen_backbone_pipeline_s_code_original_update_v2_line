"""Neural speech gate for the ASR lane: is there any human speech in this audio at all?

The server's own voice-activity check is energy-only (RMS above 360), so a click, a key
tap or a tone starts an "utterance". Whisper then invents a word for it. The RunPod v1
and v2 runs produced "Thank you.", "You", "What?", "Yeah.", "Easy.", "Beep.", "Woo!" and
"Wow." from non-speech sounds, and each one started or cancelled a reply.

Measured with Silero VAD (the model faster-whisper already ships) on every recorded clip:

    real utterances      43-169 speech frames, max probability 0.97-1.00
    non-speech clips     0 speech frames, max probability <= 0.49
                         (one echo of Aiden's own voice: 7 frames, handled elsewhere)

so "no speech" is a clean, model-based decision, not a guess from a phrase list.

Silero needs onnxruntime, which faster-whisper already depends on. If it cannot load, the
gate reports why and the worker runs ungated (the phrase filter in live_session.py still
applies), so a missing model can never stop the demo.

Environment (all optional):
  AIDEN_VAD_GATE         "0" switches the gate off
  AIDEN_VAD_THRESHOLD    per-frame speech probability, default 0.5
  AIDEN_VAD_MIN_SPEECH   seconds of speech needed to count as speech, default 0.10
"""
from __future__ import annotations

import os
import sys

import numpy as np

RATE = 16000
WINDOW = 512                       # Silero's frame: 32 ms at 16 kHz
FRAME_S = WINDOW / RATE


class SpeechGate:
    """Wraps a frame-probability model: `model(float32 audio, multiple of 512) -> probs`."""

    def __init__(self, model, threshold=0.5, min_speech_s=0.10):
        self.model = model
        self.threshold = threshold
        self.min_speech_s = min_speech_s

    def check(self, audio):
        """{'speech': bool, 'speech_s': float, 'max_p': float, 'frames': int}."""
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size == 0:
            return {'speech': False, 'speech_s': 0.0, 'max_p': 0.0, 'frames': 0}
        # np.pad copies, so the model's in-place context handling never touches the caller's audio.
        padded = np.pad(x, (0, -x.size % WINDOW))
        probs = np.asarray(self.model(padded), dtype=np.float32).reshape(-1)
        frames = int((probs > self.threshold).sum())
        speech_s = frames * FRAME_S
        return {'speech': speech_s >= self.min_speech_s, 'speech_s': round(speech_s, 3),
                'max_p': round(float(probs.max()) if probs.size else 0.0, 3), 'frames': frames}


def _float_env(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def load():
    """(gate, status). `gate` is None when switched off or unavailable; `status` says why."""
    if os.environ.get('AIDEN_VAD_GATE', '1').strip().lower() in ('0', 'off', 'false', 'no'):
        return None, 'off (AIDEN_VAD_GATE=0)'
    try:
        from faster_whisper.vad import get_vad_model
        gate = SpeechGate(get_vad_model(), _float_env('AIDEN_VAD_THRESHOLD', 0.5),
                          _float_env('AIDEN_VAD_MIN_SPEECH', 0.10))
        gate.check(np.zeros(RATE, dtype=np.float32))          # load and warm the ONNX session
        return gate, 'silero'
    except Exception as exc:                                  # never block start-up on a filter
        print(f'SPEECH_GATE unavailable: {exc!r}', file=sys.stderr, flush=True)
        return None, f'unavailable: {exc!r}'[:160]
