"""Per-session conversation logging for the Aiden duplex demo.

Writes three things per browser session, so a recorded run can be analysed
offline without a microphone:

  conversation_<stamp>.log    human-readable transcript (one line per event)
  events_<stamp>.jsonl        the same events with every field, for analysis
  audio_<stamp>/utt_0001.wav  the exact PCM that was handed to Whisper

Nothing here changes the behaviour of the demo: every call is best-effort and
swallows its own errors, because a logging failure must never drop a turn.

Environment switches (all optional):
  AIDEN_LOG_DIR     directory for the files      (default <repo>/logs)
  AIDEN_LOG         "0" disables logging entirely
  AIDEN_LOG_AUDIO   "0" disables the WAV copies  (default on)
  AIDEN_LOG_MAX_WAV maximum WAV files per session (default 500)
  AIDEN_LOG_PROMPT  "0" keeps full thinker prompts out of the files
"""
from __future__ import annotations

import json
import os
import threading
import time
import wave
from datetime import datetime
from pathlib import Path

# Events whose payload can be large; they are truncated in the readable log only.
_TEXT_LIMIT = 400


def _truthy(name, default='1'):
    return os.environ.get(name, default).strip().lower() not in ('0', 'false', 'no', 'off')


def default_dir():
    """<repo>/logs unless AIDEN_LOG_DIR says otherwise (notebook points it at /workspace)."""
    configured = os.environ.get('AIDEN_LOG_DIR', '').strip()
    if configured:
        return Path(configured)
    here = Path(__file__).resolve().parent            # code/duplex
    return here.parent.parent / 'logs'                # <repo>/logs


class ConversationLog:
    """One open log per WebSocket session. Safe to call from any thread."""

    def __init__(self, directory=None, audio=None, max_audio=None, stamp=None):
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.seq = 0
        self.wav_count = 0
        self.closed = False
        self.text_file = self.json_file = self.audio_dir = None
        self.text_path = self.json_path = None
        self.dir = Path(directory) if directory else default_dir()
        self.stamp = stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
        self.want_audio = _truthy('AIDEN_LOG_AUDIO') if audio is None else bool(audio)
        try:
            self.max_audio = int(os.environ.get('AIDEN_LOG_MAX_WAV', '500'))
        except ValueError:
            self.max_audio = 500
        if max_audio is not None:
            self.max_audio = int(max_audio)
        self._open()

    # ------------------------------------------------------------------ setup
    def _open(self):
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            self.text_path = self.dir / f'conversation_{self.stamp}.log'
            self.json_path = self.dir / f'events_{self.stamp}.jsonl'
            self.text_file = open(self.text_path, 'a', encoding='utf-8', buffering=1)
            self.json_file = open(self.json_path, 'a', encoding='utf-8', buffering=1)
            if self.want_audio:
                self.audio_dir = self.dir / f'audio_{self.stamp}'
                self.audio_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:                     # read-only volume, full disk
            print(f'CONVO_LOG disabled: {exc!r}', flush=True)
            self.text_file = self.json_file = self.audio_dir = None

    @property
    def active(self):
        return self.text_file is not None and not self.closed

    # ------------------------------------------------------------------ events
    def event(self, kind, text='', **fields):
        """Record one event. `kind` is a short uppercase tag, e.g. 'ASR'."""
        if not self.active:
            return
        now = time.monotonic()
        stamp = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        try:
            # The sequence number is assigned under the lock, so two threads logging
            # at once get distinct, ordered numbers and never interleave a line.
            with self.lock:
                # "n" rather than "seq": call sites log a clause `seq=` of their own,
                # and the record counter must not be overwritten by it.
                record = {'n': self.seq, 'at': round(now - self.t0, 3), 'time': stamp,
                          'kind': kind, 'text': text, **fields}
                self.seq += 1
                self.text_file.write(self._render(record) + '\n')
                self.json_file.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
        except (OSError, ValueError):
            pass

    @staticmethod
    def _render(record):
        head = f"{record['time']} {record['at']:8.3f} {record['kind']:<8}"
        body = str(record.get('text') or '')
        if len(body) > _TEXT_LIMIT:
            body = body[:_TEXT_LIMIT] + f'…(+{len(body) - _TEXT_LIMIT} chars)'
        skip = {'n', 'at', 'time', 'kind', 'text'}
        extra = []
        for key, value in record.items():
            if key in skip or value is None:
                continue
            if isinstance(value, float):
                value = round(value, 3)
            rendered = (json.dumps(value, ensure_ascii=False, default=str)
                        if isinstance(value, (dict, list)) else str(value))
            if len(rendered) > _TEXT_LIMIT:
                rendered = rendered[:_TEXT_LIMIT] + '…'
            extra.append(f'{key}={rendered}')
        return ' '.join(x for x in (head, body, ' '.join(extra)) if x).rstrip()

    # ------------------------------------------------------------------ audio
    def wav(self, name, pcm, rate=16000):
        """Save the exact PCM that was sent to ASR; returns the file name or None."""
        if not self.active or not self.audio_dir or not pcm:
            return None
        with self.lock:
            if self.wav_count >= self.max_audio:
                return None
            self.wav_count += 1
        path = self.audio_dir / f'{name}.wav'
        try:
            with wave.open(str(path), 'wb') as w:
                w.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
                w.writeframes(bytes(pcm))
        except (OSError, wave.Error, ValueError):
            return None
        return path.name

    # ------------------------------------------------------------------ close
    def close(self, **fields):
        if not self.active:
            return
        self.event('SESSION', 'closed', **fields)
        self.closed = True
        for handle in (self.text_file, self.json_file):
            try:
                handle.close()
            except OSError:
                pass


class NullLog:
    """Stand-in used when logging is switched off, so call sites stay unconditional."""

    active = False
    text_path = json_path = None

    def event(self, *_args, **_kwargs):
        return None

    def wav(self, *_args, **_kwargs):
        return None

    def close(self, **_kwargs):
        return None


def open_log(**kwargs):
    """ConversationLog, or a NullLog when AIDEN_LOG=0 or the directory is unusable."""
    if not _truthy('AIDEN_LOG'):
        return NullLog()
    try:
        log = ConversationLog(**kwargs)
    except Exception as exc:                        # never block a session on logging
        print(f'CONVO_LOG disabled: {exc!r}', flush=True)
        return NullLog()
    return log if log.active else NullLog()


def log_prompts():
    """True when full thinker prompts may be written (AIDEN_LOG_PROMPT=0 turns it off)."""
    return _truthy('AIDEN_LOG_PROMPT')
