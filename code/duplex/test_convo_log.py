"""Conversation-log contracts (no GPU, no server, standard library only)."""
import json
import os
import tempfile
import threading
import unittest
import wave
from pathlib import Path

import convo_log
from convo_log import ConversationLog, NullLog, open_log


class ConversationLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def log(self, **kwargs):
        log = ConversationLog(directory=self.dir, stamp='test', **kwargs)
        self.addCleanup(log.close)
        return log

    def test_writes_both_a_readable_line_and_a_json_record(self):
        log = self.log(audio=False)
        log.event('ASR', 'Thank you.', utt='utt_0001', no_speech=0.81)
        log.close()
        text = (self.dir / 'conversation_test.log').read_text(encoding='utf-8')
        self.assertIn('ASR', text)
        self.assertIn('Thank you.', text)
        self.assertIn('no_speech=0.81', text)
        records = [json.loads(line) for line
                   in (self.dir / 'events_test.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(records[0]['kind'], 'ASR')
        self.assertEqual(records[0]['utt'], 'utt_0001')
        self.assertEqual(records[-1]['text'], 'closed')      # close() writes a final event

    def test_long_text_is_truncated_in_the_readable_log_but_not_in_json(self):
        log = self.log(audio=False)
        log.event('THINK', 'x' * 900)
        line = (self.dir / 'conversation_test.log').read_text(encoding='utf-8').splitlines()[0]
        self.assertIn('(+500 chars)', line)
        record = json.loads((self.dir / 'events_test.jsonl').read_text(encoding='utf-8')
                            .splitlines()[0])
        self.assertEqual(len(record['text']), 900)

    def test_none_fields_are_omitted_so_lines_stay_readable(self):
        log = self.log(audio=False)
        log.event('ROUTE', 'hello', epoch=2, prosody=None)
        line = (self.dir / 'conversation_test.log').read_text(encoding='utf-8').splitlines()[0]
        self.assertIn('epoch=2', line)
        self.assertNotIn('prosody', line)

    def test_audio_is_a_playable_wav_and_capped_per_session(self):
        log = self.log(audio=True, max_audio=2)
        pcm = b'\x00\x01' * 1600
        self.assertEqual(log.wav('utt_0001', pcm), 'utt_0001.wav')
        self.assertEqual(log.wav('utt_0002', pcm), 'utt_0002.wav')
        self.assertIsNone(log.wav('utt_0003', pcm))          # cap reached
        with wave.open(str(self.dir / 'audio_test' / 'utt_0001.wav')) as w:
            self.assertEqual((w.getnchannels(), w.getsampwidth(), w.getframerate()),
                             (1, 2, 16000))
            self.assertEqual(w.getnframes(), 1600)

    def test_concurrent_writers_never_interleave_a_line(self):
        log = self.log(audio=False)

        def writer(n):
            for i in range(50):
                log.event('MIC', f'thread {n} line {i}')

        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        lines = (self.dir / 'events_test.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(lines), 200)
        self.assertEqual(len({json.loads(line)['n'] for line in lines}), 200)

    def test_a_clause_seq_field_does_not_overwrite_the_record_counter(self):
        log = self.log(audio=False)
        log.event('TTS', 'first clause', epoch=1, seq=1)
        log.event('TTS', 'second clause', epoch=1, seq=2)
        records = [json.loads(line) for line
                   in (self.dir / 'events_test.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual([r['n'] for r in records], [0, 1])
        self.assertEqual([r['seq'] for r in records], [1, 2])
        self.assertIn('seq=1', (self.dir / 'conversation_test.log')
                      .read_text(encoding='utf-8').splitlines()[0])

    def test_a_dead_log_is_silent_rather_than_raising(self):
        log = self.log(audio=False)
        log.close()
        log.event('MIC', 'after close')                       # must not raise
        self.assertIsNone(log.wav('utt_0001', b'\x00\x01'))
        self.assertEqual(len((self.dir / 'events_test.jsonl')
                             .read_text(encoding='utf-8').splitlines()), 1)


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.saved = {k: os.environ.get(k) for k in
                      ('AIDEN_LOG', 'AIDEN_LOG_DIR', 'AIDEN_LOG_PROMPT')}

    def tearDown(self):
        for key, value in self.saved.items():
            os.environ.pop(key, None)
            if value is not None:
                os.environ[key] = value

    def test_aiden_log_zero_returns_a_null_log(self):
        os.environ['AIDEN_LOG'] = '0'
        log = open_log()
        self.assertIsInstance(log, NullLog)
        self.assertFalse(log.active)
        log.event('MIC', 'ignored')                           # must not raise
        log.close()

    def test_log_dir_is_honoured_and_prompts_can_be_switched_off(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ['AIDEN_LOG'] = '1'
            os.environ['AIDEN_LOG_DIR'] = tmp
            self.assertEqual(convo_log.default_dir(), Path(tmp))
            os.environ['AIDEN_LOG_PROMPT'] = '1'
            self.assertTrue(convo_log.log_prompts())
            os.environ['AIDEN_LOG_PROMPT'] = '0'
            self.assertFalse(convo_log.log_prompts())


if __name__ == '__main__':
    unittest.main()
