"""Speech gate contracts. The model is faked, so no onnxruntime or GPU is needed."""
import os
import unittest

import numpy as np

import speech_gate
from speech_gate import SpeechGate, WINDOW


def fake_model(pattern):
    """A model that reports `pattern` (per-frame probabilities), repeating if needed."""
    def model(audio):
        assert audio.ndim == 1 and len(audio) % WINDOW == 0, 'model needs whole 512-sample frames'
        frames = len(audio) // WINDOW
        return np.array([pattern[i % len(pattern)] for i in range(frames)], dtype=np.float32)
    return model


class GateTests(unittest.TestCase):
    def test_a_click_with_no_speech_frames_is_rejected(self):
        gate = SpeechGate(fake_model([0.05, 0.4, 0.49]))
        out = gate.check(np.zeros(16000, dtype=np.float32))
        self.assertFalse(out['speech'])
        self.assertEqual(out['frames'], 0)
        self.assertLess(out['max_p'], 0.5)

    def test_real_speech_frames_are_accepted(self):
        gate = SpeechGate(fake_model([0.97, 0.99, 0.98]))
        out = gate.check(np.zeros(16000, dtype=np.float32))
        self.assertTrue(out['speech'])
        self.assertEqual(out['frames'], 32)               # 16000 samples pad to 32 x 512
        self.assertAlmostEqual(out['speech_s'], 32 * 0.032, places=3)

    def test_a_single_stray_frame_is_not_enough_speech(self):
        # 3 frames x 32 ms = 96 ms is under the 100 ms minimum; the v1 echo had 7 frames.
        gate = SpeechGate(fake_model([0.9, 0.9, 0.9] + [0.0] * 40))
        out = gate.check(np.zeros(WINDOW * 43, dtype=np.float32))
        self.assertEqual(out['frames'], 3)
        self.assertFalse(out['speech'])

    def test_odd_lengths_are_padded_and_the_callers_audio_is_untouched(self):
        audio = np.arange(1000, dtype=np.float32)
        before = audio.copy()
        SpeechGate(fake_model([0.0])).check(audio)
        np.testing.assert_array_equal(audio, before)

    def test_empty_audio_is_not_speech(self):
        out = SpeechGate(fake_model([1.0])).check(np.zeros(0, dtype=np.float32))
        self.assertFalse(out['speech'])

    def test_threshold_is_configurable(self):
        pattern = [0.6] * 10
        audio = np.zeros(WINDOW * 10, dtype=np.float32)
        self.assertTrue(SpeechGate(fake_model(pattern), threshold=0.5).check(audio)['speech'])
        self.assertFalse(SpeechGate(fake_model(pattern), threshold=0.7).check(audio)['speech'])


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.saved = os.environ.get('AIDEN_VAD_GATE')

    def tearDown(self):
        os.environ.pop('AIDEN_VAD_GATE', None)
        if self.saved is not None:
            os.environ['AIDEN_VAD_GATE'] = self.saved

    def test_switch_off(self):
        os.environ['AIDEN_VAD_GATE'] = '0'
        gate, status = speech_gate.load()
        self.assertIsNone(gate)
        self.assertIn('off', status)

    def test_a_missing_model_never_raises(self):
        os.environ['AIDEN_VAD_GATE'] = '1'
        gate, status = speech_gate.load()          # faster_whisper is not installed here
        if gate is None:
            self.assertIn('unavailable', status)
        else:
            self.assertEqual(status, 'silero')


if __name__ == '__main__':
    unittest.main()
