"""TTS model selection / fallback contracts with a fake Qwen3-TTS (no GPU, no torch)."""
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import compare_tts
import tts_engine


class FakeCancelled(Exception):
    pass


def fake_modules(models):
    """sys.modules entries for torch, qwen_tts and tts_fast. `models`: path -> behaviour dict."""
    torch = types.ModuleType('torch')
    torch.bfloat16 = 'bf16'
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    rng = {'seed': None, 'calls': 0}

    def manual_seed(v):
        rng['seed'] = v
    torch.manual_seed = manual_seed

    class FakeTTS:
        loaded = []

        def __init__(self, path):
            self.path, self.cfg, self.calls = path, models[path], []

        @classmethod
        def from_pretrained(cls, path, **kw):
            if models[path].get('load_error'):
                raise RuntimeError(models[path]['load_error'])
            cls.loaded.append(path)
            return cls(path)

        def get_supported_speakers(self):
            return self.cfg.get('speakers', ['aiden', 'ryan'])

        def generate_custom_voice(self, text, **kw):
            self.calls.append(kw)
            if 'instruct' in kw and self.cfg.get('instruct') == 'reject':
                raise ValueError('instruct not supported')
            styled = 'instruct' in kw and self.cfg.get('instruct') == 'used'
            n = len(text) if isinstance(text, list) else 1
            base = 0.5 if styled else 0.1
            # Like Qwen3-TTS: the code predictor samples. 'sampled' is reproducible only
            # under the same seed; 'unseedable' never is.
            rng['calls'] += 1
            noise = {'sampled': rng['seed'] or 0, 'unseedable': rng['calls']}.get(self.cfg.get('rng'), 0)
            rng['seed'] = None if self.cfg.get('rng') == 'sampled' else rng['seed']
            return [np.full(10, base + noise * 1e-3, np.float32)] * n, 24000

    qwen = types.ModuleType('qwen_tts')
    qwen.Qwen3TTSModel = FakeTTS
    fast = types.ModuleType('tts_fast')
    fast.Cancelled = FakeCancelled
    fast.install = lambda tts, warm, mode, is_cancelled: (warm(), {'mode': 'graph'})[1]
    return {'torch': torch, 'qwen_tts': qwen, 'tts_fast': fast}, FakeTTS


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.small = self.model_dir('qwen3-tts-0.6b')
        self.large = self.model_dir('qwen3-tts')

    def model_dir(self, name, config=True):
        p = Path(self.tmp.name) / name
        p.mkdir()
        if config:
            (p / 'config.json').write_text('{}')
        return str(p)

    def load(self, behaviour, candidates=None, **kw):
        mods, fake = fake_modules(behaviour)
        with mock.patch.dict(sys.modules, mods):
            eng = tts_engine.TTSEngine(candidates or [('small', self.small), ('large', self.large)],
                                       log=lambda m: None, **kw)
            return eng, eng.load(), fake

    def test_small_model_serves_and_instruct_effect_is_measured(self):
        eng, rep, fake = self.load({self.small: {'instruct': 'used'}, self.large: {}})
        self.assertEqual((rep['tts_model'], rep['fallback_used'], rep['tts_fast']), ('small', False, 'graph'))
        self.assertEqual(rep['instruct'], 'used')
        self.assertEqual(fake.loaded, [self.small])                  # the 1.7B is never loaded

    def test_ignored_instruct_is_reported_and_still_sent(self):
        eng, rep, _ = self.load({self.small: {'instruct': 'ignored'}, self.large: {}})
        self.assertEqual(rep['instruct'], 'ignored by model')
        self.assertEqual(eng._kwargs()['instruct'], tts_engine.INSTRUCT)

    def test_sampling_model_needs_the_seed_to_judge_the_instruction(self):
        # v2 bug: unseeded sampling made every model look like it used the instruction.
        _e, rep, _ = self.load({self.small: {'instruct': 'ignored', 'rng': 'sampled'}, self.large: {}})
        self.assertEqual(rep['instruct'], 'ignored by model')
        _e, rep, _ = self.load({self.small: {'instruct': 'used', 'rng': 'sampled'}, self.large: {}})
        self.assertEqual(rep['instruct'], 'used')

    def test_unreproducible_synthesis_is_not_misreported(self):
        eng, rep, _ = self.load({self.small: {'instruct': 'ignored', 'rng': 'unseedable'}, self.large: {}})
        self.assertTrue(rep['instruct'].startswith('sent (effect not measurable'))
        self.assertEqual(eng._kwargs()['instruct'], tts_engine.INSTRUCT)

    def test_rejected_instruct_is_dropped_not_fatal(self):
        eng, rep, _ = self.load({self.small: {'instruct': 'reject'}, self.large: {}})
        self.assertEqual(rep['tts_model'], 'small')
        self.assertTrue(rep['instruct'].startswith('unsupported'))
        self.assertNotIn('instruct', eng._kwargs())
        eng.synthesize('Hi.')                                       # serving works without it

    def test_missing_download_falls_back(self):
        missing = str(Path(self.tmp.name) / 'absent')
        eng, rep, _ = self.load({self.large: {}}, [('small', missing), ('large', self.large)])
        self.assertEqual(rep['tts_model'], 'large')
        self.assertTrue(rep['fallback_used'])
        self.assertIn('not downloaded', rep['rejected'][0]['reason'])

    def test_unknown_speaker_and_load_errors_fall_back(self):
        _e, rep, _ = self.load({self.small: {'speakers': ['vivian']}, self.large: {}})
        self.assertEqual(rep['tts_model'], 'large')
        self.assertIn('speaker', rep['rejected'][0]['reason'])
        _e, rep, _ = self.load({self.small: {'load_error': 'CUDA out of memory'}, self.large: {}})
        self.assertEqual(rep['tts_model'], 'large')
        self.assertIn('out of memory', rep['rejected'][0]['reason'])

    def test_no_candidate_raises_with_reasons(self):
        with self.assertRaises(RuntimeError) as ctx:
            self.load({self.small: {'load_error': 'boom'}, self.large: {'load_error': 'bang'}})
        self.assertIn('boom', str(ctx.exception))
        self.assertIn('bang', str(ctx.exception))

    def test_batch_kwargs_are_lists(self):
        eng, _rep, _ = self.load({self.small: {'instruct': 'used'}, self.large: {}})
        kw = eng._kwargs(3)
        self.assertEqual(kw['speaker'], ['Aiden'] * 3)
        self.assertEqual(kw['instruct'], [tts_engine.INSTRUCT] * 3)
        self.assertEqual(len(eng.synth_batch(['a', 'b', 'c'])[0]), 3)

    def test_the_token_cap_is_sized_from_the_clause(self):
        """v1 run: the five words "you need. How about you?" ran to the flat 256-token
        cap and produced 20.4 s of audio in 9.7 s, which the client saw as a 4.1 s
        playback gap. The cap now follows the text, and never clips a real clause."""
        budget = tts_engine.token_budget
        short = budget('you need. How about you?')
        self.assertLess(short, tts_engine.MAX_NEW_TOKENS)
        # 5 words is well under 20 s of speech: ~3 s of room is plenty, 21 s is not.
        self.assertLessEqual(short / tts_engine.FRAMES_PER_SECOND, 6)
        self.assertGreaterEqual(short, tts_engine.MIN_NEW_TOKENS)
        # Every real clause of the v1 run must still fit, with its measured duration.
        for text, spoken_s in (("I'm doing well,", 1.44),
                               ('My name is Aiden.', 1.76),
                               ('The sources show rates for other dates in December,', 3.12),
                               ('ranging from about 124.27 to 125.73 BDT per USD,', 8.88),
                               ('two sources. Exchange Rates UK listed it at $45,339.57 '
                                'per Bitcoin, while', 10.08)):
            with self.subTest(text=text):
                self.assertGreaterEqual(budget(text) / tts_engine.FRAMES_PER_SECOND, spoken_s)
                self.assertLessEqual(budget(text), tts_engine.MAX_NEW_TOKENS)
        self.assertEqual(budget(''), tts_engine.MIN_NEW_TOKENS)
        self.assertEqual(budget('word ' * 200), tts_engine.MAX_NEW_TOKENS)

    def test_the_batch_cap_covers_the_longest_clause(self):
        eng, _rep, _ = self.load({self.small: {'instruct': 'used'}, self.large: {}})
        short, long = 'Yes.', 'ranging from about 124.27 to 125.73 BDT per USD,'
        eng.synth_batch([short, long])
        self.assertEqual(eng.tts.calls[-1]['max_new_tokens'], tts_engine.token_budget(long))
        eng.synthesize(short)
        self.assertEqual(eng.tts.calls[-1]['max_new_tokens'], tts_engine.token_budget(short))

    def test_candidates_from_env(self):
        with mock.patch.dict(os.environ, {'AIDEN_TTS_MODEL': self.small,
                                          'AIDEN_TTS_FALLBACK_MODEL': self.large}):
            self.assertEqual([p for _l, p in tts_engine.candidates_from_env()], [self.small, self.large])
        with mock.patch.dict(os.environ, {'AIDEN_TTS_MODEL': self.large, 'AIDEN_TTS_FALLBACK_MODEL': ''}):
            self.assertEqual([p for _l, p in tts_engine.candidates_from_env()], [self.large])
        self.assertIn('0.6B', tts_engine.describe(self.small))


class CompareTests(unittest.TestCase):
    def test_wer(self):
        self.assertEqual(compare_tts.wer('It was finished in 1889.', 'it was finished in 1889'), 0.0)
        self.assertAlmostEqual(compare_tts.wer('a b c d', 'a x c'), 0.5)

    def result(self, peak, rtf, cancel, wer_mean, **kw):
        return {'speakers': ['aiden'], 'tts_fast': 'graph', 'instruct': 'used', 'batch_ok': True,
                'deterministic': True, 'wer_mean': wer_mean,
                'vram': {'process_peak_mb': peak, 'torch_peak_reserved_mb': peak},
                'speed': {'rtf_mean': rtf, 'first_audio_ms': rtf * 1000},
                'cancel': {'ms': cancel, 'all_cancelled': True}, **kw}

    def test_verdict(self):
        ref = self.result(5000, 0.9, [60, 70, 80], 0.02)
        good = self.result(2900, 0.6, [40, 50, 45], 0.03)
        self.assertTrue(all(s == 'PASS' for _n, s, _d in compare_tts.verdict(ref, good)))
        bad = self.result(4800, 1.2, [400, 50, 45], 0.10, instruct='ignored by model')
        bad['deterministic'] = False
        status = {n: s for n, s, _d in compare_tts.verdict(ref, bad)}
        self.assertEqual(status['reproducible'], 'WARN')
        self.assertEqual(status['VRAM'], 'FAIL')
        self.assertEqual(status['real time'], 'FAIL')
        self.assertEqual(status['barge-in cancel'], 'FAIL')
        self.assertEqual(status['pronunciation (WER)'], 'FAIL')
        self.assertEqual(status['style instruction'], 'WARN')
        report = {'written': 'now', 'gpu': '0', 'models': [dict(ref, label='1.7b', load_s=5,
                  phrases={n: {'ms': 1, 'audio_s': 1, 'rtf': 1} for n in compare_tts.PHRASES})],
                  'checks': [], 'verdict': 'PASS'}
        self.assertIn('1.7b', compare_tts.render(report))


if __name__ == '__main__':
    unittest.main()
