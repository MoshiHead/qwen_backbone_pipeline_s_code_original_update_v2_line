"""GPU monitor contracts without a GPU: a fake two-device CUDA backend and fake NVML."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import gpu_monitor

MB = 1024 * 1024


class FakeCuda:
    """Two devices; tests move 'allocated' to simulate loads and inference."""

    def __init__(self, devices=2, initialized=True):
        self.n = devices
        self.initialized = initialized
        self.alloc = [0] * devices
        self.reserved = [0] * devices
        self.peak = [0] * devices
        self.total = 32000 * MB

    def is_available(self):
        return True

    def is_initialized(self):
        return self.initialized

    def init(self):
        self.initialized = True

    def current_device(self):
        return 0

    def device_count(self):
        return self.n

    def set(self, i, alloc_mb, reserved_mb=None):
        self.alloc[i] = alloc_mb * MB
        self.reserved[i] = (reserved_mb if reserved_mb is not None else alloc_mb) * MB
        self.peak[i] = max(self.peak[i], self.alloc[i])

    def memory_stats(self, i):
        return {'allocated_bytes.all.current': self.alloc[i], 'allocated_bytes.all.peak': self.peak[i],
                'reserved_bytes.all.current': self.reserved[i], 'reserved_bytes.all.peak': self.reserved[i]}

    def reset_peak_memory_stats(self, i):
        self.peak[i] = self.alloc[i]

    def mem_get_info(self, i):
        return self.total - self.reserved[i] - 500 * MB, self.total

    def get_device_properties(self, i):
        return SimpleNamespace(name=f'Fake GPU {i}', total_memory=self.total)


class FakeTensor:
    def __init__(self, mb, device='cuda:0', ptr=None):
        self.bytes, self.device = int(mb * MB), device
        self.ptr = ptr if ptr is not None else id(self)

    def numel(self):
        return self.bytes // 2

    def element_size(self):
        return 2

    def data_ptr(self):
        return self.ptr


class FakeModule:
    def __init__(self, params):
        self.params = params

    def named_parameters(self):
        return iter(self.params.items())

    def named_buffers(self):
        return iter(())


def fake_torch(cuda):
    return SimpleNamespace(__version__='fake', cuda=cuda, Tensor=FakeTensor,
                           nn=SimpleNamespace(Module=FakeModule))


class FakeReader:
    kind, cheap = 'nvml', True

    def __init__(self):
        self.used = 1000.0

    def devices(self):
        return [{'gpu': 0, 'name': 'Fake GPU 0', 'uuid': 'u0', 'util_pct': 80, 'mem_util_pct': 30,
                 'total_mb': 32000.0, 'used_mb': self.used, 'free_mb': 32000.0 - self.used,
                 'temp_c': 60, 'power_w': 300.0},
                {'gpu': 1, 'name': 'Fake GPU 1', 'uuid': 'u1', 'util_pct': 0, 'mem_util_pct': 0,
                 'total_mb': 32000.0, 'used_mb': 0.0, 'free_mb': 32000.0, 'temp_c': 30, 'power_w': 20.0}]

    def processes(self):
        return [{'gpu': 0, 'pid': 4242, 'used_mb': 5000.0, 'sm_util_pct': 70, 'mem_util_pct': 20}]


class MonitorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make(self, cuda, component='thinker', reader=None, sample=False):
        patches = [mock.patch.object(gpu_monitor, '_torch', fake_torch(cuda) if cuda else None)]
        if reader:
            patches.append(mock.patch.object(gpu_monitor, 'DeviceReader', lambda: reader))
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        mon = gpu_monitor.GpuMonitor(component, directory=self.tmp.name, run='run1',
                                     sample_devices=sample, interval=3600)
        self.addCleanup(mon.close)
        return mon

    def events(self, mon, name=None):
        path = mon.dir / f'{name or mon.component}.jsonl'
        return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class GpuPathTests(MonitorTest):
    def test_load_phase_records_per_device_deltas_and_peak(self):
        cuda, reader = FakeCuda(), FakeReader()
        mon = self.make(cuda, reader=reader)
        with mon.phase('load', 'thinker: model'):
            cuda.set(0, 9000, 9500)        # transient peak
            cuda.set(0, 8000, 9500)
            cuda.set(1, 1000)
            reader.used = 11000.0
        rec = [e for e in self.events(mon) if e['event'] == 'phase'][0]
        d0, d1 = rec['devices']
        self.assertEqual((d0['device'], d0['allocated_delta_mb'], d0['peak_allocated_mb']), ('cuda:0', 8000.0, 9000.0))
        self.assertEqual(d0['reserved_delta_mb'], 9500.0)
        self.assertEqual(d1['allocated_delta_mb'], 1000.0)
        self.assertEqual(rec['gpus'][0]['used_delta_mb'], 10000.0)
        text = (mon.dir / 'thinker.log').read_text(encoding='utf-8')
        self.assertIn('LOAD', text)
        self.assertIn('cuda:1: allocated 0 -> 1000 MB', text)

    def test_untouched_devices_are_not_initialised(self):
        cuda = FakeCuda(initialized=False)
        mon = self.make(cuda)
        with mon.phase('inference', 'x', op='turn'):
            pass
        self.assertFalse(cuda.initialized)
        with mon.phase('load', 'asr', probe=True):
            pass
        self.assertTrue(cuda.initialized)

    def test_inference_peak_over_start_and_quiet_ops(self):
        cuda = FakeCuda()
        cuda.set(0, 8000)
        mon = self.make(cuda)
        with mon.phase('inference', 'thinker: reply turn', op='turn') as info:
            cuda.set(0, 8600)
            cuda.set(0, 8100)
            info['tokens'] = 42
        with mon.phase('inference', 'thinker: floor decision', op='decide'):
            cuda.set(0, 8300)
        ops = mon.summary()['inference']
        self.assertEqual(ops['turn']['max_peak_over_start_mb'], 600.0)   # peak 8600 - start 8000
        self.assertEqual(ops['decide']['count'], 1)
        text = (mon.dir / 'thinker.log').read_text(encoding='utf-8')
        self.assertIn('[turn]', text)
        self.assertIn('tokens=42', text)
        self.assertNotIn('[decide]', text)                      # high-frequency: JSONL only
        self.assertTrue(any(e.get('op') == 'decide' for e in self.events(mon)))

    def test_overlapping_phases_are_flagged(self):
        cuda = FakeCuda()
        mon = self.make(cuda)
        outer = mon.begin('inference', 'turn', op='turn')
        with mon.phase('inference', 'decide', op='decide'):
            pass
        mon.end(outer)
        recs = [e for e in self.events(mon) if e['event'] == 'phase']
        self.assertTrue(all(r['overlap'] for r in recs))

    def test_threads_do_not_corrupt_files(self):
        mon = self.make(FakeCuda())

        def work():
            for _ in range(50):
                with mon.phase('inference', 'decide', op='decide'):
                    pass
        threads = [threading.Thread(target=work) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(mon.summary()['inference']['decide']['count'], 200)
        self.assertEqual(len([e for e in self.events(mon) if e['event'] == 'phase']), 200)

    def test_model_footprint_groups_and_dedupes_tied_weights(self):
        mon = self.make(FakeCuda())
        emb = FakeTensor(100, ptr=1)
        lm = FakeModule({'base_model.model.model.embed_tokens.weight': emb,
                         'base_model.model.lm_head.weight': FakeTensor(100, ptr=1),     # tied
                         'base_model.model.model.layers.0.mlp.up.weight': FakeTensor(300),
                         'base_model.model.model.layers.0.mlp.up.lora_A.weight': FakeTensor(5)})
        wrapper = SimpleNamespace(model=lm, name='tts')                       # wrapper object
        mon.register_modules('after load', {'LM': lm, 'bias': FakeTensor(2), 'TTS wrapper': wrapper})
        models = mon.summary()['models']
        self.assertEqual(models['LM']['vram_mb'], 405.0)
        groups = {g['group']: g['mb'] for g in models['LM']['groups']}
        self.assertEqual(groups, {'layers.mlp': 300.0, 'embed_tokens': 100.0, 'LoRA adapters': 5.0})
        self.assertEqual(models['TTS wrapper']['vram_mb'], 405.0)

    def test_sampler_attributes_processes_and_combined_ranking(self):
        cuda, reader = FakeCuda(), FakeReader()
        mon = self.make(cuda, reader=reader, sample=True)
        mon.register_pid(4242, 'voice-tts')
        mon.sample()
        line = (mon.dir / 'devices.log').read_text(encoding='utf-8')
        self.assertIn('voice-tts 5000 MB sm 70%', line)
        # A worker's summary in the same run folder is merged into the ranking.
        worker = {'component': 'voice-tts', 'pid': 4242, 'lifetime_peak': {'cuda:0': {
            'peak_allocated_mb': 4000.0, 'peak_reserved_mb': 4500.0}},
            'models': {'TTS': {'name': 'TTS', 'vram_mb': 3500.0, 'stage': 'after load'}},
            'phases': [{'phase': 'load', 'name': 'tts', 'ms': 9000.0, 'allocated_delta_mb': 3500.0,
                        'reserved_delta_mb': 3600.0, 'device_used_delta_mb': 3900.0,
                        'peak_allocated_mb': 3600.0, 'gpus_touched': ['cuda:0']}],
            'inference': {'tts': {'name': 'tts', 'count': 3, 'total_ms': 4500.0, 'mean_ms': 1500.0,
                                  'max_ms': 2000.0, 'max_peak_over_start_mb': 700.0,
                                  'mean_peak_over_start_mb': 500.0, 'mean_util_pct': 90.0}},
            'gpus': {}, 'processes': {}}
        (mon.dir / 'summary_voice-tts.json').write_text(json.dumps(worker), encoding='utf-8')
        with mon.phase('load', 'thinker: model'):
            cuda.set(0, 8000)
        mon.close()
        combined = json.loads((mon.dir / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(combined['components_by_vram'][0]['component'], 'thinker')
        tts = [c for c in combined['components_by_vram'] if c['component'] == 'voice-tts'][0]
        self.assertEqual(tts['nvml_peak_used_mb'], 5000.0)            # from the device sampler
        self.assertEqual(combined['loads_by_footprint'][0]['component'], 'thinker')
        self.assertEqual(combined['inference_by_peak_extra'][0]['op'], 'tts')
        text = (mon.dir / 'summary.txt').read_text(encoding='utf-8')
        self.assertIn('gpu0 Fake GPU 0', text)
        self.assertIn('voice-tts', text)


class CpuOnlyTests(MonitorTest):
    def test_no_torch_still_logs_timings(self):
        mon = self.make(None)
        with mon.phase('load', 'cpu model'):
            pass
        with mon.phase('inference', 'turn', op='turn'):
            pass
        mon.register_modules('after load', {'m': object()})
        mon.close()
        rec = [e for e in self.events(mon) if e['event'] == 'phase'][0]
        self.assertEqual(rec['devices'], [])
        self.assertIn('CPU-only', (mon.dir / 'thinker.log').read_text(encoding='utf-8'))
        summary = json.loads((mon.dir / 'summary_thinker.json').read_text(encoding='utf-8'))
        self.assertFalse(summary['cuda_available'])

    def test_disabled_and_uninitialised_are_no_ops(self):
        self.assertIsInstance(gpu_monitor.get(), gpu_monitor.NullMonitor)
        with gpu_monitor.get().phase('inference', 'x') as info:
            info['a'] = 1
        with mock.patch.dict('os.environ', {'AIDEN_GPU_LOG': '0'}):
            self.assertFalse(gpu_monitor.init('thinker').enabled)

    def test_monitor_errors_never_reach_caller(self):
        mon = self.make(FakeCuda())
        with mock.patch.object(gpu_monitor, 'torch_snapshot', side_effect=RuntimeError('boom')):
            with mon.phase('inference', 'turn', op='turn'):
                result = 'ok'
        self.assertEqual(result, 'ok')
        with self.assertRaises(ValueError):           # the caller's own errors still propagate
            with mon.phase('inference', 'turn', op='turn'):
                raise ValueError('caller')


if __name__ == '__main__':
    unittest.main()
