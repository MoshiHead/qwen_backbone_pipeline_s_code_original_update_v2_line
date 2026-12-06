"""GPU resource monitoring for the Aiden duplex server.

Each process (the thinker server and the two voice workers) owns one monitor. They all
write into one folder per server run:

  <AIDEN_GPU_LOG_DIR>/<run>/                 (default <repo>/logs/gpu/<YYYYmmdd_HHMMSS>/)
    thinker.log / thinker.jsonl              thinker: load, warm-up, inference, unload
    voice-tts.log / voice-tts.jsonl          Qwen3-TTS worker
    voice-input.log / voice-input.jsonl      Whisper + Mimi + speech-gate worker
    devices.log / devices.jsonl              periodic per-GPU samples (thinker process only)
    summary_<component>.json                 per-process totals (every minute and at exit)
    summary.json / summary.txt               combined ranking across processes (thinker)

What is recorded
  * phases: load / warmup / inference / unload, each with duration and, per CUDA device,
    allocated / reserved / peak / free memory before and after (torch caching allocator).
  * device level (NVML via nvidia-ml-py, else nvidia-smi): GPU utilisation %, memory
    utilisation %, used/free/total memory, temperature, power, and per-process memory, so
    memory held outside torch (faster-whisper's CTranslate2) is still attributed.
  * model footprints: parameter + buffer bytes per model, grouped by sub-module.
  * a ranking of which models, processes and operations consume the most.

Overhead
  A phase costs a few host-side allocator queries (no device synchronisation) and one
  JSON line. Device sampling runs on a daemon thread (default every 5 s). Monitoring
  never raises into the caller: every failure is swallowed, because a logging problem
  must never drop a turn. CPU-only machines (or no torch at all) still get phase
  timings and process RSS.

Environment switches (all optional)
  AIDEN_GPU_LOG          "0" disables GPU logging entirely
  AIDEN_GPU_LOG_DIR      base directory (default <repo>/logs/gpu)
  AIDEN_GPU_SAMPLE_S     device sampling interval in seconds (default 5, 0 = off)
  AIDEN_GPU_LOG_ALL_OPS  "1" also writes high-frequency ops (decide/onset/partial)
                         to the readable .log (they are always in the .jsonl)
  AIDEN_GPU_RUN          run folder name; set by the thinker so its workers join it
"""
from __future__ import annotations

import atexit
import itertools
import json
import os
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

try:
    import torch as _torch
except Exception:                     # CPU-only tooling and tests
    _torch = None

MB = 1024 * 1024
QUIET_OPS = frozenset({'decide', 'onset', 'partial'})
SUMMARY_EVERY_S = 60.0
_TOP_GROUPS = 12


def _truthy(name, default='1'):
    return os.environ.get(name, default).strip().lower() not in ('0', 'false', 'no', 'off')


def default_dir():
    configured = os.environ.get('AIDEN_GPU_LOG_DIR', '').strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parent.parent.parent / 'logs' / 'gpu'


def _mb(n):
    return None if n is None else round(n / MB, 1)


def _now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _f(v, spec='.0f', none='n/a'):
    return none if v is None else format(v, spec)


# --------------------------------------------------------------------------- torch side
def _cuda():
    if _torch is None:
        return None
    try:
        return _torch.cuda if _torch.cuda.is_available() else None
    except Exception:
        return None


def torch_snapshot(probe=False):
    """Caching-allocator state of every CUDA device this process uses.

    Never creates a CUDA context on a device by itself (that costs 300-500 MB there):
    devices this process has not touched are skipped. probe=True initialises CUDA on the
    current device first, to measure loaders that bypass the torch allocator.
    """
    cuda = _cuda()
    if cuda is None:
        return []
    try:
        if not cuda.is_initialized():
            if not probe:
                return []
            cuda.init()
        current = cuda.current_device()
        out = []
        for i in range(cuda.device_count()):
            s = cuda.memory_stats(i)
            reserved = s.get('reserved_bytes.all.current', 0)
            if i != current and not reserved and not s.get('reserved_bytes.all.peak', 0):
                continue
            d = {'device': f'cuda:{i}',
                 'allocated_mb': _mb(s.get('allocated_bytes.all.current', 0)),
                 'reserved_mb': _mb(reserved),
                 'peak_allocated_mb': _mb(s.get('allocated_bytes.all.peak', 0)),
                 'peak_reserved_mb': _mb(s.get('reserved_bytes.all.peak', 0))}
            try:
                free, total = cuda.mem_get_info(i)
                d.update(free_mb=_mb(free), total_mb=_mb(total), used_mb=_mb(total - free))
            except Exception:
                pass
            out.append(d)
        return out
    except Exception:
        return []


def _reset_peaks(devs):
    cuda = _cuda()
    for d in devs:
        try:
            cuda.reset_peak_memory_stats(int(d['device'].split(':')[1]))
        except Exception:
            pass


def _group(name):
    """Sub-module bucket for a parameter name ('layers.mlp', 'talker.layers', 'LoRA')."""
    if 'lora_' in name:
        return 'LoRA adapters'
    parts = [p for p in name.split('.')[:-1] if p not in ('model', 'base_model') and not p.isdigit()]
    return '.'.join(parts[:2]) or name


def footprint(obj):
    """Bytes per device held by tensors reachable from obj, and the largest sub-modules.

    obj may be a tensor, an nn.Module, a list/tuple/dict of them, or a wrapper object
    whose attributes hold them (Qwen3TTSModel, for instance). Shared storage is counted
    once (tied embeddings).
    """
    by_dev, groups, seen = {}, {}, set()
    if _torch is None:
        return {}, []

    def add(t, group):
        try:
            n = t.numel() * t.element_size()
            key = (str(t.device), t.data_ptr())
        except Exception:
            return
        if not n or key in seen:
            return
        seen.add(key)
        by_dev[key[0]] = by_dev.get(key[0], 0) + n
        if group:
            groups[group] = groups.get(group, 0) + n

    def walk(o, depth):
        if isinstance(o, _torch.Tensor):
            add(o, None)
        elif isinstance(o, _torch.nn.Module):
            for name, t in itertools.chain(o.named_parameters(), o.named_buffers()):
                add(t, _group(name))
        elif isinstance(o, (list, tuple)):
            for x in o:
                walk(x, depth)
        elif depth < 2 and isinstance(o, dict):
            for x in o.values():
                walk(x, depth + 1)
        elif depth < 2 and hasattr(o, '__dict__') and not isinstance(o, type):
            for x in list(vars(o).values()):
                walk(x, depth + 1)

    try:
        walk(obj, 0)
    except Exception:
        pass
    top = sorted(groups.items(), key=lambda kv: -kv[1])
    rows = [{'group': g, 'mb': _mb(b)} for g, b in top[:_TOP_GROUPS]]
    rest = sum(b for _g, b in top[_TOP_GROUPS:])
    if rest:
        rows.append({'group': f'other ({len(top) - _TOP_GROUPS})', 'mb': _mb(rest)})
    return {d: _mb(b) for d, b in by_dev.items()}, rows


_PSUTIL = None


def rss_mb():
    """Resident set size of this process in MB (psutil, else /proc), or None."""
    global _PSUTIL
    try:
        if _PSUTIL is None:
            import psutil
            _PSUTIL = psutil.Process()
        return _mb(_PSUTIL.memory_info().rss)
    except Exception:
        _PSUTIL = False if _PSUTIL is None else _PSUTIL
    try:
        with open('/proc/self/statm') as f:
            return _mb(int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE'))
    except Exception:
        return None


# --------------------------------------------------------------------------- device side
class DeviceReader:
    """Device-level readings: pynvml (nvidia-ml-py) if importable, else nvidia-smi.

    NVML indices are physical GPUs; torch's cuda:N follows CUDA_VISIBLE_DEVICES. Inside
    some containers NVML cannot see process ids, so per-process rows may be missing.
    """

    SMI_GPU = ('index,uuid,name,utilization.gpu,utilization.memory,memory.total,'
               'memory.used,memory.free,temperature.gpu,power.draw')

    def __init__(self):
        self.kind, self.nv, self.handles = None, None, []
        self.lock = threading.Lock()
        self.last_ts = {}
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
            self.nv, self.kind = nv, 'nvml'
        except Exception:
            if shutil.which('nvidia-smi'):
                self.kind = 'nvidia-smi'

    @property
    def cheap(self):
        return self.kind == 'nvml'

    def devices(self):
        try:
            with self.lock:
                return self._nvml_devices() if self.kind == 'nvml' else self._smi_devices()
        except Exception:
            return []

    def processes(self):
        try:
            with self.lock:
                return self._nvml_procs() if self.kind == 'nvml' else self._smi_procs()
        except Exception:
            return []

    # ---- NVML
    def _nvml_devices(self):
        nv, out = self.nv, []
        for i, h in enumerate(self.handles):
            def get(fn, *a):
                try:
                    return fn(h, *a)
                except Exception:
                    return None
            name = get(nv.nvmlDeviceGetName)
            uuid = get(nv.nvmlDeviceGetUUID)
            mem = get(nv.nvmlDeviceGetMemoryInfo)
            util = get(nv.nvmlDeviceGetUtilizationRates)
            power = get(nv.nvmlDeviceGetPowerUsage)
            out.append({'gpu': i,
                        'name': name.decode() if isinstance(name, bytes) else name,
                        'uuid': uuid.decode() if isinstance(uuid, bytes) else uuid,
                        'util_pct': getattr(util, 'gpu', None),
                        'mem_util_pct': getattr(util, 'memory', None),
                        'total_mb': _mb(getattr(mem, 'total', None)),
                        'used_mb': _mb(getattr(mem, 'used', None)),
                        'free_mb': _mb(getattr(mem, 'free', None)),
                        'temp_c': get(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU),
                        'power_w': round(power / 1000, 1) if power is not None else None})
        return out

    def _nvml_procs(self):
        nv, out = self.nv, []
        for i, h in enumerate(self.handles):
            util = {}
            try:
                for s in nv.nvmlDeviceGetProcessUtilization(h, self.last_ts.get(i, 0)):
                    util[s.pid] = (s.smUtil, s.memUtil)
                    self.last_ts[i] = max(self.last_ts.get(i, 0), s.timeStamp)
            except Exception:
                pass
            try:
                procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
            except Exception:
                procs = []
            for p in procs:
                sm, mu = util.get(p.pid, (None, None))
                out.append({'gpu': i, 'pid': p.pid, 'used_mb': _mb(p.usedGpuMemory),
                            'sm_util_pct': sm, 'mem_util_pct': mu})
        return out

    # ---- nvidia-smi fallback
    def _smi(self, query, kind):
        r = subprocess.run(['nvidia-smi', f'--query-{kind}={query}', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5)
        return [[c.strip() for c in line.split(',')] for line in r.stdout.splitlines() if line.strip()]

    def _smi_devices(self):
        out = []
        for row in self._smi(self.SMI_GPU, 'gpu'):
            if len(row) < 10:
                continue
            idx, uuid, name, util, mutil, total, used, free, temp, power = row[:10]
            out.append({'gpu': int(idx), 'name': name, 'uuid': uuid,
                        'util_pct': _num(util), 'mem_util_pct': _num(mutil),
                        'total_mb': _num(total), 'used_mb': _num(used), 'free_mb': _num(free),
                        'temp_c': _num(temp), 'power_w': _num(power)})
        return out

    def _smi_procs(self):
        index = {d['uuid']: d['gpu'] for d in self._smi_devices()}
        out = []
        for row in self._smi('pid,gpu_uuid,used_memory', 'compute-apps'):
            if len(row) >= 3 and row[0].isdigit():
                out.append({'gpu': index.get(row[1]), 'pid': int(row[0]), 'used_mb': _num(row[2]),
                            'sm_util_pct': None, 'mem_util_pct': None})
        return out


# --------------------------------------------------------------------------- monitor
class NullMonitor:
    """Stand-in when monitoring is off or was never initialised in this process."""
    enabled = False

    @contextmanager
    def phase(self, kind, name, op=None, probe=False, **extra):
        yield {}

    def begin(self, *a, **k):
        return None

    def end(self, handle, **extra):
        pass

    def register_modules(self, *a, **k):
        pass

    def register_pid(self, *a, **k):
        pass

    def on_exit(self, fn):
        pass

    def close(self):
        pass


class _Handle:
    __slots__ = ('seq', 'kind', 'name', 'op', 'extra', 't', 'before', 'dev_before', 'rss_before')


class GpuMonitor:
    enabled = True

    def __init__(self, component, directory=None, run=None, sample_devices=False, interval=None):
        self.component, self.pid = component, os.getpid()
        self.run = run or os.environ.get('AIDEN_GPU_RUN') or datetime.now().strftime('%Y%m%d_%H%M%S')
        os.environ['AIDEN_GPU_RUN'] = self.run        # worker subprocesses join this run
        self.dir = (Path(directory) if directory else default_dir()) / self.run
        self.lock = threading.Lock()
        self.t0 = time.monotonic()
        self.seq = 0
        self.open = {}               # seq -> {'name':..., 'kind':..., 'overlap': bool}
        self.lifetime = {}           # device -> peak MB (allocated / reserved)
        self.phase_rows = []         # load / warmup / unload outcomes
        self.ops = {}                # inference stats per op
        self.models = {}             # name -> footprint
        self.pids = {self.pid: component}
        self.gpu_stats, self.proc_stats = {}, {}
        self.exit_hooks = []
        self.closed = False
        self.inventory_done = False
        self.reader = DeviceReader()
        self.quiet = set() if _truthy('AIDEN_GPU_LOG_ALL_OPS', '0') else set(QUIET_OPS)
        if interval is None:
            interval = _num(os.environ.get('AIDEN_GPU_SAMPLE_S', '5')) or 0.0
        self.interval = interval
        self.sample_devices = bool(sample_devices and self.reader.kind and interval > 0)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.text = open(self.dir / f'{component}.log', 'a', encoding='utf-8', buffering=1)
        self.json = open(self.dir / f'{component}.jsonl', 'a', encoding='utf-8', buffering=1)
        self.dev_text = self.dev_json = None
        if self.sample_devices:
            self.dev_text = open(self.dir / 'devices.log', 'a', encoding='utf-8', buffering=1)
            self.dev_json = open(self.dir / 'devices.jsonl', 'a', encoding='utf-8', buffering=1)
        self._header()
        self.stop = threading.Event()
        threading.Thread(target=self._loop, name='gpu-monitor', daemon=True).start()
        atexit.register(self.close)

    # ------------------------------------------------------------------ output
    def _event(self, event, **fields):
        return {'ts': _now(), 't': round(time.monotonic() - self.t0, 3), 'run': self.run,
                'component': self.component, 'pid': self.pid, 'event': event, **fields}

    def _write(self, record, lines=(), json_file=None, text_file=None):
        try:
            with self.lock:
                (json_file or self.json).write(json.dumps(record, default=str) + '\n')
                tf = text_file or self.text
                for line in lines:
                    tf.write(line + '\n')
        except Exception:
            pass

    def _ts(self):
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]

    def _header(self):
        cuda = _cuda()
        rec = self._event('start', torch=getattr(_torch, '__version__', None),
                          cuda_available=cuda is not None,
                          cuda_device_count=cuda.device_count() if cuda else 0,
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                          device_backend=self.reader.kind, sampling_s=self.interval if self.sample_devices else None,
                          nvml_devices=self.reader.devices() if self.reader.kind else [])
        lines = [f'{self._ts()}  START     {self.component} pid={self.pid} run={self.run}',
                 f'    torch {rec["torch"] or "not installed"}, CUDA '
                 f'{"available, " + str(rec["cuda_device_count"]) + " device(s)" if cuda else "unavailable (CPU-only: timings and RSS only)"}'
                 f', device backend: {self.reader.kind or "none"}'
                 f', CUDA_VISIBLE_DEVICES={rec["cuda_visible_devices"]}']
        for d in rec['nvml_devices']:
            lines.append(f'    gpu{d["gpu"]}: {d["name"]}, {_f(d["used_mb"])}/{_f(d["total_mb"])} MB used')
        self._write(rec, lines)

    def _inventory(self):
        """Torch device names once CUDA is initialised (querying earlier would initialise it)."""
        cuda = _cuda()
        if self.inventory_done or cuda is None:
            return
        try:
            if not cuda.is_initialized():
                return
            self.inventory_done = True
            devs = []
            for i in range(cuda.device_count()):
                p = cuda.get_device_properties(i)
                devs.append({'device': f'cuda:{i}', 'name': p.name, 'total_mb': _mb(p.total_memory)})
            self._write(self._event('cuda_devices', devices=devs),
                        [f'{self._ts()}  DEVICES   ' + '; '.join(f'{d["device"]} {d["name"]} '
                                                                  f'{d["total_mb"]:.0f} MB' for d in devs)])
        except Exception:
            pass

    # ------------------------------------------------------------------ phases
    @contextmanager
    def phase(self, kind, name, op=None, probe=False, **extra):
        """Measure a block: kind is load | warmup | inference | unload.

        Yields a dict; anything put into it is logged with the phase (token counts...).
        """
        handle = self.begin(kind, name, op=op, probe=probe, **extra)
        info = {}
        try:
            yield info
        finally:
            self.end(handle, **info)

    def begin(self, kind, name, op=None, probe=False, **extra):
        try:
            h = _Handle()
            h.kind, h.name, h.op, h.extra = kind, name, op, extra
            h.before = torch_snapshot(probe=probe)
            # Device-level "before" readings only for rare phases: nvidia-smi costs ~50 ms.
            h.dev_before = self.reader.devices() if kind != 'inference' else None
            h.rss_before = rss_mb() if kind != 'inference' else None
            with self.lock:
                self.seq += 1
                h.seq = self.seq
                if not self.open:
                    self._fold(h.before)
                    _reset_peaks(h.before)
                    overlap = False
                else:
                    # Peaks are per process, so overlapping phases share one.
                    for o in self.open.values():
                        o['overlap'] = True
                    overlap = True
                self.open[h.seq] = {'kind': kind, 'name': name, 'overlap': overlap}
            h.t = time.perf_counter()
            return h
        except Exception:
            return None

    def end(self, handle, **extra):
        if handle is None:
            return
        try:
            h = handle
            ms = round((time.perf_counter() - h.t) * 1000, 1)
            after = torch_snapshot()
            with self.lock:
                state = self.open.pop(h.seq, {'overlap': False})
                self._fold(after)
            dev_after = None
            if h.kind != 'inference' or self.reader.cheap:
                dev_after = self.reader.devices()
            extra = {**h.extra, **extra}
            devices = self._device_rows(h.before, after)
            gpu = self._gpu_rows(h.dev_before, dev_after)
            rec = self._event('phase', phase=h.kind, name=h.name, op=h.op, ms=ms,
                              overlap=state['overlap'], devices=devices, gpus=gpu,
                              rss_mb=rss_mb() if h.kind != 'inference' else None,
                              rss_before_mb=h.rss_before, **({'info': extra} if extra else {}))
            self._account(rec)
            self._inventory()
            if h.kind == 'inference' and (h.op in self.quiet or h.name in self.quiet):
                lines = []
            else:
                lines = self._phase_lines(rec)
            self._write(rec, lines)
        except Exception:
            pass

    def _fold(self, snap):
        for d in snap:
            p = self.lifetime.setdefault(d['device'], {'peak_allocated_mb': 0.0, 'peak_reserved_mb': 0.0,
                                                        'total_mb': d.get('total_mb')})
            p['peak_allocated_mb'] = max(p['peak_allocated_mb'], d.get('peak_allocated_mb') or 0)
            p['peak_reserved_mb'] = max(p['peak_reserved_mb'], d.get('peak_reserved_mb') or 0)

    @staticmethod
    def _device_rows(before, after):
        prev = {d['device']: d for d in before}
        rows = []
        for d in after:
            b = prev.get(d['device'], {})
            a0, r0 = b.get('allocated_mb', 0.0), b.get('reserved_mb', 0.0)
            rows.append({'device': d['device'],
                         'allocated_before_mb': a0, 'allocated_mb': d['allocated_mb'],
                         'allocated_delta_mb': round(d['allocated_mb'] - a0, 1),
                         'reserved_before_mb': r0, 'reserved_mb': d['reserved_mb'],
                         'reserved_delta_mb': round(d['reserved_mb'] - r0, 1),
                         'peak_allocated_mb': d['peak_allocated_mb'],
                         'peak_over_start_mb': round(d['peak_allocated_mb'] - a0, 1),
                         'free_mb': d.get('free_mb'), 'total_mb': d.get('total_mb'),
                         'device_used_mb': d.get('used_mb')})
        return rows

    @staticmethod
    def _gpu_rows(before, after):
        if not after:
            return []
        prev = {d['gpu']: d for d in before or []}
        rows = []
        for d in after:
            b = prev.get(d['gpu'])
            delta = (round(d['used_mb'] - b['used_mb'], 1)
                     if b and b.get('used_mb') is not None and d.get('used_mb') is not None else None)
            rows.append({'gpu': d['gpu'], 'name': d.get('name'), 'util_pct': d.get('util_pct'),
                         'mem_util_pct': d.get('mem_util_pct'), 'used_mb': d.get('used_mb'),
                         'used_delta_mb': delta, 'free_mb': d.get('free_mb'), 'total_mb': d.get('total_mb')})
        return rows

    def _account(self, rec):
        alloc = sum(d['allocated_delta_mb'] for d in rec['devices'])
        res = sum(d['reserved_delta_mb'] for d in rec['devices'])
        peak = sum(d['peak_allocated_mb'] for d in rec['devices'])
        over = sum(d['peak_over_start_mb'] for d in rec['devices'])
        used = [g['used_delta_mb'] for g in rec['gpus'] if g.get('used_delta_mb') is not None]
        util = [g['util_pct'] for g in rec['gpus'] if g.get('util_pct') is not None]
        with self.lock:
            if rec['phase'] != 'inference':
                self.phase_rows.append({'phase': rec['phase'], 'name': rec['name'], 'ms': rec['ms'],
                                        'allocated_delta_mb': round(alloc, 1),
                                        'reserved_delta_mb': round(res, 1),
                                        'device_used_delta_mb': round(sum(used), 1) if used else None,
                                        'peak_allocated_mb': round(peak, 1),
                                        'gpus_touched': [d['device'] for d in rec['devices']]})
                return
            key = rec['op'] or rec['name']
            s = self.ops.setdefault(key, {'name': rec['name'], 'count': 0, 'total_ms': 0.0, 'max_ms': 0.0,
                                          'max_peak_allocated_mb': 0.0, 'max_peak_over_start_mb': 0.0,
                                          'sum_peak_over_start_mb': 0.0, 'overlapped': 0,
                                          'util_samples': 0, 'util_sum': 0.0, 'util_max': None})
            s['count'] += 1
            s['total_ms'] += rec['ms']
            s['max_ms'] = max(s['max_ms'], rec['ms'])
            s['max_peak_allocated_mb'] = max(s['max_peak_allocated_mb'], peak)
            s['max_peak_over_start_mb'] = max(s['max_peak_over_start_mb'], over)
            s['sum_peak_over_start_mb'] += over
            s['overlapped'] += bool(rec['overlap'])
            if util:
                u = max(util)
                s['util_samples'] += 1
                s['util_sum'] += u
                s['util_max'] = u if s['util_max'] is None else max(s['util_max'], u)

    def _phase_lines(self, rec):
        tag = {'load': 'LOAD', 'warmup': 'WARMUP', 'inference': 'INFER', 'unload': 'UNLOAD'}.get(
            rec['phase'], rec['phase'].upper())
        title = rec['name'] + (f' [{rec["op"]}]' if rec['op'] and rec['op'] != rec['name'] else '')
        head = f'{self._ts()}  {tag:<9} {title}  {rec["ms"]:.0f} ms' + ('  (overlapped)' if rec['overlap'] else '')
        info = rec.get('info')
        if info:
            head += '  ' + ' '.join(f'{k}={v}' for k, v in info.items() if not isinstance(v, (dict, list)))
        if rec['phase'] == 'inference':
            parts = [f'{d["device"]} alloc {d["allocated_mb"]:.0f} MB, peak {d["peak_allocated_mb"]:.0f} '
                     f'(+{d["peak_over_start_mb"]:.0f}), reserved {d["reserved_mb"]:.0f}' for d in rec['devices']]
            parts += [f'gpu{g["gpu"]} util {_f(g["util_pct"])}%' for g in rec['gpus']]
            return [head + (' | ' + ' | '.join(parts) if parts else '')]
        lines = [head]
        for d in rec['devices']:
            lines.append(f'    {d["device"]}: allocated {d["allocated_before_mb"]:.0f} -> {d["allocated_mb"]:.0f} MB '
                         f'({d["allocated_delta_mb"]:+.0f}), reserved {d["reserved_before_mb"]:.0f} -> '
                         f'{d["reserved_mb"]:.0f} MB ({d["reserved_delta_mb"]:+.0f}), peak '
                         f'{d["peak_allocated_mb"]:.0f} MB, free {_f(d["free_mb"])}/{_f(d["total_mb"])} MB')
        for g in rec['gpus']:
            lines.append(f'    gpu{g["gpu"]} {g["name"]}: used {_f(g["used_mb"])} MB '
                         f'({_f(g["used_delta_mb"], "+.0f")}), util {_f(g["util_pct"])}%, '
                         f'mem-util {_f(g["mem_util_pct"])}%')
        if not rec['devices'] and not rec['gpus']:
            lines.append('    no CUDA device in use (CPU)')
        if rec.get('rss_mb') is not None:
            lines.append(f'    process RSS {_f(rec["rss_before_mb"])} -> {rec["rss_mb"]:.0f} MB')
        return lines

    # ------------------------------------------------------------------ models
    def register_modules(self, stage, mapping):
        """Log the VRAM footprint (parameters + buffers) of each named model/component."""
        try:
            rows, lines = [], [f'{self._ts()}  MODELS    {stage}']
            for name, obj in mapping.items():
                by_dev, groups = footprint(obj)
                total = round(sum(v for d, v in by_dev.items() if d.startswith('cuda')), 1)
                cpu = round(sum(v for d, v in by_dev.items() if not d.startswith('cuda')), 1)
                row = {'name': name, 'vram_mb': total, 'cpu_mb': cpu, 'by_device': by_dev, 'groups': groups}
                rows.append(row)
                with self.lock:
                    self.models[name] = {**row, 'stage': stage}
                lines.append(f'    {name}: {total:.0f} MB VRAM'
                             + (f' ({", ".join(f"{d} {v:.0f}" for d, v in by_dev.items())})' if by_dev else '')
                             + (f', {cpu:.0f} MB on CPU' if cpu else ''))
                for g in groups[:6]:
                    lines.append(f'        {g["group"]:<34} {g["mb"]:>9.1f} MB')
            self._write(self._event('models', stage=stage, models=rows), lines)
        except Exception:
            pass

    def register_pid(self, pid, component):
        with self.lock:
            self.pids[pid] = component
        self._write(self._event('register_pid', child_pid=pid, child=component))

    def on_exit(self, fn):
        """Run fn (typically an unload phase) when the monitor closes."""
        self.exit_hooks.append(fn)

    # ------------------------------------------------------------------ sampling
    def _loop(self):
        tick = self.interval if self.sample_devices else SUMMARY_EVERY_S
        last = time.monotonic()
        while not self.stop.wait(tick):
            if self.sample_devices:
                self.sample()
            if time.monotonic() - last >= SUMMARY_EVERY_S:
                last = time.monotonic()
                self.write_summary()

    def sample(self):
        try:
            devs, procs = self.reader.devices(), self.reader.processes()
            if not devs:
                return
            with self.lock:
                active = sorted({f'{o["kind"]}:{o["name"]}' for o in self.open.values()})
                labels = dict(self.pids)
            for p in procs:
                p['component'] = labels.get(p['pid'], f'pid {p["pid"]}')
            self._account_sample(devs, procs)
            lines = []
            for d in devs:
                mine = [p for p in procs if p['gpu'] == d['gpu']]
                lines.append(f'{self._ts()}  gpu{d["gpu"]} {d["name"]}: util {_f(d["util_pct"])}%, '
                             f'mem-util {_f(d["mem_util_pct"])}%, used {_f(d["used_mb"])}/{_f(d["total_mb"])} MB, '
                             f'{_f(d["temp_c"])}C, {_f(d["power_w"], ".0f")} W'
                             + (' | ' + ', '.join(f'{p["component"]} {_f(p["used_mb"])} MB'
                                                  + (f' sm {p["sm_util_pct"]}%' if p['sm_util_pct'] is not None else '')
                                                  for p in mine) if mine else '')
                             + (f' | thinker active: {", ".join(active)}' if active else ''))
            self._write(self._event('sample', gpus=devs, processes=procs, thinker_active=active), lines,
                        json_file=self.dev_json, text_file=self.dev_text)
        except Exception:
            pass

    def _account_sample(self, devs, procs):
        with self.lock:
            for d in devs:
                s = self.gpu_stats.setdefault(d['gpu'], {'name': d['name'], 'total_mb': d['total_mb'], 'samples': 0,
                                                         'util_sum': 0.0, 'util_max': 0.0, 'mem_util_sum': 0.0,
                                                         'mem_util_max': 0.0, 'used_max_mb': 0.0,
                                                         'power_max_w': None, 'temp_max_c': None, 'busy_samples': 0})
                s['samples'] += 1
                u, mu = d.get('util_pct') or 0, d.get('mem_util_pct') or 0
                s['util_sum'] += u
                s['util_max'] = max(s['util_max'], u)
                s['mem_util_sum'] += mu
                s['mem_util_max'] = max(s['mem_util_max'], mu)
                s['busy_samples'] += u > 0
                s['used_max_mb'] = max(s['used_max_mb'], d.get('used_mb') or 0)
                for k, v in (('power_max_w', d.get('power_w')), ('temp_max_c', d.get('temp_c'))):
                    if v is not None:
                        s[k] = v if s[k] is None else max(s[k], v)
            for p in procs:
                s = self.proc_stats.setdefault(p['component'], {'gpus': [], 'max_used_mb': 0.0, 'samples': 0,
                                                                'sm_util_sum': 0.0, 'sm_util_max': None,
                                                                'sm_samples': 0})
                if p['gpu'] not in s['gpus']:
                    s['gpus'].append(p['gpu'])
                s['samples'] += 1
                s['max_used_mb'] = max(s['max_used_mb'], p.get('used_mb') or 0)
                if p.get('sm_util_pct') is not None:
                    s['sm_samples'] += 1
                    s['sm_util_sum'] += p['sm_util_pct']
                    s['sm_util_max'] = max(s['sm_util_max'] or 0, p['sm_util_pct'])

    # ------------------------------------------------------------------ summaries
    def summary(self):
        with self.lock:
            ops = {k: {**{x: v[x] for x in ('name', 'count', 'max_ms', 'max_peak_allocated_mb',
                                             'max_peak_over_start_mb', 'overlapped', 'util_max')},
                       'total_ms': round(v['total_ms'], 1),
                       'mean_ms': round(v['total_ms'] / v['count'], 1),
                       'mean_peak_over_start_mb': round(v['sum_peak_over_start_mb'] / v['count'], 1),
                       'mean_util_pct': round(v['util_sum'] / v['util_samples'], 1) if v['util_samples'] else None}
                   for k, v in self.ops.items()}
            gpus = {str(k): {**{x: v[x] for x in ('name', 'total_mb', 'samples', 'util_max', 'mem_util_max',
                                                    'used_max_mb', 'power_max_w', 'temp_max_c')},
                             'util_mean_pct': round(v['util_sum'] / v['samples'], 1),
                             'mem_util_mean_pct': round(v['mem_util_sum'] / v['samples'], 1),
                             'busy_fraction': round(v['busy_samples'] / v['samples'], 3)}
                    for k, v in self.gpu_stats.items()}
            procs = {k: {'gpus': v['gpus'], 'max_used_mb': v['max_used_mb'], 'samples': v['samples'],
                         'sm_util_max_pct': v['sm_util_max'],
                         'sm_util_mean_pct': round(v['sm_util_sum'] / v['sm_samples'], 1) if v['sm_samples'] else None}
                     for k, v in self.proc_stats.items()}
            return {'run': self.run, 'component': self.component, 'pid': self.pid, 'written': _now(),
                    'uptime_s': round(time.monotonic() - self.t0, 1),
                    'cuda_available': _cuda() is not None, 'device_backend': self.reader.kind,
                    'lifetime_peak': {k: dict(v) for k, v in self.lifetime.items()},
                    'current': torch_snapshot(),
                    'models': dict(self.models), 'phases': list(self.phase_rows), 'inference': ops,
                    'gpus': gpus, 'processes': procs}

    def write_summary(self):
        try:
            data = self.summary()
            tmp = self.dir / f'.summary_{self.component}.json.tmp'
            tmp.write_text(json.dumps(data, indent=2, default=str), encoding='utf-8')
            os.replace(tmp, self.dir / f'summary_{self.component}.json')
            if self.sample_devices:
                self.write_combined()
        except Exception:
            pass

    def write_combined(self):
        """Merge every process's summary in this run and rank the consumers."""
        try:
            parts = []
            for f in sorted(self.dir.glob('summary_*.json')):
                try:
                    parts.append(json.loads(f.read_text(encoding='utf-8')))
                except Exception:
                    continue
            combined = build_combined(self.run, parts)
            tmp = self.dir / '.summary.json.tmp'
            tmp.write_text(json.dumps(combined, indent=2, default=str), encoding='utf-8')
            os.replace(tmp, self.dir / 'summary.json')
            (self.dir / 'summary.txt').write_text(render_combined(combined), encoding='utf-8')
        except Exception:
            pass

    def close(self):
        if self.closed:
            return
        self.closed = True
        for fn in self.exit_hooks:
            try:
                fn()
            except Exception:
                pass
        self.stop.set()
        if self.sample_devices:
            self.sample()
        self._write(self._event('stop', lifetime_peak=self.lifetime),
                    [f'{self._ts()}  STOP      lifetime peak: ' + (', '.join(
                        f'{d} allocated {v["peak_allocated_mb"]:.0f} MB / reserved {v["peak_reserved_mb"]:.0f} MB'
                        for d, v in self.lifetime.items()) or 'no CUDA memory used')])
        self.write_summary()
        with self.lock:
            for f in (self.text, self.json, self.dev_text, self.dev_json):
                try:
                    if f:
                        f.close()
                except Exception:
                    pass


def build_combined(run, parts):
    """Rankings across all processes of one run (pure function: testable without a GPU)."""
    models, phases, ops, comps = [], [], [], []
    gpus, procs = {}, {}
    for s in parts:
        c = s.get('component')
        for m in s.get('models', {}).values():
            models.append({'component': c, 'name': m['name'], 'vram_mb': m['vram_mb'], 'stage': m.get('stage')})
        for p in s.get('phases', []):
            phases.append({'component': c, **p})
        for k, o in s.get('inference', {}).items():
            ops.append({'component': c, 'op': k, **o})
        peak = s.get('lifetime_peak', {})
        comps.append({'component': c, 'pid': s.get('pid'),
                      'peak_allocated_mb': round(sum(v['peak_allocated_mb'] for v in peak.values()), 1),
                      'peak_reserved_mb': round(sum(v['peak_reserved_mb'] for v in peak.values()), 1),
                      'devices': sorted(peak)})
        gpus.update(s.get('gpus') or {})
        procs.update(s.get('processes') or {})
    known = {c['component'] for c in comps}
    for name, p in procs.items():         # seen by NVML only (no summary file, other users)
        if name not in known:
            comps.append({'component': name, 'pid': None, 'peak_allocated_mb': 0.0,
                          'peak_reserved_mb': 0.0, 'devices': [f'gpu{g}' for g in p.get('gpus', [])]})
    for c in comps:                       # NVML sees memory outside torch too (CTranslate2, context)
        c['nvml_peak_used_mb'] = (procs.get(c['component']) or {}).get('max_used_mb')
        c['rank_mb'] = max(c['peak_reserved_mb'], c['nvml_peak_used_mb'] or 0)
    loads = [p for p in phases if p['phase'] == 'load']
    for p in loads:
        p['footprint_mb'] = max(p['reserved_delta_mb'], p.get('device_used_delta_mb') or 0)
    return {
        'run': run, 'written': _now(),
        'gpus_in_use': sorted({d for c in comps for d in c['devices'] if d.startswith('cuda')}),
        'gpus': gpus,
        'components_by_vram': sorted(comps, key=lambda c: -c['rank_mb']),
        'models_by_weights': sorted(models, key=lambda m: -m['vram_mb']),
        'loads_by_footprint': sorted(loads, key=lambda p: -p['footprint_mb']),
        'inference_by_peak_extra': sorted(ops, key=lambda o: -o['max_peak_over_start_mb']),
        'inference_by_gpu_time': sorted(ops, key=lambda o: -o['total_ms']),
        'phases': phases,
        'processes_nvml': procs,
    }


def render_combined(c):
    out = [f'GPU summary  run {c["run"]}  written {c["written"]}', '']
    out.append(f'CUDA devices in use by Aiden processes: {len(c["gpus_in_use"])} '
               f'({", ".join(c["gpus_in_use"]) or "none - CPU only"})')
    for k, g in sorted(c['gpus'].items()):
        out.append(f'  gpu{k} {g["name"]}: util mean {g["util_mean_pct"]}% max {g["util_max"]}%, '
                   f'mem-util mean {g["mem_util_mean_pct"]}% max {g["mem_util_max"]}%, '
                   f'used max {g["used_max_mb"]:.0f}/{_f(g["total_mb"])} MB, busy {g["busy_fraction"] * 100:.0f}% '
                   f'of {g["samples"]} samples')
    out += ['', 'Processes by VRAM (torch reserved peak; NVML process peak incl. non-torch memory)']
    for p in c['components_by_vram']:
        out.append(f'  {p["component"]:<14} reserved peak {p["peak_reserved_mb"]:>8.0f} MB  allocated peak '
                   f'{p["peak_allocated_mb"]:>8.0f} MB  nvml {_f(p["nvml_peak_used_mb"]):>6} MB  '
                   f'on {", ".join(p["devices"]) or "-"}')
    out += ['', 'Models by weight footprint (parameters + buffers on GPU)']
    for m in c['models_by_weights']:
        out.append(f'  {m["vram_mb"]:>9.0f} MB  [{m["component"]}] {m["name"]}  ({m["stage"]})')
    out += ['', 'Model loads by footprint (max of torch reserved delta, device-used delta)']
    for p in c['loads_by_footprint']:
        out.append(f'  {p["footprint_mb"]:>9.0f} MB  [{p["component"]}] {p["name"]}  {p["ms"] / 1000:.1f} s')
    out += ['', 'Inference: extra memory above the resident weights (activations, KV cache)']
    for o in c['inference_by_peak_extra']:
        out.append(f'  {o["component"]}/{o["op"]:<10} peak +{o["max_peak_over_start_mb"]:.0f} MB '
                   f'(mean +{o["mean_peak_over_start_mb"]:.0f}), {o["count"]} calls, mean {o["mean_ms"]:.0f} ms, '
                   f'max {o["max_ms"]:.0f} ms, gpu util at end mean {_f(o["mean_util_pct"])}%')
    out += ['', 'Inference by total time']
    for o in c['inference_by_gpu_time']:
        out.append(f'  {o["total_ms"] / 1000:>8.1f} s  {o["component"]}/{o["op"]}')
    unloads = [p for p in c['phases'] if p['phase'] == 'unload']
    if unloads:
        out += ['', 'Unloads']
        for p in unloads:
            out.append(f'  [{p["component"]}] {p["name"]}: reserved {p["reserved_delta_mb"]:+.0f} MB, '
                       f'device used {_f(p["device_used_delta_mb"], "+.0f")} MB, {p["ms"]:.0f} ms')
    return '\n'.join(out) + '\n'


# --------------------------------------------------------------------------- process API
_MONITOR = NullMonitor()


def init(component, **kwargs):
    """Start this process's monitor (once). Returns a NullMonitor when disabled or broken."""
    global _MONITOR
    if isinstance(_MONITOR, GpuMonitor):
        return _MONITOR
    if not _truthy('AIDEN_GPU_LOG'):
        return _MONITOR
    try:
        _MONITOR = GpuMonitor(component, **kwargs)
    except Exception as exc:                       # unwritable directory and similar
        import sys
        print(f'GPU monitor disabled: {exc!r}', file=sys.stderr, flush=True)
    return _MONITOR


def get():
    """The monitor of this process; a no-op NullMonitor unless init() was called."""
    return _MONITOR
