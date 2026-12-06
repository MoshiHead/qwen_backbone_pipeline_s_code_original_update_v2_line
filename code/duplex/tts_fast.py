"""Fast code-predictor path for Qwen3-TTS 12 Hz (qwen-tts 0.1.1, transformers 4.57.x).

Why: every 80 ms audio frame the talker calls `code_predictor.generate()` (Hugging Face
generate) for 15 more codebook tokens. That pays HF generate's per-call setup, its
logits-processor/stopping-criteria machinery and a GPU->CPU sync (`padding_mask.all()`)
on each of the 15 steps. The GPU work itself is tiny (5 small layers), so TTS is CPU and
launch bound, which is why it ran slower than real time with a mostly idle GPU.

What this does: replaces `code_predictor.generate` on the loaded instance with

  * `eager`: the same modules called directly (no HF generate), a preallocated KV cache
    and on-device sampling (no per-step sync), or
  * `graph` (default): the whole 15-step loop, sampling included, captured once per
    (batch, sampling config) into a CUDA graph and replayed per frame.

Fidelity: the attention call is the same as the original (mask=None, causal for the
2-token prefill, GQA SDPA), the same lm_head/embedding per step, and the same
temperature -> top-k -> top-p order as HF's warpers. Sampling draws with the
exponential-race method (argmax(p / Exp(1))), which samples exactly from p and is
graph-safe; only the random stream differs from torch.multinomial.

Safety: before enabling, a greedy self-check compares the fast path with the original
`generate` on real talker states recorded during warm-up. Any mismatch, unsupported
generation-config processor or capture error falls back (graph -> eager -> original)
and is reported. AIDEN_TTS_FAST=off|eager|graph|force-eager|force-graph.
"""
from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import torch
from transformers.cache_utils import Cache


class Cancelled(Exception):
    """Raised inside generation when the server abandoned the request."""


def log(*args):
    print('[tts_fast]', *args, file=sys.stderr, flush=True)


class _StaticKV(Cache):
    """Preallocated per-layer K/V; returns views over the positions written so far.

    The model code only calls `update()`; `length` is set by the caller before each step
    (a Python int, so the slice is static and graph-safe).
    """

    def __init__(self, n_layers, max_len):
        super().__init__(layers=[])
        self.n_layers, self.max_len = n_layers, max_len
        self.k = [None] * n_layers
        self.v = [None] * n_layers
        self.length = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if self.k[layer_idx] is None:
            b, h, _, d = key_states.shape
            self.k[layer_idx] = key_states.new_zeros((b, h, self.max_len, d))
            self.v[layer_idx] = value_states.new_zeros((b, h, self.max_len, d))
        pos = cache_kwargs['cache_position']
        self.k[layer_idx].index_copy_(2, pos, key_states)
        self.v[layer_idx].index_copy_(2, pos, value_states)
        return (self.k[layer_idx][:, :, :self.length],
                self.v[layer_idx][:, :, :self.length])

    def get_seq_length(self, layer_idx=0):
        return self.length


def _pick(logits, do_sample, top_k, top_p, temperature):
    """HF order: temperature -> top-k -> top-p, then sample. All on device."""
    scores = logits.float()
    if not do_sample:
        return scores.argmax(-1)
    if temperature is not None and temperature != 1.0:
        scores = scores / temperature
    if top_k:
        k = min(int(top_k), scores.size(-1))
        kth = torch.topk(scores, k)[0][..., -1, None]
        scores = scores.masked_fill(scores < kth, float('-inf'))
    if top_p is not None and top_p < 1.0:
        s, idx = torch.sort(scores, descending=False)
        remove = s.softmax(-1).cumsum(-1) <= (1 - top_p)
        remove[..., -1:] = False
        scores = scores.masked_fill(remove.scatter(-1, idx, remove), float('-inf'))
    probs = scores.softmax(-1)
    return (probs / torch.empty_like(probs).exponential_(1)).argmax(-1)


class _Runner:
    """One batch size + sampling config: static buffers, optional CUDA graph."""

    def __init__(self, cp, batch, hidden, n_new, sampling, device, dtype, use_graph):
        self.cp, self.n_new, self.sampling = cp, n_new, sampling
        self.cache = _StaticKV(cp.config.num_hidden_layers, n_new + 1)
        self.emb = torch.zeros((batch, 2, hidden), device=device, dtype=dtype)
        self.seq = torch.zeros((batch, n_new), device=device, dtype=torch.long)
        # step 0 writes positions 0..1, step i writes position i+1
        self.cpos = [torch.arange(0, 2, device=device)] + [
            torch.tensor([i + 1], device=device) for i in range(1, n_new)]
        self.pids = [p[None].expand(batch, -1) for p in self.cpos]
        self.masks = {'full_attention': None}
        self.graph = None
        if use_graph:
            self._capture()

    def _body(self):
        cp, model = self.cp, self.cp.model
        tok = None
        for i in range(self.n_new):
            if i == 0:
                inp = cp.small_to_mtp_projection(self.emb)
            else:
                inp = cp.small_to_mtp_projection(model.codec_embedding[i - 1](tok[:, None]))
            self.cache.length = i + 2
            out = model(inputs_embeds=inp, attention_mask=self.masks, position_ids=self.pids[i],
                        past_key_values=self.cache, use_cache=True,
                        cache_position=self.cpos[i])
            # lm_head over all positions then take the last, exactly like HF generate
            logits = cp.lm_head[i](out.last_hidden_state)[:, -1, :]
            tok = _pick(logits, *self.sampling)
            self.seq[:, i] = tok

    def _capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._body()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._body()
        self.graph = graph

    def __call__(self, inputs_embeds):
        self.emb.copy_(inputs_embeds)
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()
        return self.seq


class FastCodePredictor:
    def __init__(self, cp, original, mode, is_cancelled):
        self.cp, self.original, self.mode = cp, original, mode
        self.is_cancelled = is_cancelled
        self.n_new = cp.config.num_code_groups - 1
        self.runners = {}
        self.enabled = False
        self.calls = 0
        self.fast_s = 0.0

    def _runner(self, inputs_embeds, sampling):
        b, _, h = inputs_embeds.shape
        key = (b, sampling)
        r = self.runners.get(key)
        if r is None:
            r = _Runner(self.cp, b, h, self.n_new, sampling, inputs_embeds.device,
                        inputs_embeds.dtype, self.mode == 'graph')
            self.runners[key] = r
        return r

    def run(self, inputs_embeds, sampling):
        with torch.inference_mode():
            seq = self._runner(inputs_embeds, sampling)(inputs_embeds)
        with torch.no_grad():
            return seq.clone()  # a normal tensor, safe to use outside inference mode

    def generate(self, inputs_embeds=None, max_new_tokens=None, do_sample=None, top_p=None,
                 top_k=None, temperature=None, **kwargs):
        if self.is_cancelled():
            raise Cancelled()
        usable = (self.enabled and inputs_embeds is not None and inputs_embeds.dim() == 3
                  and inputs_embeds.shape[1] == 2 and max_new_tokens == self.n_new
                  and do_sample is not None
                  and set(kwargs) <= {'output_hidden_states', 'return_dict_in_generate'})
        if not usable:
            return self.original(inputs_embeds=inputs_embeds, max_new_tokens=max_new_tokens,
                                 do_sample=do_sample, top_p=top_p, top_k=top_k,
                                 temperature=temperature, **kwargs)
        sampling = (bool(do_sample), int(top_k or 0), float(1.0 if top_p is None else top_p),
                    None if temperature is None else float(temperature))
        self.calls += 1
        return SimpleNamespace(sequences=self.run(inputs_embeds, sampling))


_UNSUPPORTED = {  # generation-config fields that would add processors the fast path lacks
    'repetition_penalty': (None, 1.0), 'encoder_repetition_penalty': (None, 1.0),
    'no_repeat_ngram_size': (None, 0), 'min_p': (None,), 'typical_p': (None, 1.0),
    'epsilon_cutoff': (None, 0.0), 'eta_cutoff': (None, 0.0), 'suppress_tokens': (None,),
    'begin_suppress_tokens': (None,), 'bad_words_ids': (None,), 'sequence_bias': (None,),
    'forced_bos_token_id': (None,), 'forced_eos_token_id': (None,),
    'min_new_tokens': (None, 0), 'min_length': (None, 0), 'renormalize_logits': (None, False),
}


def _config_problems(cp):
    gc = getattr(cp, 'generation_config', None)
    problems = []
    if gc is not None:
        for name, ok in _UNSUPPORTED.items():
            if getattr(gc, name, None) not in ok:
                problems.append(f'{name}={getattr(gc, name)!r}')
        eos = gc.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        if any(0 <= e < cp.config.vocab_size for e in eos):
            problems.append(f'reachable eos_token_id={eos}')
    if getattr(cp.model, 'has_sliding_layers', False):
        problems.append('sliding-window layers')
    return problems


def install(tts, warm, mode='graph', is_cancelled=lambda: False):
    """Patch `tts` (a qwen_tts.Qwen3TTSModel) in place. Returns a report dict.

    `warm()` must run one synthesis; it is used to record real talker states for the
    greedy self-check and, afterwards, to capture the default sampling graph.
    """
    mode = (mode or 'graph').lower()
    force = mode.startswith('force-')
    mode = mode.removeprefix('force-')
    report = {'mode': 'off', 'requested': mode}
    cp = tts.model.talker.code_predictor
    original = cp.generate
    fast = FastCodePredictor(cp, original, 'eager', is_cancelled)
    recorded = []

    def recorder(**kw):
        if is_cancelled():
            raise Cancelled()
        e = kw.get('inputs_embeds')
        if e is not None and len(recorded) < 4:
            recorded.append(e.detach().clone())
        return original(**kw)

    cp.generate = recorder
    t0 = time.time()
    warm()
    report['warm_original_s'] = round(time.time() - t0, 3)
    cp.generate = fast.generate
    if mode == 'off':
        report['note'] = 'disabled by AIDEN_TTS_FAST'
        return report
    problems = _config_problems(cp)
    if problems and not force:
        report['note'] = 'unsupported code-predictor config: ' + ', '.join(problems)
        log(report['note'])
        return report
    if not recorded:
        report['note'] = 'no talker states recorded during warm-up'
        return report

    for candidate in (['graph', 'eager'] if mode == 'graph' else ['eager']):
        fast.mode, fast.runners = candidate, {}
        try:
            mismatches = 0
            for e in recorded:
                ref = original(inputs_embeds=e, max_new_tokens=fast.n_new, do_sample=False,
                               output_hidden_states=True, return_dict_in_generate=True).sequences
                got = fast.run(e, (False, 0, 1.0, None))
                mismatches += int(not torch.equal(ref.to(got.device), got))
            report[f'{candidate}_greedy_mismatch'] = f'{mismatches}/{len(recorded)}'
            if mismatches and not force:
                log(f'{candidate}: greedy self-check differs on {mismatches}/{len(recorded)} '
                    'frames; not enabled')
                continue
        except Exception as exc:  # capture or shape problems: try the next mode
            report[f'{candidate}_error'] = repr(exc)[:300]
            log(f'{candidate} unavailable: {exc!r}')
            continue
        fast.enabled, fast.runners = True, {}
        report['mode'] = candidate
        break

    if fast.enabled:
        t0 = time.time()
        warm()  # captures the live sampling configuration before the first request
        report['warm_fast_s'] = round(time.time() - t0, 3)
    log(report)
    tts._aiden_fast = fast
    return report
