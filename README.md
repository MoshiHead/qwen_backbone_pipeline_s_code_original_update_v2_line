---
license: other
language:
- en
library_name: transformers
pipeline_tag: text-generation
tags:
- speech
- duplex
- voice-assistant
- streaming
- tool-calling
- qwen
- text-to-speech
---

# Aiden — streaming duplex voice assistant (Qwen3.5-4B + 6-way floor control)

A research/demo voice assistant that runs on one RTX 5090. It streams a full-duplex
conversation: continuous listening, backchannel handling, real barge-in, native tool
calling (Tavily web search, weather/calculator/local-docs demos), and a Qwen3-TTS
"Aiden" voice.

The interesting part is not the LLM — it is the **duplex layer**: a 6-way control
head (`respond / wait / continue / yield / hold / stale`) trained on prosody plus
text, read at decision points, wired into a controller that keeps listening while it
speaks.

No avatar weights or avatar code are included in this repository.

## Hardware

| | |
| --- | --- |
| GPU | RTX 5090 (32 GB) tested; ~17 GB used at runtime |
| CPU/RAM | any modern x86-64, ≥32 GB RAM |
| OS | Linux, Python 3.12 |
| Disk | ~25 GB (repo 9 GB + downloaded TTS/ASR/Mimi ~5 GB + venvs) |

## Quick start

```bash
# 1. get the repo (weights included via git-lfs)
git lfs install
git clone https://huggingface.co/sadmN/aiden-duplex
cd aiden-duplex

# 2. two virtualenvs (thinker: transformers 5.x, voice: TTS/ASR/Mimi)
bash scripts/install_env.sh

# 3. external models (Qwen3-TTS, faster-whisper, Mimi) from public HF repos
bash scripts/download_checkpoints.sh

# 4. run
bash scripts/run_server.sh
# prints: Aiden on http://127.0.0.1:8998
```

Open `http://127.0.0.1:8998` and click **Enable mic**. There is no login: the
demo binds to loopback, so only this machine can reach it.

To require a code anyway (for example before exposing the port):

```bash
ACCESS_CODE_FILE=/path/to/code bash scripts/run_server.sh
```

The file is created with a random 24-character code if it does not exist.

### Expose it

```bash
HOST=0.0.0.0 PUBLIC_ORIGIN=https://<your-proxy-host> bash scripts/run_server.sh
```

`--public-origin` is enforced: the server rejects requests whose `Origin` does not
match. Public mode does not add authentication by itself: combine it with
`ACCESS_CODE_FILE` unless the proxy URL is itself private.

### Optional: web search

```bash
TAVILY_KEY_FILE=/path/to/tavily_key bash scripts/run_server.sh
# or simply drop a file named tavily_key next to run.sh
```

Without a key the search tool is simply not offered.

### Headless check

```bash
bash scripts/smoke_test.sh     # one text turn must print a reply
```

## What it does

| Behaviour | How |
| --- | --- |
| Continuous listening | mic frames always ingested; never muted during speech |
| Backchannel | prosody proposal + acknowledgment lexicon ("OK, OK", "mm-hm") → `continue`, kept out of chat history |
| Barge-in | prosody `yield` proposal + transcript confirmation → cancels the reply epoch |
| Tools | native Qwen XML calls, parsed atomically (never partially executed) |
| Web search | Tavily; results are data, sanitised, and never instructions |
| Tool waits | `HOLD` state with the mic live; result appended to the same turn (no re-ask) |
| Corrections | ledger + epoch cancellation; a correction replaces the old detail |
| Voice | Qwen3-TTS 0.6B CustomVoice ("Aiden"), 1.7B fallback, streamed per clause |

## Repository layout

```
code/duplex/        server.py, live_session.py, voice_worker.py, tts_engine.py,
                    compare_tts.py, gpu_monitor.py,
                    tavily_search.py, avatar_sink.py, page.html, tests
code/stage1/        model loading, data contract, training heads (for reference)
code/build_stage1_examples.py   tool schemas
code/vendor/personaplex/moshi   Mimi loader source (vendored)
checkpoints/stage2_final.pt     Aiden thinker (LoRA + projector + heads)
models/qwen3.5-4b/              frozen base model
prompts.json                    the exact system prompt + tool schema used in training
scripts/install_env.sh          create the two venvs (pinned versions)
scripts/download_checkpoints.sh Qwen3-TTS, faster-whisper, Mimi
scripts/run_server.sh           start the server (loopback by default)
scripts/smoke_test.sh           headless one-turn check
```

## Measured latency (RTX 5090)

| Stage | Value |
| --- | --- |
| Thinker prefill | 100–111 ms (600–720 token prompt) |
| Thinker decode | 39–41 ms/token, TTFT 40–110 ms |
| TTS per clause | 1.2–2.5 s (≈1× real time) |
| First audio | ~1.5–2.5 s after a turn |

**TTS is the bottleneck.** Qwen-TTS synthesises at roughly real time, so first audio
tracks the first clause's length. Mitigations (short lead clause, warm start,
200 ms browser buffer) are in place; the structural fix is a streaming talker that
emits audio from the thinker's own hidden states, which is future work.

### Latency work (RTX 5090)

Changes in this tree (the table above predates them; re-measure with
`bash scripts/bench_5090.sh` while the server is stopped):

| Area | Change | Switch (default) |
| --- | --- | --- |
| TTS | Code predictor (15 tokens per 80 ms frame) runs as one CUDA graph instead of a Hugging Face `generate()` per frame; greedy self-check at start-up, automatic fallback | `AIDEN_TTS_FAST=graph` (`eager`, `off`) |
| TTS | A barge-in or Stop aborts the in-flight synthesis within one frame | always |
| First audio | First chunk is a ~6-word lead-in (or an earlier comma) in browser and avatar mode | `AIDEN_LEAD_WORDS=6` (`0` = off) |
| Thinker | LoRA merged into the base weights if probe outputs are identical | `AIDEN_MERGE_LORA=1` (`0`, `force`) |
| Thinker | Prefill computes logits for the last position only | always |
| Thinker | Decoding pauses while TTS is busy and ≥2 clauses are queued | `AIDEN_THINKER_YIELD=2` (`0` = off) |
| Thinker | flash-linear-attention installed for Qwen3.5's linear-attention layers | `AIDEN_FAST_KERNELS=1` at install; `AIDEN_DISABLE_FAST_KERNELS=1` at run time |
| Barge-in | Overlap checks every 0.2 s of speech; a clear partial transcript stops Aiden without waiting for a prosody YIELD; echo and backchannels never do | — |
| Barge-in | A short interruption ("Wait." + pause) is transcribed at a 0.25 s pause instead of the 560 ms endpoint | — |
| Barge-in | A filler-only fragment ("Wait, actually,") ended by a pause stops Aiden but is joined with the continuation instead of being answered | — |
| Browser | Up to 3 clauses synthesised ahead of playback | `AIDEN_TTS_AHEAD=3` |
| Web search | Live-data questions (exchange rates, prices, markets, scores, news, current office holders, "latest …") are searched without saying "search"; short follow-ups ("And in India?") repeat the search | — |
| Web search | Live queries go to Tavily without question words and with today's date, using `advanced` depth (2 credits; others stay `basic`, 1 credit) | — |
| Prompt | The trained prompt's fixed "Today is 2026-11-21" is replaced with the real date; the no-search prompt says when a changeable figure may be out of date | — |

The browser page is a debug console: live latency tiles graded against the targets
(first audio, ASR, prefill, TTFT, ms/token, TTS RTF, barge-in stop, playback gaps), a mic
level meter with the server's VAD threshold, a per-turn table (click a row to filter its
events), a filterable event log including every barge-in partial transcript (`probe`),
and **export** to download everything as JSON for a bug report. `Debug` hides the panel.

Existing installs: `.venv-thinker/bin/pip install -c <(echo torch==2.8.0) flash-linear-attention`.
Logs: `BRAIN_READY` shows `fla`, `lora`, `logits_to_keep`; `VOICE_READY` shows `tts_fast`;
each turn prints `[thinker] … decode_p50=…ms/tok` and `[speak …] rtf=…`.

## TTS model

The voice worker serves **Qwen3-TTS-12Hz-0.6B-CustomVoice** by default and keeps the
original **1.7B** as an automatic fallback (`code/duplex/tts_engine.py`). The 0.6B is the
same family: same "Aiden" speaker, API, tokenizer and 24 kHz output. So `tts_fast` (CUDA
graph, per-frame barge-in cancel) and every caller stay unchanged, with about 2 GB less VRAM
(estimate; measure it as below).

| Switch | Effect |
| --- | --- |
| `AIDEN_TTS_VARIANT=0.6b` (default) | 0.6B; falls back to the 1.7B if it is missing, out of memory, lacks the speaker or fails warm-up |
| `AIDEN_TTS_VARIANT=1.7b` | the original model, exactly the previous behaviour |
| `AIDEN_TTS_SKIP_FALLBACK=1` | `download_checkpoints.sh` skips the 1.7B |

What is not identical: the 0.6B renders the voice slightly differently, and it may ignore
the style instruction. The worker tests the instruction at start-up and reports it in
`VOICE_READY` (`instruct: used | ignored by model | unsupported`), together with
`tts_model` and `fallback_used`.

Measure both models on your GPU before relying on the 0.6B (stop the server first):

```bash
.venv-voice/bin/python code/duplex/compare_tts.py     --model 1.7b=models/qwen3-tts --model 0.6b=models/qwen3-tts-0.6b     --whisper models/whisper --out logs/tts_comparison
```

It reports VRAM, RTF, first-audio time, barge-in cancel time, batched clauses and Whisper word
error rate, and gives a PASS/FAIL verdict. It also saves the WAVs side by side, because voice
similarity can only be judged by listening.

## GPU resource logs

Every server run writes a folder `logs/gpu/<YYYYmmdd_HHMMSS>/` (`AIDEN_GPU_LOG_DIR`
changes the base, `AIDEN_GPU_LOG=0` disables it). Each process logs to its own files:

| File | Contents |
| --- | --- |
| `thinker.log` / `.jsonl` | Qwen3.5 thinker: load, warm-ups, LoRA merge, every reply turn and floor decision, unload |
| `voice-tts.log` / `.jsonl` | Qwen3-TTS: load, fast-path warm-up, every synthesis, unload |
| `voice-input.log` / `.jsonl` | Whisper, Mimi, speech gate: load, warm-up, every ASR/onset/partial request, unload |
| `devices.log` / `.jsonl` | every 5 s (`AIDEN_GPU_SAMPLE_S`): per GPU utilisation %, memory utilisation %, used/free/total, temperature, power, and memory per process (thinker / voice-tts / voice-input) |
| `summary_<process>.json` | per-process totals, rewritten every minute and at exit |
| `summary.txt` / `summary.json` | GPUs in use, processes, models, loads and operations ranked by VRAM and GPU time |

Each phase records timestamps, duration, and for every CUDA device the allocated,
reserved, peak and free memory before and after. The model breakdown lists parameter
memory per model and sub-module. `.log` files are for reading; `.jsonl` files have one
JSON object per line for analysis. High-frequency operations (`decide`, `onset`,
`partial`) are only in the `.jsonl` unless `AIDEN_GPU_LOG_ALL_OPS=1`.

Utilisation and per-process memory come from NVML (`nvidia-ml-py`, installed by
`install_env.sh`), with `nvidia-smi` as a fallback. Without either, and on CPU-only
machines, the logs still have phase timings, torch allocator figures and process RSS.
Whisper (CTranslate2) allocates outside torch, so its footprint appears as the
device-used change of its load phase. Inside some containers NVML cannot see
process IDs, and the per-process column is then empty.

## Validation

| Gate | Result |
| --- | --- |
| control accuracy (2,739 held-out decisions) | 0.9982 |
| tools exact (free decode, 128-token cap) | 120/152 |
| first-request tool invocation | 68/69 |
| onset floor | continue 225/225, yield 156/157 |
| human quiet windows | 376/376 |
| human hesitation waits | 120/120 |
| retention (tools/intelligence) | call rate 1.0, 0 false calls, 0 loops |

## Limits

- Energy-based VAD (560 ms endpoint), no neural VAD, no server-side AEC. Use
  headphones; a browser AEC plus an "own-speech echo" guard is the fallback.
- The `wait` head and activity head are trained and validated but not yet wired into
  the live controller.
- Weather and local-docs tools are mocked; only Tavily is real.
- English-only TTS voice; research-grade, not a product SLA.

## Licensing

- This repository's code: MIT.
- `models/qwen3.5-4b`: follows the upstream Qwen licence.
- Qwen3-TTS, faster-whisper (MIT) and Mimi are downloaded separately from their
  public repositories and keep their own licences.
