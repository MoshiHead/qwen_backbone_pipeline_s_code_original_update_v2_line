#!/usr/bin/env bash
# External models the runtime needs (all public HF repos). The Aiden checkpoint and
# the base model are already in this repository (or fetched by run.sh).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
HF="$ROOT/.venv-thinker/bin/hf"
[ -x "$HF" ] || HF="huggingface-cli"

# TTS: the 0.6B CustomVoice is the default voice model (same "Aiden" speaker and API,
# ~2 GB less VRAM). The original 1.7B stays as the fallback until the 0.6B is verified
# on your GPU (code/duplex/compare_tts.py); AIDEN_TTS_SKIP_FALLBACK=1 skips it.
"$HF" download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --local-dir "$ROOT/models/qwen3-tts-0.6b"
if [ "${AIDEN_TTS_SKIP_FALLBACK:-0}" != 1 ]; then
  "$HF" download Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local-dir "$ROOT/models/qwen3-tts"
fi
"$HF" download mobiuslabsgmbh/faster-whisper-large-v3-turbo --local-dir "$ROOT/models/whisper"

# Mimi-8 codec used for causal prosody. The exact tokenizer we trained with lives in
# the public moshiko repos (kyutai/mimi ships a different architecture and will not load).
"$HF" download kyutai/moshiko-pytorch-bf16 \
    --include "tokenizer-e351c8d8-checkpoint125.safetensors" --local-dir "$ROOT/models/mimi"

MIMI="$ROOT/models/mimi/tokenizer-e351c8d8-checkpoint125.safetensors"
EXPECT=09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50
if [ -f "$MIMI" ]; then
  GOT=$(sha256sum "$MIMI" | cut -d' ' -f1)
  if [ "$GOT" = "$EXPECT" ]; then
    echo "Mimi tokenizer verified"
  else
    echo "WARNING: Mimi tokenizer checksum differs (params may shift)"
  fi
fi
echo "External models ready."
