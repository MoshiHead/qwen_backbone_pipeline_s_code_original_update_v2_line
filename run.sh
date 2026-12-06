#!/usr/bin/env bash
# Aiden duplex voice - unzip and run:  bash run.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

# Hub token shipped with this zip. The repo and all external models are public, so
# this only raises rate limits. DELETE hf_token before sharing the zip.
if [ -s "$ROOT/hf_token" ]; then
  export HF_TOKEN="$(cat "$ROOT/hf_token")"
fi

command -v python3.12 >/dev/null || { echo "python3.12 is required"; exit 1; }

if [ ! -x "$ROOT/.venv-thinker/bin/python" ] || [ ! -x "$ROOT/.venv-voice/bin/python" ]; then
  echo "== installing environments (first run, 5-10 min) =="
  bash scripts/install_env.sh
else
  echo "== environments already present =="
fi

HF="$ROOT/.venv-thinker/bin/hf"
[ -x "$HF" ] || HF="huggingface-cli"

if [ ! -f "$ROOT/checkpoints/stage2_final.pt" ] || [ ! -f "$ROOT/models/qwen3.5-4b/config.json" ]; then
  echo "== downloading Aiden checkpoint + base model (~9 GB) =="
  "$HF" download sadmN/aiden-duplex --include "models/qwen3.5-4b/*" --include "checkpoints/*" --local-dir "$ROOT"
fi

if [ ! -d "$ROOT/models/qwen3-tts-0.6b" ] || [ ! -d "$ROOT/models/qwen3-tts" ] || [ ! -d "$ROOT/models/whisper" ] || [ ! -d "$ROOT/models/mimi" ]; then
  echo "== downloading TTS / ASR / Mimi (~5 GB) =="
  bash scripts/download_checkpoints.sh
fi

echo "== starting server =="
exec bash scripts/run_server.sh
