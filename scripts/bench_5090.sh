#!/usr/bin/env bash
# Before/after benchmarks on the GPU. Stop the server first (the GPU must be idle).
#   bash scripts/bench_5090.sh            # TTS modes off/eager/graph, thinker unmerged/merged
#   bash scripts/bench_5090.sh tts        # only TTS
#   bash scripts/bench_5090.sh thinker    # only thinker
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CODE="$ROOT/code"
export AIDEN_BASE_MODEL=${AIDEN_BASE_MODEL:-"$ROOT/models/qwen3.5-4b"}
export AIDEN_CKPT=${AIDEN_CKPT:-"$ROOT/checkpoints/stage2_final.pt"}
export AIDEN_TTS_MODEL=${AIDEN_TTS_MODEL:-"$ROOT/models/qwen3-tts"}
export PYTHONPATH="$CODE:$CODE/stage1:$CODE/duplex"
VOICE_PY=${AIDEN_VOICE_PYTHON:-"$ROOT/.venv-voice/bin/python"}
WHAT=${1:-all}

nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv || true
if [ "$WHAT" = all ] || [ "$WHAT" = tts ]; then
  echo "== TTS (Qwen3-TTS code predictor: off = original HF generate) =="
  "$VOICE_PY" -u "$CODE/duplex/bench_voice.py" --modes "${TTS_MODES:-off,eager,graph}"
fi
if [ "$WHAT" = all ] || [ "$WHAT" = thinker ]; then
  echo "== Thinker (Qwen3.5-4B + Aiden LoRA) =="
  "$ROOT/.venv-thinker/bin/python" -u "$CODE/duplex/bench_thinker.py" \
      --configs "${THINKER_CONFIGS:-unmerged,merged}"
fi
