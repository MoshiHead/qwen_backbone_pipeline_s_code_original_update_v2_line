#!/usr/bin/env bash
# Start the Aiden duplex server. Loopback by default; set PUBLIC_ORIGIN for a proxy.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
CODE="$ROOT/code"
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8998}

export AIDEN_BASE_MODEL=${AIDEN_BASE_MODEL:-"$ROOT/models/qwen3.5-4b"}
export AIDEN_CKPT=${AIDEN_CKPT:-"$ROOT/checkpoints/stage2_final.pt"}
# TTS model: AIDEN_TTS_VARIANT=0.6b (default) serves Qwen3-TTS 0.6B CustomVoice and falls
# back to the original 1.7B if the 0.6B is missing or fails its start-up checks;
# AIDEN_TTS_VARIANT=1.7b restores the original model exactly. The voice worker reports
# which one serves (VOICE_READY ... 'tts_model', 'fallback_used', 'instruct').
TTS_SMALL="$ROOT/models/qwen3-tts-0.6b"
TTS_LARGE="$ROOT/models/qwen3-tts"
case "${AIDEN_TTS_VARIANT:-0.6b}" in
  1.7b|1.7B) TTS_PRIMARY="$TTS_LARGE"; TTS_FALLBACK="" ;;
  0.6b|0.6B) TTS_PRIMARY="$TTS_SMALL"; TTS_FALLBACK="$TTS_LARGE" ;;
  *) echo "AIDEN_TTS_VARIANT must be 0.6b or 1.7b" >&2; exit 2 ;;
esac
export AIDEN_TTS_MODEL=${AIDEN_TTS_MODEL:-"$TTS_PRIMARY"}
export AIDEN_TTS_FALLBACK_MODEL=${AIDEN_TTS_FALLBACK_MODEL-"$TTS_FALLBACK"}
export AIDEN_ASR_MODEL=${AIDEN_ASR_MODEL:-"$ROOT/models/whisper"}
MIMI=$(ls "$ROOT/models/mimi"/*.safetensors 2>/dev/null | head -1 || true)
export AIDEN_MIMI=${AIDEN_MIMI:-$MIMI}
export AIDEN_MOSHI_SRC=${AIDEN_MOSHI_SRC:-"$CODE/vendor/personaplex"}
export PYTHONPATH="$CODE:$CODE/stage1:$CODE/duplex"
export AIDEN_VOICE_PYTHON=${AIDEN_VOICE_PYTHON:-"$ROOT/.venv-voice/bin/python"}
# flash-linear-attention compiles Triton kernels on first use; keep them next to the repo
# (persistent on RunPod's /workspace) instead of ~/.triton, which a pod restart wipes.
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-"$ROOT/.cache/triton"}
mkdir -p "$TRITON_CACHE_DIR"

# Per-session conversation logs (transcript + JSONL + the audio sent to Whisper).
# AIDEN_LOG=0 switches them off; AIDEN_LOG_AUDIO=0 keeps the WAV copies out.
export AIDEN_LOG_DIR=${AIDEN_LOG_DIR:-"$ROOT/logs/conversations"}
mkdir -p "$AIDEN_LOG_DIR"

# GPU resource logs: one folder per server run, logs/gpu/<YYYYmmdd_HHMMSS>/ (VRAM per
# model, utilisation samples, load/inference/unload phases, summary.txt ranking).
# AIDEN_GPU_LOG=0 switches them off; AIDEN_GPU_SAMPLE_S sets the sampling interval.
export AIDEN_GPU_LOG_DIR=${AIDEN_GPU_LOG_DIR:-"$ROOT/logs/gpu"}
mkdir -p "$AIDEN_GPU_LOG_DIR"

# Open by default: anyone who can reach HOST:PORT gets the page.
# Set ACCESS_CODE_FILE=/path/to/code to require a code (the file is created with a
# random code, 20+ chars, if it does not exist yet).
# A file named tavily_key next to run.sh enables real web search without any
# environment variable. No key ships in this zip; without one Aiden answers from
# memory and the web_search tool is simply not offered.
if [ -z "${TAVILY_KEY_FILE:-}" ] && [ -s "$ROOT/tavily_key" ]; then
  TAVILY_KEY_FILE="$ROOT/tavily_key"
fi

ARGS=(--host "$HOST" --port "$PORT" --voice-python "$AIDEN_VOICE_PYTHON")
if [ -n "${ACCESS_CODE_FILE:-}" ]; then
  if [ ! -s "$ACCESS_CODE_FILE" ]; then
    python3 -c 'import secrets;print(secrets.token_urlsafe(18))' > "$ACCESS_CODE_FILE"
    chmod 600 "$ACCESS_CODE_FILE"
  fi
  ARGS+=(--access-code-file "$ACCESS_CODE_FILE")
fi
[ -n "${PUBLIC_ORIGIN:-}" ] && ARGS+=(--public-origin "$PUBLIC_ORIGIN")
[ -n "${TAVILY_KEY_FILE:-}" ] && ARGS+=(--tavily-key-file "$TAVILY_KEY_FILE")
[ -n "${AVATAR_ORIGIN:-}" ] && ARGS+=(--avatar-origin "$AVATAR_ORIGIN")

echo "Aiden on http://$HOST:$PORT"
echo "conversation logs: $AIDEN_LOG_DIR"
echo "TTS model: $AIDEN_TTS_MODEL (fallback: ${AIDEN_TTS_FALLBACK_MODEL:-none})"
echo "GPU logs: $AIDEN_GPU_LOG_DIR/<run>/"
if [ -n "${ACCESS_CODE_FILE:-}" ]; then
  echo "access code: $(cat "$ACCESS_CODE_FILE")"
fi
exec "$ROOT/.venv-thinker/bin/python" -u "$CODE/duplex/server.py" "${ARGS[@]}"
