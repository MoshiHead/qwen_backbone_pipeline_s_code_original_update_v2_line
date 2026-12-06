# Aiden duplex voice - zip quickstart

    unzip aiden-server.zip && cd aiden-server
    bash run.sh

run.sh creates two pinned virtualenvs, downloads the Aiden checkpoint and base model
from sadmN/aiden-duplex (~9 GB), downloads Qwen3-TTS / faster-whisper / Mimi (~5 GB),
then starts the server on http://127.0.0.1:8998. There is no login.

Requirements: Linux x86-64, Python 3.12, one RTX 5090 (32 GB, ~17 GB VRAM), ~30 GB disk.

This zip ships `hf_token` so the downloads work in one go. The repo and all
external models are public, so the token is optional; DELETE `hf_token` before
sharing the zip, and rotate the token if it has been distributed.

Optional:
    TAVILY_KEY_FILE=/path/to/tavily_key bash run.sh
    HOST=0.0.0.0 PUBLIC_ORIGIN=https://host bash run.sh

With the server running: bash scripts/smoke_test.sh
See README.md for architecture, latency and limits.
