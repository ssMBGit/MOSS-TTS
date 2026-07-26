#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
. .venv/bin/activate

export LD_LIBRARY_PATH="/home/scott/llama.cpp/build/bin:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/home/scott/MOSS-TTS:${PYTHONPATH:-}"
export PORT="${PORT:-17494}"

exec python moss_web_app/moss_web.py
