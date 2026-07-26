#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
. .venv/bin/activate

hf download OpenMOSS-Team/MOSS-TTS-GGUF \
  --local-dir weights/MOSS-TTS-GGUF \
  --include MOSS_TTS_Q4_K_M.gguf \
  --include "embeddings/*" \
  --include "lm_heads/*" \
  --include "tokenizer/*"

hf download OpenMOSS-Team/MOSS-Audio-Tokenizer-ONNX \
  --local-dir weights/MOSS-Audio-Tokenizer-ONNX \
  --include encoder.onnx \
  --include encoder.data \
  --include decoder.onnx \
  --include decoder.data

echo "MOSS weights downloaded."
