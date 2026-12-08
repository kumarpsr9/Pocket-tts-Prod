#!/usr/bin/env bash
# Container entrypoint. Fully offline: models are mounted read-only at /app/models
# (filled on the host by scripts/fetch_models.sh); nothing is downloaded here.
set -e
cd /app

CONFIG_FILE="${1:-config.onnx.env}"
TELUGU_MODEL_PATH="${INDIC_TELUGU_MODEL_PATH:-models/telugu}"
ENGLISH_MODEL_PATH="${INDIC_ENGLISH_MODEL_PATH:-models/english}"
TELUGU_LEXICON_PATH="${INDIC_TELUGU_LEXICON_PATH:-models/translit/te.tsv}"

missing=0
for dir in "$TELUGU_MODEL_PATH" "$ENGLISH_MODEL_PATH"; do
    for f in config.json onnx/text_encoder.onnx onnx/flow_decoder.onnx onnx/vocoder.onnx; do
        if [ ! -s "$dir/$f" ]; then
            echo "[-] Missing model file: /app/$dir/$f" >&2
            missing=1
        fi
    done
done
if [ "$missing" = 1 ]; then
    echo "[-] Run scripts/fetch_models.sh on the host to fill ./models/indian-tts, then restart." >&2
    exit 1
fi
if [ ! -s "$TELUGU_LEXICON_PATH" ]; then
    echo "[!] Telugu lexicon not found at /app/$TELUGU_LEXICON_PATH: English words in Telugu text are spelled by rules" >&2
fi

exec ./build/tts_server "$CONFIG_FILE"
