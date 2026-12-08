#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "⚡ Starting Indic Tiny TTS Service in [ONNX C++20] mode..."

if [ ! -f "build/tts_server" ]; then
    echo "[*] Building C++20 TTS server..."
    bash build.sh
fi

CONFIG_FILE="${1:-config.onnx.env}"
exec ./build/tts_server "$CONFIG_FILE"
