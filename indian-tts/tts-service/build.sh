#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
source scripts/read_config.sh

echo "============================================="
echo " Building Indic Tiny TTS Service (C++20)     "
echo "============================================="

TELUGU_MODEL_PATH="$(cfg TELUGU_MODEL_PATH models/telugu)"
ENGLISH_MODEL_PATH="$(cfg ENGLISH_MODEL_PATH models/english)"

# Ensure models are symlinked or downloaded
if [ ! -d "$TELUGU_MODEL_PATH" ] || [ ! -d "$ENGLISH_MODEL_PATH" ]; then
    bash scripts/setup_models.sh
fi

# Ensure lib directory symlinks exist (search dirs come from ORT_SEARCH_DIRS in the config)
if [ ! -f "lib/libonnxruntime.so" ]; then
    mkdir -p lib
    read -r -a ORT_DIRS <<< "$(cfg ORT_SEARCH_DIRS /usr)"
    ORT_SO=$(find "${ORT_DIRS[@]}" -name "libonnxruntime.so*" 2>/dev/null | head -n 1)
    if [ -n "$ORT_SO" ]; then
        ln -sf "$ORT_SO" lib/libonnxruntime.so
        ln -sf "$ORT_SO" lib/libonnxruntime.so.1
    else
        echo "[-] libonnxruntime.so not found in: ${ORT_DIRS[*]} (set ORT_SEARCH_DIRS in $CONFIG_FILE)"
    fi
fi

mkdir -p build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)

echo "[+] Build complete!"
echo "    - HTTP Server: ./build/tts_server"
echo "    - CLI Tool:    ./build/tts_cli"
echo "    - Benchmark:   ./build/bench_cpp [config.env]"
