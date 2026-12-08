#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SCRIPT_DIR}"
source scripts/read_config.sh

# Model locations and HF repos come from the config file (or environment)
TELUGU_MODEL_PATH="$(cfg TELUGU_MODEL_PATH models/telugu)"
ENGLISH_MODEL_PATH="$(cfg ENGLISH_MODEL_PATH models/english)"
TELUGU_MODEL_ID="$(cfg TELUGU_MODEL_ID sulabhkatiyar/indic-tiny-tts-telugu)"
ENGLISH_MODEL_ID="$(cfg ENGLISH_MODEL_ID sulabhkatiyar/indic-tiny-tts-english)"
TELUGU_LEXICON_PATH="$(cfg TELUGU_LEXICON_PATH models/translit/te.tsv)"

# translit-1.2 Telugu lexicon (English word -> Telugu script) used by POST /v1/normalize/telugu.
# Published in the Telugu model repo; sha256 from its textnorm/_translit/lexicon/MANIFEST.json.
TE_LEXICON_URL="https://huggingface.co/${TELUGU_MODEL_ID}/resolve/main/indic_tiny_tts/textnorm/_translit/lexicon/te.tsv.gz"
TE_LEXICON_SHA256="d43ce588b3f124e538c23f40ec8e59102c4f895e3ff8e89d484d8e1312f1b003"

setup_lexicon() {
    if [ -s "$TELUGU_LEXICON_PATH" ]; then return 0; fi
    echo "[*] Downloading Telugu translit lexicon to ${TELUGU_LEXICON_PATH}..."
    mkdir -p "$(dirname "$TELUGU_LEXICON_PATH")"
    local tmp="${TELUGU_LEXICON_PATH}.gz.tmp"
    curl -fsSL "$TE_LEXICON_URL" -o "$tmp"
    local got
    got="$( (sha256sum "$tmp" 2>/dev/null || shasum -a 256 "$tmp") | cut -d' ' -f1)"
    if [ "$got" != "$TE_LEXICON_SHA256" ]; then
        rm -f "$tmp"
        echo "[-] Telugu lexicon checksum mismatch (got $got); not installed" >&2
        return 1
    fi
    gzip -dc "$tmp" > "$TELUGU_LEXICON_PATH" && rm -f "$tmp"
    echo "[+] Telugu lexicon ready: $TELUGU_LEXICON_PATH"
}

if [ "${1:-}" = "--lexicon-only" ]; then
    setup_lexicon
    exit $?
fi

echo "[*] Setting up Indic Tiny TTS models..."

HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}/hub"

# HF cache layout: models--<org>--<name>/snapshots/<rev>
hf_cache_dir_for() {
    local repo_id="$1"
    find "$HF_CACHE_DIR" -mindepth 3 -maxdepth 3 -type d -path "*models--${repo_id//\//--}/snapshots/*" 2>/dev/null | head -n 1
}

download_hf_repo() {
    local repo_id="$1"
    local dest_dir="$2"
    echo "[*] Downloading ${repo_id} to ${dest_dir} via curl..."
    mkdir -p "${dest_dir}/onnx"
    curl -fsSL "https://huggingface.co/${repo_id}/raw/main/config.json" -o "${dest_dir}/config.json"
    curl -fsSL "https://huggingface.co/${repo_id}/resolve/main/onnx/text_encoder.onnx" -o "${dest_dir}/onnx/text_encoder.onnx"
    curl -fsSL "https://huggingface.co/${repo_id}/resolve/main/onnx/flow_decoder.onnx" -o "${dest_dir}/onnx/flow_decoder.onnx"
    curl -fsSL "https://huggingface.co/${repo_id}/resolve/main/onnx/vocoder.onnx" -o "${dest_dir}/onnx/vocoder.onnx"
}

setup_model() {
    local repo_id="$1" dest="$2" cached
    cached=$(hf_cache_dir_for "$repo_id")
    # Drop a dangling symlink (e.g. a cache path that no longer exists)
    if [ -L "$dest" ] && [ ! -e "$dest" ]; then rm -f "$dest"; fi
    if [ -n "$cached" ] && [ -d "$cached" ]; then
        echo "[+] Found ${repo_id} in cache: $cached"
        mkdir -p "$(dirname "$dest")"
        ln -sfn "$cached" "$dest"
    else
        download_hf_repo "$repo_id" "$dest"
    fi
}

setup_model "$TELUGU_MODEL_ID" "$TELUGU_MODEL_PATH"
setup_model "$ENGLISH_MODEL_ID" "$ENGLISH_MODEL_PATH"
# The lexicon is optional at runtime (letters/rules still work), so a failure here is not fatal.
setup_lexicon || echo "[!] Continuing without the Telugu lexicon"

echo "[+] Models ready in $TELUGU_MODEL_PATH and $ENGLISH_MODEL_PATH!"
