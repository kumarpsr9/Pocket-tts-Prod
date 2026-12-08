#!/usr/bin/env bash
# One-time setup: put every file Pocket-TTS needs into ./models so the service runs
# fully offline (no Hugging Face token at runtime).
#
# Files are copied from the local Hugging Face cache when present; otherwise they are
# downloaded with the `hf` CLI. Only the voice-cloning weights are gated: downloading
# them needs a one-time `hf auth login` after accepting the terms at
# https://huggingface.co/kyutai/pocket-tts. Without them the service still runs, using
# the built-in voices only.
#
# Usage: scripts/fetch_models.sh [dest_dir]   (default: ./models)
set -euo pipefail

DEST="${1:-$(cd "$(dirname "$0")/.." && pwd)/models}"
CACHE="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

# Revisions pinned to match tts/app/pocket-tts/pocket_tts/config/b6369a24.yaml
CLONE_REPO="kyutai/pocket-tts"
CLONE_REV="427e3d61b276ed69fdd03de0d185fa8a8d97fc5b"
BASE_REPO="kyutai/pocket-tts-without-voice-cloning"
BASE_REV="d4fdd22ae8c8e1cb3634e150ebeff1dab2d16df3"
VOICES=(alba marius javert jean fantine cosette eponine azelma)

mkdir -p "$DEST/embeddings"

# fetch <repo> <revision> <file in repo> <destination> [optional]
fetch() {
  local repo=$1 rev=$2 file=$3 out=$4 optional=${5:-}
  if [[ -s "$out" ]]; then
    echo "ok       $out"
    return 0
  fi
  local cached="$CACHE/models--${repo//\//--}/snapshots/$rev/$file"
  if [[ -f "$cached" ]]; then
    cp -L "$cached" "$out.part" && mv "$out.part" "$out"
    echo "copied   $out (from HF cache)"
    return 0
  fi
  if ! command -v hf >/dev/null; then
    echo "ERROR: $file not in HF cache and the 'hf' CLI is not installed (pip install -U huggingface_hub)" >&2
    [[ -n "$optional" ]] && return 0 || exit 1
  fi
  local tmp
  tmp=$(mktemp -d)
  if hf download "$repo" "$file" --revision "$rev" --local-dir "$tmp" >/dev/null; then
    mv "$tmp/$file" "$out"
    echo "download $out"
  elif [[ -n "$optional" ]]; then
    echo "WARNING: could not download $repo/$file (gated: accept the terms and run 'hf auth login')." >&2
    echo "         The service will run WITHOUT voice cloning." >&2
  else
    rm -rf "$tmp"
    exit 1
  fi
  rm -rf "$tmp"
}

fetch "$BASE_REPO" "$BASE_REV" tokenizer.model "$DEST/tokenizer.model"
fetch "$BASE_REPO" "$BASE_REV" tts_b6369a24.safetensors "$DEST/tts_b6369a24_no_clone.safetensors"
for v in "${VOICES[@]}"; do
  fetch "$BASE_REPO" "$BASE_REV" "embeddings/$v.safetensors" "$DEST/embeddings/$v.safetensors"
done
fetch "$CLONE_REPO" "$CLONE_REV" tts_b6369a24.safetensors "$DEST/tts_b6369a24.safetensors" optional

echo "Done. Models in $DEST"
