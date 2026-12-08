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
# Also fetches the Indic TTS models (public, no login) into <dest>/indian-tts.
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

# ---------------------------------------------------------------------------
# Indic TTS (indian-tts service): ONNX models from sulabhkatiyar/indic-tiny-tts-<language>, public,
# CC-BY-4.0, ~91 MB each, one female + one male voice each. Pinned revisions; mounted read-only at
# /app/models in the indian-tts container. INDIC_LANGUAGES (from the environment or .env) picks which
# to fetch; telugu and english are always fetched. Use INDIC_LANGUAGES=all for every language.
# ---------------------------------------------------------------------------
INDIC_DEST="$DEST/indian-tts"
TE_REPO="sulabhkatiyar/indic-tiny-tts-telugu"
TE_REV="135ea08dcf0ecae4c6df164598e9cc1d3091fbc4"
EN_REPO="sulabhkatiyar/indic-tiny-tts-english"
EN_REV="c2b1dd7607a2198483a7373a4d861e6663cc1c7c"
INDIC_ALL="telugu,english,assamese,bengali,gujarati,hindi,kannada,malayalam,marathi,odia,punjabi,tamil"
indic_rev() {  # plain case, not an associative array: macOS ships bash 3.2
  case $1 in
    telugu) echo $TE_REV ;;
    english) echo $EN_REV ;;
    assamese) echo 4cdae62e0adf90d01f64751dd5cb98265613ac94 ;;
    bengali) echo 7e1ca2947179f676e964de3dc9ff484c6948f71a ;;
    gujarati) echo 95992eb98bdf0c1c173752f26783410747a9e724 ;;
    hindi) echo 0ec944736087f6815201c3efc6403e58b24ae091 ;;
    kannada) echo 94eeabb26d06168ea4c9a0e5fe0b0cefa7a65bfa ;;
    malayalam) echo 4a95a196354826c52729065d46da2fa3d4d1dd31 ;;
    marathi) echo 350f922dbd6b0b6d4f54cbc26e804ce7f24bca6d ;;
    odia) echo e1791a9da17c5f9c53128823b1b3d2b4046525bf ;;
    punjabi) echo 0a5769ef4ff9ec823cd64ba6b216bd6c8f3c4ca3 ;;
    tamil) echo 17681b67fe591d4594a9d2da2efe116ce49575fd ;;
  esac
}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [[ -z "${INDIC_LANGUAGES:-}" && -f "$ROOT/.env" ]]; then
  INDIC_LANGUAGES=$(sed -n 's/^INDIC_LANGUAGES=//p' "$ROOT/.env" | tail -1 | tr -d "\"' ")
fi
INDIC_LANGUAGES=${INDIC_LANGUAGES:-telugu,english}
[[ $INDIC_LANGUAGES == all ]] && INDIC_LANGUAGES=$INDIC_ALL
TE_LEXICON_SHA256="d43ce588b3f124e538c23f40ec8e59102c4f895e3ff8e89d484d8e1312f1b003"

# fetch_public <repo> <revision> <file in repo> <destination>: HF cache, else plain HTTPS (no token).
fetch_public() {
  local repo=$1 rev=$2 file=$3 out=$4
  if [[ -s "$out" ]]; then echo "ok       $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  local cached="$CACHE/models--${repo//\//--}/snapshots/$rev/$file"
  if [[ -f "$cached" ]]; then
    cp -L "$cached" "$out.part" && mv "$out.part" "$out"
    echo "copied   $out (from HF cache)"
  else
    curl -fL --retry 3 -sS "https://huggingface.co/$repo/resolve/$rev/$file" -o "$out.part"
    mv "$out.part" "$out"
    echo "download $out"
  fi
}

for lang in $(echo "telugu,english,$INDIC_LANGUAGES" | tr ',' '\n' | awk 'NF && !seen[$0]++'); do
  rev=$(indic_rev "$lang")
  if [[ -z $rev ]]; then echo "WARNING: unknown Indic language '$lang', skipped" >&2; continue; fi
  repo="sulabhkatiyar/indic-tiny-tts-$lang"
  fetch_public "$repo" "$rev" config.json "$INDIC_DEST/$lang/config.json"
  for f in text_encoder flow_decoder vocoder; do
    fetch_public "$repo" "$rev" "onnx/$f.onnx" "$INDIC_DEST/$lang/onnx/$f.onnx"
  done
done

# Telugu transliteration lexicon (English words in Telugu text), checksum-verified.
LEX="$INDIC_DEST/translit/te.tsv"
if [[ -s "$LEX" ]]; then
  echo "ok       $LEX"
else
  fetch_public "$TE_REPO" "$TE_REV" indic_tiny_tts/textnorm/_translit/lexicon/te.tsv.gz "$LEX.gz"
  got=$( (sha256sum "$LEX.gz" 2>/dev/null || shasum -a 256 "$LEX.gz") | cut -d' ' -f1)
  if [[ "$got" == "$TE_LEXICON_SHA256" ]]; then
    gzip -dc "$LEX.gz" > "$LEX" && rm -f "$LEX.gz"
    echo "ok       $LEX (checksum verified)"
  else
    rm -f "$LEX.gz"
    echo "WARNING: Telugu lexicon checksum mismatch; English words in Telugu text will be spelled by rules" >&2
  fi
fi

echo "Done. Models in $DEST"
