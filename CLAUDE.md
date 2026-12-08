# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A production deployment wrapper around Kyutai's **pocket-tts** (CPU text-to-speech with optional voice cloning) that runs **fully offline**: model files come from a mounted `./models` dir, voices from a mounted `./voices` dir, and `HF_HUB_OFFLINE=1` is set. No Hugging Face token at runtime.

Two layers:
1. **Deployment / API layer** (owned by this repo): `docker-compose.yml`, `nginx/`, `tts/Dockerfile`, `tts/app/main.py`, `scripts/fetch_models.sh`, `voices/`.
2. **Vendored upstream library**: `tts/app/pocket-tts/`, installed editable into the image and left unmodified. It has its own `AGENTS.md` (architecture, streaming/stateful-module design, ruff line length 100). Read it before touching `pocket_tts/`; prefer doing customization in `main.py`.

## Commands

```bash
scripts/fetch_models.sh          # one-time: fill ./models (copies from ~/.cache/huggingface if present, else `hf download`)
docker compose up -d --build     # .env is optional
docker compose logs -f pocket-tts

curl localhost:8086/gen/voices
curl -X POST localhost:8086/gen/save -H 'Content-Type: application/json' \
  -d '{"id":"welcome_001","text":"Hello","folder_name":"announcements","voice":"edtech"}'
# -> served at localhost:8086/output/announcements/welcome_001.mp3
```

Tests exist only for the vendored library: `cd tts/app/pocket-tts && uv run pytest -n 3 -v` (single file: `uv run pytest tests/test_python_api.py -v`). There are no tests for `main.py`; verify it by running the container with `--network none` and calling the endpoints via `docker exec`.

## Architecture

```
client -> nginx :8086
            /gen/*    -> pocket-tts:8000/ (prefix stripped, 600s proxy timeout)
            /output/* -> static files from ./output (1y immutable cache)
          pocket-tts :8000 (FastAPI, WEB_CONCURRENCY workers, default 8)
            POST /tts   -> MP3 returned in the response body (nothing written to disk)
            POST /save  -> normalize + OUTPUT_GAIN, atomic write to output/<folder_name>/<id>.mp3
            GET  /, /health, /voices
```

- **Offline model loading**: `main.py` rewrites the packaged `pocket_tts/config/b6369a24.yaml` into a temp YAML pointing at `/models/...` and passes it to `TTSModel.load_model(config=...)`. Expected files: `tokenizer.model`, `tts_b6369a24.safetensors` (voice cloning, gated on HF), `tts_b6369a24_no_clone.safetensors`, `embeddings/<name>.safetensors` (built-in voices). The HF revisions in `fetch_models.sh` must match the pinned ones in that YAML.
- **Clone vs no-clone mode** is decided by whether the cloning weights file exists; `main.py` sets `has_voice_cloning` itself because the library only detects this on a failed download. Without it, `.wav` voices are skipped and only `.safetensors` voices work.
- **Voices are an allow-list** built at startup: built-ins from `/models/embeddings`, then `/voices/<name>.{wav,mp3,flac,ogg,safetensors}` (custom overrides built-in). Requests use the name (`clone`); `clone.wav` is accepted for old clients. Never pass user input to `get_state_for_audio_prompt` directly: it accepts URLs and arbitrary paths. Adding a voice = drop a file in `./voices` and restart (no rebuild).
- **Concurrency**: the model is not thread-safe, so each worker serializes inference with `MODEL_LOCK`; parallelism comes from uvicorn worker processes, each holding its own model (~470 MB) and voice cache. `torch.set_num_threads(1)` is set by the library.
- `./output` is bind-mounted into both containers; output paths are validated (`ID_RE`, `FOLDER_RE`, plus a resolve check) to stay inside it.
- Intentional tuning: `/tts` wraps text as `f"...{text}..."`, `/save` as `f".{text}."`; only `/save` applies the volume boost.
- **Output formats**: both endpoints take optional `format` (`mp3` default, `wav`, `flac`, `opus`, `pcm`, `mulaw`, `alaw`) and `sample_rate` (8000–48000, model native 24000). `encode_audio()` resamples with soxr and encodes once from the float samples; never transcode between formats.
- **Tuning** is env-driven (`.env.example` lists all, with presets): `tts/app/entrypoint.sh` resolves `WEB_CONCURRENCY` (`auto` uses CPU affinity + cgroup quota, not `nproc`, which returns `OMP_NUM_THREADS`), preloads jemalloc (`USE_JEMALLOC`), and passes `MAX_CONNECTIONS_PER_WORKER` to uvicorn. `TORCH_THREADS` and `QUEUE_TIMEOUT_SECONDS` (503 when a worker stays busy) are applied in `main.py`. Each worker needs ~1.1 GB RAM; containers killed with exit 137 / `OOMKilled` mean too many workers for the memory.
- Keep torch versions in `tts/Dockerfile` (CPU wheel index) and `requirements.txt` aligned.
