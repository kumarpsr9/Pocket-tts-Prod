# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A production deployment wrapper around Kyutai's **pocket-tts** (CPU text-to-speech with optional voice cloning) that runs **fully offline**: model files come from a mounted `./models` dir, voices from a mounted `./voices` dir, and `HF_HUB_OFFLINE=1` is set. No Hugging Face token at runtime.

Two layers:
1. **Deployment / API layer** (owned by this repo): `docker-compose.yml`, `nginx/`, `tts/Dockerfile`, `tts/app/{main,cache}.py`, `tts/app/entrypoint.sh`, `scripts/fetch_models.sh`, `voices/`. `README.md` is the user-facing API/deployment doc and `.env.example` lists every setting; update both when changing request fields, formats or env vars.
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

Tests exist only for the vendored library: `cd tts/app/pocket-tts && uv run pytest -n 3 -v` (single file: `uv run pytest tests/test_python_api.py -v`). There are no tests for `main.py`/`cache.py`. To verify, build the image (`docker build -t pocket-tts-prod:test tts`) and run it on an `--internal` Docker network (no internet, proves offline operation) alongside a `redis:7.4-alpine` container with network alias `redis`, with `WEB_CONCURRENCY=1`; call the endpoints via `docker exec` since internal networks don't publish ports. `cache.py` can be tested without loading the model (`docker run ... pocket-tts-prod:test python script.py` with a stub generator), which matters on Docker Desktop: its VM is ~8 GB and each model worker needs ~1.1 GB.

## Architecture

```
client -> nginx :8086   (container 3; / = frontend/ Voice Studio, /docs.html = API reference)
            /gen/*    -> pocket-tts:8000/ (prefix stripped, keepalive upstream, 600s timeout)
            /output/* -> static files from ./output (1y immutable cache)
          pocket-tts :8000   (container 1: FastAPI, WEB_CONCURRENCY workers, default 8)
            POST /tts   -> audio in the response body, any format (nothing written to disk)
            POST /save  -> normalize + OUTPUT_GAIN, atomic write to output/<folder_name>/<id>.<ext>
            GET  /, /health, /voices    POST /voices -> multipart upload, saved as voices/<name>.wav
          redis :6379   (container 2, pocket-tts-redis: audio cache, no host port, in-memory LRU)
```

- **Offline model loading**: `main.py` rewrites the packaged `pocket_tts/config/b6369a24.yaml` into a temp YAML pointing at `/models/...` and passes it to `TTSModel.load_model(config=...)`. Expected files: `tokenizer.model`, `tts_b6369a24.safetensors` (voice cloning, gated on HF), `tts_b6369a24_no_clone.safetensors`, `embeddings/<name>.safetensors` (built-in voices). The HF revisions in `fetch_models.sh` must match the pinned ones in that YAML.
- **Clone vs no-clone mode** is decided by whether the cloning weights file exists; `main.py` sets `has_voice_cloning` itself because the library only detects this on a failed download. Without it, `.wav` voices are skipped and only `.safetensors` voices work.
- **Voices are an allow-list** of files on disk: built-ins from `/models/embeddings`, then `/voices/<name>.{wav,mp3,flac,ogg,safetensors}` (custom overrides built-in). `load_voice()` re-checks the file (stat; re-hash only when mtime/size/inode change) on every request and `/voices` re-scans, so voices added by another worker or by hand work without a restart; `VOICE_CACHE` is keyed by checksum. Requests use the name (`clone`); `clone.wav` is accepted for old clients; lookups only accept `VOICE_NAME_RE` names. Never pass user input to `get_state_for_audio_prompt` directly: it accepts URLs and arbitrary paths.
- **Voice upload** `POST /voices` (multipart `name`, `file`, `overwrite`; optional `VOICE_UPLOAD_TOKEN` bearer): decodes with soundfile, mono, min `VOICE_MIN_SECONDS`, trims to `VOICE_MAX_SECONDS`, resamples to 24 kHz and stores 16-bit PCM `voices/<name>.wav` atomically (the library's WAV reader only handles 16-bit PCM), deleting other-extension files of that name. `./voices` is therefore mounted read-write, and nginx has an exact `location = /gen/voices` with `client_max_body_size 25m` (the rest of `/gen/` stays 1 MB).
- **Concurrency**: the model is not thread-safe, so each worker serializes inference with `MODEL_LOCK`; parallelism comes from uvicorn worker processes, each holding its own model (~470 MB weights, ~1.1 GB RSS) and voice-state cache. The library calls `torch.set_num_threads(1)` at import; `main.py` re-applies `TORCH_THREADS` after importing it.
- `./output` is bind-mounted into both containers; output paths are validated (`ID_RE`, `FOLDER_RE`, plus a resolve check) to stay inside it.
- Intentional tuning: `/tts` wraps text as `f"...{text}..."`, `/save` as `f".{text}."`; only `/save` applies the volume boost.
- **Output formats**: both endpoints take optional `format` (`mp3` default, `wav`, `flac`, `opus`, `pcm`, `mulaw`, `alaw`) and `sample_rate` (8000–48000, model native 24000). `encode_audio()` resamples with soxr and encodes once from the float samples; never transcode between formats.
- **Audio cache** (`tts/app/cache.py`): Redis, key = SHA-256 of JSON `{CACHE_VERSION, MODEL_ID, voice file SHA-256, normalized model text (incl. the `...`/`.` wrapping), gain, format, rate}`; the same JSON is stored with the audio and compared on hit. Single-flight via a Redis lock; fail-open with a 30 s back-off. Bump `CACHE_VERSION` whenever the audio produced for the same inputs changes (text wrapping, gain logic, encoder settings), or stale audio will be served. `/tts` passes `gain=None`, `/save` passes `OUTPUT_GAIN`. Indic TTS has a C++ port of the same cache (`indian-tts/tts-service/src/audio_cache.cpp`, hiredis + OpenSSL, keys `indic:audio:*`, settings `INDIC_CACHE_*`/`INDIC_REDIS_URL`); its key includes the effective Indic config and the SHA-256 of every loaded model file, and `AudioCache::kVersion` must be bumped when synthesis output changes for the same inputs.
- **Settings: one `.env` for the whole stack** (`.env.example` is the commented template, in Server / Pocket TTS / Indic TTS sections). `docker-compose.yml` has no `environment:` blocks: pocket-tts and indian-tts load `.env` via `env_file`, and the only `${...}` left are Docker-level values (ports, cpus/mem_limit, build args, Redis maxmemory) with fallbacks. indian-tts's image sets `CONFIG_ENV_PREFIX=INDIC_`, so it reads only `INDIC_<KEY>` (its `TTSConfig` keys) and never Pocket's unprefixed `DEFAULT_VOICE`; therefore no host-port or compose-level variable may be named `INDIC_<config key>` (hence `INDIC_HOST_PORT`, not `INDIC_PORT`). nginx's Pocket upstream uses `server pocket-tts:8000 resolve` (zone + resolver), otherwise a recreated pocket-tts container gives 502 until nginx restarts.
- **Tuning** is env-driven (`.env.example` lists all, with presets): `tts/app/entrypoint.sh` resolves `WEB_CONCURRENCY` (`auto` uses CPU affinity + cgroup quota, not `nproc`, which returns `OMP_NUM_THREADS`), preloads jemalloc (`USE_JEMALLOC`), and passes `MAX_CONNECTIONS_PER_WORKER` to uvicorn. `TORCH_THREADS` and `QUEUE_TIMEOUT_SECONDS` (503 when a worker stays busy) are applied in `main.py`. Each worker needs ~1.1 GB RAM; containers killed with exit 137 / `OOMKilled` mean too many workers for the memory.
- Keep torch versions in `tts/Dockerfile` (CPU wheel index) and `requirements.txt` aligned.
- **Frontend** (`frontend/`, served by nginx at `/`, no build step): `index.html`/`app.js` is the Voice Studio for both engines (the Indic language list comes from `/indic/health`); `docs.html`/`docs.css`/`docs.js` is the developer API reference. When an endpoint, request field, header, default or error changes, update `docs.html` too (it is hand-written, not generated).
