# Pocket-TTS Production

CPU text-to-speech API with voice cloning, built on [Kyutai pocket-tts](https://huggingface.co/kyutai/pocket-tts).
Runs fully offline: models and voices are read from local folders, so no Hugging Face token is needed once it's set up.

- **Voice cloning** from a short `.wav` sample (`voices/edtech.wav` is the default voice, `voices/clone.wav` is also included)
- **Output formats**: MP3 (default), WAV, FLAC, Opus, raw PCM, G.711 μ-law / A-law, at 8–48 kHz
- **CPU only**: no GPU needed. Scales with CPU cores (1 worker per core).
- **Redis audio cache**: repeated texts (IVR prompts, greetings, lessons) are returned instantly instead of being generated again.

```
client ──> nginx :8086 ──/gen/*────> pocket-tts API :8000  (FastAPI, N workers) ──> Redis (audio cache)
                        └─/output/*─> saved audio files (./output)
```

---

## API

Base URL through nginx: `http://<server>:8086/gen`. The API also listens directly on `http://<server>:8000`.

**Web console and developer docs** (served by nginx from `./frontend`):

| URL | What |
|---|---|
| `http://<server>:8086/` | Voice Studio: try both engines, every voice, format and language |
| `http://<server>:8086/docs.html` | **API reference** for Pocket TTS (`/gen/`) and Indic TTS (`/indic/`): every endpoint, field, response header and error, with curl, JavaScript and Python examples |
| `http://<server>:8086/indic/` | Indic TTS API (Telugu, Indian English, Hindi, Tamil, Kannada and 7 more languages) |

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/tts` | Generate speech and return the audio in the response (nothing stored) |
| `POST` | `/save` | Generate speech, save to `output/<folder_name>/<id>.<ext>`, return its URL |
| `GET` | `/voices` | Available voices, formats and sample rates |
| `GET` | `/health` | `{"status":"ok","voice_cloning":true,"cache":"ok"}` |

### Request fields (both endpoints)

| Field | Required | Default | Notes |
|---|---|---|---|
| `id` | yes | | Letters, digits, `_` `-` `.`, max 128. Used as the file name. |
| `text` | yes | | Max 5000 characters (`MAX_TEXT_CHARS`) |
| `voice` | no | `edtech` | A voice name from `/voices`. `edtech.wav` style is also accepted. |
| `format` | no | `mp3` | See [Output formats](#output-formats) |
| `sample_rate` | no | `24000` | 8000, 16000, 22050, 24000, 44100, 48000 |
| `folder_name` | `/save` only | | e.g. `announcements` or `course/unit1` (up to 5 levels) |
| `cache` | no | `true` | Set `false` to skip the audio cache (for texts with personal data) |

### Examples

```bash
# MP3 file saved on the server (default format)
curl -X POST http://localhost:8086/gen/save -H 'Content-Type: application/json' \
  -d '{"id":"welcome_001","text":"Welcome to the course.","folder_name":"announcements"}'
# {"status":"success","id":"welcome_001","voice":"edtech","format":"mp3","sample_rate":24000,
#  "file_path":"output/announcements/welcome_001.mp3","url":"/output/announcements/welcome_001.mp3",
#  "cache":"MISS"}
# Download: http://localhost:8086/output/announcements/welcome_001.mp3

# Audio returned directly, telephony format (8 kHz A-law)
curl -X POST http://localhost:8086/gen/tts -H 'Content-Type: application/json' \
  -d '{"id":"call_01","text":"Hello, how can I help you?","format":"alaw","sample_rate":8000}' \
  -o call_01.alaw

# WAV at 16 kHz with the other cloned voice
curl -X POST http://localhost:8086/gen/tts -H 'Content-Type: application/json' \
  -d '{"id":"bot_01","text":"Your order has shipped.","voice":"clone","format":"wav","sample_rate":16000}' \
  -o bot_01.wav
```

`/tts` responses include the headers `X-Audio-Format`, `X-Sample-Rate` and `X-Cache`. For raw formats the
`Content-Type` also carries the rate, for example `audio/PCMA;rate=8000;channels=1`.

Errors: `400` unknown voice, `422` invalid field (with the reason), `503` server busy (retry after `Retry-After` seconds), `500` generation failed.

---

## Output formats

Every format is encoded once, directly from the model's audio (resampled first if you ask for a different rate). There is no intermediate WAV or MP3 step.

| `format` | Container / codec | File ext | Content-Type | Best for |
|---|---|---|---|---|
| `mp3` *(default)* | MP3 | `.mp3` | `audio/mpeg` | General use, browsers, saved files |
| `wav` | WAV, 16-bit PCM | `.wav` | `audio/wav` | Editing, systems that need WAV |
| `flac` | FLAC, lossless | `.flac` | `audio/flac` | Archival, lossless but smaller than WAV |
| `opus` | Ogg Opus | `.ogg` | `audio/ogg` | Internet / WebRTC voice bots (smallest size for the quality) |
| `pcm` | Raw 16-bit little-endian, mono | `.pcm` | `audio/L16;rate=…` | Voice-bot pipelines, ASR, streaming SDKs |
| `mulaw` | Raw G.711 μ-law, mono | `.ulaw` | `audio/PCMU;rate=…` | Telephony: Twilio media streams, US/Japan SIP |
| `alaw` | Raw G.711 A-law, mono | `.alaw` | `audio/PCMA;rate=…` | Telephony: India/Europe SIP and IVR (Exotel, Asterisk) |

**Sample rate** (`sample_rate`, in Hz):

| Rate | Use |
|---|---|
| `8000` | Phone calls (use with `mulaw` / `alaw`) |
| `16000` | Voice bots, wideband VoIP, speech recognition |
| `24000` | Model native rate, best quality and no resampling (default) |
| `22050`, `44100`, `48000` | Media and players that need these rates |

`opus` only supports 8000, 16000, 24000 and 48000. Raw formats (`pcm`, `mulaw`, `alaw`) have no header, so
the receiver must already know the rate. It is returned in `Content-Type`, `X-Sample-Rate`, and the `/save` response.

Server-wide defaults can be changed with `DEFAULT_FORMAT` and `DEFAULT_SAMPLE_RATE` in `.env`, for example
`DEFAULT_FORMAT=alaw` and `DEFAULT_SAMPLE_RATE=8000` for a telephony-only deployment. Requests can still override them.

---

## Audio cache (Redis)

Generating audio takes seconds of CPU time; a cache hit takes about a millisecond. Every result is stored in Redis
under a **SHA-256 checksum** of everything that affects the output:

```
key = SHA-256( text (normalized) + voice file checksum + format + sample_rate + gain + model + cache version )
```

- **Same text, same settings → HIT**, whatever the request `id`. Telecalling scripts and IVR prompts are generated once.
- **Any change → MISS**: a different voice, format, rate or text gets its own entry. Replacing a voice file
  (e.g. `voices/edtech.wav`) changes its checksum, so old audio for that voice is never served.
- **No wrong audio, even on a collision**: the inputs are stored with the audio and compared on every hit.
- **Bursts are generated once**: if many identical requests arrive together, one generates and the others wait for its result.
- **Text normalization**: spaces are collapsed and Unicode is normalized before hashing. Case and punctuation are kept,
  because they change how the speech sounds.
- **Fail-safe**: if Redis is down, requests are generated normally (`X-Cache: BYPASS`) and Redis is retried after 30 s.

Cache status is shown on every response: `X-Cache` header on `/tts`, `"cache"` field on `/save`:

| Value | Meaning |
|---|---|
| `HIT` | Returned from the cache |
| `MISS` | Generated now, then stored |
| `BYPASS` | Cache not used (`"cache": false`, `CACHE_ENABLED=0`, or Redis unavailable) |

**Privacy:** cached entries contain the text. Send `"cache": false` for texts with personal data (names, numbers,
amounts). Entries expire after `CACHE_TTL_SECONDS` (7 days by default). Redis is not published on any host port.

**Memory:** Redis keeps at most `REDIS_MAXMEMORY` and removes the least-recently-used entries beyond that.
2 GB holds roughly 50,000 short MP3 clips. The cache is in memory only and starts empty after a Redis restart.

---

## Voices

- Built-in voices: `alba`, `marius`, `javert`, `jean`, `fantine`, `cosette`, `eponine`, `azelma`
- Cloned voices: every `.wav` / `.mp3` / `.flac` / `.ogg` file in `./voices`, named after the file (`voices/edtech.wav` → `edtech`)

**Add a cloned voice:** copy a clean 5–30 second recording of one speaker to `voices/<name>.wav`, then
`docker compose restart pocket-tts`. No rebuild is needed. Add it to `PRELOAD_VOICES` so its first request isn't slower.

Voice cloning needs the voice-cloning model file (`models/tts_b6369a24.safetensors`). Without it the service
still runs, but only the built-in voices work and `/health` shows `"voice_cloning": false`.

---

## Deployment

### 1. Requirements

- Linux server (x86-64) or a Mac with Docker Desktop
- Docker with Docker Compose v2.24+
- About 1.1 GB RAM per worker, plus 2 GB
- About 500 MB disk for models, plus the Docker image

### 2. Get the code and models (one time)

```bash
git clone <this repo> Pocket-tts-Prod && cd Pocket-tts-Prod
scripts/fetch_models.sh            # fills ./models (about 450 MB)
```

The script copies files from the local Hugging Face cache if they are there, otherwise it downloads them with the `hf` CLI
(`pip install -U huggingface_hub`). Everything is public **except the voice-cloning weights**, which are gated:

1. Accept the terms at https://huggingface.co/kyutai/pocket-tts with a Hugging Face account.
2. Run `hf auth login` once on the machine running the script.

That token is only needed for this one download. The running service never contacts Hugging Face (`HF_HUB_OFFLINE=1`).
On a server without internet access, copy the folder from a machine that already has it:

```bash
rsync -a models/ user@server:/path/to/Pocket-tts-Prod/models/
```

`models/` is git-ignored. Don't commit the weights.

### 3. Configure

```bash
cp .env.example .env               # every setting is optional; edit what you need
```

| Setting | Default | Meaning |
|---|---|---|
| `WEB_CONCURRENCY` | `8` | Worker processes = requests generated at the same time. A number, or `auto` |
| `TORCH_THREADS` | `1` | CPU threads per worker. Keep 1 when workers ≈ cores |
| `QUEUE_TIMEOUT_SECONDS` | `300` | Max wait for a free worker before a `503` |
| `MAX_CONNECTIONS_PER_WORKER` | *(empty)* | Optional: reject with `503` above this many open connections per worker |
| `USE_JEMALLOC` | `1` | Faster memory allocator for PyTorch |
| `POCKET_CPUS` / `POCKET_MEMORY` | `0` (no limit) | Docker CPU and memory caps, e.g. `31` / `64g` |
| `POCKET_START_PERIOD` | `180s` | Healthcheck grace time while workers load |
| `DEFAULT_VOICE` | `edtech` | Voice used when a request has no `voice` |
| `PRELOAD_VOICES` | `edtech,clone` | Voices prepared at startup |
| `DEFAULT_FORMAT` | `mp3` | Format used when a request has no `format` |
| `DEFAULT_SAMPLE_RATE` | `24000` | Rate used when a request has no `sample_rate` |
| `MAX_TEXT_CHARS` | `5000` | Max text length per request |
| `OUTPUT_GAIN` | `2.0` | `/save` volume: peak-normalized, then multiplied and clipped. Use `1.0` for no boost |
| `LOG_LEVEL` | `INFO` | |
| `CACHE_ENABLED` | `1` | Redis audio cache on/off |
| `CACHE_TTL_SECONDS` | `604800` | Cache entry lifetime (7 days). `0` = keep until evicted |
| `CACHE_MAX_ITEM_BYTES` | `10485760` | Results larger than this (10 MB) aren't cached |
| `REDIS_MAXMEMORY` | `2gb` | Redis memory limit; least-recently-used audio is evicted beyond it |
| `REDIS_URL` | `redis://redis:6379/0` | Use an external Redis instead of the bundled one |

### 4. Start

```bash
docker compose up -d --build
docker compose logs -f pocket-tts  # wait for "Pocket-TTS ready" once per worker
curl http://localhost:8086/gen/health
```

Update after code changes: `git pull && docker compose up -d --build`. After adding voices or changing `.env`: `docker compose up -d`.

### Sizing

Each worker generates one request at a time on one CPU core and uses about 1.1 GB RAM. More requests
wait in a queue, and any request still waiting after `QUEUE_TIMEOUT_SECONDS` gets a `503`. A GPU doesn't help
this model: it is small, generates one 80 ms frame at a time, and has no batching. Add CPU cores or servers instead.

**Production: 32-core Xeon, 128 GB RAM**

```ini
WEB_CONCURRENCY=30
POCKET_CPUS=31
POCKET_MEMORY=64g
POCKET_START_PERIOD=300s
TORCH_THREADS=1
REDIS_MAXMEMORY=8gb
```

This gives 30 requests generating at once using about 33 GB RAM, plus up to 8 GB of cached audio. Check the real core count first with
`lscpu | grep -E "Core|Socket|Thread"`. If the 32 are 16 physical cores × 2 threads, use `WEB_CONCURRENCY=15`.
Don't use `auto` on hyper-threaded servers, because it counts logical CPUs.

**Development: MacBook (Docker Desktop, 8 GB VM)**

```ini
WEB_CONCURRENCY=4
POCKET_MEMORY=6g
```

If a container stops with exit code `137` (`OOMKilled`), there are too many workers for the memory available.
Lower `WEB_CONCURRENCY` or give Docker Desktop more memory (Settings → Resources).

**More capacity:** run the same stack on more servers behind a load balancer. Copy `models/` and `voices/` to each one.
Point every server's `REDIS_URL` at one shared Redis so a text generated on one server is a cache hit on all of them.
If clients download saved files, `./output` must be shared storage (NFS or similar), or upload files to object storage.

### Ports and security

- `8086`: nginx (API under `/gen/`, saved files under `/output/`). Expose this one.
- Redis: not published on the host; only the API container can reach it.
- `8000`: the API directly. Firewall it, or remove the `ports:` entry for `pocket-tts` in `docker-compose.yml`, if clients should only go through nginx.
- The API has no authentication. Put it on a private network or add auth at a gateway before exposing it to the internet.
- Saved files are served with a 1-year cache header. Use a new `id` when the content changes, instead of overwriting.

---

## Project layout

```
docker-compose.yml        pocket-tts API + nginx
.env.example              all settings with presets
nginx/conf.d/             reverse proxy and static /output
scripts/fetch_models.sh   one-time model setup
models/                   model weights (git-ignored, mounted read-only)
voices/                   voice samples for cloning (mounted read-only)
output/                   files written by /save (served by nginx)
tts/Dockerfile            CPU-only image
tts/app/main.py           FastAPI service
tts/app/cache.py          Redis audio cache (SHA-256 keys)
tts/app/entrypoint.sh     worker count / tuning from environment
tts/app/pocket-tts/       upstream pocket-tts library (vendored, unmodified)
```

Model license and voice-cloning terms: see https://huggingface.co/kyutai/pocket-tts.
