# Indic Tiny TTS Microservice (C++20 ONNX Runtime)

High-performance, ultra-low-latency speech synthesis service implemented in **modern C++20** using **ONNX Runtime**. This microservice runs Torch-free ONNX acoustic and neural vocoder graphs for Indic languages.

> [!NOTE]
> For the legacy implementation, switch to the `python` branch (`git checkout python`). The `main` branch is the production C++20 ONNX Runtime microservice.

---

## 🌟 Highlights

- **Pure C++20 Engine**: Native compiled binary without interpreter overhead.
- **ONNX Runtime Backend**: Runs `text_encoder.onnx`, 4-step Euler ODE flow matching `flow_decoder.onnx`, and `vocoder.onnx` directly via ONNX Runtime C++ API.
- **Sub-150ms Synthesis Latency**: Direct vectorised ISTFT with periodic Hann window and NOLA overlap-add normalization in native C++.
- **Models Supported**:
  - **Telugu**: [sulabhkatiyar/indic-tiny-tts-telugu](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-telugu) (Default Speed: **1.1X**)
  - **English**: [sulabhkatiyar/indic-tiny-tts-english](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-english) (Default Speed: **1.0X**)
- **Voices**: Female & Male voices for both languages (`indic-te-female`, `indic-te-male`, `indic-en-female`, `indic-en-male`).
- **OpenAI Compatible**: Direct drop-in replacement for `/v1/audio/speech`.
- **Stand-alone CLI Tool**: Test and generate speech directly from the terminal without launching the server.
- **Web Playground**: Browser UI at **http://localhost:8000/playground/** to try voices, languages, speed and seed.

---

## 🏗️ Architecture

```
User / REST Client
       │
       ▼
 ┌─────────────┐
 │ tts_server  │  (C++20 HTTP REST API via cpp-httplib & nlohmann/json)
 └──────┬──────┘
        │
 ┌──────▼─────────────────────────────────────────────────────────────┐
 │ SingleModelEngine                                                  │
 │                                                                    │
 │  1. UTF-8 Character Tokenizer (c:<char> with Matcha blank padding) │
 │  2. text_encoder.onnx  ──> mu_x, logw, cond                        │
 │  3. Duration & Length Regulation (Euler ODE time-span)             │
 │  4. flow_decoder.onnx  ──> 4-step Euler ODE vector field solve     │
 │  5. Mel denormalization (mel_mean, mel_std)                        │
 │  6. vocoder.onnx       ──> Complex STFT spectrogram (real, imag)   │
 │  7. Vectorised 1024-point IRFFT & Hann overlap-add (24 kHz PCM)    │
 └──────┬─────────────────────────────────────────────────────────────┘
        │
        ▼
   audio/wav (24,000 Hz, 16-bit Mono PCM)
```

---

## 🚀 Quick Start

### 1. Build

Prerequisites: A C++20 compatible compiler (`g++ >= 11` or `clang++ >= 13`) and `cmake >= 3.20`.

```bash
chmod +x build.sh run_onnx.sh scripts/*.sh
./build.sh
```

This compiles:
- `./build/tts_server`: High-performance HTTP server
- `./build/tts_cli`: Command-line speech synthesis tool

### 2. Command-Line Interface (CLI)

Generate audio directly with the CLI:

```bash
# Telugu synthesis (default speed: 1.1x)
./build/tts_cli "నమస్కారం, మీరు ఎలా ఉన్నారు?" --lang telugu --speed 1.1 --voice female --out telugu.wav

# English synthesis (default speed: 1.0x)
./build/tts_cli "Hello and welcome to AI Space speech service." --lang english --speed 1.0 --voice female --out english.wav
```

### 3. Run the HTTP Microservice

```bash
./run_onnx.sh
# Server starts on 0.0.0.0:8000
```

### 4. Web Playground

Once the server is running, open **http://localhost:8000/playground/** (`http://localhost:8000/` redirects there).

- Type text or pick a sample, choose language (or auto-detect), voice, speed and an optional seed, then press **Synthesize** (or Ctrl/Cmd+Enter).
- The page plays the audio, offers a WAV download, shows round-trip latency and real-time factor, and displays the equivalent `curl` request.
- It is a single static file, `web/index.html`, with no external dependencies. It calls `/health`, `/v1/voices` and `/v1/synthesize` on the same server.
- The URL path and the folder it is served from come from `config.onnx.env`:
  - `PLAYGROUND_BASE_URL` (default `/playground`; leave empty to disable)
  - `PLAYGROUND_DIR` (default `web`)

  For example, `PLAYGROUND_BASE_URL=/ui` serves it at `http://localhost:8000/ui/`.

---

## 📡 API Reference

All routes are defined in `src/main.cpp`. The server listens on `HOST:PORT` (default `0.0.0.0:8000`).

### Endpoint Summary

| Method | Path | Purpose | Request Body (JSON) | Response |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/health` | Health check | — | JSON status; `200` when both models are loaded, `503` otherwise |
| `GET` | `/v1/voices` | List available voices | — | JSON list of the 4 voices |
| `POST` | `/v1/audio/speech` | OpenAI-compatible speech | `input` *(required)*, `model`, `voice`, `speed` | `audio/wav` (24 kHz, 16-bit mono) |
| `POST` | `/v1/synthesize` | Custom synthesis | `text` *(required)*, `language`, `voice`, `speed`, `seed` | `audio/wav` (24 kHz, 16-bit mono) |
| `POST` | `/v1/normalize/telugu` | Mixed Telugu/English/number text → Telugu words (no audio) | `text` *(required)* | `application/json` |
| `OPTIONS` | `*` | CORS preflight | — | `204 No Content` |
| `GET` | `/playground/` | Web playground UI (path set by `PLAYGROUND_BASE_URL`) | — | `text/html` |
| `GET` | `/` | Redirects to the playground (when enabled) | — | `302` |

**Request rules**

- **Language selection:**
  - `/v1/audio/speech`: if `model` or `voice` contains `english`/`en`, English is used; if it contains `telugu`/`te`, Telugu. Otherwise the language is detected from the text: Telugu script means Telugu, anything else English.
  - `/v1/synthesize`: `language` (`telugu` / `english`) picks the model directly. If it is omitted, the same detection is used.
- **Voice:** `male` if the voice string contains `male` but not `female`; otherwise `female`.
- **Speed:** optional multiplier. If omitted, it defaults to `TELUGU_DEFAULT_SPEED` (1.1) or `ENGLISH_DEFAULT_SPEED` (1.0).
- **Seed** (`/v1/synthesize` only): fixes the noise for reproducible output. If omitted, the seed is `42`, so output is deterministic by default.
- **Errors:** `400` with `{"error": "..."}` when `input`/`text` is missing; `500` with `{"error": "..."}` on synthesis failure.
- **CORS:** every response sends `Access-Control-Allow-Origin: *`.

### 1. Health Check
`GET /health`

```bash
curl http://localhost:8000/health
# Playground: http://localhost:8000/playground/
```

**Response:**
```json
{
  "status": "healthy",
  "backend": "onnx-cpp20",
  "device": "cpu",
  "sample_rate": 24000,
  "telugu_speed_default": 1.1,
  "english_speed_default": 1.0,
  "models_loaded": {
    "telugu": true,
    "english": true
  }
}
```

### 2. List Available Voices
`GET /v1/voices`

```bash
curl http://localhost:8000/v1/voices
```

**Response:**
```json
{
  "voices": [
    {
      "id": "indic-te-female",
      "name": "Telugu Female (Padmavathi)",
      "language": "telugu",
      "locale": "te-IN",
      "gender": "female",
      "default_speed": 1.1,
      "model_repo": "sulabhkatiyar/indic-tiny-tts-telugu"
    },
    {
      "id": "indic-te-male",
      "name": "Telugu Male (Venkatesh)",
      "language": "telugu",
      "locale": "te-IN",
      "gender": "male",
      "default_speed": 1.1,
      "model_repo": "sulabhkatiyar/indic-tiny-tts-telugu"
    },
    {
      "id": "indic-en-female",
      "name": "Indian English Female",
      "language": "english",
      "locale": "en-IN",
      "gender": "female",
      "default_speed": 1.0,
      "model_repo": "sulabhkatiyar/indic-tiny-tts-english"
    },
    {
      "id": "indic-en-male",
      "name": "Indian English Male",
      "language": "english",
      "locale": "en-IN",
      "gender": "male",
      "default_speed": 1.0,
      "model_repo": "sulabhkatiyar/indic-tiny-tts-english"
    }
  ]
}
```

### 3. OpenAI Compatible Speech Endpoint
`POST /v1/audio/speech`

```bash
curl -X POST http://localhost:8000/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "indic-tiny-tts-telugu",
    "input": "హలో, నమస్కారం!",
    "voice": "female"
  }' \
  --output speech_telugu.wav
```

### 4. Custom Synthesize Endpoint
`POST /v1/synthesize`

```bash
curl -X POST http://localhost:8000/v1/synthesize \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Artificial intelligence speech synthesis in modern C++20.",
    "language": "english",
    "voice": "female",
    "speed": 1.0,
    "seed": 42
  }' \
  --output speech_english.wav
```

### 5. Mixed Text → Telugu Words
`POST /v1/normalize/telugu`

The Telugu model cannot read digits or Latin letters, and `/v1/synthesize` skips them silently. This endpoint rewrites
them as Telugu words; send its `text` to `/v1/synthesize` with `"language": "telugu"`.

```bash
curl -X POST http://localhost:8000/v1/normalize/telugu \
  -H "Content-Type: application/json" \
  -d '{"text": "నేను ఈ రోజు office కి వెళ్తున్నాను, meeting 10:30 కి ఉంది. Fees ₹1,500."}'
```
```json
{"english_words":{"letters":0,"lexicon":3,"rules":0},"language":"telugu",
 "text":"నేను ఈ రోజు ఆఫీస్ కి వెళ్తున్నాను, మీటింగ్ పది గంటల ముప్పై నిమిషాలు కి ఉంది. ఫీస్ వెయ్యి ఐదు వందలు రూపాయలు."}
```

- **English words**: looked up in the reference runtime's translit-1.2 Telugu lexicon (5,754 words, fetched by
  `scripts/setup_models.sh`); acronyms (no vowel, e.g. `ATM`, `BJP`) are spelled with letter names; other unknown
  words go through approximate spelling rules. `english_words` counts how each was resolved.
- **Numbers**: integers in the Indian system (`1,00,000` → ఒక లక్ష); leading zeros and more than 9 digits are read
  digit by digit. Decimals (పాయింట్), `%` (శాతం), `₹` (రూపాయలు), `$` (డాలర్లు) and `hh:mm` (గంటల … నిమిషాలు) are read;
  other `/` `:` forms are read number by number.

---

## ⚙️ Configuration (`config.onnx.env`)

Configuration can be customized via `config.onnx.env` or shell environment variables:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HOST` | `0.0.0.0` | Server bind host address |
| `PORT` | `8000` | Server listen port |
| `BACKEND` | `onnx` | Active engine backend (`onnx` C++20) |
| `DEVICE` | `cpu` | Target execution device (`cpu`) |
| `TELUGU_MODEL_PATH` | `models/telugu` | Telugu model directory |
| `ENGLISH_MODEL_PATH` | `models/english` | English model directory |
| `TELUGU_DEFAULT_SPEED`| `1.1` | Default speech speed multiplier for Telugu |
| `ENGLISH_DEFAULT_SPEED`| `1.0` | Default speech speed multiplier for English |
| `SAMPLE_RATE` | `24000` | Audio sampling rate in Hertz |
| `PLAYGROUND_BASE_URL` | `/playground` | URL path of the web playground (empty = disabled) |
| `PLAYGROUND_DIR` | `web` | Directory containing the playground's `index.html` |
| `ENGLISH_TEMPERATURE` | `0.5` | English sampling temperature; overrides the model's 0.667 for clearer speech (`0` = use the model's value) |
| `TELUGU_LOUDNESS_DBFS` | `-15` | Telugu speech level in dBFS, normalised per clip with a -1 dBFS peak limiter (the Telugu model is 12-20 dB quieter than English; `0` = off) |
| `TELUGU_LEXICON_PATH` | `models/translit/te.tsv` | Telugu translit lexicon for `/v1/normalize/telugu` (fetched by `scripts/setup_models.sh`) |
| `ORT_INTRA_OP_THREADS` | `2` | ONNX Runtime threads per model session (`0` = all cores) |
| `ORT_SEARCH_DIRS` | `/usr /home/devteam` | Build-time only: directories `build.sh` searches for `libonnxruntime.so*` |
| `TELUGU_MODEL_ID` / `ENGLISH_MODEL_ID` | `sulabhkatiyar/indic-tiny-tts-*` | Hugging Face repos used by `scripts/setup_models.sh` |

Environment variables take precedence over values in the file.

---

## 🐳 Docker Deployment

This service runs as `indian-tts` in the Pocket-TTS-Prod stack (`docker-compose.yml` in the repository root). Run from the root:

```bash
scripts/fetch_models.sh                    # once: fills ./models/indian-tts (INDIC_LANGUAGES picks the languages)
docker compose up -d --build indian-tts
curl http://localhost:8086/indic/health    # through nginx; direct: host port INDIC_HOST_PORT (8001)
```

- `Dockerfile.tts` (in `indian-tts/`) fetches ONNX Runtime from the PyPI `onnxruntime` wheel (build arg `INDIC_ORT_VERSION`), so no local `lib/` is needed.
- Settings come from the stack's single root `.env`, as `INDIC_<KEY>` (e.g. `INDIC_LANGUAGES`, `INDIC_OUTPUT_GAIN_DB`). The image sets `CONFIG_ENV_PREFIX=INDIC_`, so unprefixed names in that file (which belong to Pocket TTS) are ignored. Defaults are in `config.onnx.env`.
- Fully offline: `./models/indian-tts` is mounted read-only at `/app/models`. The entrypoint only checks the files are there and exits with a clear message if not; it never downloads.
- The full developer API reference (both engines) is the web console's **API docs** page: `http://localhost:8086/docs.html`.
