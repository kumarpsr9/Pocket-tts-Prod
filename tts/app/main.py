"""Pocket-TTS production API.

All model files are read from a locally mounted directory (MODEL_DIR) and all voices
from another (VOICES_DIR); nothing is downloaded at runtime and no Hugging Face token
is needed. See scripts/fetch_models.sh for populating MODEL_DIR once.
"""

import io
import logging
import os
import re
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr
import torch
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator, model_validator

import pocket_tts
from cache import CACHE_VERSION, cache, file_checksum, normalize_text
from pocket_tts import TTSModel
from pocket_tts.default_parameters import DEFAULT_VARIANT

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("pocket-tts-api")

# =====================================================
# Settings (all overridable through the environment)
# =====================================================
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/models"))
VOICES_DIR = Path(os.getenv("VOICES_DIR", "/voices"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output")).resolve()
DEFAULT_VOICE = os.getenv("DEFAULT_VOICE", "edtech")
PRELOAD_VOICES = [v.strip() for v in os.getenv("PRELOAD_VOICES", "edtech,clone").split(",") if v.strip()]
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "5000"))
OUTPUT_GAIN = float(os.getenv("OUTPUT_GAIN", "2.0"))
# CPU threads per worker. 1 is best when running one worker per core; raise it only
# with fewer workers (lower latency per request, less total throughput).
TORCH_THREADS = int(os.getenv("TORCH_THREADS", "1"))
# How long a request may wait for this worker's model before getting 503 (server busy),
# instead of piling up until the proxy times out.
QUEUE_TIMEOUT = float(os.getenv("QUEUE_TIMEOUT_SECONDS", "300"))

# pocket_tts sets 1 thread at import time; apply our setting after it.
torch.set_num_threads(TORCH_THREADS)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:  # already set in this process
    pass

CLONE_WEIGHTS = MODEL_DIR / f"tts_{DEFAULT_VARIANT}.safetensors"
BASE_WEIGHTS = MODEL_DIR / f"tts_{DEFAULT_VARIANT}_no_clone.safetensors"
TOKENIZER = MODEL_DIR / "tokenizer.model"
BUILTIN_EMBEDDINGS_DIR = MODEL_DIR / "embeddings"

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
FOLDER_RE = re.compile(r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+){0,4}$")

# =====================================================
# Per-worker state
# =====================================================
tts_model: TTSModel | None = None
VOICES: dict[str, Path] = {}  # name -> file (only files found at startup)
VOICE_CACHE: dict[str, dict] = {}  # name -> encoded model state
VOICE_CHECKSUMS: dict[str, str] = {}  # name -> SHA-256 of the voice file (audio-cache key)
MODEL_ID = ""  # identifies the loaded weights in audio-cache keys
# pocket-tts is not thread-safe and FastAPI runs sync endpoints on a thread pool, so
# inference is serialized per worker; concurrency comes from uvicorn worker processes.
MODEL_LOCK = threading.Lock()


def build_local_config() -> Path:
    """Write a copy of the packaged model config that points only at files in MODEL_DIR."""
    if not TOKENIZER.is_file():
        raise RuntimeError(f"Missing {TOKENIZER}. Run scripts/fetch_models.sh first.")
    if not CLONE_WEIGHTS.is_file() and not BASE_WEIGHTS.is_file():
        raise RuntimeError(
            f"No model weights in {MODEL_DIR} (expected {CLONE_WEIGHTS.name} and/or "
            f"{BASE_WEIGHTS.name}). Run scripts/fetch_models.sh first."
        )

    packaged = Path(pocket_tts.__file__).parent / "config" / f"{DEFAULT_VARIANT}.yaml"
    cfg = yaml.safe_load(packaged.read_text())
    cfg["flow_lm"]["lookup_table"]["tokenizer_path"] = str(TOKENIZER)
    cfg["weights_path"] = str(CLONE_WEIGHTS if CLONE_WEIGHTS.is_file() else BASE_WEIGHTS)
    cfg["weights_path_without_voice_cloning"] = str(BASE_WEIGHTS) if BASE_WEIGHTS.is_file() else None

    fd, path = tempfile.mkstemp(suffix=".yaml", prefix="pocket_tts_local_")
    with os.fdopen(fd, "w") as f:
        yaml.safe_dump(cfg, f)
    return Path(path)


def discover_voices(voice_cloning: bool) -> dict[str, Path]:
    voices: dict[str, Path] = {}
    # Built-in voices (precomputed embeddings, work without the voice-cloning weights).
    if BUILTIN_EMBEDDINGS_DIR.is_dir():
        for f in sorted(BUILTIN_EMBEDDINGS_DIR.glob("*.safetensors")):
            voices[f.stem] = f
    # Custom voices; same-named custom voices override built-ins.
    if VOICES_DIR.is_dir():
        for f in sorted(VOICES_DIR.iterdir()):
            if f.suffix.lower() == ".safetensors":
                voices[f.stem] = f
            elif f.suffix.lower() in AUDIO_EXTS:
                if voice_cloning:
                    voices[f.stem] = f
                else:
                    log.warning("Skipping voice %s: voice-cloning weights are not installed", f.name)
    return voices


def resolve_voice_name(voice: str) -> str:
    """Accept 'clone' or 'clone.wav' (old clients) and return the registry name."""
    name = Path(voice.strip()).stem if Path(voice.strip()).suffix else voice.strip()
    if name not in VOICES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown voice '{voice}'. Available voices: {sorted(VOICES)}",
        )
    return name


def get_voice_state(name: str) -> dict:
    # Called with MODEL_LOCK held.
    if name not in VOICE_CACHE:
        VOICE_CACHE[name] = tts_model.get_state_for_audio_prompt(VOICES[name])
    return VOICE_CACHE[name]


def synthesize(name: str, text: str) -> np.ndarray:
    if not MODEL_LOCK.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(
            status_code=503,
            detail="Server busy, try again later",
            headers={"Retry-After": "10"},
        )
    try:
        with torch.no_grad():
            audio = tts_model.generate_audio(get_voice_state(name), text)
    finally:
        MODEL_LOCK.release()
    return audio.cpu().numpy().astype(np.float32).squeeze()


def boost_volume(audio: np.ndarray, gain: float) -> np.ndarray:
    """Peak-normalize to 0.99, apply gain, clip to [-1, 1]. Silent audio is returned as is."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    audio = audio * (0.99 / peak) * gain
    return np.clip(audio, -1.0, 1.0)


# =====================================================
# Output formats
# =====================================================
# format -> (soundfile format, subtype, Content-Type, file extension)
# Every format is encoded once, directly from the model's float samples (optionally
# resampled first). There is no intermediate file and no transcoding between formats.
OUTPUT_FORMATS: dict[str, tuple[str, str | None, str, str]] = {
    "mp3": ("MP3", None, "audio/mpeg", "mp3"),
    "wav": ("WAV", "PCM_16", "audio/wav", "wav"),          # 16-bit PCM WAV
    "flac": ("FLAC", "PCM_16", "audio/flac", "flac"),
    "opus": ("OGG", "OPUS", "audio/ogg", "ogg"),           # best quality per kbit for internet
    "pcm": ("RAW", "PCM_16", "audio/L16", "pcm"),          # raw 16-bit little-endian mono
    "mulaw": ("RAW", "ULAW", "audio/PCMU", "ulaw"),        # raw G.711 u-law (Twilio, US/JP telephony)
    "alaw": ("RAW", "ALAW", "audio/PCMA", "alaw"),         # raw G.711 A-law (EU/India telephony)
}
OutputFormat = Literal["mp3", "wav", "flac", "opus", "pcm", "mulaw", "alaw"]
SAMPLE_RATES = (8000, 16000, 22050, 24000, 44100, 48000)
OPUS_SAMPLE_RATES = (8000, 16000, 24000, 48000)
DEFAULT_FORMAT = os.getenv("DEFAULT_FORMAT", "mp3")
DEFAULT_SAMPLE_RATE = int(os.getenv("DEFAULT_SAMPLE_RATE", "24000"))  # model native rate


def encode_audio(audio: np.ndarray, fmt: str, sample_rate: int) -> bytes:
    """Resample (if needed) and encode float samples straight into the requested format."""
    native = tts_model.sample_rate
    if sample_rate != native:
        audio = soxr.resample(audio, native, sample_rate, quality="HQ")
    sf_format, subtype, _, _ = OUTPUT_FORMATS[fmt]
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format=sf_format, subtype=subtype)
    return buf.getvalue()


def produce(
    voice_name: str, model_text: str, gain: float | None, fmt: str, sample_rate: int, use_cache: bool
) -> tuple[bytes, str]:
    """Return (encoded audio, cache status HIT/MISS/BYPASS) from Redis or by generating it."""

    def generate() -> bytes:
        audio = synthesize(voice_name, model_text)
        if gain is not None:
            audio = boost_volume(audio, gain)
        return encode_audio(audio, fmt, sample_rate)

    meta = {
        "v": CACHE_VERSION,
        "model": MODEL_ID,
        "voice": VOICE_CHECKSUMS[voice_name],
        "text": model_text,
        "gain": gain,
        "format": fmt,
        "rate": sample_rate,
    }
    return cache.get_or_generate(meta, generate, use_cache)


def content_type(fmt: str, sample_rate: int) -> str:
    ctype = OUTPUT_FORMATS[fmt][2]
    # Headerless formats need the rate in the type, the decoder can't read it from the data.
    return f"{ctype};rate={sample_rate};channels=1" if OUTPUT_FORMATS[fmt][0] == "RAW" else ctype


# =====================================================
# Startup: load model + voices once per worker
# =====================================================
@asynccontextmanager
async def lifespan(_: FastAPI):
    global tts_model, VOICES, VOICE_CHECKSUMS, MODEL_ID

    if DEFAULT_FORMAT not in OUTPUT_FORMATS:
        raise RuntimeError(f"DEFAULT_FORMAT '{DEFAULT_FORMAT}' invalid, use one of {list(OUTPUT_FORMATS)}")
    if DEFAULT_SAMPLE_RATE not in SAMPLE_RATES:
        raise RuntimeError(f"DEFAULT_SAMPLE_RATE {DEFAULT_SAMPLE_RATE} invalid, use one of {SAMPLE_RATES}")

    config_path = build_local_config()
    try:
        tts_model = TTSModel.load_model(config=config_path)
    finally:
        config_path.unlink(missing_ok=True)
    # The library only detects missing clone weights when a download fails; with local
    # files we decide here.
    tts_model.has_voice_cloning = CLONE_WEIGHTS.is_file()
    if not tts_model.has_voice_cloning:
        log.warning("Voice-cloning weights not found in %s: only built-in/.safetensors voices", MODEL_DIR)

    VOICES = discover_voices(tts_model.has_voice_cloning)
    if not VOICES:
        raise RuntimeError(f"No voices found in {VOICES_DIR} or {BUILTIN_EMBEDDINGS_DIR}")
    if DEFAULT_VOICE not in VOICES:
        raise RuntimeError(f"DEFAULT_VOICE '{DEFAULT_VOICE}' not found. Available: {sorted(VOICES)}")

    # Audio-cache identity: replacing a voice file or the weights changes every key.
    VOICE_CHECKSUMS = {name: file_checksum(path) for name, path in VOICES.items()}
    weights = CLONE_WEIGHTS if CLONE_WEIGHTS.is_file() else BASE_WEIGHTS
    MODEL_ID = f"{DEFAULT_VARIANT}:{weights.name}:{weights.stat().st_size}"

    with MODEL_LOCK, torch.no_grad():
        for name in PRELOAD_VOICES:
            if name in VOICES:
                get_voice_state(name)
            else:
                log.warning("PRELOAD_VOICES entry '%s' not found, skipping", name)
        tts_model.generate_audio(get_voice_state(DEFAULT_VOICE), "warmup")  # warm-up inference

    log.info(
        "Pocket-TTS ready | pid=%d | torch threads=%d | voice cloning=%s | voices=%s | "
        "preloaded=%s | audio cache=%s",
        os.getpid(), torch.get_num_threads(), tts_model.has_voice_cloning,
        sorted(VOICES), sorted(VOICE_CACHE), cache.status(),
    )
    yield


app = FastAPI(
    title="Pocket TTS API",
    description="CPU-optimized Text-to-Speech API using Pocket-TTS (offline, local models)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# =====================================================
# Request schemas
# =====================================================
class _BaseTTSRequest(BaseModel):
    id: str = Field(..., examples=["sample_001"])
    text: str = Field(..., examples=["Hello, welcome to Pocket TTS"])
    voice: str = Field(default=DEFAULT_VOICE, examples=["edtech"])
    format: OutputFormat = Field(
        default=DEFAULT_FORMAT,
        description="mp3 (default), wav, flac, opus (Ogg), pcm (raw s16le), mulaw, alaw (raw G.711)",
    )
    sample_rate: int = Field(
        default=DEFAULT_SAMPLE_RATE,
        description=f"Output sample rate in Hz, one of {SAMPLE_RATES}. Model native rate is 24000; "
        "use 8000 for telephony (mulaw/alaw), 16000 for voice bots / ASR.",
    )
    cache: bool = Field(
        default=True,
        description="Use the Redis audio cache. Set false for texts with personal data.",
    )

    @field_validator("id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        if not ID_RE.fullmatch(v) or ".." in v:
            raise ValueError("id may contain only letters, digits, '_', '-', '.' (max 128 chars)")
        return v

    @field_validator("text")
    @classmethod
    def _check_text(cls, v: str) -> str:
        v = normalize_text(v)
        if not v:
            raise ValueError("Text cannot be empty")
        if len(v) > MAX_TEXT_CHARS:
            raise ValueError(f"Text longer than {MAX_TEXT_CHARS} characters")
        return v

    @model_validator(mode="after")
    def _check_audio_options(self):
        if self.sample_rate not in SAMPLE_RATES:
            raise ValueError(f"sample_rate must be one of {SAMPLE_RATES}")
        if self.format == "opus" and self.sample_rate not in OPUS_SAMPLE_RATES:
            raise ValueError(f"opus supports sample_rate {OPUS_SAMPLE_RATES}")
        return self


class TTSRequest(_BaseTTSRequest):
    pass


class TTSSaveRequest(_BaseTTSRequest):
    folder_name: str = Field(..., examples=["announcements"])

    @field_validator("folder_name")
    @classmethod
    def _check_folder(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if not FOLDER_RE.fullmatch(v):
            raise ValueError(
                "folder_name may contain only letters, digits, '_', '-' and up to 5 '/'-separated levels"
            )
        return v


# =====================================================
# Endpoints
# =====================================================
@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "ok" if tts_model is not None else "loading",
        "voice_cloning": bool(tts_model and tts_model.has_voice_cloning),
        "cache": cache.status(),
    }


@app.get("/voices")
def list_voices():
    return {
        "default": DEFAULT_VOICE,
        "voices": sorted(VOICES),
        "formats": list(OUTPUT_FORMATS),
        "default_format": DEFAULT_FORMAT,
        "sample_rates": list(SAMPLE_RATES),
        "default_sample_rate": DEFAULT_SAMPLE_RATE,
        "max_text_chars": MAX_TEXT_CHARS,
    }


@app.post("/tts")
def generate_tts(req: TTSRequest):
    """Generate speech and return it in the requested format (nothing is stored on disk)."""
    voice_name = resolve_voice_name(req.voice)
    try:
        data, cache_status = produce(
            voice_name, f"...{req.text}...", None, req.format, req.sample_rate, req.cache
        )
    except HTTPException:
        raise
    except Exception:
        log.exception("TTS generation failed for id=%s", req.id)
        raise HTTPException(status_code=500, detail="TTS generation failed")

    ext = OUTPUT_FORMATS[req.format][3]
    return Response(
        content=data,
        media_type=content_type(req.format, req.sample_rate),
        headers={
            "Content-Disposition": f'attachment; filename="{req.id}_{voice_name}.{ext}"',
            "X-Sample-Rate": str(req.sample_rate),
            "X-Audio-Format": req.format,
            "X-Cache": cache_status,
        },
    )


@app.post("/save")
def generate_tts_and_save(req: TTSSaveRequest):
    """Generate speech and save it as output/<folder_name>/<id>.<ext> (served by nginx)."""
    save_dir = (OUTPUT_DIR / req.folder_name).resolve()
    if not save_dir.is_relative_to(OUTPUT_DIR):
        raise HTTPException(status_code=400, detail="Invalid folder_name")
    ext = OUTPUT_FORMATS[req.format][3]
    out_path = save_dir / f"{req.id}.{ext}"
    voice_name = resolve_voice_name(req.voice)

    try:
        data, cache_status = produce(
            voice_name, f".{req.text}.", OUTPUT_GAIN, req.format, req.sample_rate, req.cache
        )

        save_dir.mkdir(parents=True, exist_ok=True)
        # Write to a temp file then rename, so nginx never serves a half-written file.
        fd, tmp = tempfile.mkstemp(dir=save_dir, suffix=".part")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.chmod(tmp, 0o644)
            os.replace(tmp, out_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    except HTTPException:
        raise
    except Exception:
        log.exception("TTS save failed for id=%s folder=%s", req.id, req.folder_name)
        raise HTTPException(status_code=500, detail="TTS generation failed")

    rel = f"{req.folder_name}/{req.id}.{ext}"
    return {
        "status": "success",
        "id": req.id,
        "voice": voice_name,
        "format": req.format,
        "sample_rate": req.sample_rate,
        "file_path": f"output/{rel}",
        "url": f"/output/{rel}",
        "cache": cache_status,
    }
