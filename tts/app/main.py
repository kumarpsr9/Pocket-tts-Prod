"""Pocket-TTS production API.

All model files are read from a locally mounted directory (MODEL_DIR) and all voices
from another (VOICES_DIR); nothing is downloaded at runtime and no Hugging Face token
is needed. See scripts/fetch_models.sh for populating MODEL_DIR once.
"""

import io
import logging
import os
import re
import secrets
import tempfile
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr
import torch
import yaml
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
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
# Voice upload (POST /voices): saves a cloning sample to VOICES_DIR as <name>.wav.
VOICE_UPLOAD_ENABLED = os.getenv("VOICE_UPLOAD_ENABLED", "1").strip().lower() not in ("0", "false", "no", "off")
VOICE_UPLOAD_TOKEN = os.getenv("VOICE_UPLOAD_TOKEN", "").strip()  # empty = no token needed
VOICE_UPLOAD_MAX_MB = float(os.getenv("VOICE_UPLOAD_MAX_MB", "20"))
VOICE_MIN_SECONDS = float(os.getenv("VOICE_MIN_SECONDS", "3"))
VOICE_MAX_SECONDS = float(os.getenv("VOICE_MAX_SECONDS", "30"))  # longer samples are trimmed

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
# Same precedence as discover_voices() (sorted listing, last one wins): first match wins here.
VOICE_EXT_PRIORITY = (".wav", ".safetensors", ".ogg", ".mp3", ".flac")
VOICE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
FOLDER_RE = re.compile(r"^[A-Za-z0-9_-]+(/[A-Za-z0-9_-]+){0,4}$")

# =====================================================
# Per-worker state
# =====================================================
@dataclass(frozen=True)
class Voice:
    name: str
    path: Path
    checksum: str  # SHA-256 of the file: audio-cache key and voice-state cache key
    stamp: tuple[int, int, int]  # (mtime_ns, size, inode): detects a replaced file cheaply


tts_model: TTSModel | None = None
# Voices are re-checked on disk on every request, so a voice uploaded through another
# worker (or copied into ./voices) is usable at once, and a replaced file is re-read.
VOICES: dict[str, Voice] = {}
VOICE_CACHE: dict[str, tuple[str, dict]] = {}  # name -> (checksum, encoded model state)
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


def discover_voices(voice_cloning: bool, quiet: bool = False) -> dict[str, Path]:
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
                elif not quiet:
                    log.warning("Skipping voice %s: voice-cloning weights are not installed", f.name)
    return voices


def voice_file(name: str) -> Path | None:
    """The file currently on disk for a voice name (custom voices override built-ins)."""
    for ext in VOICE_EXT_PRIORITY:
        path = VOICES_DIR / f"{name}{ext}"
        if path.is_file() and (ext == ".safetensors" or tts_model.has_voice_cloning):
            return path
    path = BUILTIN_EMBEDDINGS_DIR / f"{name}.safetensors"
    return path if path.is_file() else None


def load_voice(name: str) -> Voice | None:
    """Return the voice as it is on disk now, re-hashing only when the file changed."""
    path = voice_file(name)
    if path is None:
        VOICES.pop(name, None)
        VOICE_CACHE.pop(name, None)
        return None
    st = path.stat()
    stamp = (st.st_mtime_ns, st.st_size, st.st_ino)
    current = VOICES.get(name)
    if current is not None and current.path == path and current.stamp == stamp:
        return current
    voice = Voice(name, path, file_checksum(path), stamp)
    VOICES[name] = voice
    if current is not None:
        log.info("Voice '%s' changed on disk (%s), reloading", name, path.name)
    return voice


def refresh_voices() -> None:
    """Re-scan both voice folders (picks up voices added or removed since startup)."""
    names = set(discover_voices(tts_model.has_voice_cloning, quiet=True)) | set(VOICES)
    for name in names:
        load_voice(name)


def resolve_voice(voice: str) -> Voice:
    """Accept 'clone' or 'clone.wav' (old clients) and return the voice.

    Only plain names (or names already found on disk) are looked up, so user input never
    becomes a path or URL for get_state_for_audio_prompt.
    """
    raw = voice.strip()
    name = Path(raw).stem if Path(raw).suffix else raw
    found = load_voice(name) if (VOICE_NAME_RE.fullmatch(name) or name in VOICES) else None
    if found is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown voice '{voice}'. Available voices: {sorted(VOICES)}",
        )
    return found


def get_voice_state(voice: Voice) -> dict:
    # Called with MODEL_LOCK held.
    cached = VOICE_CACHE.get(voice.name)
    if cached is None or cached[0] != voice.checksum:
        VOICE_CACHE[voice.name] = (voice.checksum, tts_model.get_state_for_audio_prompt(voice.path))
    return VOICE_CACHE[voice.name][1]


def synthesize(voice: Voice, text: str) -> np.ndarray:
    if not MODEL_LOCK.acquire(timeout=QUEUE_TIMEOUT):
        raise HTTPException(
            status_code=503,
            detail="Server busy, try again later",
            headers={"Retry-After": "10"},
        )
    try:
        with torch.no_grad():
            audio = tts_model.generate_audio(get_voice_state(voice), text)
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
    voice: Voice, model_text: str, gain: float | None, fmt: str, sample_rate: int, use_cache: bool
) -> tuple[bytes, str]:
    """Return (encoded audio, cache status HIT/MISS/BYPASS) from Redis or by generating it."""

    def generate() -> bytes:
        audio = synthesize(voice, model_text)
        if gain is not None:
            audio = boost_volume(audio, gain)
        return encode_audio(audio, fmt, sample_rate)

    meta = {
        "v": CACHE_VERSION,
        "model": MODEL_ID,
        "voice": voice.checksum,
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
    global tts_model, MODEL_ID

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

    # Audio-cache identity: replacing a voice file or the weights changes every key.
    refresh_voices()
    if not VOICES:
        raise RuntimeError(f"No voices found in {VOICES_DIR} or {BUILTIN_EMBEDDINGS_DIR}")
    if DEFAULT_VOICE not in VOICES:
        raise RuntimeError(f"DEFAULT_VOICE '{DEFAULT_VOICE}' not found. Available: {sorted(VOICES)}")

    weights = CLONE_WEIGHTS if CLONE_WEIGHTS.is_file() else BASE_WEIGHTS
    MODEL_ID = f"{DEFAULT_VARIANT}:{weights.name}:{weights.stat().st_size}"

    with MODEL_LOCK, torch.no_grad():
        for name in PRELOAD_VOICES:
            if name in VOICES:
                get_voice_state(VOICES[name])
            else:
                log.warning("PRELOAD_VOICES entry '%s' not found, skipping", name)
        tts_model.generate_audio(get_voice_state(VOICES[DEFAULT_VOICE]), "warmup")  # warm-up inference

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
    refresh_voices()
    return {
        "default": DEFAULT_VOICE,
        "voices": sorted(VOICES),
        "formats": list(OUTPUT_FORMATS),
        "default_format": DEFAULT_FORMAT,
        "sample_rates": list(SAMPLE_RATES),
        "default_sample_rate": DEFAULT_SAMPLE_RATE,
        "max_text_chars": MAX_TEXT_CHARS,
        "upload": {
            "enabled": VOICE_UPLOAD_ENABLED and bool(tts_model and tts_model.has_voice_cloning),
            "token_required": bool(VOICE_UPLOAD_TOKEN),
            "max_mb": VOICE_UPLOAD_MAX_MB,
            "min_seconds": VOICE_MIN_SECONDS,
            "max_seconds": VOICE_MAX_SECONDS,
        },
    }


@app.post("/tts")
def generate_tts(req: TTSRequest):
    """Generate speech and return it in the requested format (nothing is stored on disk)."""
    voice = resolve_voice(req.voice)
    try:
        data, cache_status = produce(
            voice, f"...{req.text}...", None, req.format, req.sample_rate, req.cache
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
            "Content-Disposition": f'attachment; filename="{req.id}_{voice.name}.{ext}"',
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
    voice = resolve_voice(req.voice)

    try:
        data, cache_status = produce(
            voice, f".{req.text}.", OUTPUT_GAIN, req.format, req.sample_rate, req.cache
        )

        save_dir.mkdir(parents=True, exist_ok=True)
        atomic_write(out_path, data)  # nginx never serves a half-written file
    except HTTPException:
        raise
    except Exception:
        log.exception("TTS save failed for id=%s folder=%s", req.id, req.folder_name)
        raise HTTPException(status_code=500, detail="TTS generation failed")

    rel = f"{req.folder_name}/{req.id}.{ext}"
    return {
        "status": "success",
        "id": req.id,
        "voice": voice.name,
        "format": req.format,
        "sample_rate": req.sample_rate,
        "file_path": f"output/{rel}",
        "url": f"/output/{rel}",
        "cache": cache_status,
    }


def atomic_write(path: Path, data: bytes) -> None:
    """Write to a temp file then rename, so readers never see a half-written file."""
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


@app.post("/voices", status_code=201)
def upload_voice(
    name: str = Form(..., description="Voice name: letters, digits, '_', '-' (max 64)"),
    file: UploadFile = File(..., description="Recording of one speaker: WAV (also FLAC, OGG, MP3)"),
    overwrite: bool = Form(False, description="Replace an existing voice with this name"),
    authorization: str | None = Header(default=None),
    x_upload_token: str | None = Header(default=None),
):
    """Add a cloned voice: the recording is saved as voices/<name>.wav and usable at once."""
    if not VOICE_UPLOAD_ENABLED:
        raise HTTPException(status_code=403, detail="Voice upload is disabled on this server")
    if VOICE_UPLOAD_TOKEN:
        given = x_upload_token or ""
        if authorization and authorization.lower().startswith("bearer "):
            given = authorization[7:].strip()
        if not secrets.compare_digest(given.encode(), VOICE_UPLOAD_TOKEN.encode()):
            raise HTTPException(
                status_code=401,
                detail="Missing or wrong upload token",
                headers={"WWW-Authenticate": "Bearer"},
            )
    if not tts_model.has_voice_cloning:
        raise HTTPException(
            status_code=400,
            detail="Voice cloning is not available: the voice-cloning weights are not installed",
        )
    name = name.strip()
    if not VOICE_NAME_RE.fullmatch(name):
        raise HTTPException(
            status_code=400,
            detail="name may contain only letters, digits, '_' and '-' (max 64, starting with a letter or digit)",
        )

    max_bytes = int(VOICE_UPLOAD_MAX_MB * 1024 * 1024)
    raw = file.file.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File larger than {VOICE_UPLOAD_MAX_MB:g} MB")
    try:
        data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Not a readable audio file (use WAV, FLAC, OGG or MP3)")

    audio = data.mean(axis=1)  # mono
    duration = audio.size / rate if rate else 0.0
    if duration < VOICE_MIN_SECONDS:
        raise HTTPException(
            status_code=400,
            detail=f"Recording is {duration:.1f} s; at least {VOICE_MIN_SECONDS:g} s of speech is needed",
        )
    if float(np.max(np.abs(audio))) < 1e-3:
        raise HTTPException(status_code=400, detail="Recording is silent")
    trimmed = duration > VOICE_MAX_SECONDS
    if trimmed:
        audio = audio[: int(VOICE_MAX_SECONDS * rate)]
    # Stored as 16-bit PCM mono at the model rate: the library's WAV reader only handles
    # 16-bit PCM, and it would resample on every load anyway.
    native = tts_model.sample_rate
    if rate != native:
        audio = soxr.resample(audio, rate, native, quality="HQ")
    buf = io.BytesIO()
    sf.write(buf, np.clip(audio, -1.0, 1.0), native, format="WAV", subtype="PCM_16")

    existing = load_voice(name)
    if existing is not None and not overwrite:
        raise HTTPException(
            status_code=409,
            detail=f"Voice '{name}' already exists; send overwrite=true to replace it",
        )
    target = VOICES_DIR / f"{name}.wav"
    try:
        VOICES_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write(target, buf.getvalue())
        # Another file with the same name (e.g. <name>.safetensors) would shadow or confuse it.
        for ext in VOICE_EXT_PRIORITY:
            other = VOICES_DIR / f"{name}{ext}"
            if other != target:
                other.unlink(missing_ok=True)
    except OSError:
        log.exception("Saving voice '%s' failed", name)
        raise HTTPException(status_code=500, detail="Could not save the voice (is ./voices writable?)")

    voice = load_voice(name)
    log.info("Voice '%s' uploaded (%.1f s%s, %s)", name, min(duration, VOICE_MAX_SECONDS),
             ", trimmed" if trimmed else "", "replaced" if existing else "new")
    return {
        "status": "success",
        "voice": name,
        "file": f"voices/{target.name}",
        "duration_seconds": round(min(duration, VOICE_MAX_SECONDS), 2),
        "trimmed": trimmed,
        "sample_rate": native,
        "replaced": existing is not None,
        "checksum": voice.checksum if voice else None,
    }
