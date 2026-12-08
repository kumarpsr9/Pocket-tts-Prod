"""Redis cache for generated audio, keyed by a SHA-256 checksum of everything that
determines the output bytes.

Design rules:
- Key = SHA-256 over (cache version, model id, voice-file checksum, normalized text,
  gain, format, sample rate). A change to any of them gives a different key, so a hit
  can only return audio identical to what would be generated now.
- The normalized text and the other inputs are stored next to the audio and compared on
  every hit, so even a hash collision can never return the wrong audio.
- Identical requests arriving together are generated once (single-flight lock); the
  others wait for that result instead of occupying more workers.
- Fail-open: if Redis is down or slow, requests are generated normally and the cache is
  skipped for a short back-off period. The cache can never make a request fail.
"""

import hashlib
import json
import logging
import os
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

import redis

log = logging.getLogger("pocket-tts-cache")

CACHE_ENABLED = os.getenv("CACHE_ENABLED", "1") == "1"
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/0")
CACHE_TTL = int(os.getenv("CACHE_TTL_SECONDS", str(7 * 24 * 3600)))  # 0 = no expiry
CACHE_MAX_ITEM_BYTES = int(os.getenv("CACHE_MAX_ITEM_BYTES", str(10 * 1024 * 1024)))
# Bump when the audio produced for the same inputs changes (text wrapping, gain logic,
# encoder settings...), so old entries stop matching.
CACHE_VERSION = "1"

_KEY_PREFIX = "tts:audio:"
_LOCK_PREFIX = "tts:lock:"
_LOCK_TTL = 600  # s; longer than the slowest generation
_WAIT_POLL = 0.1  # s
_BACKOFF = 30  # s to skip Redis after an error


def normalize_text(text: str) -> str:
    """Unicode NFC + collapsed whitespace. Case and punctuation are kept: they change
    how the speech sounds."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def file_checksum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class AudioCache:
    def __init__(self) -> None:
        self.enabled = CACHE_ENABLED
        self._down_until = 0.0
        self._client: redis.Redis | None = None
        if self.enabled:
            self._client = redis.Redis.from_url(
                REDIS_URL,
                socket_connect_timeout=0.5,
                socket_timeout=2.0,
                health_check_interval=30,
            )

    # ---------------------------------------------------------------- status
    def status(self) -> str:
        if not self.enabled:
            return "disabled"
        if not self._usable():
            return "down"
        try:
            self._client.ping()
            return "ok"
        except redis.RedisError as e:
            self._failed(e)
            return "down"

    def _usable(self) -> bool:
        return self.enabled and time.monotonic() >= self._down_until

    def _failed(self, err: Exception) -> None:
        if time.monotonic() >= self._down_until:
            log.warning("Redis unavailable (%s); generating without cache for %ds", err, _BACKOFF)
        self._down_until = time.monotonic() + _BACKOFF

    # ---------------------------------------------------------------- keys
    @staticmethod
    def make_key(meta: dict) -> str:
        payload = json.dumps(meta, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- get/put
    def _get(self, key: str, meta_json: bytes) -> bytes | None:
        audio, stored_meta = self._client.hmget(_KEY_PREFIX + key, "audio", "meta")
        if audio is None:
            return None
        if stored_meta != meta_json:  # collision or corrupted entry: never serve it
            log.error("Cache key %s matched different inputs; ignoring entry", key)
            return None
        return audio

    def _put(self, key: str, meta_json: bytes, audio: bytes) -> None:
        if len(audio) > CACHE_MAX_ITEM_BYTES:
            return
        pipe = self._client.pipeline(transaction=True)
        pipe.hset(_KEY_PREFIX + key, mapping={"audio": audio, "meta": meta_json})
        if CACHE_TTL > 0:
            pipe.expire(_KEY_PREFIX + key, CACHE_TTL)
        pipe.execute()

    # ---------------------------------------------------------------- main entry
    def get_or_generate(
        self, meta: dict, generate: Callable[[], bytes], use_cache: bool = True
    ) -> tuple[bytes, str]:
        """Return (audio bytes, status) where status is HIT, MISS or BYPASS."""
        if not use_cache or not self._usable():
            return generate(), "BYPASS"

        key = self.make_key(meta)
        meta_json = json.dumps(meta, sort_keys=True, ensure_ascii=False).encode("utf-8")
        lock = None
        try:
            hit = self._get(key, meta_json)
            if hit is not None:
                return hit, "HIT"

            # Single-flight: one request generates, identical concurrent ones wait for it.
            lock = self._client.lock(_LOCK_PREFIX + key, timeout=_LOCK_TTL, blocking=False)
            if not lock.acquire(blocking=False):
                lock = None
                deadline = time.monotonic() + _LOCK_TTL
                while time.monotonic() < deadline:
                    time.sleep(_WAIT_POLL)
                    hit = self._get(key, meta_json)
                    if hit is not None:
                        return hit, "HIT"
                    if not self._client.exists(_LOCK_PREFIX + key):
                        break  # the other request failed or gave up: generate ourselves
        except redis.RedisError as e:
            self._failed(e)
            return generate(), "BYPASS"

        try:
            audio = generate()
            try:
                self._put(key, meta_json, audio)
            except redis.RedisError as e:
                self._failed(e)
            return audio, "MISS"
        finally:
            if lock is not None:
                try:
                    lock.release()
                except redis.RedisError:
                    pass  # expired or Redis down: it times out by itself


cache = AudioCache()
