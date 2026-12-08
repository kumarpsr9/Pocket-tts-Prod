#pragma once
// Redis cache for synthesized audio: the C++ counterpart of Pocket TTS's tts/app/cache.py.
//
// - Key = SHA-256 of a canonical JSON "meta" object holding everything that determines the
//   output bytes (cache version, model fingerprint, effective config, text, language, voice,
//   speed, pitch, gain, seed). Any change gives a different key.
// - The meta JSON is stored next to the audio and compared on every hit, so a hash collision
//   can never return the wrong audio.
// - Single-flight: identical concurrent requests are synthesized once (Redis lock, SET NX EX);
//   the others poll for that result.
// - Fail-open: if Redis is down or slow the request is synthesized normally and Redis is
//   skipped for 30 s. The cache can never make a request fail.
#include "json.hpp"
#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace tts {

struct CacheSettings {
    bool enabled = true;
    std::string redis_url = "redis://redis:6379/0";
    long ttl_seconds = 7L * 24 * 3600;       // 0 = no expiry (until evicted by Redis LRU)
    long max_item_bytes = 10L * 1024 * 1024; // larger results are not stored
};

// Audio plus the text the model actually read (X-Normalized-Text), so a hit returns both.
struct CachedAudio {
    std::vector<uint8_t> audio;
    std::string normalized_text;
};

class AudioCache {
public:
    // Bump when the audio produced for the same inputs changes (DSP, normalizer, WAV writer...),
    // so old entries stop matching.
    static constexpr const char* kVersion = "1";

    explicit AudioCache(CacheSettings s);

    // "ok", "down" or "disabled".
    std::string status();

    // Returns the audio and sets status to HIT, MISS or BYPASS.
    CachedAudio get_or_generate(const nlohmann::json& meta, const std::function<CachedAudio()>& generate,
                                bool use_cache, std::string& status);

    static std::string sha256_hex(const std::string& data);
    // SHA-256 of a file's bytes ("" if it cannot be read).
    static std::string file_sha256(const std::string& path);

    struct Conn;  // one Redis connection (defined in audio_cache.cpp)

private:
    Conn* conn();  // this thread's connection (hiredis contexts are not thread-safe), or nullptr
    bool usable() const;
    void failed(const std::string& why);

    bool get(Conn* c, const std::string& key, const std::string& meta, CachedAudio& out);
    void put(Conn* c, const std::string& key, const std::string& meta, const CachedAudio& v);

    CacheSettings s_;
    std::string host_ = "redis", password_, username_;
    int port_ = 6379, db_ = 0;
    std::atomic<int64_t> down_until_ms_{0};
};

}  // namespace tts
