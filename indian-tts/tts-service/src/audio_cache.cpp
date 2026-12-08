#include "audio_cache.hpp"

#include <hiredis/hiredis.h>
#include <openssl/evp.h>

#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <thread>

namespace tts {

namespace {

constexpr const char* kKeyPrefix = "indic:audio:";
constexpr const char* kLockPrefix = "indic:lock:";
constexpr int kLockTtl = 600;         // s; longer than the slowest synthesis
constexpr int kWaitPollMs = 100;
constexpr int kBackoffMs = 30 * 1000; // skip Redis this long after an error

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct RedisError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct ReplyDeleter {
    void operator()(redisReply* r) const { if (r) freeReplyObject(r); }
};
using Reply = std::unique_ptr<redisReply, ReplyDeleter>;

std::string random_token() {
    static thread_local std::mt19937_64 rng(std::random_device{}());
    const char* hex = "0123456789abcdef";
    std::string t;
    for (int i = 0; i < 32; ++i) t += hex[rng() & 0xF];
    return t;
}

}  // namespace

struct AudioCache::Conn {
    redisContext* ctx = nullptr;
    ~Conn() { if (ctx) redisFree(ctx); }

    // Runs a command; throws RedisError on connection/protocol errors and error replies.
    template <typename... Args>
    Reply cmd(const char* fmt, Args... args) {
        Reply r(static_cast<redisReply*>(redisCommand(ctx, fmt, args...)));
        if (!r) throw RedisError(ctx->errstr[0] ? ctx->errstr : "no reply");
        if (r->type == REDIS_REPLY_ERROR) throw RedisError(std::string(r->str, r->len));
        return r;
    }
};

// One connection per server thread, reconnected after an error.
static thread_local std::unique_ptr<AudioCache::Conn> t_conn;

AudioCache::AudioCache(CacheSettings s) : s_(std::move(s)) {
    // redis://[[user]:password@]host[:port][/db]
    std::string u = s_.redis_url;
    const std::string scheme = "redis://";
    if (u.rfind(scheme, 0) == 0) u = u.substr(scheme.size());
    if (auto at = u.rfind('@'); at != std::string::npos) {
        std::string cred = u.substr(0, at);
        u = u.substr(at + 1);
        if (auto colon = cred.find(':'); colon != std::string::npos) {
            username_ = cred.substr(0, colon);
            password_ = cred.substr(colon + 1);
        } else {
            password_ = cred;
        }
    }
    if (auto slash = u.find('/'); slash != std::string::npos) {
        const std::string db = u.substr(slash + 1);
        if (!db.empty()) db_ = std::stoi(db);
        u = u.substr(0, slash);
    }
    if (auto colon = u.rfind(':'); colon != std::string::npos) {
        port_ = std::stoi(u.substr(colon + 1));
        u = u.substr(0, colon);
    }
    if (!u.empty()) host_ = u;
}

AudioCache::Conn* AudioCache::conn() {
    if (t_conn && t_conn->ctx && !t_conn->ctx->err) return t_conn.get();
    t_conn.reset();
    auto c = std::make_unique<Conn>();
    c->ctx = redisConnectWithTimeout(host_.c_str(), port_, timeval{0, 500 * 1000});
    if (!c->ctx || c->ctx->err) {
        failed(c->ctx ? c->ctx->errstr : "cannot allocate Redis context");
        return nullptr;
    }
    redisSetTimeout(c->ctx, timeval{2, 0});
    try {
        if (!password_.empty()) {
            if (username_.empty()) c->cmd("AUTH %s", password_.c_str());
            else c->cmd("AUTH %s %s", username_.c_str(), password_.c_str());
        }
        if (db_ != 0) c->cmd("SELECT %d", db_);
    } catch (const RedisError& e) {
        failed(e.what());
        return nullptr;
    }
    t_conn = std::move(c);
    return t_conn.get();
}

bool AudioCache::usable() const {
    return s_.enabled && now_ms() >= down_until_ms_.load();
}

void AudioCache::failed(const std::string& why) {
    if (now_ms() >= down_until_ms_.load())
        std::cerr << "[cache] Redis unavailable (" << why << "); synthesizing without cache for "
                  << kBackoffMs / 1000 << "s\n";
    down_until_ms_.store(now_ms() + kBackoffMs);
    t_conn.reset();
}

std::string AudioCache::status() {
    if (!s_.enabled) return "disabled";
    if (!usable()) return "down";
    Conn* c = conn();
    if (!c) return "down";
    try {
        c->cmd("PING");
        return "ok";
    } catch (const RedisError& e) {
        failed(e.what());
        return "down";
    }
}

std::string AudioCache::sha256_hex(const std::string& data) {
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    EVP_Digest(data.data(), data.size(), md, &len, EVP_sha256(), nullptr);
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (unsigned int i = 0; i < len; ++i) { out += hex[md[i] >> 4]; out += hex[md[i] & 0xF]; }
    return out;
}

std::string AudioCache::file_sha256(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr);
    std::vector<char> buf(1 << 20);
    while (f.read(buf.data(), buf.size()) || f.gcount() > 0) EVP_DigestUpdate(ctx.get(), buf.data(), f.gcount());
    unsigned char md[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    EVP_DigestFinal_ex(ctx.get(), md, &len);
    static const char* hex = "0123456789abcdef";
    std::string out;
    for (unsigned int i = 0; i < len; ++i) { out += hex[md[i] >> 4]; out += hex[md[i] & 0xF]; }
    return out;
}

bool AudioCache::get(Conn* c, const std::string& key, const std::string& meta, CachedAudio& out) {
    const std::string k = kKeyPrefix + key;
    Reply r = c->cmd("HMGET %b audio meta norm", k.data(), k.size());
    if (r->type != REDIS_REPLY_ARRAY || r->elements != 3) return false;
    redisReply* audio = r->element[0];
    redisReply* stored_meta = r->element[1];
    redisReply* norm = r->element[2];
    if (audio->type != REDIS_REPLY_STRING) return false;
    if (stored_meta->type != REDIS_REPLY_STRING || std::string(stored_meta->str, stored_meta->len) != meta) {
        std::cerr << "[cache] key " << key << " matched different inputs; ignoring entry\n";
        return false;
    }
    out.audio.assign(audio->str, audio->str + audio->len);
    out.normalized_text = norm->type == REDIS_REPLY_STRING ? std::string(norm->str, norm->len) : "";
    return true;
}

void AudioCache::put(Conn* c, const std::string& key, const std::string& meta, const CachedAudio& v) {
    if (static_cast<long>(v.audio.size()) > s_.max_item_bytes) return;
    const std::string k = kKeyPrefix + key;
    // MULTI/EXEC so the entry never exists without its expiry.
    c->cmd("MULTI");
    c->cmd("HSET %b audio %b meta %b norm %b", k.data(), k.size(), v.audio.data(), v.audio.size(),
           meta.data(), meta.size(), v.normalized_text.data(), v.normalized_text.size());
    if (s_.ttl_seconds > 0) c->cmd("EXPIRE %b %ld", k.data(), k.size(), s_.ttl_seconds);
    c->cmd("EXEC");
}

CachedAudio AudioCache::get_or_generate(const nlohmann::json& meta, const std::function<CachedAudio()>& generate,
                                        bool use_cache, std::string& status) {
    Conn* c = (use_cache && usable()) ? conn() : nullptr;
    if (!c) {
        status = "BYPASS";
        return generate();
    }

    const std::string meta_json = meta.dump();  // nlohmann objects are key-sorted: canonical
    const std::string key = sha256_hex(meta_json);
    const std::string lock_key = kLockPrefix + key;
    std::string token;
    CachedAudio hit;
    try {
        if (get(c, key, meta_json, hit)) { status = "HIT"; return hit; }

        // Single-flight: one request synthesizes, identical concurrent ones wait for it.
        const std::string t = random_token();
        Reply r = c->cmd("SET %b %s NX EX %d", lock_key.data(), lock_key.size(), t.c_str(), kLockTtl);
        if (r->type == REDIS_REPLY_STATUS) {
            token = t;
        } else {
            const int64_t deadline = now_ms() + kLockTtl * 1000L;
            while (now_ms() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(kWaitPollMs));
                if (get(c, key, meta_json, hit)) { status = "HIT"; return hit; }
                Reply e = c->cmd("EXISTS %b", lock_key.data(), lock_key.size());
                if (e->type == REDIS_REPLY_INTEGER && e->integer == 0) break;  // the other request failed
            }
        }
    } catch (const RedisError& e) {
        failed(e.what());
        status = "BYPASS";
        return generate();
    }

    auto release = [&] {
        if (token.empty() || !t_conn) return;
        try {  // delete the lock only if it is still ours
            t_conn->cmd("EVAL %s 1 %b %s",
                        "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end return 0",
                        lock_key.data(), lock_key.size(), token.c_str());
        } catch (const RedisError&) {
            // expired or Redis down: it times out by itself
        }
    };

    CachedAudio result;
    try {
        result = generate();
    } catch (...) {
        release();
        throw;
    }
    try {
        if (Conn* c2 = conn()) put(c2, key, meta_json, result);
    } catch (const RedisError& e) {
        failed(e.what());
    }
    release();
    status = "MISS";
    return result;
}

}  // namespace tts
