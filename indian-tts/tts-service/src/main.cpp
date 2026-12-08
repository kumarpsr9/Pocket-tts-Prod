#include "tts_config.hpp"
#include "tts_engine.hpp"
#include "audio_cache.hpp"
#include "httplib.h"
#include "json.hpp"
#include <iostream>
#include <string>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <stdexcept>

using json = nlohmann::json;

namespace {

// Thrown for client mistakes in the request body; mapped to HTTP 400.
struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Absent/null → default speed. Non-positive values also fall back to the default
// (unchanged behaviour); range limiting happens in TTSService::synthesize_wav.
std::optional<float> parse_speed(const json& body) {
    if (!body.contains("speed") || body["speed"].is_null()) return std::nullopt;
    const json& v = body["speed"];
    if (!v.is_number()) throw BadRequest("'speed' must be a number");
    return v.get<float>();
}

// Absent/null -> the language's configured default pitch. Semitones, duration unchanged.
std::optional<float> parse_pitch(const json& body) {
    if (!body.contains("pitch") || body["pitch"].is_null()) return std::nullopt;
    const json& v = body["pitch"];
    if (!v.is_number()) throw BadRequest("'pitch' must be a number of semitones");
    const float p = v.get<float>();
    if (p < -12.0f || p > 12.0f) throw BadRequest("'pitch' must be between -12 and 12 semitones");
    return p;
}

// Absent/null -> OUTPUT_GAIN_DB. Volume boost in dB (+6 = about twice as loud).
std::optional<float> parse_gain(const json& body) {
    if (!body.contains("gain_db") || body["gain_db"].is_null()) return std::nullopt;
    const json& v = body["gain_db"];
    if (!v.is_number()) throw BadRequest("'gain_db' must be a number of decibels");
    const float g = v.get<float>();
    if (g < -20.0f || g > 20.0f) throw BadRequest("'gain_db' must be between -20 and 20 dB");
    return g;
}

// Rejects text longer than MAX_TEXT_CHARS code points (a huge request would hold a CPU for minutes).
void check_text_length(const std::string& text, int max_chars) {
    if (max_chars <= 0) return;
    long chars = 0;
    for (unsigned char c : text) chars += (c & 0xC0) != 0x80;  // count UTF-8 lead bytes
    if (chars > max_chars)
        throw BadRequest("Text longer than " + std::to_string(max_chars) + " characters (" + std::to_string(chars) + ")");
}

// nlohmann's get<uint32_t>() silently wraps negatives, so validate explicitly.
std::optional<uint32_t> parse_seed(const json& body) {
    if (!body.contains("seed") || body["seed"].is_null()) return std::nullopt;
    const json& v = body["seed"];
    if (!v.is_number_unsigned() ||
        v.get<uint64_t>() > std::numeric_limits<uint32_t>::max()) {
        throw BadRequest("'seed' must be an integer in [0, 4294967295]");
    }
    return static_cast<uint32_t>(v.get<uint64_t>());
}

// RFC 3986 percent-encoding, so UTF-8 text can travel in an HTTP header (decodeURIComponent in JS).
std::string percent_encode(const std::string& s) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : s) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out += static_cast<char>(c);
        } else {
            out += '%'; out += hex[c >> 4]; out += hex[c & 0xF];
        }
    }
    return out;
}

// Absent/null -> true. false skips the Redis audio cache (texts with personal data).
bool parse_cache(const json& body) {
    if (!body.contains("cache") || body["cache"].is_null()) return true;
    if (!body["cache"].is_boolean()) throw BadRequest("'cache' must be true or false");
    return body["cache"].get<bool>();
}

// Identifies the loaded models and the Telugu lexicon in audio-cache keys: replacing any model
// file changes every key, so the cache never returns audio from an older model.
std::string model_fingerprint(const tts::TTSConfig& c) {
    std::string acc;
    for (const auto& lang : c.languages) {
        const std::string dir = lang == "telugu" ? c.telugu_model_path
                              : lang == "english" ? c.english_model_path
                              : (std::filesystem::path(c.models_root) / lang).string();
        acc += lang;
        for (const char* f : {"config.json", "onnx/text_encoder.onnx", "onnx/flow_decoder.onnx", "onnx/vocoder.onnx"})
            acc += ":" + tts::AudioCache::file_sha256(dir + "/" + f);
        acc += ";";
    }
    acc += "lexicon:" + tts::AudioCache::file_sha256(c.telugu_lexicon_path);
    return tts::AudioCache::sha256_hex(acc);
}

template <typename T>
json opt_json(const std::optional<T>& o) { return o ? json(*o) : json(nullptr); }

void send_error(httplib::Response& res, int status, const std::string& msg) {
    res.status = status;
    res.set_content(json{{"error", msg}}.dump(), "application/json");
}

}  // namespace

int main(int argc, char* argv[]) {
    std::cout << std::unitbuf;  // one log line per request, even when stdout is a pipe (docker logs)
    std::string env_path = "config.onnx.env";
    if (argc > 1) {
        env_path = argv[1];
    }

    std::cout << "========================================================\n"
              << "  Indic Tiny TTS Microservice (C++20 ONNX Runtime)      \n"
              << "========================================================\n";
    std::cout << "[*] Loading configuration from: " << env_path << std::endl;
    auto config = tts::TTSConfig::load(env_path);

    std::cout << "[*] Host: " << config.host << ":" << config.port << "\n"
              << "[*] Backend: C++20 ONNX Runtime (" << config.device << ")\n"
              << "[*] Telugu Model: " << config.telugu_model_path << " (Default speed: " << config.telugu_default_speed << "x)\n"
              << "[*] English Model: " << config.english_model_path << " (Default speed: " << config.english_default_speed << "x)\n"
              << "[*] Sample Rate: " << config.sample_rate << " Hz\n";

    std::cout << "[*] Initializing TTS engines...\n";
    tts::TTSService tts_service(config);

    if (!tts_service.is_ready()) {
        std::cerr << "[-] Error: One or more TTS engines failed to initialize properly.\n";
    } else {
        std::cout << "[+] All TTS models loaded successfully in ONNX Runtime!\n";
    }

    // Redis audio cache: everything that changes the output bytes goes into the key.
    tts::AudioCache audio_cache({config.cache_enabled, config.redis_url, config.cache_ttl_seconds,
                                 config.cache_max_item_bytes});
    const std::string model_id = config.cache_enabled ? model_fingerprint(config) : "";
    const json config_id = {
        {"sample_rate", config.sample_rate},
        {"speed", {config.telugu_default_speed, config.english_default_speed, config.other_default_speed}},
        {"pitch", {config.telugu_pitch_semitones, config.english_pitch_semitones}},
        {"temperature", {config.telugu_temperature, config.english_temperature}},
        {"loudness", {config.telugu_loudness_dbfs, config.other_loudness_dbfs}},
        {"gain_db", config.output_gain_db},
        {"telugu_read_mixed", config.telugu_read_mixed},
    };
    auto cache_meta = [&](const std::string& op, const std::string& text, const std::string& lang,
                          const std::string& voice, std::optional<float> speed, std::optional<float> pitch,
                          std::optional<float> gain, std::optional<uint32_t> seed) {
        return json{{"v", tts::AudioCache::kVersion}, {"model", model_id}, {"config", config_id}, {"op", op},
                    {"text", text}, {"language", lang}, {"voice", voice}, {"speed", opt_json(speed)},
                    {"pitch", opt_json(pitch)}, {"gain_db", opt_json(gain)}, {"seed", opt_json(seed)}};
    };
    std::cout << "[*] Audio cache: " << audio_cache.status()
              << (config.cache_enabled ? " (" + config.redis_url + ", TTL " + std::to_string(config.cache_ttl_seconds) + "s)" : "")
              << std::endl;

    httplib::Server svr;

    // CORS middleware
    svr.set_post_routing_handler([&config](const httplib::Request& req, httplib::Response& res) {
        // The playground must never run from a stale browser cache: its JS has to match this server's API.
        if (!config.playground_base_url.empty() && req.method == "GET" &&
            req.path.rfind(config.playground_base_url, 0) == 0) {
            res.set_header("Cache-Control", "no-cache");
        }
        res.set_header("Access-Control-Allow-Origin", "*");
        res.set_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
        res.set_header("Access-Control-Allow-Headers", "Content-Type, Authorization");
        res.set_header("Access-Control-Expose-Headers", "X-Normalized-Text, X-Cache");
    });

    // OPTIONS preflight handler
    svr.Options(".*", [](const httplib::Request&, httplib::Response& res) {
        res.status = 204;
    });

    // 1. Health check endpoint
    svr.Get("/health", [&tts_service, &config, &audio_cache](const httplib::Request&, httplib::Response& res) {
        bool ready = tts_service.is_ready();
        json j = {
            {"status", ready ? "healthy" : "degraded"},
            {"backend", "onnx-cpp20"},
            {"device", config.device},
            {"sample_rate", config.sample_rate},
            {"telugu_speed_default", config.telugu_default_speed},
            {"english_speed_default", config.english_default_speed},
            {"english_pitch_default", config.english_pitch_semitones},
            {"telugu_pitch_default", config.telugu_pitch_semitones},
            {"output_gain_db_default", config.output_gain_db},
            {"max_text_chars", config.max_text_chars},
            {"other_speed_default", config.other_default_speed},
            {"languages", tts_service.loaded_languages()},
            {"models_loaded", tts_service.readiness()},
            {"cache", audio_cache.status()}
        };
        res.set_content(j.dump(2), "application/json");
        res.status = ready ? 200 : 503;
    });

    // 2. Voices listing endpoint
    svr.Get("/v1/voices", [&tts_service](const httplib::Request&, httplib::Response& res) {
        auto voices = tts_service.list_voices();
        json voice_list = json::array();
        for (const auto& v : voices) {
            voice_list.push_back({
                {"id", v.id},
                {"name", v.name},
                {"language", v.language},
                {"locale", v.locale},
                {"gender", v.gender},
                {"default_speed", v.default_speed},
                {"model_repo", v.model_repo}
            });
        }
        json response = {
            {"voices", voice_list}
        };
        res.set_content(response.dump(2), "application/json");
    });

    // Helper to resolve language and voice
    auto resolve_params = [&](const std::string& raw_model, const std::string& raw_voice, const std::string& text) {
        // Language: from the model/language string, else a language code in the voice id
        // ("indic-hi-female"), else the script of the text (see include/languages.hpp).
        const std::string from_model = tts::language_from_string(raw_model) ? raw_model : "";
        const std::string lang = tts_service.resolve_language(
            !from_model.empty() ? from_model : (tts::language_from_string(raw_voice) ? raw_voice : ""), text);

        std::string v = tts::to_lower(raw_voice);
        std::string voice = (v.find("male") != std::string::npos && v.find("female") == std::string::npos) ? "male" : "female";
        return std::make_pair(lang, voice);
    };

    // 3. OpenAI-compatible /v1/audio/speech endpoint
    svr.Post("/v1/audio/speech", [&tts_service, &resolve_params, &audio_cache, &cache_meta](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string text = body.value("input", "");
            if (text.empty()) {
                res.status = 400;
                res.set_content(R"({"error": "Missing 'input' text field"})", "application/json");
                return;
            }
            check_text_length(text, tts_service.config().max_text_chars);

            // No model: the language comes from the voice id or the script of the text.
            std::string model = body.value("model", "");
            std::string voice_req = body.value("voice", "female");

            auto [lang, voice] = resolve_params(model, voice_req, text);

            std::optional<float> speed_override = parse_speed(body);
            const auto pitch = parse_pitch(body);
            const auto gain = parse_gain(body);

            auto start = std::chrono::high_resolution_clock::now();
            std::string cache_status;
            auto out = audio_cache.get_or_generate(
                cache_meta("synth", text, lang, voice, speed_override, pitch, gain, std::nullopt),
                [&] {
                    tts::CachedAudio r;
                    r.audio = tts_service.synthesize_wav(text, lang, voice, speed_override, std::nullopt,
                                                         &r.normalized_text, pitch, gain);
                    return r;
                },
                parse_cache(body), cache_status);
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start
            ).count();

            std::cout << "[Speech] Processed " << text.size() << " bytes (lang: " << lang
                      << ", voice: " << voice << ", cache: " << cache_status << ") in " << elapsed << " ms\n";

            // The exact characters the model read: shows what was converted or skipped.
            res.set_header("X-Normalized-Text", percent_encode(out.normalized_text));
            res.set_header("X-Cache", cache_status);
            res.set_content(reinterpret_cast<const char*>(out.audio.data()), out.audio.size(), "audio/wav");
            res.status = 200;
        } catch (const tts::LanguageNotLoaded& e) {
            send_error(res, 400, e.what());
        } catch (const BadRequest& e) {
            send_error(res, 400, e.what());
        } catch (const json::exception& e) {
            // Malformed JSON, non-object body, or a field of the wrong type.
            send_error(res, 400, std::string("Invalid request body: ") + e.what());
        } catch (const std::exception& e) {
            send_error(res, 500, e.what());
        }
    });

    // 4. Custom /v1/synthesize endpoint
    svr.Post("/v1/synthesize", [&tts_service, &resolve_params, &audio_cache, &cache_meta](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string text = body.value("text", "");
            if (text.empty()) {
                res.status = 400;
                res.set_content(R"({"error": "Missing 'text' field"})", "application/json");
                return;
            }
            check_text_length(text, tts_service.config().max_text_chars);

            std::string lang = body.value("language", "");
            std::string voice = body.value("voice", "female");
            // Always reduce the voice to "female"/"male" (the keys in the model config). Before, an explicit
            // language skipped this, so ids like "indic-te-male" fell back to the female speaker.
            // An explicit language wins over a language code in the voice id, which wins over detection.
            auto resolved = resolve_params(lang, voice, text);
            voice = resolved.second;
            lang = resolved.first;

            std::optional<float> speed_override = parse_speed(body);

            std::optional<uint32_t> seed = parse_seed(body);
            const auto pitch = parse_pitch(body);
            const auto gain = parse_gain(body);

            auto start = std::chrono::high_resolution_clock::now();
            std::string cache_status;
            auto out = audio_cache.get_or_generate(
                cache_meta("synth", text, lang, voice, speed_override, pitch, gain, seed),
                [&] {
                    tts::CachedAudio r;
                    r.audio = tts_service.synthesize_wav(text, lang, voice, speed_override, seed,
                                                         &r.normalized_text, pitch, gain);
                    return r;
                },
                parse_cache(body), cache_status);
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start
            ).count();

            std::cout << "[Synthesize] Processed " << text.size() << " bytes (lang: " << lang
                      << ", voice: " << voice << ", cache: " << cache_status << ") in " << elapsed << " ms\n";

            // The exact characters the model read: shows what was converted or skipped.
            res.set_header("X-Normalized-Text", percent_encode(out.normalized_text));
            res.set_header("X-Cache", cache_status);
            res.set_content(reinterpret_cast<const char*>(out.audio.data()), out.audio.size(), "audio/wav");
            res.status = 200;
        } catch (const tts::LanguageNotLoaded& e) {
            send_error(res, 400, e.what());
        } catch (const BadRequest& e) {
            send_error(res, 400, e.what());
        } catch (const json::exception& e) {
            // Malformed JSON, non-object body, or a field of the wrong type.
            send_error(res, 400, std::string("Invalid request body: ") + e.what());
        } catch (const std::exception& e) {
            send_error(res, 500, e.what());
        }
    });

    // 5. Mixed Telugu/English/number text -> Telugu words, then synthesized as Telugu (same engine call as
    //    /v1/synthesize). Returns audio/wav with the converted text in X-Normalized-Text (percent-encoded UTF-8);
    //    "text_only": true returns the converted text as JSON instead, without synthesis.
    svr.Post("/v1/normalize/telugu", [&tts_service, &audio_cache, &cache_meta](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::parse(req.body);
            std::string text = body.value("text", "");
            if (text.empty()) throw BadRequest("Missing 'text' field");
            check_text_length(text, tts_service.config().max_text_chars);
            const bool text_only = body.value("text_only", false);

            tts::telugu::LatinStats stats;
            const std::string out = tts_service.telugu_frontend().convert(text, &stats);

            if (text_only) {
                json resp = {
                    {"text", out},
                    {"language", "telugu"},
                    {"english_words", {{"lexicon", stats.lexicon}, {"letters", stats.letters}, {"rules", stats.rules}}},
                };
                res.set_content(resp.dump(), "application/json");
                res.status = 200;
                return;
            }

            const std::string voice_req = body.value("voice", "female");
            const std::string voice =
                (voice_req.find("male") != std::string::npos && voice_req.find("female") == std::string::npos)
                    ? "male" : "female";
            std::optional<float> speed_override = parse_speed(body);
            std::optional<uint32_t> seed = parse_seed(body);
            const auto pitch = parse_pitch(body);
            const auto gain = parse_gain(body);

            auto start = std::chrono::high_resolution_clock::now();
            std::string cache_status;
            // Keyed on the converted text: what the model reads, and the X-Normalized-Text returned.
            auto cached = audio_cache.get_or_generate(
                cache_meta("normalize-telugu", out, "telugu", voice, speed_override, pitch, gain, seed),
                [&] {
                    tts::CachedAudio r;
                    r.audio = tts_service.synthesize_wav(out, "telugu", voice, speed_override, seed, nullptr,
                                                         pitch, gain);
                    return r;
                },
                parse_cache(body), cache_status);
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - start
            ).count();
            std::cout << "[Normalize+Synthesize] " << text.size() << " -> " << out.size() << " bytes (voice: " << voice
                      << ", english words: " << stats.lexicon + stats.letters + stats.rules
                      << ", cache: " << cache_status << ") in " << elapsed << " ms\n";

            res.set_header("X-Normalized-Text", percent_encode(out));
            res.set_header("X-Cache", cache_status);
            res.set_content(reinterpret_cast<const char*>(cached.audio.data()), cached.audio.size(), "audio/wav");
            res.status = 200;
        } catch (const tts::LanguageNotLoaded& e) {
            send_error(res, 400, e.what());
        } catch (const BadRequest& e) {
            send_error(res, 400, e.what());
        } catch (const json::exception& e) {
            send_error(res, 400, std::string("Invalid request body: ") + e.what());
        } catch (const std::exception& e) {
            send_error(res, 500, e.what());
        }
    });

    // 6. Web playground (static files from PLAYGROUND_DIR served at PLAYGROUND_BASE_URL)
    std::string pg_base = config.playground_base_url;
    while (!pg_base.empty() && pg_base.back() == '/') pg_base.pop_back();  // "/playground/" -> "/playground", "/" -> ""
    if (!config.playground_base_url.empty()) {
        if (!pg_base.empty() && pg_base.front() != '/') pg_base = "/" + pg_base;
        const std::string mount = pg_base.empty() ? "/" : pg_base + "/";
        if (svr.set_mount_point(mount, config.playground_dir)) {
            if (!pg_base.empty()) {
                // "/playground" -> "/playground/" so relative paths resolve; "/" -> playground for convenience
                svr.Get(pg_base, [mount](const httplib::Request&, httplib::Response& res) { res.set_redirect(mount); });
                svr.Get("/", [mount](const httplib::Request&, httplib::Response& res) { res.set_redirect(mount); });
            }
            std::cout << "[*] Playground: http://" << config.host << ":" << config.port << mount
                      << " (files: " << config.playground_dir << ")" << std::endl;
        } else {
            std::cerr << "[-] Warning: playground directory not found: " << config.playground_dir
                      << " (set PLAYGROUND_DIR, or PLAYGROUND_BASE_URL= to disable)\n";
        }
    }

    std::cout << "[+] Starting HTTP server on " << config.host << ":" << config.port << "..." << std::endl;
    if (!svr.listen(config.host, config.port)) {
        std::cerr << "[-] Error: Failed to bind or listen on " << config.host << ":" << config.port << std::endl;
        return 1;
    }

    return 0;
}
