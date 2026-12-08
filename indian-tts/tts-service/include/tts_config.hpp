#pragma once
#include <string>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <vector>

namespace tts {

struct TTSConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string backend = "onnx";
    std::string device = "cpu";

    std::string telugu_model_path = "models/telugu";
    std::string english_model_path = "models/english";

    // Languages to load (comma-separated in LANGUAGES). telugu and english are always loaded from the
    // paths above; any other (hindi, tamil, ...) from <models_root>/<name>. ~150 MB RAM each.
    std::vector<std::string> languages = {"telugu", "english"};
    std::string models_root = "models";
    // Defaults for languages other than Telugu and English.
    float other_default_speed = 1.0f;
    float other_loudness_dbfs = -15.0f;

    // Presets: Telugu default speed is 1.1x as requested; English is 1.0x
    float telugu_default_speed = 1.1f;
    float english_default_speed = 1.0f;

    // English sampling temperature (noise scale). Overrides the model's config.json
    // (0.667); 0.5 was picked by ear for clarity at no latency cost. <= 0 = use the model's value.
    float english_temperature = 0.5f;

    // Default pitch shift in semitones per language (duration unchanged). 0 = the model's own pitch.
    // A request's "pitch" field overrides it.
    float english_pitch_semitones = 0.0f;

    // Volume boost in dB for every language (-20..20), on top of the loudness level, through a
    // -1 dBFS peak limiter (no hard clipping). A request's "gain_db" field overrides it.
    float output_gain_db = 0.0f;

    // Longest text accepted per request, in characters (Unicode code points). 0 = no limit.
    int max_text_chars = 5000;
    float telugu_pitch_semitones = 0.0f;

    // Telugu sampling temperature (noise scale). <= 0 = use the model's config.json value (0.667).
    // Lower values give steadier, more clearly articulated speech; too low sounds flat.
    float telugu_temperature = 0.0f;

    // Run the model's declared Telugu text front end on every Telugu request (config.json
    // "frontend": cleaner "inference", latin_reading "translit"): numbers and English words are read
    // in Telugu instead of being silently dropped. false = the old behaviour (dropped).
    bool telugu_read_mixed = true;

    // Telugu output speech level in dBFS (the Telugu model is 12-20 dB quieter than English).
    // Normalised per clip with a -1 dBFS peak limiter. >= 0 = leave the model's level as is.
    float telugu_loudness_dbfs = -15.0f;

    // translit-1.2 Telugu lexicon (English word -> Telugu script), fetched by scripts/setup_models.sh.
    std::string telugu_lexicon_path = "models/translit/te.tsv";

    std::string default_voice = "female";
    int sample_rate = 24000;

    // ONNX Runtime intra-op threads per session (0 = ORT default: all physical cores)
    int ort_intra_op_threads = 2;

    // Web playground: URL path it is served at (empty = disabled) and the directory holding index.html
    std::string playground_base_url = "/playground";
    std::string playground_dir = "web";

    // Redis audio cache (same semantics as Pocket TTS's CACHE_* settings).
    bool cache_enabled = true;
    std::string redis_url = "redis://redis:6379/0";
    long cache_ttl_seconds = 604800;        // 7 days; 0 = until evicted
    long cache_max_item_bytes = 10485760;   // larger clips are not cached

    // "hindi, Tamil" -> {"telugu", "english", "hindi", "tamil"}; "all" = every known language.
    void set_languages(const std::string& csv) {
        languages = {"telugu", "english"};
        std::string list = csv == "all"
            ? "assamese,bengali,gujarati,hindi,kannada,malayalam,marathi,odia,punjabi,tamil" : csv;
        std::string item;
        for (size_t i = 0; i <= list.size(); ++i) {
            if (i == list.size() || list[i] == ',') {
                std::string t;
                for (char c : item) if (!std::isspace(static_cast<unsigned char>(c))) t += static_cast<char>(std::tolower(c));
                if (!t.empty() && std::find(languages.begin(), languages.end(), t) == languages.end()) languages.push_back(t);
                item.clear();
            } else {
                item += list[i];
            }
        }
    }

    // Environment overrides. With CONFIG_ENV_PREFIX set (the Docker image sets INDIC_), only prefixed names
    // are read (INDIC_LANGUAGES, INDIC_DEFAULT_VOICE, ...): the stack shares one .env between services, and
    // an unprefixed name such as DEFAULT_VOICE belongs to Pocket TTS. Without it (local runs), plain names.
    static const char* env_var(const char* key) {
        static const char* prefix = std::getenv("CONFIG_ENV_PREFIX");
        if (prefix && *prefix) return std::getenv((std::string(prefix) + key).c_str());
        return std::getenv(key);
    }

    static bool parse_bool(const std::string& v) {
        return !(v == "0" || v == "false" || v == "False" || v == "FALSE" || v == "no" || v == "off");
    }

    static TTSConfig load(const std::string& env_file = "config.onnx.env") {
        TTSConfig cfg;

        // 1. Try reading from env file if present
        std::ifstream file(env_file);
        if (file.is_open()) {
            std::string line;
            while (std::getline(file, line)) {
                // Strip comments and trim
                auto comment_pos = line.find('#');
                if (comment_pos != std::string::npos) {
                    line = line.substr(0, comment_pos);
                }
                auto eq_pos = line.find('=');
                if (eq_pos == std::string::npos) continue;

                std::string key = line.substr(0, eq_pos);
                std::string val = line.substr(eq_pos + 1);

                // Trim whitespace
                auto trim = [](std::string& s) {
                    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.erase(s.begin());
                    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
                    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
                        s = s.substr(1, s.size() - 2);
                    }
                };
                trim(key);
                trim(val);

                if (key == "HOST" && !val.empty()) cfg.host = val;
                else if (key == "PORT" && !val.empty()) cfg.port = std::stoi(val);
                else if (key == "BACKEND" && !val.empty()) cfg.backend = val;
                else if (key == "DEVICE" && !val.empty()) cfg.device = val;
                else if (key == "TELUGU_MODEL_PATH" && !val.empty()) cfg.telugu_model_path = val;
                else if (key == "LANGUAGES" && !val.empty()) cfg.set_languages(val);
                else if (key == "MODELS_ROOT" && !val.empty()) cfg.models_root = val;
                else if (key == "OTHER_DEFAULT_SPEED" && !val.empty()) cfg.other_default_speed = std::stof(val);
                else if (key == "OTHER_LOUDNESS_DBFS" && !val.empty()) cfg.other_loudness_dbfs = std::stof(val);
                else if (key == "ENGLISH_MODEL_PATH" && !val.empty()) cfg.english_model_path = val;
                else if (key == "TELUGU_DEFAULT_SPEED" && !val.empty()) cfg.telugu_default_speed = std::stof(val);
                else if (key == "ENGLISH_DEFAULT_SPEED" && !val.empty()) cfg.english_default_speed = std::stof(val);
                else if (key == "TELUGU_LEXICON_PATH" && !val.empty()) cfg.telugu_lexicon_path = val;
                else if (key == "TELUGU_LOUDNESS_DBFS" && !val.empty()) cfg.telugu_loudness_dbfs = std::stof(val);
                else if (key == "ENGLISH_TEMPERATURE" && !val.empty()) cfg.english_temperature = std::stof(val);
                else if (key == "TELUGU_TEMPERATURE" && !val.empty()) cfg.telugu_temperature = std::stof(val);
                else if (key == "ENGLISH_PITCH_SEMITONES" && !val.empty()) cfg.english_pitch_semitones = std::stof(val);
                else if (key == "OUTPUT_GAIN_DB" && !val.empty()) cfg.output_gain_db = std::stof(val);
                else if (key == "MAX_TEXT_CHARS" && !val.empty()) cfg.max_text_chars = std::stoi(val);
                else if (key == "TELUGU_PITCH_SEMITONES" && !val.empty()) cfg.telugu_pitch_semitones = std::stof(val);
                else if (key == "TELUGU_READ_NUMBERS_AND_ENGLISH" && !val.empty()) cfg.telugu_read_mixed = parse_bool(val);
                else if (key == "DEFAULT_VOICE" && !val.empty()) cfg.default_voice = val;
                else if (key == "SAMPLE_RATE" && !val.empty()) cfg.sample_rate = std::stoi(val);
                else if (key == "ORT_INTRA_OP_THREADS" && !val.empty()) cfg.ort_intra_op_threads = std::stoi(val);
                else if (key == "PLAYGROUND_BASE_URL") cfg.playground_base_url = val; // empty disables
                else if (key == "PLAYGROUND_DIR" && !val.empty()) cfg.playground_dir = val;
                else if (key == "CACHE_ENABLED" && !val.empty()) cfg.cache_enabled = parse_bool(val);
                else if (key == "REDIS_URL" && !val.empty()) cfg.redis_url = val;
                else if (key == "CACHE_TTL_SECONDS" && !val.empty()) cfg.cache_ttl_seconds = std::stol(val);
                else if (key == "CACHE_MAX_ITEM_BYTES" && !val.empty()) cfg.cache_max_item_bytes = std::stol(val);
            }
        }

        // 2. Override with system environment variables if set
        if (const char* v = env_var("HOST")) cfg.host = v;
        if (const char* v = env_var("PORT")) cfg.port = std::stoi(v);
        if (const char* v = env_var("BACKEND")) cfg.backend = v;
        if (const char* v = env_var("DEVICE")) cfg.device = v;
        if (const char* v = env_var("TELUGU_MODEL_PATH")) cfg.telugu_model_path = v;
        if (const char* v = env_var("LANGUAGES"); v && *v) cfg.set_languages(v);
        if (const char* v = env_var("MODELS_ROOT"); v && *v) cfg.models_root = v;
        if (const char* v = env_var("OTHER_DEFAULT_SPEED")) cfg.other_default_speed = std::stof(v);
        if (const char* v = env_var("OTHER_LOUDNESS_DBFS")) cfg.other_loudness_dbfs = std::stof(v);
        if (const char* v = env_var("ENGLISH_MODEL_PATH")) cfg.english_model_path = v;
        if (const char* v = env_var("TELUGU_DEFAULT_SPEED")) cfg.telugu_default_speed = std::stof(v);
        if (const char* v = env_var("ENGLISH_DEFAULT_SPEED")) cfg.english_default_speed = std::stof(v);
        if (const char* v = env_var("TELUGU_LEXICON_PATH")) cfg.telugu_lexicon_path = v;
        if (const char* v = env_var("TELUGU_LOUDNESS_DBFS")) cfg.telugu_loudness_dbfs = std::stof(v);
        if (const char* v = env_var("ENGLISH_TEMPERATURE")) cfg.english_temperature = std::stof(v);
        if (const char* v = env_var("TELUGU_TEMPERATURE")) cfg.telugu_temperature = std::stof(v);
        if (const char* v = env_var("ENGLISH_PITCH_SEMITONES")) cfg.english_pitch_semitones = std::stof(v);
        if (const char* v = env_var("OUTPUT_GAIN_DB"); v && *v) cfg.output_gain_db = std::stof(v);
        if (const char* v = env_var("MAX_TEXT_CHARS"); v && *v) cfg.max_text_chars = std::stoi(v);
        if (const char* v = env_var("TELUGU_PITCH_SEMITONES")) cfg.telugu_pitch_semitones = std::stof(v);
        if (const char* v = env_var("TELUGU_READ_NUMBERS_AND_ENGLISH")) cfg.telugu_read_mixed = parse_bool(v);
        if (const char* v = env_var("DEFAULT_VOICE")) cfg.default_voice = v;
        if (const char* v = env_var("SAMPLE_RATE")) cfg.sample_rate = std::stoi(v);
        if (const char* v = env_var("ORT_INTRA_OP_THREADS")) cfg.ort_intra_op_threads = std::stoi(v);
        if (const char* v = env_var("PLAYGROUND_BASE_URL")) cfg.playground_base_url = v;
        if (const char* v = env_var("PLAYGROUND_DIR")) cfg.playground_dir = v;
        if (const char* v = env_var("CACHE_ENABLED"); v && *v) cfg.cache_enabled = parse_bool(v);
        if (const char* v = env_var("REDIS_URL"); v && *v) cfg.redis_url = v;
        if (const char* v = env_var("CACHE_TTL_SECONDS"); v && *v) cfg.cache_ttl_seconds = std::stol(v);
        if (const char* v = env_var("CACHE_MAX_ITEM_BYTES"); v && *v) cfg.cache_max_item_bytes = std::stol(v);

        return cfg;
    }
};

} // namespace tts
