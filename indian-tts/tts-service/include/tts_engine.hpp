#pragma once
#include <string>
#include <vector>
#include <memory>
#include <map>
#include <optional>
#include "telugu_frontend.hpp"
#include <string_view>
#include <random>
#include <onnxruntime_cxx_api.h>
#include "json.hpp"
#include "tts_config.hpp"
#include "languages.hpp"
#include <stdexcept>

namespace tts {

// A request named a language whose model is not loaded (not in LANGUAGES). Maps to HTTP 400.
struct LanguageNotLoaded : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct VoiceInfo {
    std::string id;
    std::string name;
    std::string language;
    std::string locale;
    std::string gender;
    float default_speed;
    std::string model_repo;
};

class SingleModelEngine {
public:
    SingleModelEngine(const std::string& model_dir, const std::string& language_code, int intra_op_threads = 2,
                      std::optional<float> temperature_override = std::nullopt);
    ~SingleModelEngine() = default;

    std::vector<float> synthesize(
        std::string_view text,
        std::string_view voice,
        float speed,
        std::optional<uint32_t> seed = std::nullopt
    );

    bool is_ready() const { return ready_; }
    const std::string& language() const { return lang_; }

    // Raw text -> the character string the model reads (English pre-pass + number reading for English models,
    // then characters outside the vocabulary removed). Exposed for testing.
    std::string normalize_text(std::string_view text) const;

private:
    // One sentence chunk (already normalised) -> waveform. `gen` is shared across chunks of one request.
    std::vector<float> synthesize_chunk(std::string_view chunk, std::string_view voice, float speed, std::mt19937& gen);

    std::vector<int64_t> text_to_tokens(std::string_view text);

    void decode_euler(
        const float* mu_y,
        const float* mask,
        const float* cond,
        float* x_mel, // in/out [1, 100, y_pad]
        int y_pad
    );

    std::vector<float> run_vocoder_and_istft(const float* mel, int y_len);

    std::string model_dir_;
    std::string lang_;
    bool ready_ = false;

    // Config metadata
    std::map<std::string, int64_t> symbol_to_id_;
    int64_t language_id_ = 0;
    std::map<std::string, int64_t> speaker_ids_;
    std::map<std::string, std::string> voice_to_speaker_;
    std::map<std::string, float> speaker_length_scale_;
    std::string model_language_;      // config.json "language" ("en", "te", ...)
    float sentence_pause_s_ = 0.15f;  // silence inserted between sentence chunks
    int n_timesteps_ = 4;
    float temperature_ = 0.667f;
    float mel_mean_ = 0.0f;
    float mel_std_ = 1.0f;
    int n_fft_ = 1024;
    int hop_length_ = 256;
    int sample_rate_ = 24000;

    // ONNX Runtime sessions
    std::unique_ptr<Ort::Env> env_;
    std::unique_ptr<Ort::SessionOptions> session_options_;
    std::unique_ptr<Ort::Session> text_encoder_sess_;
    std::unique_ptr<Ort::Session> flow_decoder_sess_;
    std::unique_ptr<Ort::Session> vocoder_sess_;
    Ort::MemoryInfo memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

class TTSService {
public:
    explicit TTSService(const TTSConfig& config);
    ~TTSService() = default;

    std::vector<uint8_t> synthesize_wav(
        std::string_view text,
        std::string_view language_or_model,
        std::string_view voice,
        std::optional<float> speed_override = std::nullopt,
        std::optional<uint32_t> seed = std::nullopt,
        std::string* model_text = nullptr,  // out: the exact characters the model read (for X-Normalized-Text)
        std::optional<float> pitch_semitones = std::nullopt,  // nullopt = the language's configured default
        std::optional<float> gain_db = std::nullopt           // volume boost in dB; nullopt = OUTPUT_GAIN_DB
    );

    std::vector<VoiceInfo> list_voices() const;

    bool is_ready() const;

    // Loaded languages, in LANGUAGES order (telugu, english first), and each one's readiness.
    std::vector<std::string> loaded_languages() const;
    std::map<std::string, bool> readiness() const;

    // The language a request means: language_or_model as a name/code/locale/model/voice id, else the
    // script of the text. Throws LanguageNotLoaded for a known language that is not loaded.
    std::string resolve_language(std::string_view language_or_model, std::string_view text) const;

    const TTSConfig& config() const { return config_; }

    // Mixed Telugu/English/number text -> Telugu words (used by POST /v1/normalize/telugu).
    const telugu::MixedToTelugu& telugu_frontend() const { return telugu_frontend_; }

private:
    TTSConfig config_;
    telugu::MixedToTelugu telugu_frontend_;
    std::unique_ptr<SingleModelEngine> telugu_engine_;
    std::unique_ptr<SingleModelEngine> english_engine_;
    std::map<std::string, std::unique_ptr<SingleModelEngine>> other_engines_;  // hindi, tamil, ...

    SingleModelEngine* engine_for(const std::string& language) const;
    std::vector<VoiceInfo> base_voices() const;  // the fixed Telugu + English entries
};

} // namespace tts
