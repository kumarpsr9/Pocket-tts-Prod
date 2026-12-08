#include "tts_engine.hpp"
#include "wav_writer.hpp"
#include "text_normalizer.hpp"
#include "pitch_shift.hpp"
#include <iostream>
#include <fstream>
#include <cmath>
#include <complex>
#include <random>
#include <numeric>
#include <algorithm>
#include <deque>
#include <numbers>
#include <filesystem>

namespace fs = std::filesystem;

namespace tts {

// Fast Radix-2 In-place FFT / IFFT for 1024 points
static void fft_1024(std::vector<std::complex<double>>& a, bool invert) {
    constexpr size_t n = 1024;
    // Bit-reversal permutation
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) {
            j ^= bit;
        }
        j ^= bit;
        if (i < j) {
            std::swap(a[i], a[j]);
        }
    }

    // Cooley-Tukey butterflies.
    // Forward DFT uses e^{-2πi kn/N}; inverse uses e^{+2πi kn/N} (same convention as numpy/torch).
    // The sign was previously swapped, which time-reversed every ISTFT frame and caused crackling audio.
    for (size_t len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * std::numbers::pi / len * (invert ? 1 : -1);
        std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                std::complex<double> u = a[i + j];
                std::complex<double> v = a[i + j + len / 2] * w;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }

    if (invert) {
        for (size_t i = 0; i < n; ++i) {
            a[i] /= static_cast<double>(n);
        }
    }
}

// ---------------------------------------------------------------------------
// SingleModelEngine Implementation
// ---------------------------------------------------------------------------

SingleModelEngine::SingleModelEngine(const std::string& model_dir, const std::string& language_code, int intra_op_threads,
                                     std::optional<float> temperature_override)
    : model_dir_(model_dir), lang_(language_code)
{
    std::string config_path = model_dir_ + "/config.json";
    std::ifstream cfg_file(config_path);
    if (!cfg_file.is_open()) {
        std::cerr << "[-] Error: Failed to open model config at " << config_path << std::endl;
        return;
    }

    nlohmann::json cfg;
    cfg_file >> cfg;

    sample_rate_ = cfg.value("sample_rate", 24000);
    model_language_ = cfg.value("language", std::string());

    // Parse vocab
    if (cfg.contains("vocab") && cfg["vocab"].contains("symbols")) {
        const auto& syms = cfg["vocab"]["symbols"];
        for (size_t i = 0; i < syms.size(); ++i) {
            symbol_to_id_[syms[i].get<std::string>()] = static_cast<int64_t>(i);
        }
    }

    // Parse ids
    if (cfg.contains("ids")) {
        language_id_ = cfg["ids"].value("language", 0);
        if (cfg["ids"].contains("speakers")) {
            for (auto& [spk, id] : cfg["ids"]["speakers"].items()) {
                speaker_ids_[spk] = id.get<int64_t>();
            }
        }
    }

    // Parse voices
    if (cfg.contains("voices")) {
        for (auto& [v, spk] : cfg["voices"].items()) {
            voice_to_speaker_[v] = spk.get<std::string>();
        }
    }

    // Parse synthesis params
    if (cfg.contains("synthesis")) {
        n_timesteps_ = std::clamp(cfg["synthesis"].value("n_timesteps", 4), 1, 64);
        temperature_ = cfg["synthesis"].value("temperature", 0.667f);
        sentence_pause_s_ = cfg["synthesis"].value("sentence_pause_s", 0.15f);
        if (cfg["synthesis"].contains("length_scale")) {
            for (auto& [spk, ls] : cfg["synthesis"]["length_scale"].items()) {
                speaker_length_scale_[spk] = ls.get<float>();
            }
        }
    }
    if (temperature_override) temperature_ = *temperature_override;

    // Parse mel stats [mean, std]
    if (cfg.contains("mel_stats") && cfg["mel_stats"].is_array() && cfg["mel_stats"].size() >= 2) {
        mel_mean_ = cfg["mel_stats"][0].get<float>();
        mel_std_ = cfg["mel_stats"][1].get<float>();
    }

    // Parse vocoder config
    if (cfg.contains("vocoder") && cfg["vocoder"].contains("head")) {
        n_fft_ = cfg["vocoder"]["head"].value("n_fft", 1024);
        hop_length_ = cfg["vocoder"]["head"].value("hop_length", 256);
    }

    // Initialize ONNX Runtime
    env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "IndicTTS");
    session_options_ = std::make_unique<Ort::SessionOptions>();
    session_options_->SetIntraOpNumThreads(intra_op_threads); // 0 = ORT default
    session_options_->SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    std::string enc_path = model_dir_ + "/onnx/text_encoder.onnx";
    std::string dec_path = model_dir_ + "/onnx/flow_decoder.onnx";
    std::string voc_path = model_dir_ + "/onnx/vocoder.onnx";

    try {
        text_encoder_sess_ = std::make_unique<Ort::Session>(*env_, enc_path.c_str(), *session_options_);
        flow_decoder_sess_ = std::make_unique<Ort::Session>(*env_, dec_path.c_str(), *session_options_);
        vocoder_sess_ = std::make_unique<Ort::Session>(*env_, voc_path.c_str(), *session_options_);
        ready_ = true;
        std::cout << "[+] Loaded ONNX model for " << lang_ << " from " << model_dir_ << std::endl;
    } catch (const std::exception& e) {
        std::cerr << "[-] Error loading ONNX sessions for " << lang_ << ": " << e.what() << std::endl;
        ready_ = false;
    }
}

std::vector<int64_t> SingleModelEngine::text_to_tokens(std::string_view text) {
    std::vector<int64_t> tokens;
    tokens.push_back(0); // leading <blank>

    size_t i = 0;
    while (i < text.size()) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        size_t char_len = 1;
        if ((c & 0x80) == 0) {
            char_len = 1;
        } else if ((c & 0xE0) == 0xC0) {
            char_len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            char_len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            char_len = 4;
        }

        std::string utf8_char(text.substr(i, char_len));
        i += char_len;

        std::string sym = "c:" + utf8_char;
        int64_t id = 1; // default <unk>
        auto it = symbol_to_id_.find(sym);
        if (it != symbol_to_id_.end()) {
            id = it->second;
        }
        tokens.push_back(id);
        tokens.push_back(0); // interspersing <blank>
    }
    return tokens;
}

void SingleModelEngine::decode_euler(
    const float* mu_y,
    const float* mask,
    const float* cond,
    float* x_mel,
    int y_pad
) {
    // Uniform Euler schedule over [0, 1], as in Matcha's torch.linspace(0, 1, n + 1).
    // n_timesteps = 4 gives the original [0, 0.25, 0.5, 0.75, 1].
    std::vector<float> t_span(n_timesteps_ + 1);
    for (int i = 0; i <= n_timesteps_; ++i) {
        t_span[i] = static_cast<float>(i) / static_cast<float>(n_timesteps_);
    }

    std::vector<int64_t> x_shape = {1, 100, y_pad};
    std::vector<int64_t> mask_shape = {1, 1, y_pad};
    std::vector<int64_t> mu_shape = {1, 100, y_pad};
    std::vector<int64_t> t_shape = {1};
    std::vector<int64_t> cond_shape = {1, 112};

    const char* input_names[] = {"x", "mask", "mu", "t", "cond"};
    const char* output_names[] = {"v"};

    for (int step = 0; step < n_timesteps_; ++step) {
        float t_val = t_span[step];
        float dt = t_span[step + 1] - t_span[step];

        Ort::Value x_tensor = Ort::Value::CreateTensor<float>(memory_info_, x_mel, 100 * y_pad, x_shape.data(), x_shape.size());
        Ort::Value mask_tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(mask), y_pad, mask_shape.data(), mask_shape.size());
        Ort::Value mu_tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(mu_y), 100 * y_pad, mu_shape.data(), mu_shape.size());
        Ort::Value t_tensor = Ort::Value::CreateTensor<float>(memory_info_, &t_val, 1, t_shape.data(), t_shape.size());
        Ort::Value cond_tensor = Ort::Value::CreateTensor<float>(memory_info_, const_cast<float*>(cond), 112, cond_shape.data(), cond_shape.size());

        std::vector<Ort::Value> inputs;
        inputs.push_back(std::move(x_tensor));
        inputs.push_back(std::move(mask_tensor));
        inputs.push_back(std::move(mu_tensor));
        inputs.push_back(std::move(t_tensor));
        inputs.push_back(std::move(cond_tensor));

        auto outputs = flow_decoder_sess_->Run(
            Ort::RunOptions{nullptr},
            input_names,
            inputs.data(),
            inputs.size(),
            output_names,
            1
        );

        float* v_ptr = outputs[0].GetTensorMutableData<float>();
        for (int k = 0; k < 100 * y_pad; ++k) {
            x_mel[k] += dt * v_ptr[k];
        }
    }
}

std::vector<float> SingleModelEngine::run_vocoder_and_istft(const float* mel, int y_len) {
    std::vector<int64_t> mel_shape = {1, 100, y_len};
    const char* input_names[] = {"mel"};
    const char* output_names[] = {"real", "imag"};

    Ort::Value mel_tensor = Ort::Value::CreateTensor<float>(
        memory_info_,
        const_cast<float*>(mel),
        100 * y_len,
        mel_shape.data(),
        mel_shape.size()
    );

    auto outputs = vocoder_sess_->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &mel_tensor,
        1,
        output_names,
        2
    );

    const float* real_data = outputs[0].GetTensorData<float>(); // [1, 513, y_len]
    const float* imag_data = outputs[1].GetTensorData<float>(); // [1, 513, y_len]

    // Precompute periodic Hann window
    std::vector<double> window(n_fft_);
    for (int n = 0; n < n_fft_; ++n) {
        window[n] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / n_fft_);
    }

    int total = n_fft_ + hop_length_ * (y_len - 1);
    std::vector<double> y_accum(total, 0.0);
    std::vector<double> env_accum(total, 0.0);

    std::vector<std::complex<double>> full_spec(n_fft_);

    for (int t = 0; t < y_len; ++t) {
        std::fill(full_spec.begin(), full_spec.end(), std::complex<double>(0.0, 0.0));
        for (int k = 0; k < 513; ++k) {
            // Index in tensor: k * y_len + t
            int idx = k * y_len + t;
            full_spec[k] = std::complex<double>(real_data[idx], imag_data[idx]);
        }
        full_spec[0] = std::complex<double>(full_spec[0].real(), 0.0);
        full_spec[512] = std::complex<double>(full_spec[512].real(), 0.0);
        for (int k = 1; k < 512; ++k) {
            full_spec[n_fft_ - k] = std::conj(full_spec[k]);
        }

        // 1024-point IFFT
        fft_1024(full_spec, true);

        int offset = t * hop_length_;
        for (int n = 0; n < n_fft_; ++n) {
            y_accum[offset + n] += full_spec[n].real() * window[n];
            env_accum[offset + n] += window[n] * window[n];
        }
    }

    int pad = n_fft_ / 2;
    int out_len = total - 2 * pad;
    if (out_len <= 0) return {};

    std::vector<float> audio(out_len);
    for (int i = 0; i < out_len; ++i) {
        double env = env_accum[pad + i];
        double val = (env > 1e-11) ? (y_accum[pad + i] / env) : y_accum[pad + i];
        audio[i] = static_cast<float>(std::clamp(val, -1.0, 1.0));
    }

    return audio;
}

std::string SingleModelEngine::normalize_text(std::string_view text) const {
    // English character models were trained on text read through the release pre-pass (abbreviations, numbers,
    // acronyms spelled "B J P", ...); raw digits/symbols are not in the vocabulary and stretch the speech.
    std::string norm = (model_language_ == "en" || lang_ == "english") ? textnorm::normalize_en(text) : std::string(text);
    return textnorm::fit_vocab(norm, [this](std::string_view ch) {
        return symbol_to_id_.count("c:" + std::string(ch)) > 0;
    });
}

std::vector<float> SingleModelEngine::synthesize(
    std::string_view text,
    std::string_view voice,
    float speed,
    std::optional<uint32_t> seed
) {
    if (!ready_ || text.empty()) return {};

    // Sentence chunks synthesised separately, joined with the model's sentence pause (as the reference runtime).
    std::mt19937 gen(seed.value_or(42));
    const size_t pause = static_cast<size_t>(sentence_pause_s_ * static_cast<float>(sample_rate_));
    std::vector<float> out;
    for (const auto& chunk : textnorm::split_chunks(normalize_text(text))) {
        auto wav = synthesize_chunk(chunk, voice, speed, gen);
        if (wav.empty()) continue;
        if (!out.empty()) out.insert(out.end(), pause, 0.0f);
        out.insert(out.end(), wav.begin(), wav.end());
    }
    return out;
}

std::vector<float> SingleModelEngine::synthesize_chunk(
    std::string_view text,
    std::string_view voice,
    float speed,
    std::mt19937& gen
) {
    if (text.empty()) return {};

    // Resolve speaker
    std::string v(voice);
    std::string spk = "female";
    if (voice_to_speaker_.contains(v)) {
        spk = voice_to_speaker_[v];
    } else if (voice_to_speaker_.contains("female")) {
        spk = voice_to_speaker_["female"];
    } else if (!voice_to_speaker_.empty()) {
        spk = voice_to_speaker_.begin()->second;
    }

    int64_t speaker_id = speaker_ids_.contains(spk) ? speaker_ids_.at(spk) : 0;

    // 1. Text to token IDs
    std::vector<int64_t> tokens = text_to_tokens(text);
    int64_t token_len = static_cast<int64_t>(tokens.size());

    // 2. Run Text Encoder
    std::vector<int64_t> tokens_shape = {1, token_len};
    std::vector<int64_t> len_shape = {1};
    std::vector<int64_t> scalar_shape = {1};

    int64_t style_id = 0;

    const char* enc_input_names[] = {"tokens", "token_lengths", "language", "speaker", "style"};
    const char* enc_output_names[] = {"mu_x", "logw", "cond"};

    std::vector<Ort::Value> enc_inputs;
    enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory_info_, tokens.data(), token_len, tokens_shape.data(), tokens_shape.size()));
    enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory_info_, &token_len, 1, len_shape.data(), len_shape.size()));
    enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory_info_, &language_id_, 1, scalar_shape.data(), scalar_shape.size()));
    enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory_info_, &speaker_id, 1, scalar_shape.data(), scalar_shape.size()));
    enc_inputs.push_back(Ort::Value::CreateTensor<int64_t>(memory_info_, &style_id, 1, scalar_shape.data(), scalar_shape.size()));

    auto enc_outputs = text_encoder_sess_->Run(
        Ort::RunOptions{nullptr},
        enc_input_names,
        enc_inputs.data(),
        enc_inputs.size(),
        enc_output_names,
        3
    );

    const float* mu_x = enc_outputs[0].GetTensorData<float>(); // [1, 100, token_len]
    const float* logw = enc_outputs[1].GetTensorData<float>(); // [1, 1, token_len]
    const float* cond = enc_outputs[2].GetTensorData<float>(); // [1, 112]

    // 3. Durations & Length Regulation
    float base_ls = speaker_length_scale_.contains(spk) ? speaker_length_scale_[spk] : 1.0f;
    float length_scale = base_ls / (speed > 0.0f ? speed : 1.0f);

    std::vector<float> w_ceil(token_len);
    double sum_w = 0.0;
    for (int64_t i = 0; i < token_len; ++i) {
        w_ceil[i] = std::ceil(std::exp(logw[i])) * length_scale;
        sum_w += w_ceil[i];
    }
    int y_len = std::max(1, static_cast<int>(sum_w));
    if (y_len < 2) return {};          // MIN_FRAMES: the ISTFT needs at least 2 frames
    int y_pad = ((y_len + 1) / 2) * 2; // frame_multiple = 2

    // Compute cumulative sum
    std::vector<double> cum(token_len);
    double c_acc = 0.0;
    for (int64_t i = 0; i < token_len; ++i) {
        c_acc += w_ceil[i];
        cum[i] = c_acc;
    }

    // Regulate mu_x to mu_y [100, y_pad]
    std::vector<float> mu_y(100 * y_pad, 0.0f);
    std::vector<float> mask(y_pad, 0.0f);

    for (int j = 0; j < y_pad; ++j) {
        if (j < y_len) {
            mask[j] = 1.0f;
            // Find first i where cum[i] > j
            auto it = std::upper_bound(cum.begin(), cum.end(), static_cast<double>(j));
            int64_t tok_idx = std::distance(cum.begin(), it);
            if (tok_idx < token_len) {
                for (int c = 0; c < 100; ++c) {
                    mu_y[c * y_pad + j] = mu_x[c * token_len + tok_idx];
                }
            }
        }
    }

    // 4. Noise Generation for Euler ODE
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> x_mel(100 * y_pad);
    for (int i = 0; i < 100 * y_pad; ++i) {
        x_mel[i] = dist(gen) * temperature_;
    }

    // Run Flow Decoder Euler ODE
    decode_euler(mu_y.data(), mask.data(), cond, x_mel.data(), y_pad);

    // 5. Denormalize Mel Spectrogram
    std::vector<float> mel(100 * y_len);
    for (int c = 0; c < 100; ++c) {
        for (int j = 0; j < y_len; ++j) {
            mel[c * y_len + j] = x_mel[c * y_pad + j] * mel_std_ + mel_mean_;
        }
    }

    // 6. Run Vocoder and ISTFT
    return run_vocoder_and_istft(mel.data(), y_len);
}

// ---------------------------------------------------------------------------
// TTSService Implementation
// ---------------------------------------------------------------------------

TTSService::TTSService(const TTSConfig& config) : config_(config) {
    std::optional<float> te_temp;
    if (config_.telugu_temperature > 0.0f) te_temp = config_.telugu_temperature;
    telugu_engine_ = std::make_unique<SingleModelEngine>(config_.telugu_model_path, "telugu", config_.ort_intra_op_threads, te_temp);
    std::optional<float> en_temp;
    if (config_.english_temperature > 0.0f) en_temp = config_.english_temperature;
    english_engine_ = std::make_unique<SingleModelEngine>(config_.english_model_path, "english", config_.ort_intra_op_threads, en_temp);

    for (const auto& lang : config_.languages) {
        if (lang == "telugu" || lang == "english") continue;
        if (!find_language(lang)) {
            std::cerr << "[!] Unknown language '" << lang << "' in LANGUAGES, skipped\n";
            continue;
        }
        const std::string dir = config_.models_root + "/" + lang;
        auto engine = std::make_unique<SingleModelEngine>(dir, lang, config_.ort_intra_op_threads);
        if (engine->is_ready()) {
            std::cout << "[+] " << lang << " model loaded from " << dir << "\n";
            other_engines_[lang] = std::move(engine);
        } else {
            std::cerr << "[!] " << lang << " model not loaded from " << dir
                      << " (run scripts/fetch_models.sh with INDIC_LANGUAGES including it)\n";
        }
    }

    if (telugu_frontend_.load_lexicon(config_.telugu_lexicon_path)) {
        std::cout << "[+] Telugu translit lexicon: " << telugu_frontend_.lexicon_size() << " words from "
                  << config_.telugu_lexicon_path << "\n";
    } else {
        std::cerr << "[!] Telugu translit lexicon not found at " << config_.telugu_lexicon_path
                  << " (run scripts/setup_models.sh); English words will use letter/rule spelling only\n";
    }
}

bool TTSService::is_ready() const {
    return telugu_engine_ && telugu_engine_->is_ready() &&
           english_engine_ && english_engine_->is_ready();
}

SingleModelEngine* TTSService::engine_for(const std::string& language) const {
    if (language == "telugu") return telugu_engine_.get();
    if (language == "english") return english_engine_.get();
    auto it = other_engines_.find(language);
    return it == other_engines_.end() ? nullptr : it->second.get();
}

std::vector<std::string> TTSService::loaded_languages() const {
    std::vector<std::string> out;
    for (const auto& l : LANGUAGES) {
        const std::string name(l.name);
        if (auto* e = engine_for(name); e && e->is_ready()) out.push_back(name);
    }
    return out;
}

std::map<std::string, bool> TTSService::readiness() const {
    std::map<std::string, bool> out;
    out["telugu"] = telugu_engine_ && telugu_engine_->is_ready();
    out["english"] = english_engine_ && english_engine_->is_ready();
    for (const auto& [name, e] : other_engines_) out[name] = e->is_ready();
    return out;
}

std::string TTSService::resolve_language(std::string_view language_or_model, std::string_view text) const {
    const auto loaded = loaded_languages();
    const LanguageInfo* l = language_from_string(language_or_model);
    if (!l) l = detect_language(text, loaded);
    const std::string name(l->name);
    if (std::find(loaded.begin(), loaded.end(), name) == loaded.end()) {
        std::string list;
        for (const auto& n : loaded) list += (list.empty() ? "" : ", ") + n;
        throw LanguageNotLoaded("language '" + name + "' is not installed on this server (available: " + list +
                                "); add it to INDIC_LANGUAGES and run scripts/fetch_models.sh");
    }
    return name;
}

namespace {

// Character-level clean-up the reference runtime applies before every model (textnorm.core
// normalize_for_chars), which the vocabulary fit alone does not do. Order follows the reference:
//  * ml: legacy chillu (consonant + virama + ZWJ) -> atomic chillu; legacy NTA -> conjunct.
//  * bn/as: khanda ta (TA + virama + ZWJ) -> U+09CE.
//  * ZWJ / ZWNJ and invisible format characters (ZWSP, BOM, word joiner, soft hyphen) are REMOVED.
//    fit_vocab would turn them into spaces, splitting a word in two (హోంవర్క్<ZWNJ>ను -> "హోంవర్క్ ను").
//  * NFC for the Indic blocks (the 21 canonical compositions in U+0900-0D7F, e.g. Telugu E + AI
//    length mark -> ై, Tamil E + AA -> ொ, Bengali E + AA -> ো). Decomposed input would otherwise be
//    read as two separate signs.
//  * as: Bengali RA -> Assamese RA ৰ; bn: Assamese ৰ/ৱ -> র/ব (the voices read them as letter names).
//  * Native digits of every Indic script -> ASCII (the Telugu number reader then says them).
std::u32string utf8_decode(std::string_view s) {
    std::u32string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        int len = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        char32_t cp = len == 4 ? (c & 0x07) : len == 3 ? (c & 0x0F) : len == 2 ? (c & 0x1F) : c;
        for (int k = 1; k < len && i + k < s.size(); ++k) cp = (cp << 6) | (s[i + k] & 0x3F);
        out.push_back(cp);
        i += len;
    }
    return out;
}

std::string utf8_encode(const std::u32string& s) {
    std::string out;
    out.reserve(s.size() * 3);
    for (char32_t cp : s) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    return out;
}

void replace_all(std::u32string& s, const std::u32string& from, const std::u32string& to) {
    for (size_t pos = 0; (pos = s.find(from, pos)) != std::u32string::npos; pos += to.size()) s.replace(pos, from.size(), to);
}

// Canonical compositions in U+0900-0D7F (generated from Unicode 16 with Python unicodedata).
constexpr char32_t INDIC_NFC[][3] = {
    {0x0928, 0x093C, 0x0929}, {0x0930, 0x093C, 0x0931}, {0x0933, 0x093C, 0x0934}, {0x09C7, 0x09BE, 0x09CB},
    {0x09C7, 0x09D7, 0x09CC}, {0x0B47, 0x0B56, 0x0B48}, {0x0B47, 0x0B3E, 0x0B4B}, {0x0B47, 0x0B57, 0x0B4C},
    {0x0B92, 0x0BD7, 0x0B94}, {0x0BC6, 0x0BBE, 0x0BCA}, {0x0BC7, 0x0BBE, 0x0BCB}, {0x0BC6, 0x0BD7, 0x0BCC},
    {0x0C46, 0x0C56, 0x0C48}, {0x0CBF, 0x0CD5, 0x0CC0}, {0x0CC6, 0x0CD5, 0x0CC7}, {0x0CC6, 0x0CD6, 0x0CC8},
    {0x0CC6, 0x0CC2, 0x0CCA}, {0x0CCA, 0x0CD5, 0x0CCB}, {0x0D46, 0x0D3E, 0x0D4A}, {0x0D47, 0x0D3E, 0x0D4B},
    {0x0D46, 0x0D57, 0x0D4C},
};

// First code point of each script's digit run (0-9 are consecutive).
constexpr char32_t INDIC_DIGIT_ZERO[] = {0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66};

std::string clean_text(std::string_view in, const std::string& lang) {
    constexpr char32_t ZWJ = 0x200D, VIRAMA_ML = 0x0D4D, VIRAMA_BN = 0x09CD;
    std::u32string s = utf8_decode(in);

    if (lang == "malayalam") {
        replace_all(s, {0x0D28, VIRAMA_ML, ZWJ, 0x0D31}, {0x0D28, VIRAMA_ML, 0x0D31});  // legacy NTA
        const char32_t chillu[][2] = {{0x0D23, 0x0D7A}, {0x0D28, 0x0D7B}, {0x0D30, 0x0D7C},
                                      {0x0D32, 0x0D7D}, {0x0D33, 0x0D7E}, {0x0D15, 0x0D7F}};
        for (const auto& c : chillu) replace_all(s, {c[0], VIRAMA_ML, ZWJ}, {c[1]});
    }
    if (lang == "bengali" || lang == "assamese") replace_all(s, {0x09A4, VIRAMA_BN, ZWJ}, {0x09CE});

    std::u32string out;
    out.reserve(s.size());
    for (char32_t cp : s) {
        if (cp == 0x200C || cp == ZWJ || cp == 0x200B || cp == 0xFEFF || cp == 0x2060 || cp == 0x00AD) continue;
        bool composed = false;
        if (!out.empty()) {
            for (const auto& p : INDIC_NFC) {
                if (out.back() == p[0] && cp == p[1]) { out.back() = p[2]; composed = true; break; }
            }
        }
        if (composed) continue;
        for (char32_t zero : INDIC_DIGIT_ZERO) {
            if (cp >= zero && cp <= zero + 9) { cp = U'0' + (cp - zero); break; }
        }
        if (lang == "assamese" && cp == 0x09B0) cp = 0x09F0;
        if (lang == "bengali" && cp == 0x09F0) cp = 0x09B0;
        if (lang == "bengali" && cp == 0x09F1) cp = 0x09AC;
        out.push_back(cp);
    }
    return utf8_encode(out);
}

// Bring the speech level of `audio` to `target_dbfs`, then apply a look-ahead peak
// limiter so nothing exceeds -1 dBFS. Speech level = RMS over 20 ms frames within
// 26 dB of the loudest frame (pauses don't drag the measurement down).
void limit_peaks(std::vector<float>& audio, int sample_rate);

void normalize_loudness(std::vector<float>& audio, int sample_rate, float target_dbfs) {
    const size_t n = audio.size();
    const size_t frame = static_cast<size_t>(sample_rate / 50);
    if (n < frame || frame == 0) return;

    std::vector<double> frame_ms;
    double max_ms = 0.0;
    for (size_t i = 0; i + frame <= n; i += frame) {
        double s = 0.0;
        for (size_t k = i; k < i + frame; ++k) s += static_cast<double>(audio[k]) * audio[k];
        frame_ms.push_back(s / frame);
        max_ms = std::max(max_ms, frame_ms.back());
    }
    if (max_ms <= 1e-12) return;  // silence
    double sum = 0.0; size_t cnt = 0;
    for (double ms : frame_ms) {
        if (ms > max_ms * 0.0025) { sum += ms; ++cnt; }  // 0.0025 = (0.05)^2, i.e. -26 dB
    }
    const double level_db = 10.0 * std::log10(sum / cnt);
    const float gain = static_cast<float>(std::pow(10.0, std::min(30.0, target_dbfs - level_db) / 20.0));
    for (float& s : audio) s *= gain;
    limit_peaks(audio, sample_rate);
}

// Look-ahead peak limiter at -1 dBFS: brings peaks down smoothly instead of hard clipping, so a
// louder level (or a volume boost) does not crackle.
void limit_peaks(std::vector<float>& audio, int sample_rate) {
    const size_t n = audio.size();

    // Limiter: required gain per sample, min-filtered over +-R, then box-averaged over +-R.
    // Every sample in a peak's averaging window has min-filtered gain <= the peak's
    // requirement, so the averaged gain never lets a sample exceed the ceiling.
    constexpr float ceiling = 0.891f;  // -1 dBFS
    const size_t R = static_cast<size_t>(sample_rate / 100);  // 10 ms look-ahead/release
    std::vector<float> req(n);
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(audio[i]);
        req[i] = a > ceiling ? ceiling / a : 1.0f;
        any = any || a > ceiling;
    }
    if (!any) return;

    std::vector<float> mn(n);
    std::deque<size_t> dq;  // indices with increasing req values (sliding-window minimum)
    for (size_t i = 0; i < n + R; ++i) {
        if (i < n) {
            while (!dq.empty() && req[dq.back()] >= req[i]) dq.pop_back();
            dq.push_back(i);
        }
        if (i >= R) {
            const size_t c = i - R;
            while (dq.front() + R < c) dq.pop_front();
            mn[c] = req[dq.front()];
        }
    }
    std::vector<double> prefix(n + 1, 0.0);
    for (size_t i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + mn[i];
    for (size_t i = 0; i < n; ++i) {
        const size_t lo = i >= R ? i - R : 0, hi = std::min(n, i + R + 1);
        audio[i] *= static_cast<float>((prefix[hi] - prefix[lo]) / static_cast<double>(hi - lo));
    }
}

}  // namespace

std::vector<uint8_t> TTSService::synthesize_wav(
    std::string_view text,
    std::string_view language_or_model,
    std::string_view voice,
    std::optional<float> speed_override,
    std::optional<uint32_t> seed,
    std::string* model_text,
    std::optional<float> pitch_semitones,
    std::optional<float> gain_db
) {
    const std::string lang = resolve_language(language_or_model, text);
    const bool is_telugu = lang == "telugu";
    const bool is_english = lang == "english";
    SingleModelEngine* engine = engine_for(lang);

    // Per-language defaults: Telugu 1.1x, English 1.0x, others OTHER_DEFAULT_SPEED.
    float speed = is_telugu ? config_.telugu_default_speed
                : is_english ? config_.english_default_speed : config_.other_default_speed;
    if (speed_override.has_value() && speed_override.value() > 0.0f) {
        speed = speed_override.value();
    }
    // Durations scale with 1/speed, so a tiny speed would allocate unbounded mel frames.
    speed = std::clamp(speed, 0.25f, 4.0f);

    std::string prepared = clean_text(text, lang);
    // The Telugu model declares the "inference" text front end (numbers read, English words
    // transliterated); without it they are dropped by the vocabulary fit. Telugu script is unchanged.
    if (is_telugu && config_.telugu_read_mixed) prepared = telugu_frontend_.convert(prepared);

    if (model_text) *model_text = engine->normalize_text(prepared);

    // Pitch shift (duration kept), before the loudness step so the level is measured on the final voice.
    const float pitch = std::clamp(
        pitch_semitones.value_or(is_telugu ? config_.telugu_pitch_semitones
                                 : is_english ? config_.english_pitch_semitones : 0.0f),
        -12.0f, 12.0f);

    std::vector<float> audio = dsp::pitch_shift(engine->synthesize(prepared, voice, speed, seed), pitch, config_.sample_rate);
    // The Indic-language models (and their training data) are ~12-20 dB quieter than English;
    // the author's own samples measure the same, so this is not a pipeline bug.
    const float target = is_telugu ? config_.telugu_loudness_dbfs : config_.other_loudness_dbfs;
    // Volume boost in dB (request "gain_db", else OUTPUT_GAIN_DB), applied through the limiter.
    const float boost = std::clamp(gain_db.value_or(config_.output_gain_db), -20.0f, 20.0f);
    if (!is_english && target < 0.0f) {
        normalize_loudness(audio, config_.sample_rate, target + boost);
    } else {
        // English (or loudness off): no level normalization, but always the limiter: the English
        // model's raw output can reach full scale and clip.
        if (std::abs(boost) > 0.01f) {
            const float g = std::pow(10.0f, boost / 20.0f);
            for (float& x : audio) x *= g;
        }
        limit_peaks(audio, config_.sample_rate);
    }

    return WavWriter::encode_wav(audio, config_.sample_rate, 1);
}

std::vector<VoiceInfo> TTSService::base_voices() const {
    return {
        VoiceInfo{
            .id = "indic-te-female",
            .name = "Telugu Female (Padmavathi)",
            .language = "telugu",
            .locale = "te-IN",
            .gender = "female",
            .default_speed = config_.telugu_default_speed, // 1.1x
            .model_repo = "sulabhkatiyar/indic-tiny-tts-telugu"
        },
        VoiceInfo{
            .id = "indic-te-male",
            .name = "Telugu Male (Venkatesh)",
            .language = "telugu",
            .locale = "te-IN",
            .gender = "male",
            .default_speed = config_.telugu_default_speed, // 1.1x
            .model_repo = "sulabhkatiyar/indic-tiny-tts-telugu"
        },
        VoiceInfo{
            .id = "indic-en-female",
            .name = "Indian English Female",
            .language = "english",
            .locale = "en-IN",
            .gender = "female",
            .default_speed = config_.english_default_speed, // 1.0x
            .model_repo = "sulabhkatiyar/indic-tiny-tts-english"
        },
        VoiceInfo{
            .id = "indic-en-male",
            .name = "Indian English Male",
            .language = "english",
            .locale = "en-IN",
            .gender = "male",
            .default_speed = config_.english_default_speed, // 1.0x
            .model_repo = "sulabhkatiyar/indic-tiny-tts-english"
        }
    };
}

std::vector<VoiceInfo> TTSService::list_voices() const {
    std::vector<VoiceInfo> out = base_voices();
    for (const auto& l : LANGUAGES) {
        if (!other_engines_.contains(std::string(l.name))) continue;
        for (std::string gender : {"female", "male"}) {
            out.push_back(VoiceInfo{
                .id = "indic-" + std::string(l.code) + "-" + gender,
                .name = std::string(l.label) + (gender == "female" ? " Female" : " Male"),
                .language = std::string(l.name),
                .locale = std::string(l.locale),
                .gender = gender,
                .default_speed = config_.other_default_speed,
                .model_repo = "sulabhkatiyar/indic-tiny-tts-" + std::string(l.name)});
        }
    }
    return out;
}

} // namespace tts
