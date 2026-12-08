#include "tts_config.hpp"
#include "tts_engine.hpp"
#include <iostream>
#include <string>
#include <fstream>
#include <chrono>

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [text] [options]\n"
              << "Options:\n"
              << "  -l, --lang <telugu|english>    Language (default: telugu)\n"
              << "  -v, --voice <female|male>      Voice (default: female)\n"
              << "  -s, --speed <float>            Speech speed (Telugu default: 1.1, English default: 1.0)\n"
              << "  -o, --out <path>               Output WAV filename (default: output.wav)\n"
              << "  --seed <uint>                  Random seed for ODE sampling (optional)\n"
              << "  -c, --config <path>            Config env file (default: config.onnx.env)\n"
              << "  -h, --help                     Display this help message\n"
              << "\nExample:\n"
              << "  " << prog << " \"నమస్కారం, మీరు ఎలా ఉన్నారు?\" --lang telugu --speed 1.1 --out telugu.wav\n"
              << "  " << prog << " \"Hello and welcome to AI Space!\" --lang english --speed 1.0 --out english.wav\n";
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string text;
    std::string lang = "telugu";
    std::string voice = "female";
    std::optional<float> speed_opt = std::nullopt;
    std::optional<uint32_t> seed_opt = std::nullopt;
    std::string out_path = "output.wav";
    std::string config_path = "config.onnx.env";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "-l" || arg == "--lang") {
            if (++i < argc) lang = argv[i];
        } else if (arg == "-v" || arg == "--voice") {
            if (++i < argc) voice = argv[i];
        } else if (arg == "-s" || arg == "--speed") {
            if (++i < argc) speed_opt = std::stof(argv[i]);
        } else if (arg == "-o" || arg == "--out") {
            if (++i < argc) out_path = argv[i];
        } else if (arg == "--seed") {
            if (++i < argc) seed_opt = static_cast<uint32_t>(std::stoul(argv[i]));
        } else if (arg == "-c" || arg == "--config") {
            if (++i < argc) config_path = argv[i];
        } else if (text.empty() && arg[0] != '-') {
            text = arg;
        }
    }

    if (text.empty()) {
        std::cerr << "[-] Error: No input text provided.\n";
        print_usage(argv[0]);
        return 1;
    }

    auto config = tts::TTSConfig::load(config_path);
    tts::TTSService service(config);

    if (!service.is_ready()) {
        std::cerr << "[-] Error: TTS engine failed to initialize.\n";
        return 1;
    }

    float speed = (lang == "telugu") ? config.telugu_default_speed : config.english_default_speed;
    if (speed_opt.has_value()) {
        speed = speed_opt.value();
    }

    std::cout << "[*] Synthesizing text: \"" << text << "\"\n"
              << "[*] Language: " << lang << " | Voice: " << voice << " | Speed: " << speed << "x\n";

    auto start = std::chrono::high_resolution_clock::now();
    auto wav_bytes = service.synthesize_wav(text, lang, voice, speed_opt, seed_opt);
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::high_resolution_clock::now() - start
    ).count();

    std::ofstream out_file(out_path, std::ios::binary);
    if (!out_file.is_open()) {
        std::cerr << "[-] Error: Failed to open output file " << out_path << "\n";
        return 1;
    }

    out_file.write(reinterpret_cast<const char*>(wav_bytes.data()), wav_bytes.size());
    out_file.close();

    std::cout << "[+] Successfully generated " << out_path << " (" << wav_bytes.size()
              << " bytes) in " << duration << " ms!\n";

    return 0;
}
