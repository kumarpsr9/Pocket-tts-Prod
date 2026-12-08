#include "tts_config.hpp"
#include "tts_engine.hpp"
#include <iostream>
#include <chrono>
#include <vector>
#include <numeric>
#include <algorithm>
#include <sys/resource.h>

long get_rss_kb() {
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    return usage.ru_maxrss; // in kilobytes on Linux
}

int main(int argc, char* argv[]) {
    const std::string env_path = (argc > 1) ? argv[1] : "config.onnx.env";
    std::cout << "========================================================\n"
              << "       C++20 ONNX Runtime Microbenchmark Suite          \n"
              << "========================================================\n";

    long rss_start = get_rss_kb();
    auto t_init_start = std::chrono::high_resolution_clock::now();

    auto config = tts::TTSConfig::load(env_path);
    tts::TTSService service(config);

    auto t_init_end = std::chrono::high_resolution_clock::now();
    double init_ms = std::chrono::duration<double, std::milli>(t_init_end - t_init_start).count();
    long rss_init = get_rss_kb();

    std::cout << "[*] Model Load Time: " << init_ms << " ms | RSS: " << (rss_init / 1024.0) << " MB\n\n";

    std::vector<std::pair<std::string, std::string>> tests = {
        {"Short (~27 chars)", "నమస్కారం, మీరు ఎలా ఉన్నారు?"},
        {"Medium (~108 chars)", "కృత్రిమ మేధస్సు మరియు సహజ భాషా ప్రాసెసింగ్ సాంకేతికతలు నేడు సమాచార ప్రసారంలో విప్లవాత్మక మార్పులు తెస్తున్నాయి."},
        {"Long (~195 chars)", "భారతీయ భాషల కోసం రూపొందించబడిన ఈ కృత్రిమ మేధస్సు వాక్ సంశ్లేషణ వ్యవస్థ అత్యంత వేగంగా మరియు తక్కువ వనరులతో పనిచేస్తుంది. ఆధునిక సాంకేతికతలతో ప్రతిధ్వనించే స్పష్టమైన ఉచ్చారణను అందిస్తుంది."}
    };

    for (const auto& [label, text] : tests) {
        std::cout << "--- Testing: " << label << " ---\n";

        // Warmup / Cold run
        auto t_cold_start = std::chrono::high_resolution_clock::now();
        auto wav_cold = service.synthesize_wav(text, "telugu", "female", 1.1f);
        auto t_cold_end = std::chrono::high_resolution_clock::now();
        double cold_ms = std::chrono::duration<double, std::milli>(t_cold_end - t_cold_start).count();
        double audio_sec = static_cast<double>(wav_cold.size() - 44) / (24000.0 * 2.0);

        std::cout << "  Cold Run: " << cold_ms << " ms | Audio Duration: " << audio_sec << " s | RTF: " << (cold_ms / 1000.0 / audio_sec) << "\n";

        // 10 Warm runs
        constexpr int N_RUNS = 10;
        std::vector<double> latencies;
        latencies.reserve(N_RUNS);

        for (int i = 0; i < N_RUNS; ++i) {
            auto t0 = std::chrono::high_resolution_clock::now();
            auto wav = service.synthesize_wav(text, "telugu", "female", 1.1f);
            auto t1 = std::chrono::high_resolution_clock::now();
            latencies.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        std::sort(latencies.begin(), latencies.end());
        double sum = std::accumulate(latencies.begin(), latencies.end(), 0.0);
        double mean = sum / N_RUNS;
        double p50 = latencies[N_RUNS / 2];
        double p95 = latencies[static_cast<size_t>(N_RUNS * 0.95)];
        double min_val = latencies.front();
        double max_val = latencies.back();
        double rtf = (mean / 1000.0) / audio_sec;

        std::cout << "  Warm Runs (N=" << N_RUNS << "):\n"
                  << "    Min:  " << min_val << " ms\n"
                  << "    Mean: " << mean << " ms\n"
                  << "    p50:  " << p50 << " ms\n"
                  << "    p95:  " << p95 << " ms\n"
                  << "    Max:  " << max_val << " ms\n"
                  << "    RTF:  " << rtf << " (1/" << (1.0 / rtf) << "x Real-Time)\n"
                  << "    Throughput: " << (audio_sec / (mean / 1000.0)) << " audio sec/sec\n\n";
    }

    long rss_end = get_rss_kb();
    std::cout << "[*] Final Peak RSS: " << (rss_end / 1024.0) << " MB (Delta: +" << ((rss_end - rss_start) / 1024.0) << " MB)\n";

    return 0;
}
