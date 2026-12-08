#pragma once
// Pitch shift that keeps the duration: WSOLA time-stretch by r, then a windowed-sinc
// resample by 1/r. r = 2^(semitones/12); r > 1 raises the pitch.
//
// WSOLA (waveform-similarity overlap-add) keeps pitch while changing length by picking, for each
// output frame, the input segment within +-tolerance that best continues the previous one, so
// periods line up and there is no phasiness. Formants move with the pitch (like a faster tape),
// which is natural for small shifts (+-4 semitones) and gets "chipmunk"-like beyond that.
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace tts::dsp {

inline std::vector<float> wsola_stretch(const std::vector<float>& x, double stretch, int sample_rate) {
    const int N = static_cast<int>(sample_rate * 0.030);   // 30 ms frames
    const int Hs = N / 2;                                    // synthesis hop (50% overlap)
    const int tol = static_cast<int>(sample_rate * 0.008);  // +-8 ms search, > one 125 Hz period
    const int L = Hs;                                        // samples compared for similarity
    const double Ha = Hs / stretch;                          // analysis hop
    const int n = static_cast<int>(x.size());
    if (n < 2 * N || std::abs(stretch - 1.0) < 1e-4) return x;

    std::vector<double> win(N);
    for (int i = 0; i < N; ++i) win[i] = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / N);

    const size_t out_len = static_cast<size_t>(std::llround(n * stretch));
    std::vector<double> out(out_len + N, 0.0), norm(out_len + N, 0.0);
    auto at = [&](int i) -> double { return (i >= 0 && i < n) ? x[i] : 0.0; };

    int prev = 0;
    size_t out_pos = 0;
    for (int k = 0;; ++k) {
        const int target = static_cast<int>(std::llround(k * Ha));
        if (target >= n || out_pos >= out_len) break;
        int best = target;
        if (k > 0) {
            // Natural continuation of the previous frame; find the candidate most like it.
            const int ref = prev + Hs;
            double best_score = -1e300;
            for (int c = std::max(0, target - tol); c <= std::min(n - 1, target + tol); ++c) {
                double dot = 0.0;
                for (int i = 0; i < L; ++i) dot += at(c + i) * at(ref + i);
                if (dot > best_score) { best_score = dot; best = c; }
            }
        }
        for (int i = 0; i < N; ++i) {
            out[out_pos + i] += at(best + i) * win[i];
            norm[out_pos + i] += win[i];
        }
        prev = best;
        out_pos += Hs;
    }

    std::vector<float> y(out_len);
    for (size_t i = 0; i < out_len; ++i) y[i] = static_cast<float>(norm[i] > 1e-6 ? out[i] / norm[i] : 0.0);
    return y;
}

// Resample by reading the input every `step` samples (output length = input / step), with a
// Hann-windowed sinc low-pass at min(1, 1/step) of Nyquist so a pitch rise does not alias.
inline std::vector<float> resample(const std::vector<float>& x, double step) {
    const int n = static_cast<int>(x.size());
    const size_t out_len = static_cast<size_t>(n / step);
    const double fc = std::min(1.0, 1.0 / step) * 0.95;
    const int half = static_cast<int>(std::ceil(16.0 / fc));  // taps on each side
    std::vector<float> y(out_len);
    for (size_t j = 0; j < out_len; ++j) {
        const double t = j * step;
        const int c = static_cast<int>(std::floor(t));
        double acc = 0.0, wsum = 0.0;
        for (int k = c - half + 1; k <= c + half; ++k) {
            if (k < 0 || k >= n) continue;
            const double d = t - k;
            const double s = (std::abs(d) < 1e-9) ? 1.0 : std::sin(std::numbers::pi * fc * d) / (std::numbers::pi * fc * d);
            const double w = 0.5 + 0.5 * std::cos(std::numbers::pi * d / half);
            acc += x[k] * s * w;
            wsum += s * w;
        }
        y[j] = static_cast<float>(wsum != 0.0 ? acc / wsum : 0.0);
    }
    return y;
}

inline std::vector<float> pitch_shift(const std::vector<float>& x, float semitones, int sample_rate) {
    if (std::abs(semitones) < 0.01f || x.empty()) return x;
    const double r = std::pow(2.0, semitones / 12.0);
    std::vector<float> y = resample(wsola_stretch(x, r, sample_rate), r);
    for (float& s : y) s = std::clamp(s, -1.0f, 1.0f);
    return y;
}

}  // namespace tts::dsp
