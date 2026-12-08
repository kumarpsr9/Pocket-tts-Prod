#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace tts {

class WavWriter {
public:
    static std::vector<uint8_t> encode_wav(
        const std::vector<float>& audio_samples,
        uint32_t sample_rate = 24000,
        uint16_t num_channels = 1
    ) {
        uint32_t num_samples = static_cast<uint32_t>(audio_samples.size());
        uint16_t bits_per_sample = 16;
        uint16_t bytes_per_sample = bits_per_sample / 8;
        uint32_t subchunk2_size = num_samples * num_channels * bytes_per_sample;
        uint32_t chunk_size = 36 + subchunk2_size;
        uint32_t byte_rate = sample_rate * num_channels * bytes_per_sample;
        uint16_t block_align = num_channels * bytes_per_sample;

        std::vector<uint8_t> buffer;
        buffer.reserve(44 + subchunk2_size);

        // Helper lambdas to write binary data in little-endian
        auto write_bytes = [&](const char* data, size_t len) {
            buffer.insert(buffer.end(), data, data + len);
        };
        auto write_u32 = [&](uint32_t val) {
            uint8_t bytes[4] = {
                static_cast<uint8_t>(val & 0xFF),
                static_cast<uint8_t>((val >> 8) & 0xFF),
                static_cast<uint8_t>((val >> 16) & 0xFF),
                static_cast<uint8_t>((val >> 24) & 0xFF)
            };
            buffer.insert(buffer.end(), bytes, bytes + 4);
        };
        auto write_u16 = [&](uint16_t val) {
            uint8_t bytes[2] = {
                static_cast<uint8_t>(val & 0xFF),
                static_cast<uint8_t>((val >> 8) & 0xFF)
            };
            buffer.insert(buffer.end(), bytes, bytes + 2);
        };

        // RIFF header
        write_bytes("RIFF", 4);
        write_u32(chunk_size);
        write_bytes("WAVE", 4);

        // "fmt " subchunk
        write_bytes("fmt ", 4);
        write_u32(16); // Subchunk1Size for PCM
        write_u16(1);  // AudioFormat: 1 = PCM
        write_u16(num_channels);
        write_u32(sample_rate);
        write_u32(byte_rate);
        write_u16(block_align);
        write_u16(bits_per_sample);

        // "data" subchunk
        write_bytes("data", 4);
        write_u32(subchunk2_size);

        // Convert float samples [-1.0, 1.0] to int16
        for (float s : audio_samples) {
            float clamped = std::clamp(s, -1.0f, 1.0f);
            int16_t pcm = static_cast<int16_t>(clamped * 32767.0f);
            write_u16(static_cast<uint16_t>(pcm));
        }

        return buffer;
    }
};

} // namespace tts
