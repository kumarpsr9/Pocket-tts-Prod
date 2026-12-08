#pragma once
// The languages of the sulabhkatiyar/indic-tiny-tts-<name> model family (same architecture, one
// female + one male voice each), how requests name them, and script-based detection.
#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tts {

struct LanguageInfo {
    std::string_view name;      // "hindi": model directory and the canonical request value
    std::string_view code;      // "hi": ISO 639-1, also used in voice ids (indic-hi-female)
    std::string_view label;     // "Hindi"
    std::string_view locale;    // "hi-IN"
    char32_t block_start;       // Unicode block of the script, for detection (0 = Latin)
    char32_t block_end;
};

// Order matters for detection: when two languages share a script (Hindi/Marathi = Devanagari,
// Bengali/Assamese = Bengali script) the first one that is loaded wins.
inline constexpr std::array<LanguageInfo, 12> LANGUAGES{{
    {"telugu", "te", "Telugu", "te-IN", 0x0C00, 0x0C7F},
    {"english", "en", "Indian English", "en-IN", 0, 0},
    {"hindi", "hi", "Hindi", "hi-IN", 0x0900, 0x097F},
    {"marathi", "mr", "Marathi", "mr-IN", 0x0900, 0x097F},
    {"bengali", "bn", "Bengali", "bn-IN", 0x0980, 0x09FF},
    {"assamese", "as", "Assamese", "as-IN", 0x0980, 0x09FF},
    {"punjabi", "pa", "Punjabi", "pa-IN", 0x0A00, 0x0A7F},
    {"gujarati", "gu", "Gujarati", "gu-IN", 0x0A80, 0x0AFF},
    {"odia", "or", "Odia", "or-IN", 0x0B00, 0x0B7F},
    {"tamil", "ta", "Tamil", "ta-IN", 0x0B80, 0x0BFF},
    {"kannada", "kn", "Kannada", "kn-IN", 0x0C80, 0x0CFF},
    {"malayalam", "ml", "Malayalam", "ml-IN", 0x0D00, 0x0D7F},
}};

inline const LanguageInfo* find_language(std::string_view name) {
    for (const auto& l : LANGUAGES)
        if (l.name == name) return &l;
    return nullptr;
}

inline std::string to_lower(std::string_view s) {
    std::string out(s);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
    return out;
}

// A language named by a request field: a name ("hindi"), a code ("hi"), a locale ("hi-in"), a model
// id containing the name ("indic-tiny-tts-hindi"), or a voice id with the code as a dash-separated
// part ("indic-hi-female"). Returns nullptr when nothing matches.
inline const LanguageInfo* language_from_string(std::string_view raw) {
    const std::string s = to_lower(raw);
    if (s.empty()) return nullptr;
    for (const auto& l : LANGUAGES) {
        if (s == l.name || s == l.code || s == to_lower(l.locale)) return &l;
    }
    for (const auto& l : LANGUAGES) {
        if (s.find(l.name) != std::string::npos) return &l;
    }
    // Dash/underscore-separated parts: "indic-hi-female" -> "hi". Not substrings: "female" has no "en".
    size_t start = 0;
    while (start <= s.size()) {
        size_t end = s.find_first_of("-_ ", start);
        if (end == std::string::npos) end = s.size();
        const std::string_view part(s.data() + start, end - start);
        for (const auto& l : LANGUAGES)
            if (part == l.code) return &l;
        start = end + 1;
    }
    return nullptr;
}

// The language whose script has the most letters in the text (preferring loaded languages for a
// shared script); English when there are none.
inline const LanguageInfo* detect_language(std::string_view text, const std::vector<std::string>& loaded) {
    auto is_loaded = [&](std::string_view n) { return std::find(loaded.begin(), loaded.end(), n) != loaded.end(); };
    std::vector<int> counts(LANGUAGES.size(), 0);
    for (size_t i = 0; i < text.size();) {
        const unsigned char c = text[i];
        char32_t cp = 0;
        int len = 1;
        if (c >= 0xF0) { len = 4; cp = c & 0x07; }
        else if (c >= 0xE0) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xC0) { len = 2; cp = c & 0x1F; }
        else { cp = c; }
        for (int k = 1; k < len && i + k < text.size(); ++k) cp = (cp << 6) | (text[i + k] & 0x3F);
        i += len;
        if (cp < 0x0900) continue;
        // The first loaded language for the script, else the first one at all (not loaded: the caller
        // then reports it instead of sending, say, Hindi text to the English model, which drops it all).
        int pick = -1;
        for (size_t j = 0; j < LANGUAGES.size(); ++j) {
            const auto& l = LANGUAGES[j];
            if (!l.block_start || cp < l.block_start || cp > l.block_end) continue;
            if (is_loaded(l.name)) { pick = static_cast<int>(j); break; }
            if (pick < 0) pick = static_cast<int>(j);
        }
        if (pick >= 0) ++counts[pick];
    }
    const auto best = std::max_element(counts.begin(), counts.end());
    if (*best > 0) {
        const LanguageInfo* l = &LANGUAGES[best - counts.begin()];
        // Shared scripts: letters only one of the two languages uses. Otherwise the first wins
        // (Hindi, Bengali); name the language in the request to be sure.
        auto has = [&](std::string_view utf8) { return text.find(utf8) != std::string_view::npos; };
        if (l->name == "bengali" && is_loaded("assamese") && (has("\u09F0") || has("\u09F1")))  // ৰ ৱ
            return find_language("assamese");
        if (l->name == "hindi" && is_loaded("marathi") && has("\u0933"))  // ळ
            return find_language("marathi");
        return l;
    }
    return find_language("english");
}

}  // namespace tts
