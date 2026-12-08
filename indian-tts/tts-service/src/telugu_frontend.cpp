#include "telugu_frontend.hpp"

#include <algorithm>
#include <array>
#include <iterator>
#include <tuple>
#include <fstream>
#include <utility>
#include <vector>

namespace tts::telugu {
namespace {

// ------------------------------------------------------------------ UTF-8 helpers

std::u32string to_u32(std::string_view s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        const auto c = static_cast<unsigned char>(s[i]);
        char32_t cp;
        size_t len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c >> 5) == 0x6) { cp = c & 0x1F; len = 2; }
        else if ((c >> 4) == 0xE) { cp = c & 0x0F; len = 3; }
        else if ((c >> 3) == 0x1E) { cp = c & 0x07; len = 4; }
        else { out.push_back(0xFFFD); ++i; continue; }
        if (i + len > s.size()) { out.push_back(0xFFFD); break; }
        for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
        out.push_back(cp);
        i += len;
    }
    return out;
}

void append_utf8(std::string& out, char32_t cp) {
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

std::string to_utf8(std::u32string_view s) {
    std::string out;
    for (char32_t cp : s) append_utf8(out, cp);
    return out;
}

bool is_ascii_letter(char32_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; }
bool is_space(char32_t c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v' || c == 0xA0; }

// ------------------------------------------------------------------ numbers (textnorm/numbers.py, "te")

// ASCII digits + the native digit blocks the reference accepts (Devanagari ... Malayalam, Telugu included).
int digit_value(char32_t c) {
    if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
    static constexpr char32_t zeros[] = {0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6, 0x0D66};
    for (char32_t z : zeros) if (c >= z && c <= z + 9) return static_cast<int>(c - z);
    return -1;
}
bool is_digit(char32_t c) { return digit_value(c) >= 0; }

const std::array<std::string, 100>& units() {
    static const std::array<std::string, 100> table = [] {
        const char* base[] = {"సున్నా", "ఒకటి", "రెండు", "మూడు", "నాలుగు", "ఐదు", "ఆరు", "ఏడు", "ఎనిమిది", "తొమ్మిది",
                              "పది", "పదకొండు", "పన్నెండు", "పదమూడు", "పద్నాలుగు", "పదిహేను", "పదహారు", "పదిహేడు",
                              "పద్దెనిమిది", "పందొమ్మిది"};
        const char* tens[] = {"ఇరవై", "ముప్పై", "నలభై", "యాభై", "అరవై", "డెబ్బై", "ఎనభై", "తొంభై"};
        std::array<std::string, 100> t;
        for (int i = 0; i < 20; ++i) t[i] = base[i];
        for (int k = 0; k < 8; ++k) {
            t[20 + 10 * k] = tens[k];
            for (int u = 1; u <= 9; ++u) t[20 + 10 * k + u] = std::string(tens[k]) + " " + base[u];
        }
        return t;
    }();
    return table;
}

// (final, non-final) forms; non-final is used when a smaller non-zero part follows.
std::string hundreds_word(int d, bool final) {
    if (d == 1) return final ? "వంద" : "నూట";
    return units()[d] + (final ? " వందలు" : " వందల");
}

std::string scale_word(int value, int scale, bool final) {  // scale: 0 thousand, 1 lakh, 2 crore
    static const char* singular[] = {"వెయ్యి", "ఒక లక్ష", "ఒక కోటి"};
    static const char* fin[] = {"వేలు", "లక్షలు", "కోట్లు"};
    static const char* nonfin[] = {"వేల", "లక్షల", "కోట్ల"};
    if (value == 1) return singular[scale];
    return units()[value] + " " + (final ? fin[scale] : nonfin[scale]);
}

std::string read_digits(const std::string& digits) {
    std::string out;
    for (char c : digits) {
        if (!out.empty()) out += ' ';
        out += units()[c - '0'];
    }
    return out;
}

constexpr size_t kMaxCardinalDigits = 9;

std::string integer_words(const std::string& digits) {
    if ((digits.size() > 1 && digits[0] == '0') || digits.size() > kMaxCardinalDigits) return read_digits(digits);
    return MixedToTelugu::cardinal(std::stoll(digits));
}

// "1,500" / "1,50,000" style groups -> digits, else "".
std::string grouped(const std::string& body) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= body.size(); ++i) {
        if (i == body.size() || body[i] == ',') { parts.push_back(body.substr(start, i - start)); start = i + 1; }
    }
    if (parts.size() < 2) return "";
    auto all_len = [&](size_t from, size_t to, size_t len) {
        for (size_t i = from; i < to; ++i) if (parts[i].size() != len) return false;
        return true;
    };
    const size_t first = parts[0].size();
    const bool western = first >= 1 && first <= 3 && all_len(1, parts.size(), 3);
    const bool indian = parts.size() >= 3 && first >= 1 && first <= 2 && all_len(1, parts.size() - 1, 2) &&
                        parts.back().size() == 3;
    if (!western && !indian) return "";
    std::string out;
    for (auto& p : parts) out += p;
    return out;
}

std::vector<std::string> split_any(const std::string& s, const std::string& seps) {
    std::vector<std::string> parts;
    size_t start = 0;
    for (size_t i = 0; i <= s.size(); ++i) {
        if (i == s.size() || seps.find(s[i]) != std::string::npos) { parts.push_back(s.substr(start, i - start)); start = i + 1; }
    }
    return parts;
}

std::string join_integers(const std::vector<std::string>& parts, const char* sep) {
    std::string out;
    for (auto& p : parts) {
        if (p.empty()) continue;
        if (!out.empty()) out += sep;
        out += integer_words(p);
    }
    return out;
}

// Words for a numeric body (ASCII digits and , . : / separators). Never fails: anything unusual is read
// part by part, so no digit is ever silently dropped.
std::string body_words(const std::string& body) {
    const auto n_colon = std::count(body.begin(), body.end(), ':');
    const auto n_slash = std::count(body.begin(), body.end(), '/');
    const auto n_dot = std::count(body.begin(), body.end(), '.');
    const auto n_comma = std::count(body.begin(), body.end(), ',');

    if (n_colon == 1 && !n_slash && !n_dot && !n_comma) {  // hh:mm
        auto hm = split_any(body, ":");
        if (hm[0].size() <= 2 && hm[1].size() == 2) {
            const int h = std::stoi(hm[0]), m = std::stoi(hm[1]);
            if (h >= 1 && h <= 23 && m >= 0 && m <= 59) {
                std::string hour = h == 1 ? "ఒంటి గంట" : units()[h] + (m == 0 ? " గంటలు" : " గంటల");
                if (m == 0) return hour;
                return hour + " " + units()[m] + (m == 1 ? " నిమిషం" : " నిమిషాలు");
            }
        }
    }
    if (n_colon || n_slash || n_dot > 1) return join_integers(split_any(body, ":/.,"), " ");
    if (n_dot == 1) {
        auto ip = split_any(body, ".");
        std::string int_digits = ip[0];
        if (ip[1].find(',') == std::string::npos && !int_digits.empty()) {
            if (int_digits.find(',') != std::string::npos) int_digits = grouped(int_digits);
            if (!int_digits.empty()) return integer_words(int_digits) + " పాయింట్ " + read_digits(ip[1]);
        }
        return join_integers(split_any(body, ".,"), " ");
    }
    if (n_comma) {
        const std::string digits = grouped(body);
        if (!digits.empty()) return integer_words(digits);
        return join_integers(split_any(body, ","), ",");
    }
    return integer_words(body);
}

// ------------------------------------------------------------------ translit (textnorm/_translit, "te")

// Telugu = Devanagari + 0x300 (the blocks are parallel); "te" has no consonant overrides.
std::string dev(char32_t devanagari_cp) {
    std::string out;
    append_utf8(out, devanagari_cp + 0x300);
    return out;
}

struct Unit { bool vowel; std::string id; };

const std::unordered_map<std::string, std::string>& te_cons() {
    static const std::unordered_map<std::string, std::string> t = [] {
        const std::pair<const char*, char32_t> dev_cons[] = {
            {"k", 0x0915}, {"kh", 0x0916}, {"g", 0x0917}, {"gh", 0x0918}, {"ch", 0x091A}, {"chh", 0x091B},
            {"j", 0x091C}, {"jh", 0x091D}, {"t", 0x091F}, {"th", 0x0925}, {"d", 0x0921}, {"dh", 0x0927},
            {"dd", 0x0926}, {"n", 0x0928}, {"p", 0x092A}, {"ph", 0x092B}, {"b", 0x092C}, {"bh", 0x092D},
            {"m", 0x092E}, {"y", 0x092F}, {"r", 0x0930}, {"l", 0x0932}, {"v", 0x0935}, {"w", 0x0935},
            {"sh", 0x0936}, {"s", 0x0938}, {"h", 0x0939}, {"f", 0x092B}, {"z", 0x091C}};
        std::unordered_map<std::string, std::string> m;
        for (auto& [id, cp] : dev_cons) m[id] = dev(cp);
        return m;
    }();
    return t;
}

// vowel id -> (independent, sign); sign "" = inherent vowel
const std::unordered_map<std::string, std::pair<std::string, std::string>>& te_vowels() {
    static const std::unordered_map<std::string, std::pair<std::string, std::string>> t = [] {
        const std::tuple<const char*, char32_t, char32_t> dev_vow[] = {
            {"a", 0x0905, 0}, {"aa", 0x0906, 0x093E}, {"i", 0x0907, 0x093F}, {"ii", 0x0908, 0x0940},
            {"u", 0x0909, 0x0941}, {"uu", 0x090A, 0x0942}, {"e", 0x090F, 0x0947}, {"ai", 0x0910, 0x0948},
            {"o", 0x0913, 0x094B}, {"au", 0x0914, 0x094C}, {"e_s", 0x090E, 0x0946}};
        std::unordered_map<std::string, std::pair<std::string, std::string>> m;
        for (auto& [id, ind, sign] : dev_vow) m[id] = {dev(ind), sign ? dev(sign) : std::string()};
        return m;
    }();
    return t;
}

const std::string kVirama = dev(0x094D);    // U+0C4D
const std::string kAnusvara = dev(0x0902);  // U+0C02

bool is_vowel_letter(char c) { return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u'; }

std::string replace_all(std::string s, const std::string& from, const std::string& to) {
    for (size_t p = s.find(from); p != std::string::npos; p = s.find(from, p + to.size())) s.replace(p, from.size(), to);
    return s;
}

std::vector<Unit> parse(const std::string& word) {
    std::string w;
    for (char ch : word) {  // collapse doubled consonants
        if (!w.empty() && ch == w.back() && !is_vowel_letter(ch)) continue;
        w += ch;
    }
    w = replace_all(w, "tion", "shan");

    static const std::pair<const char*, const char*> vowel_graphs[] = {
        {"aa", "aa"}, {"ai", "ai"}, {"au", "au"}, {"ee", "ii"}, {"ea", "ii"}, {"ie", "ii"},
        {"oo", "uu"}, {"ou", "au"}, {"oa", "o"}, {"ei", "e"}, {"ii", "ii"}, {"uu", "uu"}};
    static const char* cons_graphs[] = {"chh", "ch", "sh", "kh", "gh", "jh", "th", "dh", "ph", "bh", "ck"};
    static const std::string single_cons = "kgjtdnpbmrlvwshfzq";

    std::vector<Unit> units_out;
    const size_t n = w.size();
    auto starts = [&](const char* g, size_t i) { return w.compare(i, std::char_traits<char>::length(g), g) == 0; };
    size_t i = 0;
    while (i < n) {
        const char ch = w[i];
        if (is_vowel_letter(ch)) {
            bool matched = false;
            for (auto& [g, vid] : vowel_graphs) {
                if (starts(g, i)) { units_out.push_back({true, vid}); i += 2; matched = true; break; }
            }
            if (matched) continue;
            if (ch == 'a' && starts("ay", i) && (i + 2 == n || !is_vowel_letter(w[i + 2]))) {
                units_out.push_back({true, "e"});
                i += 2;
                continue;
            }
            units_out.push_back({true, std::string(1, ch)});
            ++i;
            continue;
        }
        if (ch == 'y') {
            const bool prev_c = !units_out.empty() && !units_out.back().vowel;
            const bool nxt_v = i + 1 < n && is_vowel_letter(w[i + 1]);
            if (!nxt_v && (prev_c || units_out.empty())) units_out.push_back({true, i + 1 == n ? "ii" : "i"});
            else units_out.push_back({false, "y"});
            ++i;
            continue;
        }
        bool matched = false;
        for (const char* g : cons_graphs) {
            if (starts(g, i)) {
                units_out.push_back({false, std::string(g) == "ck" ? "k" : g});
                i += std::char_traits<char>::length(g);
                matched = true;
                break;
            }
        }
        if (matched) continue;
        if (ch == 'x') {
            units_out.push_back({false, "k"});
            units_out.push_back({false, "s"});
        } else if (ch == 'c') {
            const char nxt = i + 1 < n ? w[i + 1] : '\0';
            units_out.push_back({false, (nxt == 'e' || nxt == 'i' || nxt == 'y') ? "s" : "k"});
        } else if (single_cons.find(ch) != std::string::npos) {
            units_out.push_back({false, ch == 'q' ? "k" : std::string(1, ch)});
        }
        ++i;
    }
    return units_out;
}

std::string render(const std::vector<Unit>& u) {
    std::string out;
    const size_t n = u.size();
    for (size_t idx = 0; idx < n; ++idx) {
        const Unit* nxt = idx + 1 < n ? &u[idx + 1] : nullptr;
        if (u[idx].vowel) {
            const bool prev_c = idx > 0 && !u[idx - 1].vowel;
            const auto& v = te_vowels().at(u[idx].id);
            if (prev_c) out += (u[idx].id == "a" && !nxt) ? te_vowels().at("aa").second : v.second;
            else out += v.first;
            continue;
        }
        const std::string& id = u[idx].id;
        static const std::string no_nasal[] = {"y", "r", "l", "v", "w", "h", "n", "m"};
        bool nasal_before_cons = (id == "n" || id == "m") && nxt && !nxt->vowel && idx > 0 &&
                                 std::find(std::begin(no_nasal), std::end(no_nasal), nxt->id) == std::end(no_nasal);
        if (nasal_before_cons) { out += kAnusvara; continue; }
        out += te_cons().at(id);
        if (!nxt || !nxt->vowel) out += kVirama;  // word-final (te writes a virama) or before a consonant
    }
    return out;
}

const char* kLetterNames[26] = {"ఎ", "బి", "సి", "డి", "ఈ", "ఎఫ్", "జి", "హెచ్", "ఐ", "జె", "కె", "ఎల్", "ఎం",
                                "ఎన్", "ఓ", "పి", "క్యూ", "ఆర్", "ఎస్", "టి", "యు", "వి", "డబ్ల్యూ", "ఎక్స్", "వై", "జెడ్"};

std::string spell_letters(const std::string& w) {
    std::string out;
    for (char c : w) if (c >= 'a' && c <= 'z') out += kLetterNames[c - 'a'];
    return out;
}

bool is_acronym_like(const std::string& w) {
    return w.size() == 1 || w.find_first_of("aeiouy") == std::string::npos;
}

// Latin run: [A-Za-z]+('[A-Za-z]+)* starting at i; returns its length (0 if none).
size_t latin_run_len(const std::string& s, size_t i) {
    auto alpha = [&](size_t k) { return k < s.size() && is_ascii_letter(static_cast<unsigned char>(s[k])); };
    if (!alpha(i)) return 0;
    size_t j = i;
    while (alpha(j)) ++j;
    while (j < s.size() && s[j] == '\'' && alpha(j + 1)) {
        ++j;
        while (alpha(j)) ++j;
    }
    return j - i;
}

}  // namespace

// ------------------------------------------------------------------ public

std::string MixedToTelugu::cardinal(long long n) {
    if (n < 0 || n >= 1000000000LL) return read_digits(std::to_string(n < 0 ? -n : n));
    if (n < 100) return units()[n];
    const int crore = static_cast<int>(n / 10000000), lakh = static_cast<int>(n / 100000 % 100);
    const int thousand = static_cast<int>(n / 1000 % 100), hundred = static_cast<int>(n / 100 % 10);
    const int rest = static_cast<int>(n % 100);
    const int parts[5] = {crore, lakh, thousand, hundred, rest};
    std::string out;
    for (int i = 0; i < 5; ++i) {
        if (!parts[i]) continue;
        bool final = true;
        for (int k = i + 1; k < 5; ++k) if (parts[k]) final = false;
        std::string w = i == 4 ? units()[parts[i]]
                      : i == 3 ? hundreds_word(parts[i], final)
                               : scale_word(parts[i], 2 - i, final);
        if (!out.empty()) out += ' ';
        out += w;
    }
    return out;
}

std::string MixedToTelugu::rule_translit(const std::string& w) { return render(parse(w)); }

bool MixedToTelugu::load_lexicon(const std::string& path) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    if (!std::getline(f, line) || line.rfind("#", 0) != 0 || line.find("translit-1.2") == std::string::npos) return false;
    std::unordered_map<std::string, std::string> lex;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos || t1 == 0 || line[0] == '#') continue;
        const size_t t2 = line.find('\t', t1 + 1);
        lex[line.substr(0, t1)] = line.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1);
    }
    lex_ = std::move(lex);
    return true;
}

std::string MixedToTelugu::word(const std::string& run, LatinStats* stats) const {
    std::string w;
    for (char c : run) w += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
    if (auto it = lex_.find(w); it != lex_.end()) {
        if (stats) ++stats->lexicon;
        return it->second;
    }
    std::string bare;
    for (char c : w) if (c != '\'') bare += c;
    if (bare != w) {
        if (auto it = lex_.find(bare); it != lex_.end()) {
            if (stats) ++stats->lexicon;
            return it->second;
        }
    }
    if (bare.empty()) { if (stats) ++stats->rules; return ""; }
    if (is_acronym_like(bare)) { if (stats) ++stats->letters; return spell_letters(bare); }
    if (stats) ++stats->rules;
    return rule_translit(bare);
}

std::string MixedToTelugu::token(const std::string& tok, LatinStats* stats) const {
    // Gloss: one Latin run glued to one non-ASCII run (fileఫైల్ -> ఫైల్): keep the native word once.
    auto non_ascii_from = [&](size_t i) {
        for (size_t k = i; k < tok.size(); ++k) if (static_cast<unsigned char>(tok[k]) < 0x80) return false;
        return i < tok.size();
    };
    const size_t lead = latin_run_len(tok, 0);
    if (lead && lead < tok.size() && non_ascii_from(lead)) {
        const std::string native = tok.substr(lead), out = word(tok.substr(0, lead), stats);
        return out == native ? native : out + native;
    }
    size_t first_ascii = tok.size();
    for (size_t k = 0; k < tok.size(); ++k) if (static_cast<unsigned char>(tok[k]) < 0x80) { first_ascii = k; break; }
    if (first_ascii > 0 && first_ascii < tok.size() && latin_run_len(tok, first_ascii) == tok.size() - first_ascii) {
        const std::string native = tok.substr(0, first_ascii), out = word(tok.substr(first_ascii), stats);
        return out == native ? native : native + out;
    }
    std::string out;
    for (size_t i = 0; i < tok.size();) {
        const size_t len = latin_run_len(tok, i);
        if (len) { out += word(tok.substr(i, len), stats); i += len; }
        else out += tok[i++];
    }
    return out;
}

std::string MixedToTelugu::transliterate(std::string_view text, LatinStats* stats) const {
    std::string out, tok;
    auto flush = [&] {
        if (tok.empty()) return;
        if (auto it = lex_.find(tok); it != lex_.end()) {  // fast path: whole token is a lexicon key
            out += it->second;
            if (stats) ++stats->lexicon;
        } else if (std::any_of(tok.begin(), tok.end(), [](char c) { return is_ascii_letter(static_cast<unsigned char>(c)); })) {
            out += token(tok, stats);
        } else {
            out += tok;
        }
        tok.clear();
    };
    for (char c : text) {
        if (is_ascii_space(c)) { flush(); out += c; }  // byte-level: never split a UTF-8 sequence
        else tok += c;
    }
    flush();
    return out;
}

std::string MixedToTelugu::numbers_to_words(std::string_view text) const {
    const std::u32string s = to_u32(text);
    const size_t n = s.size();
    auto is_cur = [](char32_t c) { return c == U'₹' || c == U'$' || c == U'€' || c == U'£'; };
    auto is_sep = [](char32_t c) { return c == ',' || c == '.' || c == ':' || c == '/'; };

    std::u32string out;
    size_t i = 0;
    while (i < n) {
        size_t start = i, b = i;
        char32_t cur = 0;
        if (is_cur(s[i])) {
            size_t k = i + 1;
            if (k < n && is_space(s[k])) ++k;
            if (k < n && is_digit(s[k])) { cur = s[i]; b = k; }
        }
        if (!is_digit(s[b])) { out += s[i++]; continue; }
        size_t e = b + 1;
        while (e < n && (is_digit(s[e]) || (is_sep(s[e]) && e + 1 < n && is_digit(s[e + 1])))) e += is_digit(s[e]) ? 1 : 2;
        bool pct = false;
        size_t end = e;
        if (e < n && s[e] == '%') { pct = true; end = e + 1; }
        else if (e + 1 < n && is_space(s[e]) && s[e + 1] == '%') { pct = true; end = e + 2; }

        std::string body;
        for (size_t k = b; k < e; ++k) body += is_digit(s[k]) ? static_cast<char>('0' + digit_value(s[k])) : static_cast<char>(s[k]);
        std::string words = body_words(body);
        if (pct) words += " శాతం";
        if (cur == U'₹') words = words == "ఒకటి" ? "ఒక రూపాయి" : words + " రూపాయలు";
        else if (cur == U'$') words = words == "ఒకటి" ? "ఒక డాలర్" : words + " డాలర్లు";

        if (start > 0 && is_ascii_letter(s[start - 1])) out += U' ';
        out += to_u32(words);
        if (end < n && is_ascii_letter(s[end])) out += U' ';
        i = end;
    }
    return to_utf8(out);
}

std::string MixedToTelugu::convert(std::string_view text, LatinStats* stats) const {
    return transliterate(numbers_to_words(text), stats);
}

}  // namespace tts::telugu
