// C++ port of the release text front end. See include/text_normalizer.hpp.
// Rule order and behaviour follow indic_tiny_tts/frontend/en_infer.py (normalize_en) and textnorm/numbers.py;
// each pass below names the Python rule it mirrors. Regex look-arounds are implemented as explicit
// character checks on the surrounding text.
#include "text_normalizer.hpp"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace tts::textnorm {
namespace {

using sv = std::string_view;
constexpr size_t npos = std::string::npos;

const std::string RUPEE = "\xE2\x82\xB9";   // ₹
const std::string RSQUO = "\xE2\x80\x99";   // ’
const std::string LSQUO = "\xE2\x80\x98";   // ‘
const std::string LDQUO = "\xE2\x80\x9C";   // “
const std::string RDQUO = "\xE2\x80\x9D";   // ”
const std::string ENDASH = "\xE2\x80\x93";  // –
const std::string DANDA = "\xE0\xA5\xA4";   // ।

// ------------------------------------------------------------------------------------------- char helpers
bool is_digit(char c) { return c >= '0' && c <= '9'; }
bool is_upper(char c) { return c >= 'A' && c <= 'Z'; }
bool is_lower(char c) { return c >= 'a' && c <= 'z'; }
bool is_alpha(char c) { return is_upper(c) || is_lower(c); }
bool is_alnum(char c) { return is_alpha(c) || is_digit(c); }
bool is_word(char c) { return is_alnum(c) || c == '_'; }
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }
char to_lower(char c) { return is_upper(c) ? char(c - 'A' + 'a') : c; }
char to_upper(char c) { return is_lower(c) ? char(c - 'a' + 'A') : c; }

std::string lower(sv s) { std::string r(s); for (auto& c : r) c = to_lower(c); return r; }
std::string upper(sv s) { std::string r(s); for (auto& c : r) c = to_upper(c); return r; }
bool ieq(sv a, sv b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) if (to_lower(a[i]) != to_lower(b[i])) return false;
    return true;
}
bool istarts(sv s, sv p) { return s.size() >= p.size() && ieq(s.substr(0, p.size()), p); }
bool starts(sv s, sv p) { return s.substr(0, p.size()) == p; }
bool all_upper(sv s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_upper); }
bool all_digit(sv s) { return !s.empty() && std::all_of(s.begin(), s.end(), is_digit); }

char at(sv s, size_t i) { return i < s.size() ? s[i] : '\0'; }
char before(sv s, size_t i) { return i > 0 ? s[i - 1] : '\0'; }
// right single quote / apostrophe (ASCII or ’) ending at i (exclusive)
bool apos_before(sv s, size_t i) {
    return before(s, i) == '\'' || (i >= 3 && s.substr(i - 3, 3) == RSQUO);
}
// length of an apostrophe (' or ’) starting at i, else 0
size_t apos_at(sv s, size_t i) {
    if (at(s, i) == '\'') return 1;
    if (s.substr(i, 3) == RSQUO) return 3;
    return 0;
}
// length of a quote (' ’ ‘) starting at i, else 0 (decade rule)
size_t quote_at(sv s, size_t i) {
    if (at(s, i) == '\'') return 1;
    if (s.substr(i, 3) == RSQUO || s.substr(i, 3) == LSQUO) return 3;
    return 0;
}
bool quote_before(sv s, size_t i) {
    return before(s, i) == '\'' || (i >= 3 && (s.substr(i - 3, 3) == RSQUO || s.substr(i - 3, 3) == LSQUO));
}

std::string collapse_spaces(sv s) {  // _SPACES_RE ([ \t]+ -> " ") + strip
    std::string r;
    for (char c : s) {
        if (c == ' ' || c == '\t') { if (!r.empty() && r.back() != ' ') r += ' '; }
        else r += c;
    }
    size_t b = r.find_first_not_of(" \n\r"), e = r.find_last_not_of(" \n\r");
    return b == npos ? std::string() : r.substr(b, e - b + 1);
}

std::vector<std::string> split_ws(sv s) {
    std::vector<std::string> t;
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_space(s[i])) ++i;
        size_t j = i;
        while (j < s.size() && !is_space(s[j])) ++j;
        if (j > i) t.emplace_back(s.substr(i, j - i));
        i = j;
    }
    return t;
}
std::string join(const std::vector<std::string>& v) {
    std::string r;
    for (const auto& x : v) { if (x.empty()) continue; if (!r.empty()) r += ' '; r += x; }
    return r;
}

// leading punctuation of a token: ( [ { " ' “ ‘
size_t lead_len(sv t) {
    size_t i = 0;
    for (;;) {
        if (i < t.size() && std::string_view("([{\"'").find(t[i]) != npos) { ++i; continue; }
        if (t.substr(i, 3) == LDQUO || t.substr(i, 3) == LSQUO) { i += 3; continue; }
        return i;
    }
}

// --------------------------------------------------------------------------------------------- numbers
const char* EN_ONES[] = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                         "nineteen"};
const char* EN_TENS[] = {"", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"};
constexpr size_t MAX_CARDINAL_DIGITS = 9;

std::optional<std::string> en_year(int n) {
    if (!((n >= 1100 && n <= 1999) || (n >= 2010 && n <= 2099))) return std::nullopt;
    int high = n / 100, low = n % 100;
    if (low == 0) return en_cardinal(high) + " hundred";
    if (low < 10) return en_cardinal(high) + " oh " + EN_ONES[low];
    return en_cardinal(high) + " " + en_cardinal(low);
}

std::string read_digits(sv d) {
    std::string r;
    for (char c : d) if (is_digit(c)) { if (!r.empty()) r += ' '; r += EN_ONES[c - '0']; }
    return r;
}

std::string en_integer(sv digits, bool year_style) {
    if ((digits.size() > 1 && digits[0] == '0') || digits.size() > MAX_CARDINAL_DIGITS) return read_digits(digits);
    uint64_t n = std::stoull(std::string(digits));
    if (year_style && digits.size() == 4) if (auto y = en_year(int(n))) return *y;
    return en_cardinal(n);
}

// Western 1,234,567 or Indian 12,34,567 grouping -> digits without commas
std::optional<std::string> grouped(sv body) {
    std::vector<std::string> g;
    size_t s = 0;
    for (size_t i = 0; i <= body.size(); ++i) {
        if (i == body.size() || body[i] == ',') {
            sv part = body.substr(s, i - s);
            if (!all_digit(part)) return std::nullopt;
            g.emplace_back(part);
            s = i + 1;
        }
    }
    if (g.size() < 2 || g.back().size() != 3 || g.front().size() > 3) return std::nullopt;
    bool western = std::all_of(g.begin() + 1, g.end(), [](const std::string& x) { return x.size() == 3; });
    bool indian = g.front().size() <= 2 &&
                  std::all_of(g.begin() + 1, g.end() - 1, [](const std::string& x) { return x.size() == 2; });
    if (!western && !indian) return std::nullopt;
    std::string d;
    for (auto& x : g) d += x;
    return d;
}

std::optional<std::string> body_words(sv body) {  // numbers.py _body_words (lang = en)
    if (body.find(':') != npos || body.find('/') != npos || std::count(body.begin(), body.end(), '.') > 1)
        return std::nullopt;
    if (auto dot = body.find('.'); dot != npos) {
        sv ip = body.substr(0, dot), frac = body.substr(dot + 1);
        if (frac.find(',') != npos) return std::nullopt;
        std::string idig(ip);
        if (ip.find(',') != npos) { auto g = grouped(ip); if (!g) return std::nullopt; idig = *g; }
        return en_integer(idig, false) + " point " + read_digits(frac);
    }
    if (body.find(',') != npos) {
        if (auto g = grouped(body)) return en_integer(*g, false);
        std::string r;  // a list "1,2,3": each integer read, commas kept
        size_t s = 0;
        for (size_t i = 0; i <= body.size(); ++i) {
            if (i == body.size() || body[i] == ',') {
                if (s) r += ',';
                r += en_integer(body.substr(s, i - s), true);
                s = i + 1;
            }
        }
        return r;
    }
    return en_integer(body, true);
}

// --------------------------------------------------------------------------- spelled letters (en_infer)
std::string letter_spell(char c) {
    switch (to_upper(c)) {
        case 'W': return "doubleyou";
        case 'U': return "you";
        case 'Y': return "why";
        case 'Q': return "cue";
        default: return std::string(1, to_upper(c));
    }
}
std::string spell(sv letters) {
    if (ieq(letters, "HDFC")) return "aitch dee eff see";
    std::string r;
    for (char c : letters) { if (!r.empty()) r += ' '; r += letter_spell(c); }
    return r;
}

const std::set<std::string> ACRONYM_WORDS = {
    "AIDS", "AIIMS", "OK", "SARS", "ISIS", "NABARD", "ISRO", "NASA", "UNESCO", "UNICEF", "FIFA", "OPEC", "SEBI", "NEET",
    "IKEA", "BHIM", "RERA", "NOTA", "POTA", "POCSO", "NITI", "LASIK", "SWAT", "BAFTA", "OPPO", "JIPMER", "IGNOU",
    "CRISIL", "PIN", "SIM", "PAN", "VAT", "UDAN", "SWAYAM", "AYUSH", "AMRUT", "HRIDAY", "UJALA", "CIDCO", "CREDAI", "NACO",
    "MARPOL", "RITES", "ISIL", "FEMA", "RAHAT", "SKIMS", "SAT", "FOBO", "LUX", "GIFT", "SAFTA", "JAXA", "FINRA", "SCOBY",
    "SNAP", "CAMS", "NATO", "COVID", "ASEAN", "SAARC", "BRICS", "FICCI", "SAIL", "GAIL", "NALCO", "ULFA"};
const std::set<std::string> CAPS_COMMON_WORDS = {
    "THE", "AND", "OF", "TO", "IN", "ON", "AT", "BY", "FOR", "FROM", "WITH", "INTO", "IS", "ARE", "WAS", "WERE", "BE",
    "BEEN", "HAS", "HAVE", "HAD", "WILL", "NOT", "NO", "YES", "YOU", "YOUR", "MY", "ME", "WE", "OUR", "HE", "SHE", "HIS",
    "HER", "THEY", "THEM", "THIS", "THAT", "THESE", "WHAT", "WHY", "HOW", "WHEN", "WHERE", "ALL", "ANY", "SOME", "ONE",
    "TWO", "NEW", "NEWS", "LIVE", "WATCH", "READ", "ALSO", "ALERT", "NOW", "TOP", "HOT", "BIG", "SALE", "FREE", "OFF",
    "LOVE", "HAPPY", "THANK", "THANKS", "PLEASE", "STOP", "HELP", "NOTE", "MUST", "NEXT", "LIST", "POST", "EACH",
    "CHECK", "UPDATE", "VIDEO", "PHOTO", "PHOTOS", "OPEN", "CLOSED", "DAY", "TODAY", "WORLD", "STATE", "CITY", "GOOD",
    "BEST", "WIN", "WINS", "WON", "LOST", "DEATH", "SCHOOL", "LIFE", "TIME", "POWER", "OPINION", "MORE", "MOST", "VERY",
    "JUST", "ONLY", "OVER", "AFTER", "BEFORE", "SAYS", "SAID"};
const std::set<std::string> CAPS_PLACE_NAMES = {
    "INDIA", "DELHI", "MUMBAI", "PANAJI", "PUNE", "GOA", "PATNA", "AGRA", "JAIPUR", "BHOPAL", "KOCHI", "NAGPUR", "SURAT",
    "INDORE", "RANCHI", "SHIMLA", "MARGAO", "MAPUSA", "KOHIMA", "IMPHAL", "ASSAM", "KERALA", "BIHAR", "PUNJAB", "NEPAL",
    "CHINA", "JAPAN", "LONDON", "PARIS", "DHAKA"};
const std::set<std::string> ROMAN_NUMERALS = {"II", "III", "IV", "VI", "VII", "VIII", "IX", "XI",
                                               "XII", "XIII", "XIV", "XV", "XX"};
const std::set<std::string> LONG_ACRONYMS = {"MGNREGA", "MGNREGS", "APSPDCL"};
const char* MONTHS[] = {"January", "February", "March", "April", "May", "June", "July", "August", "September",
                        "October", "November", "December"};

std::string title(sv w) { std::string r = lower(w); if (!r.empty()) r[0] = to_upper(r[0]); return r; }

// ------------------------------------------------------------------- 1. mostly-uppercase sentences
bool mostly_upper(sv s) {
    int words = 0, caps = 0;
    for (size_t i = 0; i < s.size();) {
        if (!is_alpha(s[i])) { ++i; continue; }
        size_t j = i;
        while (j < s.size() && is_alpha(s[j])) ++j;
        if (j - i >= 2) { ++words; if (all_upper(s.substr(i, j - i))) ++caps; }
        i = j;
    }
    return caps >= 2 && caps >= 0.8 * words;
}

std::string lower_lone_i_fix(sv seg) {  // lowercase, then a lone "i" -> "I"
    std::string r = lower(seg);
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i] != 'i') continue;
        char b = before(r, i);
        bool bad_before = is_alpha(b) || b == '.' || apos_before(r, i);
        char a = at(r, i + 1);
        if (!bad_before && !is_alpha(a) && a != '.') r[i] = 'I';
    }
    return r;
}

std::string lower_keep_spelled(sv s) {
    std::string out;
    size_t pos = 0;
    for (size_t p = 0; p < s.size(); ++p) {
        if (!is_upper(s[p]) || is_alpha(before(s, p)) || apos_before(s, p) || is_alpha(at(s, p + 1))) continue;
        size_t k = p;
        int count = 1;
        while (at(s, k + 1) == ' ' && is_upper(at(s, k + 2)) && !is_alpha(at(s, k + 3))) { k += 2; ++count; }
        // trailing guard: not followed by a letter or apostrophe
        auto ok_end = [&](size_t last) { return !is_alpha(at(s, last + 1)) && !apos_at(s, last + 1); };
        size_t end = npos;
        if (count >= 3 && ok_end(k)) end = k + 1;
        else if (s[p] != 'A' && s[p] != 'I' && count >= 2 && ok_end(p + 2)) end = p + 3;
        if (end == npos) continue;
        out += lower_lone_i_fix(s.substr(pos, p - pos));
        out += s.substr(p, end - p);
        pos = end;
        p = end - 1;
    }
    return out + lower_lone_i_fix(s.substr(pos));
}

std::string lower_shouting(sv text) {
    std::string out;
    size_t start = 0;
    auto flush = [&](size_t end) {
        sv sent = text.substr(start, end - start);
        out += mostly_upper(sent) ? lower_keep_spelled(sent) : std::string(sent);
    };
    for (size_t i = 0; i < text.size(); ++i) {
        bool split_sp = is_space(text[i]) && (std::string_view(".?!").find(before(text, i)) != npos);
        bool split_nl = text[i] == '\n';
        if (split_sp || split_nl) {
            flush(i);
            size_t j = i;
            while (j < text.size() && (split_nl ? text[j] == '\n' : is_space(text[j]))) ++j;
            out += text.substr(i, j - i);
            start = j;
            i = j - 1;
        }
    }
    flush(text.size());
    return out;
}

// ------------------------------------------------------------------------------- 0. URLs / e-mails
const std::set<std::string> TLDS = {"com", "org", "net", "in", "gov", "edu", "co", "io", "info",
                                     "ai", "uk", "us", "me", "tv", "biz", "nic", "ac"};

std::string speak_url(std::string span) {
    if (istarts(span, "https://")) span = span.substr(8);
    else if (istarts(span, "http://")) span = span.substr(7);
    size_t slash = span.find('/');
    std::string host = span.substr(0, slash);
    bool any_lower = std::any_of(span.begin(), span.end(), is_lower);
    bool any_alpha = std::any_of(span.begin(), span.end(), is_alpha);
    bool host_lower = std::any_of(host.begin(), host.end(), is_lower);
    bool host_alpha = std::any_of(host.begin(), host.end(), is_alpha);
    if (any_alpha && !any_lower) span = lower(span);
    else if (host_alpha && !host_lower) span = lower(host) + (slash == npos ? "" : span.substr(slash));
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&]() {
        if (cur.empty()) return;
        if (ieq(cur, "www")) words.push_back(spell("www"));
        else {
            std::string w;  // ? = & # % ~ + : -> word break
            for (char c : cur) {
                if (is_alnum(c)) w += c;
                else if (!w.empty()) { words.push_back(w); w.clear(); }
            }
            if (!w.empty()) words.push_back(w);
        }
        cur.clear();
    };
    for (char c : span) {
        const char* sep = c == '.' ? "dot" : c == '/' ? "slash" : c == '@' ? "at" : c == '_' ? "underscore"
                        : c == '-' ? "dash" : nullptr;
        if (sep) { flush(); words.emplace_back(sep); }
        else cur += c;
    }
    flush();
    return join(words);
}

bool is_email(sv s) {
    size_t at_ = s.find('@');
    if (at_ == npos || at_ == 0) return false;
    for (size_t i = 0; i < at_; ++i)
        if (!(is_alnum(s[i]) || std::string_view("._%+-").find(s[i]) != npos)) return false;
    sv dom = s.substr(at_ + 1);
    if (dom.find('.') == npos) return false;
    size_t st = 0;
    for (size_t i = 0; i <= dom.size(); ++i) {
        if (i == dom.size() || dom[i] == '.') {
            if (i == st) return false;
            for (size_t k = st; k < i; ++k) if (!(is_alnum(dom[k]) || dom[k] == '-')) return false;
            st = i + 1;
        }
    }
    return true;
}

bool is_bare_url(sv s) {  // (?:[A-Za-z0-9-]+\.)+TLD(?:/...)?  (TLD lowercase)
    sv host = s.substr(0, s.find('/'));
    if (host.find('.') == npos) return false;
    size_t st = 0;
    std::string last;
    for (size_t i = 0; i <= host.size(); ++i) {
        if (i == host.size() || host[i] == '.') {
            if (i == st) return false;
            for (size_t k = st; k < i; ++k) if (!(is_alnum(host[k]) || host[k] == '-')) return false;
            last = std::string(host.substr(st, i - st));
            st = i + 1;
        }
    }
    return TLDS.count(last) > 0;
}

std::string pass_urls(sv text) {
    static const std::string TRAIL = std::string(".,;:!?)]}'\"") ;
    auto toks = split_ws(text);
    for (auto& tok : toks) {
        size_t L = lead_len(tok);
        std::string body = tok.substr(L), tail;
        while (!body.empty()) {
            if (TRAIL.find(body.back()) != npos) { tail.insert(0, 1, body.back()); body.pop_back(); }
            else if (body.size() >= 3 && (body.substr(body.size() - 3) == RSQUO || body.substr(body.size() - 3) == RDQUO)) {
                tail.insert(0, body.substr(body.size() - 3)); body.resize(body.size() - 3);
            } else break;
        }
        if (body.empty()) continue;
        if (is_email(body) || istarts(body, "http://") || istarts(body, "https://") || istarts(body, "www.") ||
            is_bare_url(body))
            tok = tok.substr(0, L) + speak_url(body) + tail;
    }
    std::string r = join(toks);
    // "@handle" underscores, then any remaining "@" -> " at "
    std::string out;
    for (size_t i = 0; i < r.size(); ++i) {
        if (r[i] == '@') {
            size_t j = i + 1;
            while (j < r.size() && is_word(r[j])) ++j;
            std::string h = r.substr(i + 1, j - i - 1), hh;
            for (char c : h) hh += (c == '_') ? std::string(" underscore ") : std::string(1, c);
            while (!out.empty() && is_space(out.back())) out.pop_back();
            out += " at " + hh;
            i = j - 1;
            while (i + 1 < r.size() && h.empty() && is_space(r[i + 1])) ++i;
        } else out += r[i];
    }
    return out;
}

// --------------------------------------------------------------------------------- 2. abbreviations
using Toks = std::vector<std::string>;

bool sentence_start_before(const Toks& t, size_t i) {  // (?:^|[.?!]\s+)$ on the text before token i
    return i == 0 || (!t[i - 1].empty() && std::string_view(".?!").find(t[i - 1].back()) != npos);
}
bool next_starts_upper(const Toks& t, size_t i) { return i + 1 < t.size() && is_upper(t[i + 1][0]); }
// _keep_stop: nothing after the match, or whitespace + capital. `rest` = rest of this token after the match.
bool keep_stop(const Toks& t, size_t i, sv rest) {
    if (!rest.empty()) return false;
    return i + 1 >= t.size() || next_starts_upper(t, i);
}
std::string cap_if(const std::string& w, bool cap) { std::string r = w; if (cap && !r.empty()) r[0] = to_upper(r[0]); return r; }

std::string pass_abbreviations(sv text) {
    Toks t = split_ws(text);
    Toks out;
    static const std::vector<std::pair<std::string, std::string>> DOTTED = {
        {"mrs", "Missus"}, {"mr", "Mister"}, {"ms", "Miss"}, {"dr", "Doctor"}, {"prof", "Professor"},
        {"shri", "Shri"}, {"sri", "Shri"}, {"smt", "Shrimati"}};
    static const std::map<std::string, std::string> TITLES = {
        {"Lt", "Lieutenant"}, {"Col", "Colonel"}, {"Capt", "Captain"}, {"Gen", "General"}, {"Maj", "Major"},
        {"Brig", "Brigadier"}, {"Mt", "Mount"}, {"Jr", "Junior"}, {"Sr", "Senior"}, {"Ltd", "Limited"},
        {"Pvt", "Private"}};
    for (size_t i = 0; i < t.size(); ++i) {
        const std::string& tok = t[i];
        size_t L = lead_len(tok);
        std::string pre = tok.substr(0, L), body = tok.substr(L);
        if (body.empty()) { out.push_back(tok); continue; }
        bool not_after = !(i > 0 && is_digit(t[i - 1].back())) && (L == 0 || pre.back() != '.');
        bool sent_start = L == 0 && sentence_start_before(t, i);
        bool done = false;
        auto emit = [&](const std::string& s) { out.push_back(s); done = true; };

        if (not_after) {
            // Dr. Mr. Mrs. Ms. Prof. Sri. Shri. Smt. ("Ms" case-sensitive, not after a lone capital "C Ms.")
            for (auto& [ab, word] : DOTTED) {
                if (body.size() > ab.size() && istarts(body, ab) && body[ab.size()] == '.') {
                    if (ab == "ms" && (body.substr(0, 2) != "Ms" ||
                                       (i > 0 && t[i - 1].size() == 1 && is_upper(t[i - 1][0])))) break;
                    if (ab == "mr" && istarts(body, "mrs")) continue;
                    if (ab == "sri" && istarts(body, "shri")) continue;
                    emit(pre + word + body.substr(ab.size() + 1));
                    break;
                }
            }
            // Dr / Prof / Smt without a dot, before a word
            if (!done && (ieq(body, "dr") || ieq(body, "prof") || ieq(body, "smt")) && i + 1 < t.size() &&
                is_alpha(t[i + 1][0]))
                emit(pre + (ieq(body, "dr") ? "Doctor" : ieq(body, "prof") ? "Professor" : "Shrimati"));
        }
        // Sr. No. 5 -> serial number 5
        if (!done && L == 0) {
            std::string b = lower(body);
            auto digit_next = [&](size_t k) { return k < t.size() && is_digit(t[k][0]); };
            std::string word = cap_if("serial number", sent_start);
            if ((b == "sr." || b == "sr") && i + 1 < t.size() && (ieq(t[i + 1], "no.") || ieq(t[i + 1], "no")) &&
                digit_next(i + 2)) { emit(word); ++i; }
            else if ((b == "sr.no." || b == "srno" || b == "sr.no" || b == "srno.") && digit_next(i + 1)) emit(word);
            else if (istarts(b, "sr.no.") && is_digit(at(b, 6))) emit(word + " " + body.substr(6));
        }
        // titles: Lt. Col. Capt. Gen. Maj. Brig. Mt. Jr. Sr. Ltd. Pvt. ; Ltd / Pvt without a dot
        if (!done && (L == 0 || !(is_alnum(pre.back()) || pre.back() == '.'))) {
            if (starts(body, "Pvt.Ltd")) {
                std::string rest = body.substr(7);  // "." or ""
                bool dot = !rest.empty() && rest[0] == '.';
                std::string after = dot ? rest.substr(1) : rest;
                bool stop = dot && keep_stop(t, i, after);
                emit(pre + "Private Limited" + (stop ? "." : "") + after);
            } else {
                size_t k = 0;
                while (k < body.size() && is_alpha(body[k])) ++k;
                std::string w = body.substr(0, k);
                auto it = TITLES.find(w);
                if (it != TITLES.end()) {
                    char nx = at(body, k);
                    if (nx == '.' && !is_alpha(at(body, k + 1))) {
                        std::string rest = body.substr(k + 1);
                        bool stop = false;
                        if (w == "Ltd") stop = keep_stop(t, i, rest);
                        else if (w == "Jr" || w == "Sr") {
                            bool name_before = i > 0 && t[i - 1].size() >= 2 && is_upper(t[i - 1][0]) &&
                                std::all_of(t[i - 1].begin() + 1, t[i - 1].end(), is_lower);
                            bool end = rest.empty() && i + 1 >= t.size();
                            stop = end || (name_before && keep_stop(t, i, rest));
                        }
                        emit(pre + it->second + (stop ? "." : "") + rest);
                    } else if ((w == "Ltd" || w == "Pvt") && nx != '.' && !is_alpha(nx)) {
                        emit(pre + it->second + body.substr(k));
                    }
                }
            }
        }
        if (!done && not_after) {
            std::string b = lower(body);
            // e.g. / i.e.
            if ((istarts(b, "e.g.") || istarts(b, "i.e.")) && !is_alpha(at(b, 4)))
                emit(pre + (b[0] == 'e' ? "for example" : "that is") + body.substr(4));
            // Govt / etc
            for (auto [ab, word] : {std::pair<const char*, const char*>{"govt", "Government"}, {"etc", "et cetera"}}) {
                if (done) break;
                std::string a(ab);
                if (istarts(b, a) && !is_alpha(at(b, a.size()))) {
                    bool dot = at(b, a.size()) == '.';
                    std::string rest = body.substr(a.size() + (dot ? 1 : 0));
                    bool stop = dot && keep_stop(t, i, rest);
                    emit(pre + word + (stop ? "." : "") + rest);
                }
            }
            // vs / vs. / VS. / v/s
            if (!done) {
                size_t k = 0;
                if ((body[0] == 'v' || body[0] == 'V') && at(body, 1) == 's') k = (at(body, 2) == '.') ? 3 : 2;
                else if (starts(body, "VS.")) k = 3;
                else if ((body[0] == 'v' || body[0] == 'V') && at(body, 1) == '/' && (at(body, 2) == 's' || at(body, 2) == 'S')) k = 3;
                if (k && !is_alpha(at(body, k))) emit(pre + "versus" + body.substr(k));
            }
            // No. 5 -> number 5
            if (!done && istarts(b, "no.")) {
                if (b.size() == 3 && i + 1 < t.size() && is_digit(t[i + 1][0])) emit(pre + cap_if("number", sent_start));
                else if (is_digit(at(b, 3))) emit(pre + cap_if("number", sent_start) + " " + body.substr(3));
            }
            // St / St. -> Saint / Street
            if (!done && istarts(b, "st") && !is_alpha(at(b, 2))) {
                bool dot = at(b, 2) == '.';
                std::string rest = body.substr(dot ? 3 : 2);
                bool nxt_cap = i + 1 < t.size() && is_upper(t[i + 1][0]);
                bool nxt_alpha = i + 1 < t.size() && is_alpha(t[i + 1][0]);
                if (!nxt_alpha) nxt_cap = false;
                bool prev_word = false, prev_cap = false;
                if (i > 0 && L == 0) {
                    const std::string& p = t[i - 1];
                    prev_word = is_alpha(p[0]);
                    for (size_t k = 0; k < p.size() && prev_word;) {
                        if (is_alpha(p[k]) || p[k] == '\'') ++k;
                        else if (p.substr(k, 3) == RSQUO) k += 3;
                        else prev_word = false;
                    }
                    prev_cap = prev_word && is_upper(p[0]) && !sentence_start_before(t, i - 1);
                }
                if (!dot) {
                    if (nxt_cap && !prev_cap) emit(pre + "Saint" + rest);
                } else if (prev_word && !nxt_cap) {
                    emit(pre + "Street" + (keep_stop(t, i, rest) ? "." : "") + rest);
                } else {
                    emit(pre + "Saint" + rest);
                }
            }
        }
        if (!done) out.push_back(tok);
    }
    return join(out);
}

// ------------------------------------------------------------------------------------- 3. currency
struct Amount { size_t len; std::string text; };
// \d[\d,]*(?:\.\d+)?  with (?<![.,]) at the end
std::optional<Amount> parse_amount(sv s, size_t p) {
    if (!is_digit(at(s, p))) return std::nullopt;
    size_t j = p + 1;
    while (j < s.size() && (is_digit(s[j]) || s[j] == ',')) ++j;
    size_t k = j;
    if (at(s, j) == '.' && is_digit(at(s, j + 1))) { k = j + 1; while (k < s.size() && is_digit(s[k])) ++k; }
    while (k > p + 1 && (s[k - 1] == ',' || s[k - 1] == '.')) --k;
    return Amount{k - p, std::string(s.substr(p, k - p))};
}
// integer \d+(?:,\d+)*
size_t parse_int_groups(sv s, size_t p) {
    if (!is_digit(at(s, p))) return 0;
    size_t j = p;
    while (j < s.size() && is_digit(s[j])) ++j;
    while (at(s, j) == ',' && is_digit(at(s, j + 1))) { ++j; while (j < s.size() && is_digit(s[j])) ++j; }
    return j - p;
}
// currency prefix at p -> (len, usd)
std::optional<std::pair<size_t, bool>> parse_cur_prefix(sv s, size_t p, bool allow_codes) {
    bool no_letter_before = !is_alpha(before(s, p));
    if (s.substr(p, 3) == RUPEE) return std::make_pair(size_t(3), false);
    if (no_letter_before && istarts(s.substr(p), "us$")) return std::make_pair(size_t(3), true);
    if (at(s, p) == '$') return std::make_pair(size_t(1), true);
    if (no_letter_before && istarts(s.substr(p), "rs")) {
        size_t k = p + 2;
        if (at(s, k) == '.') ++k;
        if (!is_alpha(at(s, k))) return std::make_pair(k - p, false);
    }
    if (allow_codes && no_letter_before && (istarts(s.substr(p), "inr") || istarts(s.substr(p), "usd")) &&
        !is_alpha(at(s, p + 3)))
        return std::make_pair(size_t(3), ieq(s.substr(p, 3), "usd"));
    return std::nullopt;
}

const std::map<std::string, std::string> SCALES = {
    {"lakh", "lakh"}, {"lakhs", "lakh"}, {"lac", "lakh"}, {"lacs", "lakh"}, {"crore", "crore"}, {"crores", "crore"},
    {"cr", "crore"}, {"crs", "crore"}, {"thousand", "thousand"}, {"million", "million"}, {"millions", "million"},
    {"billion", "billion"}, {"billions", "billion"}};
// optional  \s*(scale)\b  at p -> (end, canonical scale word, raw lowercase word)
std::optional<std::tuple<size_t, std::string, std::string>> parse_scale(sv s, size_t p, bool any_space) {
    size_t k = p;
    if (any_space) while (k < s.size() && is_space(s[k])) ++k;
    else while (k < s.size() && is_space(s[k]) && k < p + 1) ++k;
    size_t j = k;
    while (j < s.size() && is_alpha(s[j])) ++j;
    if (j == k || is_word(at(s, j))) return std::nullopt;
    std::string w = lower(s.substr(k, j - k));
    auto it = SCALES.find(w);
    if (it == SCALES.end()) return std::nullopt;
    return std::make_tuple(j, it->second, w);
}
// optional \s*/-
size_t parse_slash_dash(sv s, size_t p) {
    size_t k = p;
    while (k < s.size() && is_space(s[k])) ++k;
    return (s.substr(k, 2) == "/-") ? k + 2 : p;
}

std::string pass_currency(sv in) {
    // "50 USD" / "500 INR" -> "USD 50"
    std::string a;
    for (size_t p = 0; p < in.size();) {
        char b = before(in, p);
        if (is_digit(in[p]) && !(is_alnum(b) || b == '.' || b == ',')) {
            size_t j = p + 1;
            while (j < in.size() && (is_digit(in[j]) || in[j] == ',')) ++j;
            if (at(in, j) == '.' && is_digit(at(in, j + 1))) { ++j; while (j < in.size() && is_digit(in[j])) ++j; }
            size_t k = j + (at(in, j) == ' ' ? 1 : 0);
            if ((istarts(in.substr(k), "usd") || istarts(in.substr(k), "inr")) && !is_alpha(at(in, k + 3))) {
                a += upper(in.substr(k, 3)) + " " + std::string(in.substr(p, j - p));
                p = k + 3;
                continue;
            }
            a += in.substr(p, j - p);
            p = j;
            continue;
        }
        a += in[p++];
    }
    // ranges "$5-10", "Rs 5-10 lakh", "Rs. 500 to 800"
    std::string r;
    sv s = a;
    for (size_t p = 0; p < s.size();) {
        auto pre = parse_cur_prefix(s, p, false);
        if (pre) {
            size_t k = p + pre->first;
            if (at(s, k) == ' ') ++k;
            size_t la = parse_int_groups(s, k);
            if (la) {
                std::string A(s.substr(k, la));
                size_t m = k + la;
                if (at(s, m) == ' ') ++m;
                size_t sep = 0;
                if (at(s, m) == '-') sep = 1;
                else if (s.substr(m, 3) == ENDASH) sep = 3;
                else if (istarts(s.substr(m), "to")) sep = 2;
                if (sep) {
                    m += sep;
                    if (at(s, m) == ' ') ++m;
                    if (at(s, m) == '$') ++m;
                    else if (s.substr(m, 3) == RUPEE) m += 3;
                    else if (istarts(s.substr(m), "rs")) { m += 2; if (at(s, m) == '.') ++m; if (at(s, m) == ' ') ++m; }
                    size_t lb = parse_int_groups(s, m);
                    if (lb && !is_digit(at(s, m + lb)) &&
                        !((at(s, m + lb) == '.' || at(s, m + lb) == ',') && is_digit(at(s, m + lb + 1)))) {
                        std::string B(s.substr(m, lb));
                        size_t e = m + lb;
                        std::string words = A + " to " + B + " ";
                        auto sc = parse_scale(s, e, true);
                        bool sdot = false;
                        std::string raw;
                        if (sc) { e = std::get<0>(*sc); words += std::get<1>(*sc) + " "; raw = std::get<2>(*sc);
                                  if (at(s, e) == '.') { sdot = true; ++e; } }
                        words += pre->second ? "dollars" : "rupees";
                        e = parse_slash_dash(s, e);
                        if (sdot) {
                            bool abbr = raw == "cr" || raw == "crs";
                            sv rest = s.substr(e);
                            bool ks = rest.find_first_not_of(" \t\n") == npos ||
                                      (is_space(at(rest, 0)) && is_upper(at(rest, rest.find_first_not_of(" \t\n"))));
                            if (!abbr || ks) words += ".";
                        }
                        r += words;
                        p = e;
                        continue;
                    }
                }
            }
        }
        r += s[p++];
    }
    // amounts: Rs./INR/₹/$/US$/USD + amount (+ scale [+ crore]) (+ /-)
    std::string out;
    s = r;
    for (size_t p = 0; p < s.size();) {
        auto pre = parse_cur_prefix(s, p, true);
        if (pre) {
            size_t k = p + pre->first;
            if (at(s, k) == ' ') ++k;
            auto amt = parse_amount(s, k);
            if (amt) {
                bool usd = pre->second;
                std::string one = usd ? "dollar" : "rupee", many = usd ? "dollars" : "rupees",
                            sub = usd ? "cents" : "paise";
                size_t e = k + amt->len;
                std::string words;
                auto sc = parse_scale(s, e, true);
                if (sc) {
                    e = std::get<0>(*sc);
                    std::string raw = std::get<2>(*sc);
                    std::string scale2;
                    // optional \s+(crores?|crs?)\b
                    size_t q = e;
                    while (q < s.size() && is_space(s[q])) ++q;
                    if (q > e) {
                        size_t j = q;
                        while (j < s.size() && is_alpha(s[j])) ++j;
                        std::string w2 = lower(s.substr(q, j - q));
                        if ((w2 == "crore" || w2 == "crores" || w2 == "cr" || w2 == "crs") && !is_word(at(s, j))) {
                            scale2 = w2; e = j;
                        }
                    }
                    bool sdot = at(s, e) == '.';
                    if (sdot) ++e;
                    words = amt->text + " " + std::get<1>(*sc) + (scale2.empty() ? "" : " crore") + " " + many;
                    std::string last = scale2.empty() ? raw : scale2;
                    e = parse_slash_dash(s, e);
                    if (sdot) {
                        sv rest = s.substr(e);
                        size_t f = rest.find_first_not_of(" \t\n");
                        bool ks = f == npos || (f > 0 && is_upper(rest[f]));
                        if ((last != "cr" && last != "crs") || ks) words += ".";
                    }
                } else {
                    e = parse_slash_dash(s, e);
                    const std::string& t = amt->text;
                    words = t + " " + (t == "1" ? one : many);
                    if (auto d = t.find('.'); d != npos) {
                        std::string whole = t.substr(0, d), frac = t.substr(d + 1);
                        if (frac.size() == 2) {
                            int paise = std::stoi(frac);
                            bool zero_whole = whole.find_first_not_of("0,") == npos;
                            std::string rupees = zero_whole ? "" : whole + " " + (whole == "1" ? one : many);
                            if (!paise) words = rupees.empty() ? "0 " + many : rupees;
                            else {
                                std::string small = (sub == "cents" && paise == 1) ? "cent" : sub;
                                words = rupees.empty() ? std::to_string(paise) + " " + small
                                                       : rupees + " " + std::to_string(paise) + " " + small;
                            }
                        }
                    }
                }
                out += words;
                p = e;
                continue;
            }
        }
        out += s[p++];
    }
    return out;
}

// ---------------------------------------------------------------------------------------- 3b. units
struct Unit { const char* text; const char* one; const char* many; };
const Unit UNITS[] = {
    {"km/h", "kilometre per hour", "kilometres per hour"}, {"kmph", "kilometre per hour", "kilometres per hour"},
    {"kms", "kilometre", "kilometres"}, {"km", "kilometre", "kilometres"}, {"Kms", "kilometre", "kilometres"},
    {"Km", "kilometre", "kilometres"}, {"kgs", "kilogram", "kilograms"}, {"kg", "kilogram", "kilograms"},
    {"Kgs", "kilogram", "kilograms"}, {"Kg", "kilogram", "kilograms"}, {"cm", "centimetre", "centimetres"},
    {"mm", "millimetre", "millimetres"}, {"ft", "foot", "feet"}, {"ml", "millilitre", "millilitres"},
    {"mg", "milligram", "milligrams"}, {"gms", "gram", "grams"}, {"gm", "gram", "grams"}};

std::string pass_units(sv s) {
    std::string out;
    for (size_t p = 0; p < s.size();) {
        char b = before(s, p);
        if (is_digit(s[p]) && !(is_alnum(b) || b == '.' || b == ',')) {
            size_t j = p + 1;
            while (j < s.size() && (is_digit(s[j]) || s[j] == ',')) ++j;
            if (at(s, j) == '.' && is_digit(at(s, j + 1))) { ++j; while (j < s.size() && is_digit(s[j])) ++j; }
            std::string num(s.substr(p, j - p));
            auto ok_after = [&](size_t e) { char c = at(s, e); return !(is_alnum(c) || c == '/'); };
            bool matched = false;
            for (size_t sp = 0; sp <= 1 && !matched; ++sp) {
                if (sp && at(s, j) != ' ') break;
                for (const auto& u : UNITS) {
                    std::string ut(u.text);
                    if (s.substr(j + sp, ut.size()) == ut && ok_after(j + sp + ut.size())) {
                        out += num + " " + (num == "1" ? u.one : u.many);
                        p = j + sp + ut.size();
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched && at(s, j) == ' ' && at(s, j + 1) == 'g' && ok_after(j + 2)) {
                out += num + " " + (num == "1" ? "gram" : "grams");
                p = j + 2;
                matched = true;
            }
            if (!matched) { out += num; p = j; }
            continue;
        }
        out += s[p++];
    }
    return out;
}

// --------------------------------------------------------------------------- 4. Indian digit grouping
std::string indian_words(uint64_t n) {
    std::vector<std::string> parts;
    uint64_t crore = n / 10000000, rest = n % 10000000;
    if (crore) parts.push_back((crore >= 100000 ? indian_words(crore) : std::to_string(crore)) + " crore");
    uint64_t lakh = rest / 100000; rest %= 100000;
    if (lakh) parts.push_back(std::to_string(lakh) + " lakh");
    uint64_t th = rest / 1000; rest %= 1000;
    if (th) parts.push_back(std::to_string(th) + " thousand");
    if (rest || parts.empty()) parts.push_back(std::to_string(rest));
    return join(parts);
}

std::string pass_indian_grouping(sv s) {
    std::string out;
    for (size_t p = 0; p < s.size();) {
        char b = before(s, p);
        if (is_digit(s[p]) && !(is_digit(b) || b == ',' || b == '.')) {
            size_t j = p;
            while (j < s.size() && (is_digit(s[j]) || (s[j] == ',' && is_digit(at(s, j + 1))))) ++j;
            std::string run(s.substr(p, j - p));
            // validate d{1,2}(,dd)+,ddd
            std::vector<std::string> g;
            size_t st = 0;
            for (size_t i = 0; i <= run.size(); ++i)
                if (i == run.size() || run[i] == ',') { g.push_back(run.substr(st, i - st)); st = i + 1; }
            bool ok = g.size() >= 3 && g.front().size() <= 2 && g.back().size() == 3 &&
                      std::all_of(g.begin() + 1, g.end() - 1, [](const std::string& x) { return x.size() == 2; });
            size_t e = j;
            std::string frac;
            if (ok && at(s, e) == '.' && is_digit(at(s, e + 1))) {
                size_t k = e + 1;
                while (k < s.size() && is_digit(s[k])) ++k;
                frac = std::string(s.substr(e + 1, k - e - 1));
                e = k;
            }
            if (ok && (is_digit(at(s, e)) || ((at(s, e) == ',' || at(s, e) == '.') && is_digit(at(s, e + 1))))) ok = false;
            if (ok) {
                std::string d;
                for (auto& x : g) d += x;
                std::string w = indian_words(std::stoull(d));
                if (!frac.empty()) {
                    w += " point";
                    for (char c : frac) { w += ' '; w += c; }
                }
                out += w;
                p = e;
            } else { out += run; p = j; }
            continue;
        }
        out += s[p++];
    }
    return out;
}

// --------------------------------------------------------------------------------- 5. dates / times
std::string ordinal_digits(int d) {
    const char* suf = (d % 100 >= 11 && d % 100 <= 13) ? "th" : d % 10 == 1 ? "st" : d % 10 == 2 ? "nd"
                    : d % 10 == 3 ? "rd" : "th";
    return std::to_string(d) + suf;
}
int days_in_month(int y, int m) {
    static const int D[] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return (m == 2 && leap) ? 29 : D[m - 1];
}
std::optional<std::string> say_date(int d, int mo, int y) {
    if (!(mo >= 1 && mo <= 12 && y >= 1000 && y <= 2999 && d >= 1 && d <= days_in_month(y, mo))) return std::nullopt;
    return ordinal_digits(d) + " " + MONTHS[mo - 1] + " " + std::to_string(y);
}
size_t digit_run(sv s, size_t p) { size_t j = p; while (j < s.size() && is_digit(s[j])) ++j; return j - p; }

std::string pass_dates(sv in) {
    auto bad_before = [](char c) { return is_digit(c) || c == '/' || c == '.' || c == ':' || c == '-'; };
    auto bad_after = [](sv s, size_t e) {
        char c = at(s, e);
        return is_digit(c) || ((c == '/' || c == '.' || c == '-') && is_digit(at(s, e + 1)));
    };
    std::string a;  // dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy
    for (size_t p = 0; p < in.size();) {
        if (is_digit(in[p]) && !bad_before(before(in, p))) {
            size_t l1 = digit_run(in, p);
            char sep = at(in, p + l1);
            if (l1 <= 2 && (sep == '/' || sep == '-' || sep == '.')) {
                size_t q = p + l1 + 1, l2 = digit_run(in, q);
                if (l2 >= 1 && l2 <= 2 && at(in, q + l2) == sep) {
                    size_t r = q + l2 + 1, l3 = digit_run(in, r);
                    if (l3 == 4 && !bad_after(in, r + 4)) {
                        auto w = say_date(std::stoi(std::string(in.substr(p, l1))), std::stoi(std::string(in.substr(q, l2))),
                                          std::stoi(std::string(in.substr(r, 4))));
                        a += w ? *w : std::string(in.substr(p, r + 4 - p));
                        p = r + 4;
                        continue;
                    }
                }
            }
            a += in.substr(p, l1);
            p += l1;
            continue;
        }
        a += in[p++];
    }
    std::string b;  // ISO yyyy-mm-dd
    for (size_t p = 0; p < a.size();) {
        if (is_digit(a[p]) && !bad_before(before(a, p))) {
            size_t l1 = digit_run(a, p);
            if (l1 == 4 && at(a, p + 4) == '-') {
                size_t q = p + 5, l2 = digit_run(a, q);
                if (l2 >= 1 && l2 <= 2 && at(a, q + l2) == '-') {
                    size_t r = q + l2 + 1, l3 = digit_run(a, r);
                    if (l3 >= 1 && l3 <= 2 && !bad_after(a, r + l3)) {
                        auto w = say_date(std::stoi(a.substr(r, l3)), std::stoi(a.substr(q, l2)), std::stoi(a.substr(p, 4)));
                        b += w ? *w : a.substr(p, r + l3 - p);
                        p = r + l3;
                        continue;
                    }
                }
            }
            b += a.substr(p, l1);
            p += l1;
            continue;
        }
        b += a[p++];
    }
    static const char* DEC[] = {"", "tens", "twenties", "thirties", "forties", "fifties", "sixties", "seventies",
                                "eighties", "nineties"};
    std::string c;  // decades 1990s / 1990's -> "19 nineties"
    for (size_t p = 0; p < b.size();) {
        char bf = before(b, p);
        if (is_digit(b[p]) && !(is_alnum(bf) || bf == '.' || bf == ',' || quote_before(b, p)) && digit_run(b, p) == 4) {
            std::string cent = b.substr(p, 2);
            bool cent_ok = (cent[0] == '1') || cent == "20";
            if (cent_ok && b[p + 3] == '0') {
                size_t e = p + 4;
                e += quote_at(b, e);
                if (at(b, e) == 's' && !is_alpha(at(b, e + 1))) {
                    char dec = b[p + 2];
                    if (dec == '0') c += cent == "20" ? "2 thousands" : cent == "10" ? "thousands" : cent + " hundreds";
                    else c += cent + " " + DEC[dec - '0'];
                    p = e + 1;
                    continue;
                }
            }
        }
        c += b[p++];
    }
    std::string d;  // '80s / 80s -> eighties
    for (size_t p = 0; p < c.size();) {
        char bf = before(c, p);
        if (!(is_alnum(bf) || bf == '.' || bf == ',')) {
            size_t q = quote_at(c, p);
            size_t k = p + q;
            if (k < c.size() && c[k] >= '2' && c[k] <= '9' && at(c, k + 1) == '0') {
                size_t e = k + 2;
                e += quote_at(c, e);
                if (at(c, e) == 's' && !is_alpha(at(c, e + 1))) {
                    d += DEC[c[k] - '0'];
                    p = e + 1;
                    continue;
                }
            }
        }
        d += c[p++];
    }
    return d;
}

std::string clock_words(int h, int mi, bool ampm) {
    if (mi == 0) return ampm ? std::to_string(h) : std::to_string(h) + " o'clock";
    return std::to_string(h) + " " + (mi < 10 ? "oh " : "") + std::to_string(mi);
}

// [AaPp](\.)?\s?[Mm](\.)?(?![A-Za-z])  at p -> (end, ap, dot2)
std::optional<std::tuple<size_t, char, bool>> parse_ampm(sv s, size_t p) {
    char ap = at(s, p);
    if (!(ap == 'a' || ap == 'A' || ap == 'p' || ap == 'P')) return std::nullopt;
    size_t k = p + 1;
    if (at(s, k) == '.') ++k;
    if (at(s, k) == ' ') ++k;
    if (!(at(s, k) == 'm' || at(s, k) == 'M')) return std::nullopt;
    ++k;
    bool dot2 = false;
    if (at(s, k) == '.') { dot2 = true; ++k; }
    if (is_alpha(at(s, k))) return std::nullopt;
    return std::make_tuple(k, to_lower(ap), dot2);
}

std::string pass_times(sv in) {
    auto bad_before = [](char c) { return is_digit(c) || c == ':' || c == '.' || c == ',' || c == '/'; };
    auto say = [&](sv full, size_t e, int h, int mi, std::optional<std::tuple<size_t, char, bool>> ap,
                   const std::string& orig) -> std::string {
        if (!((h <= 23 && mi <= 59) || (h == 24 && mi == 0)) || (ap && !(h >= 1 && h <= 12))) return orig;
        if ((h == 0 || h == 24) && !ap) return mi == 0 ? "midnight" : clock_words(12, mi, true) + " ay em";
        std::string w = clock_words(h, mi, bool(ap));
        if (ap) {
            w += std::get<1>(*ap) == 'a' ? " ay em" : " pee em";
            if (std::get<2>(*ap)) {
                sv rest = full.substr(e);
                size_t f = rest.find_first_not_of(" \t\n");
                if (f == npos || (f > 0 && is_upper(rest[f]))) w += ".";
            }
        }
        return w;
    };
    // H:MM (+ am/pm)
    std::string a;
    for (size_t p = 0; p < in.size();) {
        if (is_digit(in[p]) && !bad_before(before(in, p))) {
            size_t lh = digit_run(in, p);
            if (lh <= 2 && at(in, p + lh) == ':' && digit_run(in, p + lh + 1) == 2 &&
                !(at(in, p + lh + 3) == ':' && is_digit(at(in, p + lh + 4)))) {
                size_t e = p + lh + 3;
                int h = std::stoi(std::string(in.substr(p, lh))), mi = std::stoi(std::string(in.substr(p + lh + 1, 2)));
                std::optional<std::tuple<size_t, char, bool>> ap;
                size_t q = e + (at(in, e) == ' ' ? 1 : 0);
                if (auto x = parse_ampm(in, q)) { ap = x; e = std::get<0>(*x); }
                a += say(in, e, h, mi, ap, std::string(in.substr(p, e - p)));
                p = e;
                continue;
            }
            a += in.substr(p, lh);
            p += lh;
            continue;
        }
        a += in[p++];
    }
    // H.MM am/pm
    std::string b;
    for (size_t p = 0; p < a.size();) {
        if (is_digit(a[p]) && !bad_before(before(a, p))) {
            size_t lh = digit_run(a, p);
            if (lh <= 2 && at(a, p + lh) == '.' && digit_run(a, p + lh + 1) == 2) {
                size_t e = p + lh + 3;
                size_t q = e + (at(a, e) == ' ' ? 1 : 0);
                if (auto x = parse_ampm(a, q)) {
                    e = std::get<0>(*x);
                    b += say(a, e, std::stoi(a.substr(p, lh)), std::stoi(a.substr(p + lh + 1, 2)), x, a.substr(p, e - p));
                    p = e;
                    continue;
                }
            }
            b += a.substr(p, lh);
            p += lh;
            continue;
        }
        b += a[p++];
    }
    // H am/pm
    std::string c;
    for (size_t p = 0; p < b.size();) {
        if (is_digit(b[p]) && !bad_before(before(b, p))) {
            size_t lh = digit_run(b, p);
            if (lh <= 2) {
                size_t q = p + lh + (at(b, p + lh) == ' ' ? 1 : 0);
                if (auto x = parse_ampm(b, q)) {
                    size_t e = std::get<0>(*x);
                    c += say(b, e, std::stoi(b.substr(p, lh)), 0, x, b.substr(p, e - p));
                    p = e;
                    continue;
                }
            }
            c += b.substr(p, lh);
            p += lh;
            continue;
        }
        c += b[p++];
    }
    return c;
}

// -------------------------------------------------------------------------------------- 5b. degrees
std::string pass_degrees(sv s) {
    std::string out;
    for (size_t p = 0; p < s.size();) {
        char bf = before(s, p);
        if (!(is_alpha(bf) || bf == '.')) {
            std::string g1;
            if (s.substr(p, 2) == "Ph") g1 = "Ph";
            else if (at(s, p) == 'M' || at(s, p) == 'B') g1 = std::string(1, s[p]);
            if (!g1.empty()) {
                size_t k = p + g1.size();
                if (at(s, k) == '.') ++k;
                for (const char* g2c : {"Tech", "Phil", "Com", "Sc", "D"}) {
                    std::string g2(g2c);
                    if (s.substr(k, g2.size()) != g2) continue;
                    size_t e = k + g2.size();
                    bool dot = at(s, e) == '.';
                    size_t e2 = e + (dot ? 1 : 0);
                    if (is_alpha(at(s, e2))) continue;
                    std::string key = g1 + g2;
                    std::string letters, word;
                    if (key == "PhD") letters = "PHD";
                    else if (key == "MSc") letters = "MSC";
                    else if (key == "BSc") letters = "BSC";
                    else if (key == "BTech" || key == "MTech") { letters = g1; word = "Tech"; }
                    else if (key == "BCom" || key == "MCom") { letters = g1; word = "Com"; }
                    else if (key == "MPhil") { letters = "M"; word = "Phil"; }
                    else continue;
                    std::string r = spell(letters) + (word.empty() ? "" : " " + word);
                    if (dot) {
                        sv rest = s.substr(e2);
                        size_t f = rest.find_first_not_of(" \t\n");
                        if (f == npos || (f > 0 && is_upper(rest[f]))) r += ".";
                    }
                    out += r;
                    p = e2;
                    goto next;
                }
            }
        }
        out += s[p++];
    next:;
    }
    return out;
}

// ------------------------------------------------------------------------------------- 6. acronyms
std::string pass_acronyms(sv in) {
    // dotted U.S.A. -> "you S A"
    std::string a;
    for (size_t p = 0; p < in.size();) {
        char bf = before(in, p);
        if (is_upper(in[p]) && !(is_alpha(bf) || bf == '.')) {
            std::string letters(1, in[p]);
            size_t k = p + 1;  // position after last letter
            for (;;) {
                if (at(in, k) == '.' && is_upper(at(in, k + 1))) { letters += in[k + 1]; k += 2; }
                else if (at(in, k) == '.' && at(in, k + 1) == ' ' && is_upper(at(in, k + 2))) { letters += in[k + 2]; k += 3; }
                else break;
            }
            // (?![A-Za-z]) after the optional final dot; backtrack one letter at a time if needed
            while (letters.size() >= 2) {
                size_t e = k;
                bool dot = at(in, e) == '.';
                if (dot) ++e;
                if (!is_alpha(at(in, e))) {
                    sv rest = in.substr(e);
                    bool end = rest.find_first_not_of(" \t\n\r") == npos;
                    a += spell(letters) + ((dot && end) ? "." : "");
                    p = e;
                    goto next_a;
                }
                if (!dot) break;
                break;
            }
        }
        a += in[p++];
    next_a:;
    }
    // ALLCAPS 2-6 (+ s / 's)
    std::string b;
    for (size_t p = 0; p < a.size();) {
        if (is_upper(a[p]) && !is_alpha(before(a, p)) && !apos_before(a, p)) {
            size_t j = p;
            while (j < a.size() && is_upper(a[j])) ++j;
            size_t n = j - p;
            if (n >= 2 && n <= 6) {
                std::string word = a.substr(p, n), suffix;
                size_t e = j;
                if (size_t q = apos_at(a, j); q && at(a, j + q) == 's' && !is_alpha(at(a, j + q + 1))) {
                    suffix = a.substr(j, q + 1); e = j + q + 1;
                } else if (at(a, j) == 's' && !is_alpha(at(a, j + 1))) { suffix = "s"; e = j + 1; }
                else if (is_alpha(at(a, j))) e = npos;
                if (e != npos) {
                    std::string rep;
                    if (ACRONYM_WORDS.count(word) || ROMAN_NUMERALS.count(word)) rep = a.substr(p, e - p);
                    else if (CAPS_COMMON_WORDS.count(word)) rep = lower(word) + suffix;
                    else if (CAPS_PLACE_NAMES.count(word)) rep = title(word) + suffix;
                    else {
                        rep = spell(word) + suffix;
                        if (p > 0 && is_digit(a[p - 1])) rep = " " + rep;
                        if (e < a.size() && is_digit(a[e])) rep += " ";
                    }
                    b += rep;
                    p = e;
                    continue;
                }
            }
            if (is_alpha(at(a, j))) { while (j < a.size() && is_alpha(a[j])) ++j; }
            b += a.substr(p, j - p);
            p = j;
            continue;
        }
        b += a[p++];
    }
    // ALLCAPS 7+ (emphasis) -> lowercase; places -> Title; no-vowel / known initialisms -> spelled
    std::string c;
    for (size_t p = 0; p < b.size();) {
        if (is_upper(b[p]) && !is_alpha(before(b, p)) && !apos_before(b, p)) {
            size_t j = p;
            while (j < b.size() && is_upper(b[j])) ++j;
            if (j - p >= 7) {
                std::string word = b.substr(p, j - p), suffix;
                size_t e = j;
                if (size_t q = apos_at(b, j); q && at(b, j + q) == 's') { suffix = b.substr(j, q + 1); e = j + q + 1; }
                if (!is_alpha(at(b, e))) {
                    std::string rep;
                    if (ACRONYM_WORDS.count(word)) rep = b.substr(p, e - p);
                    else if (LONG_ACRONYMS.count(word) || word.find_first_of("AEIOUY") == npos) rep = spell(word) + suffix;
                    else rep = (CAPS_PLACE_NAMES.count(word) ? title(word) : lower(word)) + suffix;
                    c += rep;
                    p = e;
                    continue;
                }
            }
            while (j < b.size() && is_alpha(b[j])) ++j;
            c += b.substr(p, j - p);
            p = j;
            continue;
        }
        c += b[p++];
    }
    // "W" inside a pre-spaced letter run ("W H O") -> doubleyou
    std::string d;
    for (size_t p = 0; p < c.size();) {
        if (is_upper(c[p]) && !is_alpha(before(c, p)) && !apos_before(c, p) && !is_alpha(at(c, p + 1))) {
            size_t k = p;
            while (at(c, k + 1) == ' ' && is_upper(at(c, k + 2)) && !is_alpha(at(c, k + 3))) k += 2;
            if (k > p && !apos_at(c, k + 1)) {
                for (size_t i = p; i <= k; i += 2) {
                    if (i > p) d += ' ';
                    d += c[i] == 'W' ? std::string("doubleyou") : std::string(1, c[i]);
                }
                p = k + 1;
                continue;
            }
        }
        d += c[p++];
    }
    return d;
}

std::string one_pass(sv text) {
    std::string t = lower_shouting(text);
    t = pass_urls(t);
    t = pass_abbreviations(t);
    t = pass_currency(t);
    t = pass_units(t);
    t = pass_indian_grouping(t);
    t = pass_dates(t);
    t = pass_times(t);
    t = pass_degrees(t);
    t = pass_acronyms(t);
    return collapse_spaces(t);
}

size_t utf8_len(unsigned char c) {
    return (c & 0x80) == 0 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 1;
}

} // namespace

// ----------------------------------------------------------------------------------------- public API
std::string en_cardinal(uint64_t n) {
    if (n < 20) return EN_ONES[n];
    if (n < 100) return std::string(EN_TENS[n / 10]) + (n % 10 ? std::string(" ") + EN_ONES[n % 10] : "");
    std::vector<std::string> words;
    const std::pair<uint64_t, const char*> scales[] = {{1000000000ULL, "billion"}, {1000000, "million"},
                                                       {1000, "thousand"}, {100, "hundred"}};
    for (auto [value, name] : scales) {
        if (n >= value) { words.push_back(en_cardinal(n / value) + " " + name); n %= value; }
    }
    if (n) words.push_back(en_cardinal(n));
    return join(words);
}

std::string en_ordinal(uint64_t n) {
    std::string w = en_cardinal(n);
    size_t sp = w.rfind(' ');
    std::string head = sp == npos ? "" : w.substr(0, sp + 1), last = sp == npos ? w : w.substr(sp + 1);
    static const std::map<std::string, std::string> IRR = {{"one", "first"}, {"two", "second"}, {"three", "third"},
        {"five", "fifth"}, {"eight", "eighth"}, {"nine", "ninth"}, {"twelve", "twelfth"}};
    if (auto it = IRR.find(last); it != IRR.end()) last = it->second;
    else if (last.back() == 'y') last = last.substr(0, last.size() - 1) + "ieth";
    else last += "th";
    return head + last;
}

std::string prepass_en(std::string_view text) {
    std::string t(text);
    for (int i = 0; i < 4; ++i) {
        std::string n = one_pass(t);
        if (n == t) break;
        t = std::move(n);
    }
    return t;
}

std::string read_numbers_en(std::string_view s) {
    std::string out;
    for (size_t p = 0; p < s.size();) {
        if (!is_digit(s[p])) { out += s[p++]; continue; }
        size_t j = p + 1;
        while (j < s.size()) {
            if (is_digit(s[j])) ++j;
            else if (std::string_view(",.:/").find(s[j]) != npos && is_digit(at(s, j + 1))) ++j;
            else break;
        }
        sv body = s.substr(p, j - p);
        bool rupee = out.size() >= 3 && out.substr(out.size() - 3) == RUPEE;
        if (rupee) out.resize(out.size() - 3);
        std::string words;
        size_t e = j;
        std::string sfx = lower(s.substr(j, 2));
        if (all_digit(body) && (sfx == "st" || sfx == "nd" || sfx == "rd" || sfx == "th") && !is_alpha(at(s, j + 2)) &&
            body.size() <= MAX_CARDINAL_DIGITS) {
            words = en_ordinal(std::stoull(std::string(body)));
            e = j + 2;
        } else if (auto w = body_words(body)) {
            words = *w;
            if (at(s, j) == '%') { words += " percent"; e = j + 1; }
            if (rupee) words += " rupees";
        } else {
            // unsupported (times, fractions, versions): read each integer part, separators become spaces
            std::string r;
            size_t st = 0;
            for (size_t i = 0; i <= body.size(); ++i)
                if (i == body.size() || !is_digit(body[i])) {
                    if (i > st) { if (!r.empty()) r += ' '; r += en_integer(body.substr(st, i - st), false); }
                    st = i + 1;
                }
            words = r;
        }
        if (!out.empty() && is_alpha(out.back())) out += ' ';
        out += words;
        if (is_alpha(at(s, e))) out += ' ';
        p = e;
    }
    return out;
}

std::string normalize_en(std::string_view text) { return collapse_spaces(read_numbers_en(prepass_en(text))); }

std::string fit_vocab(std::string_view text, const std::function<bool(std::string_view)>& known) {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        size_t n = std::min(utf8_len((unsigned char)text[i]), text.size() - i);
        sv ch = text.substr(i, n);
        i += n;
        if (ch == " " || ch == "\t" || ch == "\n" || ch == "\r") { out += ' '; continue; }
        if (known(ch)) { out += ch; continue; }
        // PAUSE_LIKE (textnorm.inference): an unknown pause character becomes a pause the model knows
        static const std::pair<const char*, const char*> PAUSE_LIKE[] = {
            {":", ","}, {";", ","}, {"\xE2\x80\xA6", "."}, {"\xE2\x80\x93", ","}, {"\xE2\x80\x94", ","}};
        bool mapped = false;
        for (auto [from, to] : PAUSE_LIKE)
            if (ch == from && known(to)) { out += to; mapped = true; break; }
        if (mapped) continue;
        // not in the reference: "&" is read as "and" instead of being dropped
        if (ch == "&" && known("a") && known("n") && known("d")) { out += " and "; continue; }
        out += ' ';  // unknown symbol -> word break (the model never saw it)
    }
    return collapse_spaces(out);
}

std::vector<std::string> split_chunks(std::string_view text) {
    constexpr size_t MAX_CHUNK = 250;  // characters
    std::vector<std::string> sentences;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        bool end_punct = (i > 0 && std::string_view(".?!").find(text[i - 1]) != npos) ||
                         (i >= 3 && text.substr(i - 3, 3) == DANDA);
        if (is_space(text[i]) && end_punct) {
            sentences.emplace_back(text.substr(start, i - start));
            while (i < text.size() && is_space(text[i])) ++i;
            start = i;
            --i;
        }
    }
    sentences.emplace_back(text.substr(start));

    auto char_count = [](sv s) { size_t n = 0; for (unsigned char c : s) if ((c & 0xC0) != 0x80) ++n; return n; };
    auto byte_offset = [](sv s, size_t chars) {  // byte index of the `chars`-th character
        size_t n = 0;
        for (size_t i = 0; i < s.size(); ++i) { if (((unsigned char)s[i] & 0xC0) != 0x80) { if (n == chars) return i; ++n; } }
        return s.size();
    };
    auto trim = [](std::string s) {
        size_t b = s.find_first_not_of(" \t\n\r"), e = s.find_last_not_of(" \t\n\r");
        return b == npos ? std::string() : s.substr(b, e - b + 1);
    };
    auto has_letter = [](sv s) {
        for (size_t i = 0; i < s.size(); ++i) {
            unsigned char c = s[i];
            if (is_alpha(char(c))) return true;
            if (c >= 0x80 && (c & 0xC0) != 0x80) {  // non-ASCII lead byte: letters except general punctuation / danda
                sv ch = s.substr(i, 3);
                if (!(c == 0xE2 && at(s, i + 1) == char(0x80)) && ch != DANDA && ch != RUPEE) return true;
            }
        }
        return false;
    };

    std::vector<std::string> chunks;
    for (std::string sent : sentences) {
        while (char_count(sent) > MAX_CHUNK) {
            size_t lim = byte_offset(sent, MAX_CHUNK);
            size_t cut = sent.rfind(',', lim - 1);
            if (cut != npos && cut > 0) cut += 1;
            else { cut = sent.rfind(' ', lim - 1); if (cut == npos || cut == 0) cut = lim; }
            chunks.push_back(trim(sent.substr(0, cut)));
            sent = trim(sent.substr(cut));
        }
        chunks.push_back(trim(sent));
    }
    std::vector<std::string> out;
    for (auto& c : chunks) if (has_letter(c)) out.push_back(c);
    return out;
}

} // namespace tts::textnorm
