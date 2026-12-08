#pragma once
// Mixed Telugu / English / number text -> Telugu words.
//
// * Latin (English) words are transliterated into Telugu script: a C++ port of the reference runtime's
//   textnorm/_translit (translit-1.2, MIT, (c) 2026 Sulabh Katiyar): exact lexicon lookup, acronyms
//   spelled with English letter names, otherwise the rule-based fallback.
// * Numbers are read as Telugu words: integers / grouped integers follow textnorm/numbers.py for "te";
//   decimals, %, currency and hh:mm times use the reference's Telugu words (పాయింట్, శాతం, రూపాయలు,
//   గంటల / నిమిషాలు) with a simpler composition than the reference inference cleaner.
#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>

namespace tts::telugu {

struct LatinStats {
    int lexicon = 0;  // found in the lexicon
    int letters = 0;  // acronym-like, spelled with letter names
    int rules = 0;    // rule-based fallback
};

class MixedToTelugu {
public:
    // Loads the translit-1.2 Telugu lexicon (uncompressed TSV: latin \t native \t source).
    // Returns false if the file is missing or has the wrong header; rules/letters still work without it.
    bool load_lexicon(const std::string& path);
    size_t lexicon_size() const { return lex_.size(); }

    // Numbers first, then Latin words. Telugu text, punctuation and whitespace are kept as is.
    std::string convert(std::string_view text, LatinStats* stats = nullptr) const;

    std::string numbers_to_words(std::string_view text) const;
    std::string transliterate(std::string_view text, LatinStats* stats = nullptr) const;

    // Exposed for checks.
    static std::string cardinal(long long n);           // 0 <= n < 10^9
    static std::string rule_translit(const std::string& lower_az_word);

private:
    std::string word(const std::string& run, LatinStats* stats) const;
    std::string token(const std::string& tok, LatinStats* stats) const;

    std::unordered_map<std::string, std::string> lex_;
};

}  // namespace tts::telugu
