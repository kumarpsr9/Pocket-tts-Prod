#pragma once
// Text front end: raw text -> the exact character string the acoustic model reads.
//
// C++ port of the release runtime's text side (indic_tiny_tts/frontend/en_infer.py `normalize_en`,
// textnorm English number reading, `fit_vocab` and sentence chunking). The models were trained on normalised
// text, so feeding raw digits, abbreviations or acronyms produces <unk> tokens and stretched, "lagging" speech.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace tts::textnorm {

// English pre-pass only (abbreviations, currency, units, Indian grouping, dates, times, degrees, acronyms,
// URLs), iterated to a fixpoint. Digits are left for read_numbers_en(). Mirrors en_infer.normalize_en.
std::string prepass_en(std::string_view text);

// Numbers -> English words (textnorm v4 rules: cardinals, years, decimals, grouped thousands, ordinals,
// percent, leading-zero / 10+ digit strings read digit by digit).
std::string read_numbers_en(std::string_view text);

// prepass_en + read_numbers_en.
std::string normalize_en(std::string_view text);

// Keep characters the model knows; anything else becomes a space (spaces collapsed, trimmed).
// `known` receives one UTF-8 character.
std::string fit_vocab(std::string_view text, const std::function<bool(std::string_view)>& known);

// Split at sentence ends ([.?!।] + whitespace); sentences longer than 250 characters are split at the last
// comma (else space) before the limit. Chunks without any letter are dropped.
std::vector<std::string> split_chunks(std::string_view text);

std::string en_cardinal(uint64_t n);
std::string en_ordinal(uint64_t n);

} // namespace tts::textnorm
