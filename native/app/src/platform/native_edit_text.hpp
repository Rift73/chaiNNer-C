#pragma once

#include "core/i18n.hpp"

#include <cstddef>
#include <optional>
#include <regex>
#include <string>
#include <string_view>

namespace cn::app {

inline std::wstring multiline_display_text(std::wstring_view text) {
    std::wstring native;
    native.reserve(text.size());
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] == L'\n' && (i == 0 || text[i - 1] != L'\r')) native += L'\r';
        native += text[i];
    }
    return native;
}

inline std::wstring clean_native_edit_text(std::wstring text, std::wstring_view invalid_pattern,
                                           std::optional<size_t> max_length, wchar_t newline = L'\n') {
    size_t length = 0;
    for (size_t read = 0; read < text.size(); ++read) {
        const wchar_t ch = text[read];
        if (ch == L'\r' && read + 1 < text.size() && text[read + 1] == L'\n') ++read;
        text[length++] = ch == L'\r' || ch == L'\n' ? newline : ch;
    }
    text.resize(length);
    if (!invalid_pattern.empty()) {
        try {
            text = std::regex_replace(text, std::wregex(invalid_pattern.begin(), invalid_pattern.end()), L"");
        } catch (const std::regex_error&) {
            // Stock treats an invalid schema pattern as absent.
        }
    }
    if (max_length && *max_length < text.size()) {
        size_t end = *max_length;
        if (end > 0 && text[end - 1] >= 0xD800 && text[end - 1] <= 0xDBFF) --end;
        text.resize(end);
    }
    return text;
}

// The first text a forbidden-character pattern matches, as stock TextInput.tsx's `invalidRegex.exec`:
// empty when nothing matches or the pattern is invalid (stock then treats it as absent).
inline std::wstring first_invalid_character(std::wstring_view text, std::wstring_view invalid_pattern) {
    if (invalid_pattern.empty()) return {};
    try {
        std::match_results<std::wstring_view::const_iterator> match;
        if (std::regex_search(text.begin(), text.end(), match,
                std::wregex(invalid_pattern.begin(), invalid_pattern.end()))) {
            return match.str();
        }
    } catch (const std::regex_error&) {
        // Stock treats an invalid schema pattern as absent.
    }
    return {};
}

// The hint of stock TextInput.tsx for a removed character ("inputs.text.invalidCharacter"), its code point
// written in upper-case hexadecimal with at least four digits (stock wrote lower case).
inline std::string invalid_character_hint(const I18nTranslator& translator, std::wstring_view character) {
    char32_t code_point = character.empty() ? 0 : static_cast<char32_t>(character[0]);
    if (character.size() >= 2 && character[0] >= 0xD800 && character[0] <= 0xDBFF
        && character[1] >= 0xDC00 && character[1] <= 0xDFFF) {
        code_point = 0x10000 + ((static_cast<char32_t>(character[0]) - 0xD800) << 10)
            + (static_cast<char32_t>(character[1]) - 0xDC00);
    }
    std::string hex;
    for (char32_t rest = code_point; rest != 0 || hex.size() < 4; rest >>= 4) {
        hex.insert(hex.begin(), "0123456789ABCDEF"[rest & 0xF]);
    }
    std::string utf8;
    for (size_t i = 0; i < character.size(); ++i) {
        char32_t cp = static_cast<char32_t>(character[i]);
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < character.size() && character[i + 1] >= 0xDC00
            && character[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (static_cast<char32_t>(character[++i]) - 0xDC00);
        }
        if (cp < 0x80) {
            utf8.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            utf8.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            utf8.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            utf8.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            utf8.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    return translator.translate_format("inputs.text.invalidCharacter",
        "Invalid character '{{character}}' (U+{{codePoint}}).", {{"character", utf8}, {"codePoint", hex}});
}

} // namespace cn::app
