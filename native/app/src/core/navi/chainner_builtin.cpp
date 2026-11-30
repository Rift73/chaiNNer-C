#include "core/navi/chainner_builtin.hpp"

#include "core/json.hpp"
#include "core/navi/builtin.hpp"

#include "chainner_regex.h"

extern "C" {
#include "unicode_tables.h"
}

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <new>
#include <system_error>
#include <utility>
#include <variant>

namespace cn::app::navi {
namespace {

constexpr auto infinity = std::numeric_limits<double>::infinity();
constexpr std::size_t max_js_string_units = (1u << 29) - 24u;

std::uint32_t next_wtf8_value(std::string_view text, std::size_t& i) {
    const auto first = static_cast<unsigned char>(text[i++]);
    if (first < 0x80) return first;
    if (first < 0xc2 || first >= 0xf5) return 0xfffd;
    const int extra = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
    auto cp = static_cast<std::uint32_t>(first & (0x7f >> (extra + 1)));
    for (int j = 0; j < extra; ++j) {
        if (i == text.size()) return 0xfffd;
        const auto byte = static_cast<unsigned char>(text[i]);
        if ((byte & 0xc0) != 0x80) return 0xfffd;
        cp = (cp << 6) | (byte & 0x3f);
        ++i;
    }
    if (cp > 0x10ffff || (extra == 2 && cp < 0x800) || (extra == 3 && cp < 0x10000)) return 0xfffd;
    return cp;
}

std::uint32_t next_code_point(std::string_view text, std::size_t& i) {
    const auto cp = next_wtf8_value(text, i);
    if (cp >= 0xd800 && cp <= 0xdbff && i < text.size()) {
        auto end = i;
        const auto low = next_wtf8_value(text, end);
        if (low >= 0xdc00 && low <= 0xdfff) {
            i = end;
            return 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
        }
    }
    return cp;
}

struct StringLength {
    std::size_t points = 0;
    std::size_t utf16_units = 0;
};

StringLength string_length(std::string_view text) {
    StringLength length;
    for (std::size_t i = 0; i < text.size();) {
        const auto cp = next_code_point(text, i);
        ++length.points;
        length.utf16_units += cp >= 0x10000 ? 2u : 1u;
    }
    return length;
}

std::span<const chn_hir_class_unicode_range> general_category(std::string_view name) {
    const std::span categories(chn_ut_general_category_by_name, chn_ut_general_category_by_name_len);
    const auto category = std::ranges::lower_bound(categories, name, {}, [](const auto& entry) {
        return std::string_view(entry.name);
    });
    if (category == categories.end() || category->name != name) return {};
    return {category->ranges, category->len};
}

const chn_hir_class_unicode_range* category_range(
    std::uint32_t cp, std::span<const chn_hir_class_unicode_range> ranges)
{
    const auto range = std::ranges::lower_bound(ranges, cp, {}, &chn_hir_class_unicode_range::end);
    return range != ranges.end() && range->start <= cp ? &*range : nullptr;
}

// The app shares Unicode 15 category data with the backend. Electron's property
// escapes use Unicode 17, which adds these letters and numbers without removals.
constexpr chn_hir_class_unicode_range additional_letters[] = {
    {0x88f, 0x88f}, {0xc5c, 0xc5c}, {0xcdc, 0xcdc}, {0x1c89, 0x1c8a}, {0xa7cb, 0xa7cf},
    {0xa7d2, 0xa7d2}, {0xa7d4, 0xa7d4}, {0xa7da, 0xa7dc}, {0xa7f1, 0xa7f1},
    {0x105c0, 0x105f3}, {0x10940, 0x10959}, {0x10d4a, 0x10d65}, {0x10d6f, 0x10d85}, {0x10ec2, 0x10ec7},
    {0x11380, 0x11389}, {0x1138b, 0x1138b}, {0x1138e, 0x1138e}, {0x11390, 0x113b5}, {0x113b7, 0x113b7},
    {0x113d1, 0x113d1}, {0x113d3, 0x113d3}, {0x11bc0, 0x11be0}, {0x11db0, 0x11ddb}, {0x13460, 0x143fa},
    {0x16100, 0x1611d}, {0x16d40, 0x16d6c}, {0x16ea0, 0x16eb8}, {0x16ebb, 0x16ed3}, {0x16ff2, 0x16ff3},
    {0x187f8, 0x187ff}, {0x18cff, 0x18cff}, {0x18d09, 0x18d1e}, {0x18d80, 0x18df2}, {0x1e5d0, 0x1e5ed},
    {0x1e5f0, 0x1e5f0}, {0x1e6c0, 0x1e6de}, {0x1e6e0, 0x1e6e2}, {0x1e6e4, 0x1e6e5}, {0x1e6e7, 0x1e6ed},
    {0x1e6f0, 0x1e6f4}, {0x1e6fe, 0x1e6ff}, {0x2b73a, 0x2b73f}, {0x2cea2, 0x2cead},
    {0x2ebf0, 0x2ee5d}, {0x323b0, 0x33479},
};
constexpr chn_hir_class_unicode_range additional_decimals[] = {
    {0x10d40, 0x10d49}, {0x116d0, 0x116e3}, {0x11bf0, 0x11bf9}, {0x11de0, 0x11de9},
    {0x16130, 0x16139}, {0x16d70, 0x16d79}, {0x1ccf0, 0x1ccf9}, {0x1e5f1, 0x1e5fa},
};
constexpr chn_hir_class_unicode_range additional_other_numbers[] = {{0x16ff4, 0x16ff6}};

bool replacement_name(std::string_view name) {
    const auto letters = general_category("Letter");
    const auto numbers = general_category("Number");
    for (std::size_t i = 0; i < name.size();) {
        const auto cp = next_code_point(name, i);
        if (cp != '_' && !category_range(cp, letters) && !category_range(cp, numbers) &&
            !category_range(cp, additional_letters) && !category_range(cp, additional_decimals) &&
            !category_range(cp, additional_other_numbers)) return false;
    }
    return !name.empty();
}

Type make_error(const Scope& scope, std::string message) {
    return instance(resolve_type("Error", scope)->descriptor, {literal(std::move(message))});
}

Type text_or_error(const Scope& scope) {
    return unite(string(), resolve_type("Error", scope));
}

struct ReplacementToken {
    std::string text;
    bool is_reference;
};

using Replacement = std::variant<std::vector<ReplacementToken>, std::string>;

Replacement parse_replacement(std::string_view pattern) {
    std::vector<ReplacementToken> tokens;
    std::string text;
    std::size_t start = 0;
    for (;;) {
        const auto open = pattern.find('{', start);
        text += pattern.substr(start, open == pattern.npos ? open : open - start);
        if (open == pattern.npos) break;
        if (open + 1 < pattern.size() && pattern[open + 1] == '{') {
            text += '{';
            start = open + 2;
            continue;
        }
        const auto close = pattern.find_first_of("{}", open + 1);
        if (close == pattern.npos || pattern[close] == '{') {
            text += '{';
            start = open + 1;
            continue;
        }
        const auto name = pattern.substr(open + 1, close - open - 1);
        if (name.empty()) {
            return "Error: Invalid replacement pattern. {} is not a valid replacement. Either specify a name or id number, "
                   "or escape a single \"{\" as \"{{\". Full pattern: " + std::string(pattern);
        }
        if (!replacement_name(name)) {
            return "Error: Invalid replacement pattern. \"{" + std::string(name) + "}\" is not a valid replacement. "
                   "Names and ids only allow letters and digits. Full pattern: " + std::string(pattern);
        }
        tokens.push_back({std::move(text), false});
        text.clear();
        tokens.push_back({std::string(name), true});
        start = close + 1;
    }
    tokens.push_back({std::move(text), false});
    return tokens;
}

Type format_pattern(const Scope& scope, std::span<const Type> args) {
    if (std::ranges::any_of(args, [](const Type& arg) { return arg.kind() == Kind::Never; })) return {};
    if (args[0].kind() != Kind::StringLiteral) return text_or_error(scope);

    auto replacement = parse_replacement(args[0]->text);
    if (auto* error = std::get_if<std::string>(&replacement)) return make_error(scope, std::move(*error));

    std::map<std::string, Type, std::less<>> arguments;
    for (std::size_t i = 1; i < args.size(); ++i) {
        auto text = intersect(args[i], string());
        if (text.kind() != Kind::Never) arguments.emplace(std::to_string(i), std::move(text));
    }
    std::vector<Type> pieces;
    for (auto& token : std::get<std::vector<ReplacementToken>>(replacement)) {
        if (!token.is_reference) {
            pieces.push_back(literal(std::move(token.text)));
        } else if (auto arg = arguments.find(token.text); arg != arguments.end()) {
            pieces.push_back(arg->second);
        } else {
            return make_error(scope, "Invalid reference {" + token.text + "} in pattern.");
        }
    }
    return call_builtin("string::concat", pieces, scope).value();
}

struct RegexDiagnostic {
    chn_regex_string bytes{};
    ~RegexDiagnostic() { chn_regex_string_drop(&bytes); }
};

std::string_view wasm_utf8(std::string_view text, std::string& encoded) {
    if (text.find('\xed') == text.npos) return text;
    // TextEncoder replaces lone surrogates and combines a high/low pair before Rust sees it.
    for (std::size_t i = 0; i < text.size();) {
        const auto begin = i;
        const auto cp = next_code_point(text, i);
        if (cp >= 0xd800 && cp <= 0xdfff) {
            encoded += "\xef\xbf\xbd";
        } else if (i - begin == 6 && cp >= 0x10000) {
            encoded += static_cast<char>(0xf0 | (cp >> 18));
            encoded += static_cast<char>(0x80 | ((cp >> 12) & 0x3f));
            encoded += static_cast<char>(0x80 | ((cp >> 6) & 0x3f));
            encoded += static_cast<char>(0x80 | (cp & 0x3f));
        } else {
            encoded += text.substr(begin, i - begin);
        }
    }
    return encoded;
}

std::string invalid_regex_message(const chn_regex_string& error) {
    constexpr std::string_view prefix = "Invalid regex: ";
    auto message = std::string_view(error.ptr, error.len);
    if (message.starts_with(prefix)) message.remove_prefix(prefix.size());
    constexpr std::string_view cause = "\nerror: ";
    if (const auto start = message.rfind(cause); start != message.npos) {
        return std::string(prefix) + std::string(message.substr(start + cause.size()));
    }
    return std::string(prefix) + "Error: " + std::string(message);
}

struct CaptureNames {
    explicit CaptureNames(const chn_regex* regex) {
        const auto count = chn_regex_captures_len(regex);
        names.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            std::size_t length = 0;
            const auto* name = chn_regex_capture_name(regex, i, &length);
            names.push_back(name ? std::string_view(name, length) : std::string_view{});
            if (name) named_indices.emplace(names.back(), i);
        }
    }

    std::vector<std::string_view> names;
    std::map<std::string_view, std::size_t, std::less<>> named_indices;
};

std::optional<std::size_t> canonical_index(std::string_view key) {
    if (key.empty() || (key.size() > 1 && key.front() == '0')) return std::nullopt;
    std::size_t index = 0;
    const auto* end = key.data() + key.size();
    const auto parsed = std::from_chars(key.data(), end, index);
    if (parsed.ec != std::errc{} || parsed.ptr != end) return std::nullopt;
    return index;
}

void append_available_key(std::string& names, std::string_view key) {
    if (!names.empty()) names += ", ";
    names += key;
}

std::optional<std::string> validate_regex_references(
    const std::vector<ReplacementToken>& tokens, const CaptureNames& groups)
{
    for (const auto& token : tokens) {
        if (!token.is_reference || groups.named_indices.contains(token.text)) continue;
        const auto index = canonical_index(token.text);
        if (index && *index < groups.names.size()) continue;

        std::string available;
        for (const auto name : groups.names) {
            if (!name.empty()) append_available_key(available, name);
        }
        for (std::size_t i = 0; i < groups.names.size(); ++i) {
            append_available_key(available, std::to_string(i));
        }
        return "Error: Invalid replacement pattern. \"{" + token.text + "}\" is not a valid replacement. "
               "Available replacements: " + available + ".";
    }
    return std::nullopt;
}

struct RegexOutput {
    bool append(std::string_view piece) {
        const auto additional = string_length(piece).utf16_units;
        if (additional > max_js_string_units - units) return false;
        units += additional;
        value += piece;
        return true;
    }

    bool append_decoded(std::string_view piece) {
        constexpr std::string_view bom = "\xef\xbb\xbf";
        if (piece.starts_with(bom)) piece.remove_prefix(bom.size());
        return append(piece);
    }

    std::string value;
    std::size_t units = 0;
};

constexpr auto invalid_string_length = "RangeError: Invalid string length";

std::optional<std::string> apply_regex_replacement(
    RegexOutput& result, const std::vector<ReplacementToken>& tokens, const CaptureNames& groups,
    std::string_view text, std::span<const std::size_t> slots, std::span<const std::size_t> numbered)
{
    for (const auto& token : tokens) {
        if (!token.is_reference) {
            if (!result.append(token.text)) return invalid_string_length;
            continue;
        }
        const auto named = groups.named_indices.find(token.text);
        std::size_t index = CHN_REGEX_NO_SLOT;
        if (named != groups.named_indices.end()) index = named->second;
        else if (const auto number = canonical_index(token.text); number && *number < numbered.size()) {
            index = numbered[*number];
        }
        if (index == CHN_REGEX_NO_SLOT || slots[2 * index] == CHN_REGEX_NO_SLOT) {
            std::string available;
            for (std::size_t i = 0; i < numbered.size(); ++i) {
                append_available_key(available, std::to_string(i));
            }
            for (std::size_t i = 0; i < groups.names.size(); ++i) {
                if (!groups.names[i].empty() && slots[2 * i] != CHN_REGEX_NO_SLOT) {
                    append_available_key(available, groups.names[i]);
                }
            }
            return "Error: Unknown replacement. There is no replacement with the name or id " + token.text +
                   ". Available replacements: " + available + ".";
        }
        const auto start = slots[2 * index];
        const auto end = slots[2 * index + 1];
        if (!result.append(text.substr(start, end - start))) return invalid_string_length;
    }
    return std::nullopt;
}

template<bool replace>
Type regex_result(const Scope& scope, std::span<const Type> args) {
    std::unique_ptr<chn_regex, decltype(&chn_regex_free)> regex(nullptr, chn_regex_free);
    if (args[1].kind() == Kind::StringLiteral) {
        std::string encoded_pattern;
        const auto pattern = wasm_utf8(args[1]->text, encoded_pattern);
        RegexDiagnostic error;
        chn_regex* compiled = nullptr;
        const auto status = chn_regex_compile(pattern.data(), pattern.size(), nullptr, &compiled, &error.bytes);
        regex.reset(compiled);
        if (status == CHN_REGEX_ERROR_INVALID) return make_error(scope, invalid_regex_message(error.bytes));
        if (status == CHN_REGEX_ERROR_NOMEM) throw std::bad_alloc{};
        if (status != CHN_REGEX_OK) throw std::logic_error("Unexpected regex compilation status.");
    }

    if (args[2].kind() != Kind::StringLiteral) return text_or_error(scope);
    auto replacement = parse_replacement(args[2]->text);
    if (auto* error = std::get_if<std::string>(&replacement)) return make_error(scope, std::move(*error));
    if (!regex) return text_or_error(scope);

    const auto& tokens = std::get<std::vector<ReplacementToken>>(replacement);
    const CaptureNames groups(regex.get());
    if (auto error = validate_regex_references(tokens, groups)) return make_error(scope, std::move(*error));
    if (args[0].kind() != Kind::StringLiteral) return text_or_error(scope);
    double count = 1;
    if constexpr (replace) {
        if (args[3].kind() != Kind::NumberLiteral) return text_or_error(scope);
        count = args[3]->range.min;
        if (count == 0) return args[0];
    }

    std::string encoded_text;
    const auto text = wasm_utf8(args[0]->text, encoded_text);
    RegexOutput result;
    std::vector<std::size_t> slots;
    if (groups.names.size() > slots.max_size() / 2) throw std::length_error("Regex capture count exceeds storage.");
    slots.resize(groups.names.size() * 2);
    std::vector<std::size_t> numbered;
    numbered.reserve(groups.names.size());

    chn_regex_iter iterator;
    chn_regex_iter_init(&iterator, regex.get(), text.data(), text.size());
    std::size_t matched = 0;
    std::size_t last_end = 0;
    while (static_cast<double>(matched) < count) {
        const auto status = chn_regex_iter_next_captures(&iterator, slots.data(), slots.size());
        if (status == CHN_REGEX_NO_MATCH) break;
        if (status == CHN_REGEX_ERROR_NOMEM) throw std::bad_alloc{};
        if (status != CHN_REGEX_OK) throw std::logic_error("Unexpected regex matching status.");
        if constexpr (replace) {
            if (!result.append_decoded(text.substr(last_end, slots[0] - last_end))) {
                return make_error(scope, invalid_string_length);
            }
            last_end = slots[1];
        }
        // RRegex's numeric captures are a dense array of the groups that participated.
        numbered.clear();
        for (std::size_t i = 0; i < groups.names.size(); ++i) {
            if (slots[2 * i] != CHN_REGEX_NO_SLOT) numbered.push_back(i);
        }
        if (auto error = apply_regex_replacement(result, tokens, groups, text, slots, numbered)) {
            return make_error(scope, std::move(*error));
        }
        ++matched;
    }
    if constexpr (replace) {
        if (matched == 0) return args[0];
        if (!result.append_decoded(text.substr(last_end))) return make_error(scope, invalid_string_length);
    } else if (matched == 0) {
        return make_error(scope, "Error: No match found.");
    }
    return literal(std::move(result.value));
}

template<class F>
Type integer_literals(const Type& input, const Type& general, const F& fn) {
    if (input.kind() == Kind::NumberLiteral) return fn(input->range.min);
    if (input.kind() != Kind::IntInterval || input->range.max - input->range.min > 10.) return general;
    std::vector<Type> values;
    for (double n = input->range.min;; ++n) {
        values.push_back(fn(n));
        if (n >= input->range.max || n + 1. == n) break;
    }
    return unite(std::move(values));
}

enum class Padding { Start, End, Center };

template<Padding direction>
Type pad(const Scope&, std::span<const Type> args) {
    const auto& text = args[0];
    const auto& fill = args[2];
    if (text.kind() != Kind::StringLiteral || fill.kind() != Kind::StringLiteral) return string();
    const auto text_length = string_length(text->text);
    const auto fill_length = string_length(fill->text);
    return integer_literals(args[1], string(), [&](double width) -> Type {
        if (fill_length.points != 1) return {};
        const double missing = width - static_cast<double>(text_length.points);
        if (missing <= 0) return text;

        // V8's bound is measured in UTF-16 code units, including both the padding and the text.
        if (static_cast<double>(text_length.utf16_units) + missing * static_cast<double>(fill_length.utf16_units)
                > static_cast<double>(max_js_string_units)) {
            return {};
        }
        const auto margin = static_cast<std::size_t>(missing);
        std::size_t leading = 0;
        if constexpr (direction == Padding::Start) leading = margin;
        if constexpr (direction == Padding::Center) {
            leading = margin / 2 + (margin % 2) * (static_cast<std::size_t>(width) % 2);
        }
        std::string padded;
        padded.reserve(text->text.size() + margin * fill->text.size());
        for (std::size_t i = 0; i < leading; ++i) padded += fill->text;
        padded += text->text;
        for (std::size_t i = leading; i < margin; ++i) padded += fill->text;
        return literal(std::move(padded));
    });
}

bool white_space(std::uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0d) || cp == 0x20 || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f ||
           cp == 0x205f || cp == 0x3000;
}

std::string normalize_integer(std::string_view text) {
    const auto decimals = general_category("Decimal_Number");
    std::string normalized;
    std::size_t end = 0;
    for (std::size_t i = 0; i < text.size();) {
        const auto cp = next_code_point(text, i);
        if (white_space(cp)) {
            if (!normalized.empty()) normalized += ' ';
            continue;
        }
        const auto* decimal = category_range(cp, decimals);
        if (!decimal) decimal = category_range(cp, additional_decimals);
        if (decimal) {
            normalized += static_cast<char>('0' + (cp - decimal->start) % 10);
        } else {
            normalized += cp < 0x80 ? static_cast<char>(cp) : '\0';
        }
        end = normalized.size();
    }
    normalized.resize(end);
    return normalized;
}

char ascii_lower(char ch) {
    return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + ('a' - 'A')) : ch;
}

Type parse_integer(const Scope&, std::span<const Type> args) {
    const auto general = int_interval(-infinity, infinity);
    if (args[0].kind() != Kind::StringLiteral) return general;
    const auto normalized = normalize_integer(args[0]->text);
    return integer_literals(args[1], general, [&](double base) -> Type {
        auto digits = std::string_view(normalized);
        if (digits.empty()) return {};
        const bool negative = digits.front() == '-';
        if (negative || digits.front() == '+') digits.remove_prefix(1);
        const auto radix = static_cast<std::uint64_t>(base);
        const char prefix = radix == 2 ? 'b' : radix == 8 ? 'o' : radix == 16 ? 'x' : '\0';
        if (prefix && digits.size() > 1 && digits[0] == '0' && ascii_lower(digits[1]) == prefix) {
            digits.remove_prefix(2);
            if (!digits.empty() && digits.front() == '_') digits.remove_prefix(1);
        }

        constexpr std::uint64_t max_safe_integer = (std::uint64_t{1} << 53) - 1;
        std::uint64_t magnitude = 0;
        bool precise = true;
        bool needs_digit = true;
        constexpr std::string_view alphabet = "0123456789abcdefghijklmnopqrstuvwxyz";
        for (char ch : digits) {
            if (ch == '_' && !needs_digit) {
                needs_digit = true;
                continue;
            }
            const auto digit = alphabet.find(ascii_lower(ch));
            if (digit == alphabet.npos || digit >= radix) return {};
            needs_digit = false;
            if (magnitude > (max_safe_integer - digit) / radix) precise = false;
            if (precise) magnitude = magnitude * radix + digit;
        }
        if (needs_digit) return {};
        if (!precise) return general;
        const double value = static_cast<double>(magnitude);
        return literal(negative && magnitude != 0 ? -value : value);
    });
}

Type parse_color_json(const Scope& scope, std::span<const Type> args) {
    const auto color = resolve_type("Color", scope);
    if (args[0].kind() != Kind::StringLiteral) return color;
    const auto parsed = parse_json(args[0]->text);
    if (!parsed.ok || !parsed.value.contains("kind")) return {};
    const auto* values = parsed.value.find("values");
    if (!values) return {};

    double length;
    if (values->is_array()) length = static_cast<double>(values->as_array().size());
    else if (values->is_string()) length = static_cast<double>(string_length(values->as_string()).utf16_units);
    else if (const auto* property = values->find("length"); property && property->is_number()) length = property->as_number();
    else return {};

    auto channels = literal(length);
    if (!is_subset(channels, color->items.front())) return {};
    return instance(color->descriptor, {std::move(channels)});
}

#ifdef _WIN32
constexpr bool windows_paths = true;
constexpr std::string_view separators = "/\\";
constexpr char preferred_separator = '\\';
#else
constexpr bool windows_paths = false;
constexpr std::string_view separators = "/";
constexpr char preferred_separator = '/';
#endif

bool is_separator(char ch) {
    return separators.find(ch) != separators.npos;
}

std::size_t drive_prefix(std::string_view path) {
    if (!windows_paths || path.size() < 2 || path[1] != ':') return 0;
    const auto letter = ascii_lower(path.front());
    return letter >= 'a' && letter <= 'z' ? 2 : 0;
}

struct PathRoot {
    std::size_t end = 0;
    bool absolute = false;
    std::string_view drive;
    std::string_view server;
    std::string_view share;
};

PathRoot path_root(std::string_view path) {
    if (path.empty()) return {};
    PathRoot root;
    if (is_separator(path.front())) {
        root.end = 1;
        root.absolute = true;
        if (windows_paths && path.size() > 2 && is_separator(path[1]) && !is_separator(path[2])) {
            const auto server_end = path.find_first_of(separators, 2);
            const auto share_start = path.find_first_not_of(separators, server_end);
            if (share_start != path.npos) {
                const auto share_end = path.find_first_of(separators, share_start);
                root.end = share_end == path.npos ? path.size() : share_end + 1;
                root.server = path.substr(2, server_end - 2);
                root.share = path.substr(share_start, share_end == path.npos ? share_end : share_end - share_start);
            }
        }
    } else if (const auto drive = drive_prefix(path)) {
        root.end = drive;
        root.drive = path.substr(0, drive);
        if (path.size() > drive && is_separator(path[drive])) {
            ++root.end;
            root.absolute = true;
        }
    }
    return root;
}

std::string_view directory_name(std::string_view path) {
    const auto root = path_root(path);
    const auto last = path.find_last_not_of(separators);
    if (last != path.npos && last >= root.end) {
        const auto before = path.find_last_of(separators, last);
        if (before != path.npos && before >= root.end) {
            if (!windows_paths && root.absolute && before == 1) return path.substr(0, 2);
            return path.substr(0, before);
        }
    }
    return root.end ? path.substr(0, root.end) : std::string_view(".");
}

Type split_file_path(const Scope& scope, std::span<const Type> args) {
    const auto split = resolve_type("SplitFilePath", scope);
    if (args[0].kind() != Kind::StringLiteral) return split;
    const std::string_view path = args[0]->text;
    auto dir = directory_name(path);
    std::string_view name;
    if (!path.empty() && is_separator(path.back())) {
        const auto last = path.find_last_not_of(separators);
        const auto end = last == path.npos ? 0 : last + 1;
        dir = path.substr(0, std::max(end, path_root(path).end));
    } else {
        const auto slash = path.find_last_of(separators);
        name = path.substr(slash == path.npos ? drive_prefix(path) : slash + 1);
    }

    std::string_view ext;
    const auto dot = name.find_last_of('.');
    const auto drive = drive_prefix(name);
    if (dot != name.npos && dot > drive && name.substr(drive) != "..") {
        ext = name.substr(dot);
        name = name.substr(0, dot);
    }
    const auto directory = instance(resolve_type("Directory", scope)->descriptor, {literal(std::string(dir))});
    return instance(split->descriptor, {directory, literal(std::string(name)), literal(std::string(ext))});
}

Type parent_directory(const Scope&, std::span<const Type> args) {
    const auto& range = args[1]->range;
    if (range.min == 0. && range.max == 0.) return args[0];
    if (args[0].kind() != Kind::StringLiteral) return string();

    std::string_view path = args[0]->text;
    for (double i = 0; i < range.min; ++i) {
        const auto next = directory_name(path);
        if (next == path) return literal(std::string(path));
        path = next;
    }
    std::vector<Type> values{literal(std::string(path))};
    for (double i = range.min; i < range.max; ++i) {
        const auto next = directory_name(path);
        if (next == path) break;
        path = next;
        values.push_back(literal(std::string(path)));
    }
    return unite(std::move(values));
}

std::string join_path(std::string_view base, std::string_view relative) {
    if (base.empty()) return std::string(relative);
    std::string path(base);
    if (!relative.empty()) {
        path += preferred_separator;
        path += relative;
    }
    if (windows_paths && is_separator(path.front()) &&
        (base.size() < 3 || !is_separator(base[1]) || is_separator(base[2]))) {
        const auto start = path.find_first_not_of(separators);
        if (start != 1) path.replace(0, start, 1, preferred_separator);
    }
    return path;
}

std::string path_device(const PathRoot& root) {
    if (!root.server.empty()) {
        return "\\\\" + std::string(root.server) + '\\' + std::string(root.share);
    }
    return std::string(root.drive);
}

std::string path_utf8(const std::filesystem::path& path) {
    const auto utf8 = path.u8string();
    return {reinterpret_cast<const char*>(utf8.data()), utf8.size()};
}

std::string working_directory(std::string_view drive) {
    std::string cwd = path_utf8(std::filesystem::current_path());
    if (drive.empty() || (drive_prefix(cwd) && ascii_lower(cwd.front()) == ascii_lower(drive.front()))) return cwd;

    // Node resolves drive-relative paths against the current directory on that drive.
    auto drive_current = std::u8string(drive.begin(), drive.end());
    drive_current += u8'.';
    std::error_code error;
    const auto absolute = std::filesystem::absolute(std::filesystem::path(drive_current), error);
    if (!error) {
        cwd = path_utf8(absolute);
        if (drive_prefix(cwd) && ascii_lower(cwd.front()) == ascii_lower(drive.front())) return cwd;
    }
    return std::string(drive) + preferred_separator;
}

void normalize_path_parts(std::string_view tail, std::vector<std::string_view>& parts) {
    while (!tail.empty()) {
        const auto end = tail.find_first_of(separators);
        const auto part = tail.substr(0, end);
        if (part == "..") {
            if (!parts.empty()) parts.pop_back();
        } else if (!part.empty() && part != ".") {
            parts.push_back(part);
        }
        if (end == tail.npos) break;
        tail.remove_prefix(end + 1);
    }
}

std::string resolve_directory(std::string_view base, std::string_view relative) {
    const auto joined = join_path(base, relative);
    const auto root = path_root(joined);
    auto result = path_device(root);
    std::string cwd;
    std::vector<std::string_view> parts;
    if (!root.absolute || (windows_paths && result.empty())) {
        cwd = working_directory(root.drive);
        const auto working_root = path_root(cwd);
        if (result.empty()) result = path_device(working_root);
        if (!root.absolute) normalize_path_parts(std::string_view(cwd).substr(working_root.end), parts);
    }
    normalize_path_parts(std::string_view(joined).substr(root.end), parts);
    result += preferred_separator;
    for (const auto part : parts) {
        if (result.back() != preferred_separator) result += preferred_separator;
        result += part;
    }
    return result;
}

Type go_into_directory(const Scope& scope, std::span<const Type> args) {
    if (args[1].kind() != Kind::StringLiteral) return text_or_error(scope);
    const auto& relative = args[1]->text;
    if ((!relative.empty() && (relative.front() == '/' || relative.front() == '\\')) || path_root(relative).absolute) {
        return make_error(scope, "Absolute paths are not allowed as folders.");
    }
    for (const char ch : relative) {
        if (static_cast<unsigned char>(ch) < 0x20 || std::string_view("<>:\"|?*").find(ch) != std::string_view::npos) {
            return make_error(scope, "Invalid character '" + std::string(1, ch) + "' in folder name.");
        }
    }
    if (args[0].kind() != Kind::StringLiteral) return text_or_error(scope);
    try {
        return literal(resolve_directory(args[0]->text, relative));
    } catch (const std::filesystem::filesystem_error& error) {
        return make_error(scope, "Error: " + std::string(error.what()));
    }
}

} // namespace

Intrinsic chainner_intrinsic(std::string_view name) {
    if (name == "formatPattern") return format_pattern;
    using Primitive = Type(*)(const Scope&, std::span<const Type>);
    static constexpr std::pair<std::string_view, Primitive> primitives[] = {
        {"regexReplace", regex_result<true>}, {"regexFind", regex_result<false>},
        {"padStart", pad<Padding::Start>}, {"padEnd", pad<Padding::End>}, {"padCenter", pad<Padding::Center>},
        {"parseInt", parse_integer}, {"splitFilePath", split_file_path}, {"parseColorJson", parse_color_json},
        {"getParentDirectory", parent_directory}, {"goIntoDirectory", go_into_directory},
    };
    for (auto [identifier, primitive] : primitives) {
        if (identifier == name) {
            return [primitive](const Scope& scope, std::span<const Type> args) {
                return distribute(args, [&](std::span<const Type> parts) { return primitive(scope, parts); });
            };
        }
    }
    return {};
}

} // namespace cn::app::navi
