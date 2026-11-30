#include "core/json.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <utility>

namespace cn::app {

static_assert(sizeof(JsonValue) <= 48, "JsonValue must stay compact (40B release / 48B debug on 64-bit)");
static_assert(std::is_nothrow_move_constructible_v<JsonValue>);
static_assert(std::is_nothrow_move_assignable_v<JsonValue>);

namespace {

bool parse_array_index(std::string_view key, uint32_t& out_index) noexcept {
    if (key.empty() || key.size() > 10) {
        return false;
    }
    if (key.size() == 1 && key[0] == '0') {
        out_index = 0;
        return true;
    }
    if (key[0] < '1' || key[0] > '9') {
        return false;
    }
    uint64_t val = 0;
    for (char ch : key) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        val = val * 10u + static_cast<uint64_t>(ch - '0');
        if (val > 0xFFFFFFFEULL) {
            return false;
        }
    }
    out_index = static_cast<uint32_t>(val);
    return true;
}

// Well-formed ECMA-262 QuoteJSONString: escapes control chars, '"', '\\', and
// WTF-8-encoded unpaired UTF-16 surrogates (U+D800..U+DFFF -> "\udxxx") while
// keeping all valid ordinary UTF-8 sequences intact.
void append_escaped_js_string(std::string& out, std::string_view s) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (size_t i = 0; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        switch (c) {
            case '"': out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    out.append("\\u00");
                    out.push_back(kHex[(c >> 4u) & 0x0Fu]);
                    out.push_back(kHex[c & 0x0Fu]);
                } else if (c == 0xEDu && s.size() - i >= 3) {
                    const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                    const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
                    if (b1 >= 0xA0u && b1 <= 0xBFu && b2 >= 0x80u && b2 <= 0xBFu) {
                        const uint32_t cp =
                            ((static_cast<uint32_t>(c & 0x0Fu)) << 12u)
                            | ((static_cast<uint32_t>(b1 & 0x3Fu)) << 6u)
                            | static_cast<uint32_t>(b2 & 0x3Fu);
                        out.append("\\u");
                        out.push_back(kHex[(cp >> 12u) & 0x0Fu]);
                        out.push_back(kHex[(cp >> 8u) & 0x0Fu]);
                        out.push_back(kHex[(cp >> 4u) & 0x0Fu]);
                        out.push_back(kHex[cp & 0x0Fu]);
                        i += 2;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

// Appends a Unicode scalar value (UTF-8) or an unpaired UTF-16 surrogate code
// unit U+D800..U+DFFF (WTF-8 3-byte sequence 0xED 0xA0..0xBF 0x80..0xBF).
void append_wtf8(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class Parser {
public:
    explicit Parser(std::string_view input) : input_(input) {}

    JsonParseResult parse() {
        skip_ws();
        JsonValue val;
        if (!parse_value(val, 0)) {
            return {false, {}, error_, pos_};
        }
        skip_ws();
        if (pos_ != input_.size()) {
            return {false, {}, "Unexpected trailing characters after JSON value", pos_};
        }
        return {true, std::move(val), {}, pos_};
    }

private:
    static constexpr int kMaxDepth = 256;

    void skip_ws() noexcept {
        while (pos_ < input_.size()) {
            const char c = input_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool fail(std::string msg) {
        if (error_.empty()) {
            error_ = std::move(msg);
        }
        return false;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            return fail("JSON nesting depth exceeded");
        }
        skip_ws();
        if (pos_ >= input_.size()) {
            return fail("Unexpected end of JSON input");
        }
        const char c = input_[pos_];
        if (c == '{') return parse_object(out, depth + 1);
        if (c == '[') return parse_array(out, depth + 1);
        if (c == '"') {
            std::string s;
            if (!parse_string(s)) return false;
            out = JsonValue(std::move(s));
            return true;
        }
        if (c == 't') return parse_literal("true", JsonValue(true), out);
        if (c == 'f') return parse_literal("false", JsonValue(false), out);
        if (c == 'n') return parse_literal("null", JsonValue(nullptr), out);
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out);
        return fail("Unexpected token in JSON");
    }

    bool parse_literal(std::string_view lit, JsonValue val, JsonValue& out) {
        if (input_.size() - pos_ < lit.size() || input_.substr(pos_, lit.size()) != lit) {
            return fail("Invalid JSON literal");
        }
        pos_ += lit.size();
        out = std::move(val);
        return true;
    }

    bool parse_hex4(uint32_t& out) {
        if (input_.size() - pos_ < 4) {
            return fail("Incomplete \\uXXXX escape");
        }
        uint32_t val = 0;
        for (size_t i = 0; i < 4; ++i) {
            const char ch = input_[pos_ + i];
            uint32_t d = 0;
            if (ch >= '0' && ch <= '9') d = static_cast<uint32_t>(ch - '0');
            else if (ch >= 'a' && ch <= 'f') d = static_cast<uint32_t>(10 + ch - 'a');
            else if (ch >= 'A' && ch <= 'F') d = static_cast<uint32_t>(10 + ch - 'A');
            else return fail("Invalid hex digit in \\uXXXX escape");
            val = (val << 4u) | d;
        }
        pos_ += 4;
        out = val;
        return true;
    }

    bool parse_string(std::string& out) {
        if (pos_ >= input_.size() || input_[pos_] != '"') {
            return fail("Expected '\"'");
        }
        ++pos_;
        out.clear();
        while (pos_ < input_.size()) {
            const unsigned char c = static_cast<unsigned char>(input_[pos_++]);
            if (c == '"') {
                return true;
            }
            if (c < 0x20u) {
                return fail("Unescaped control character in JSON string");
            }
            if (c >= 0x80u) {
                // Validate raw UTF-8 (RFC 3629): preserve ordinary UTF-8 bytes intact and
                // reject malformed byte sequences or raw unescaped UTF-8 surrogate bytes.
                if (c >= 0xC2u && c <= 0xDFu) {
                    if (pos_ >= input_.size()) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    if ((b1 & 0xC0u) != 0x80u) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(b1));
                    ++pos_;
                    continue;
                }
                if (c >= 0xE0u && c <= 0xEFu) {
                    if (input_.size() - pos_ < 2) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    const unsigned char b2 = static_cast<unsigned char>(input_[pos_ + 1]);
                    const bool b1_ok = (c == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                        : ((c == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                            : ((b1 & 0xC0u) == 0x80u));
                    if (!b1_ok || (b2 & 0xC0u) != 0x80u) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(b1));
                    out.push_back(static_cast<char>(b2));
                    pos_ += 2;
                    continue;
                }
                if (c >= 0xF0u && c <= 0xF4u) {
                    if (input_.size() - pos_ < 3) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    const unsigned char b1 = static_cast<unsigned char>(input_[pos_]);
                    const unsigned char b2 = static_cast<unsigned char>(input_[pos_ + 1]);
                    const unsigned char b3 = static_cast<unsigned char>(input_[pos_ + 2]);
                    const bool b1_ok = (c == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                        : ((c == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                            : ((b1 & 0xC0u) == 0x80u));
                    if (!b1_ok || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                        return fail("Invalid UTF-8 sequence in JSON string");
                    }
                    out.push_back(static_cast<char>(c));
                    out.push_back(static_cast<char>(b1));
                    out.push_back(static_cast<char>(b2));
                    out.push_back(static_cast<char>(b3));
                    pos_ += 3;
                    continue;
                }
                return fail("Invalid UTF-8 byte in JSON string");
            }
            if (c != '\\') {
                out.push_back(static_cast<char>(c));
                continue;
            }
            if (pos_ >= input_.size()) {
                return fail("Unterminated escape sequence in JSON string");
            }
            const char esc = input_[pos_++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!parse_hex4(u1)) return false;
                    // Handle surrogate pairs, unpaired high/low surrogates, mixed chains
                    // (e.g. "\uD800\uD83D\uDE00"), and non-\u subsequent escapes identically
                    // to ECMAScript JSON.parse + well-formed JSON.stringify.
                    while (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (input_.size() - pos_ >= 2 && input_[pos_] == '\\' && input_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t u2 = 0;
                            if (!parse_hex4(u2)) return false;
                            if (u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                                const uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                                append_wtf8(out, cp);
                                u1 = 0xFFFFFFFFu;
                                break;
                            }
                            append_wtf8(out, u1);
                            u1 = u2;
                        } else {
                            break;
                        }
                    }
                    if (u1 != 0xFFFFFFFFu) {
                        append_wtf8(out, u1);
                    }
                    break;
                }
                default:
                    return fail("Invalid escape character in JSON string");
            }
        }
        return fail("Unterminated JSON string");
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        if (input_[pos_] == '-') {
            ++pos_;
            if (pos_ >= input_.size()) return fail("Invalid number");
        }
        if (input_[pos_] == '0') {
            ++pos_;
        } else if (input_[pos_] >= '1' && input_[pos_] <= '9') {
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        } else {
            return fail("Invalid JSON number");
        }
        if (pos_ < input_.size() && input_[pos_] == '.') {
            ++pos_;
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return fail("Invalid fractional part in JSON number");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < input_.size() && (input_[pos_] == 'e' || input_[pos_] == 'E')) {
            ++pos_;
            if (pos_ < input_.size() && (input_[pos_] == '+' || input_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= input_.size() || input_[pos_] < '0' || input_[pos_] > '9') {
                return fail("Invalid exponent in JSON number");
            }
            while (pos_ < input_.size() && input_[pos_] >= '0' && input_[pos_] <= '9') {
                ++pos_;
            }
        }

        const char* first = input_.data() + start;
        const char* last = input_.data() + pos_;
        double value = 0.0;
        const auto res = std::from_chars(first, last, value);
        if (res.ec != std::errc{} || res.ptr != last) {
            // Fallback for extreme subnormal/overflow exponents
            std::string tmp(first, last);
            char* endp = nullptr;
            value = std::strtod(tmp.c_str(), &endp);
            if (!endp || endp != tmp.c_str() + tmp.size()) {
                return fail("Unable to parse JSON number");
            }
        }
        out = JsonValue(value);
        return true;
    }

    bool parse_array(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            return fail("JSON nesting depth exceeded");
        }
        ++pos_; // '['
        JsonValue::Array arr;
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == ']') {
            ++pos_;
            out = JsonValue(std::move(arr));
            return true;
        }
        for (;;) {
            JsonValue elem;
            if (!parse_value(elem, depth)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= input_.size()) return fail("Unterminated JSON array");
            if (input_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (input_[pos_] == ']') {
                ++pos_;
                out = JsonValue(std::move(arr));
                return true;
            }
            return fail("Expected ',' or ']' in JSON array");
        }
    }

    bool parse_object(JsonValue& out, int depth) {
        if (depth > kMaxDepth) {
            return fail("JSON nesting depth exceeded");
        }
        ++pos_; // '{'
        JsonValue obj = JsonValue::make_object();
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == '}') {
            ++pos_;
            out = std::move(obj);
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key)) return false;
            skip_ws();
            if (pos_ >= input_.size() || input_[pos_] != ':') {
                return fail("Expected ':' after JSON object key");
            }
            ++pos_;
            JsonValue val;
            if (!parse_value(val, depth)) return false;
            obj.set(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= input_.size()) return fail("Unterminated JSON object");
            if (input_[pos_] == ',') {
                ++pos_;
                continue;
            }
            if (input_[pos_] == '}') {
                ++pos_;
                out = std::move(obj);
                return true;
            }
            return fail("Expected ',' or '}' in JSON object");
        }
    }

    std::string_view input_;
    size_t pos_ = 0;
    std::string error_;
};

} // namespace

JsonValue::JsonValue() noexcept = default;
JsonValue::~JsonValue() = default;
JsonValue::JsonValue(const JsonValue&) = default;
JsonValue::JsonValue(JsonValue&&) noexcept = default;
JsonValue& JsonValue::operator=(const JsonValue&) = default;
JsonValue& JsonValue::operator=(JsonValue&&) noexcept = default;

JsonValue::JsonValue(Array arr) noexcept
    : storage_(std::in_place_type<Array>, std::move(arr)) {}

JsonValue::JsonValue(Object obj) noexcept
    : storage_(std::in_place_type<Object>, std::move(obj)) {}

JsonValue JsonValue::make_array() {
    return JsonValue(Array{});
}

JsonValue JsonValue::make_object() {
    return JsonValue(Object{});
}

int64_t JsonValue::as_int64(int64_t fallback) const noexcept {
    const double* n = std::get_if<double>(&storage_);
    if (!n || !std::isfinite(*n)) {
        return fallback;
    }
    constexpr double kMinInt64 = -0x1p63;          // -2^63 (exact in IEEE-754 double)
    constexpr double kMaxInt64Exclusive = 0x1p63;  //  2^63 (exact; INT64_MAX rounds up to 2^63)
    if (*n < kMinInt64 || *n >= kMaxInt64Exclusive) {
        return fallback;
    }
    return static_cast<int64_t>(*n);
}

const std::string& JsonValue::as_string() const noexcept {
    if (const auto* s = std::get_if<std::string>(&storage_)) {
        return *s;
    }
    static const std::string kEmpty;
    return kEmpty;
}

const JsonValue::Array& JsonValue::as_array() const noexcept {
    if (const auto* a = std::get_if<Array>(&storage_)) {
        return *a;
    }
    static const Array kEmpty;
    return kEmpty;
}

const JsonValue::Object& JsonValue::as_object() const noexcept {
    if (const auto* o = std::get_if<Object>(&storage_)) {
        return *o;
    }
    static const Object kEmpty;
    return kEmpty;
}

JsonValue::Array& JsonValue::as_array() {
    return std::get<Array>(storage_);
}

JsonValue::Object& JsonValue::as_object() {
    return std::get<Object>(storage_);
}

std::string format_js_number(double value) {
    if (!std::isfinite(value)) {
        return "null";
    }
    if (value == 0.0) {
        return "0";
    }

    std::string result;
    double abs_val = value;
    if (abs_val < 0.0) {
        result.push_back('-');
        abs_val = -abs_val;
    }

    char buf[64]{};
    const auto conv = std::to_chars(buf, buf + sizeof(buf), abs_val, std::chars_format::scientific);
    if (conv.ec != std::errc{}) {
        const int n = std::snprintf(buf, sizeof(buf), "%.17g", abs_val);
        if (n > 0) {
            result.append(buf, static_cast<size_t>(n));
        }
        return result;
    }

    const std::string_view sci(buf, static_cast<size_t>(conv.ptr - buf));
    const size_t e_pos = sci.find_first_of("eE");
    if (e_pos == std::string_view::npos) {
        result.append(sci);
        return result;
    }

    std::string digits;
    digits.reserve(e_pos);
    for (size_t i = 0; i < e_pos; ++i) {
        if (sci[i] != '.') {
            digits.push_back(sci[i]);
        }
    }
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }

    int exp_val = 0;
    const auto exp_conv = std::from_chars(sci.data() + e_pos + 1, sci.data() + sci.size(), exp_val);
    if (exp_conv.ec != std::errc{}) {
        // Handle optional '+' prefix which std::from_chars rejects on integers!
        const char* p = sci.data() + e_pos + 1;
        if (p < sci.data() + sci.size() && *p == '+') {
            ++p;
        }
        std::from_chars(p, sci.data() + sci.size(), exp_val);
    }

    const int k = static_cast<int>(digits.size());
    const int n = exp_val + 1;

    if (k <= n && n <= 21) {
        result.append(digits);
        result.append(static_cast<size_t>(n - k), '0');
    } else if (0 < n && n <= 21) {
        result.append(digits.data(), static_cast<size_t>(n));
        result.push_back('.');
        result.append(digits.data() + n, static_cast<size_t>(k - n));
    } else if (-6 < n && n <= 0) {
        result.append("0.");
        result.append(static_cast<size_t>(-n), '0');
        result.append(digits);
    } else {
        result.push_back(digits[0]);
        if (k > 1) {
            result.push_back('.');
            result.append(digits.data() + 1, static_cast<size_t>(k - 1));
        }
        result.push_back('e');
        result.push_back(exp_val >= 0 ? '+' : '-');
        result.append(std::to_string(std::abs(exp_val)));
    }

    return result;
}

namespace {

// A positive finite double's exact decimal value: 0.<digits> x 10^point, digits without leading or trailing zeros
// (empty for zero). A double has at most 1074 binary fraction digits, so 1074 decimals are exact.
struct ExactDecimal {
    std::string digits;
    int point = 0;
};

ExactDecimal exact_decimal(double positive) {
    char buf[1400];
    const auto conv = std::to_chars(buf, buf + sizeof(buf), positive, std::chars_format::fixed, 1074);
    const std::string_view text(buf, conv.ec == std::errc{} ? static_cast<size_t>(conv.ptr - buf) : 0u);
    ExactDecimal out;
    const size_t dot = text.find('.');
    out.digits.assign(text.substr(0, dot));
    out.point = static_cast<int>(out.digits.size());
    if (dot != std::string_view::npos) out.digits.append(text.substr(dot + 1));
    size_t lead = 0;
    while (lead < out.digits.size() && out.digits[lead] == '0') ++lead;
    out.digits.erase(0, lead);
    out.point -= static_cast<int>(lead);
    while (!out.digits.empty() && out.digits.back() == '0') out.digits.pop_back();
    return out;
}

// The first `keep` digits, rounded on the exact value with a tie going up (ECMAScript's "the larger n"); one digit
// longer when the rounding carries. Empty when `keep` < 1 and the value rounds to zero.
std::string round_exact(const ExactDecimal& value, int keep) {
    if (keep < 0) return {};
    std::string out = value.digits.substr(0, static_cast<size_t>(keep));
    out.resize(static_cast<size_t>(keep), '0');
    if (static_cast<size_t>(keep) < value.digits.size() && value.digits[static_cast<size_t>(keep)] >= '5') {
        size_t i = out.size();
        while (i > 0 && out[i - 1] == '9') out[--i] = '0';
        if (i == 0) out.insert(out.begin(), '1');
        else ++out[i - 1];
    }
    return out;
}

std::string exponent_suffix(int exponent) {
    return std::string(exponent >= 0 ? "e+" : "e-") + std::to_string(std::abs(exponent));
}

// The significant digits and exponent of toPrecision / toExponential with `precision` digits.
std::pair<std::string, int> significant_digits(double positive, int precision) {
    const ExactDecimal exact = exact_decimal(positive);
    std::string digits = round_exact(exact, precision);
    int exponent = exact.point - 1;
    if (static_cast<int>(digits.size()) > precision) {
        digits.pop_back();
        ++exponent;
    }
    return {std::move(digits), exponent};
}

} // namespace

std::string format_js_fixed(double value, int digits) {
    if (!std::isfinite(value) || std::fabs(value) >= 1e21) return format_js_number(value);
    const std::string sign = value < 0.0 ? "-" : "";
    const ExactDecimal exact = exact_decimal(std::fabs(value));
    std::string n = round_exact(exact, exact.point + digits);
    if (n.empty()) n = "0";
    if (digits == 0) return sign + n;
    if (static_cast<int>(n.size()) <= digits) n.insert(0, static_cast<size_t>(digits + 1) - n.size(), '0');
    n.insert(n.size() - static_cast<size_t>(digits), 1, '.');
    return sign + n;
}

std::string format_js_precision(double value, int precision) {
    if (!std::isfinite(value)) return format_js_number(value);
    if (value == 0.0) return precision > 1 ? "0." + std::string(static_cast<size_t>(precision - 1), '0') : "0";
    const std::string sign = value < 0.0 ? "-" : "";
    const auto [digits, exponent] = significant_digits(std::fabs(value), precision);
    if (exponent < -6 || exponent >= precision) {
        return sign + digits.substr(0, 1) + (precision > 1 ? "." + digits.substr(1) : "") + exponent_suffix(exponent);
    }
    if (exponent == precision - 1) return sign + digits;
    if (exponent >= 0) {
        return sign + digits.substr(0, static_cast<size_t>(exponent + 1)) + "." + digits.substr(static_cast<size_t>(exponent + 1));
    }
    return sign + "0." + std::string(static_cast<size_t>(-(exponent + 1)), '0') + digits;
}

std::string format_js_exponential(double value, int digits) {
    if (!std::isfinite(value)) return format_js_number(value);
    if (value == 0.0) return (digits > 0 ? "0." + std::string(static_cast<size_t>(digits), '0') : "0") + "e+0";
    const std::string sign = value < 0.0 ? "-" : "";
    const auto [significant, exponent] = significant_digits(std::fabs(value), digits + 1);
    return sign + significant.substr(0, 1) + (digits > 0 ? "." + significant.substr(1) : "") + exponent_suffix(exponent);
}

const JsonValue* JsonValue::find(std::string_view key) const noexcept {
    const auto* obj = std::get_if<Object>(&storage_);
    if (!obj) return nullptr;
    for (const auto& [k, v] : *obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

JsonValue* JsonValue::find(std::string_view key) noexcept {
    auto* obj = std::get_if<Object>(&storage_);
    if (!obj) return nullptr;
    for (auto& [k, v] : *obj) {
        if (k == key) return &v;
    }
    return nullptr;
}

JsonValue& JsonValue::set(std::string key, JsonValue value) {
    auto* obj = std::get_if<Object>(&storage_);
    if (!obj) {
        obj = &storage_.emplace<Object>();
    }
    for (auto& [k, v] : *obj) {
        if (k == key) {
            v = std::move(value);
            return v;
        }
    }
    obj->emplace_back(std::move(key), std::move(value));
    return obj->back().second;
}

bool JsonValue::erase(std::string_view key) {
    auto* obj = std::get_if<Object>(&storage_);
    if (!obj) return false;
    for (auto it = obj->begin(); it != obj->end(); ++it) {
        if (it->first == key) {
            obj->erase(it);
            return true;
        }
    }
    return false;
}

void JsonValue::append_js_to(std::string& out) const {
    switch (kind()) {
        case Kind::Null:
            out.append("null");
            return;
        case Kind::Bool:
            out.append(std::get<bool>(storage_) ? "true" : "false");
            return;
        case Kind::Number:
            out.append(format_js_number(std::get<double>(storage_)));
            return;
        case Kind::String:
            append_escaped_js_string(out, std::get<std::string>(storage_));
            return;
        case Kind::Array: {
            const auto& arr = std::get<Array>(storage_);
            out.push_back('[');
            for (size_t i = 0; i < arr.size(); ++i) {
                if (i > 0) out.push_back(',');
                arr[i].append_js_to(out);
            }
            out.push_back(']');
            return;
        }
        case Kind::Object: {
            const auto& obj = std::get<Object>(storage_);
            out.push_back('{');
            // Exact V8/ECMAScript OwnPropertyKeys ordering:
            // 1. Canonical array-index keys (0..2^32-2) in ascending numeric order
            // 2. Remaining string keys in original insertion order
            struct IndexEntry {
                uint32_t idx;
                size_t pos;
            };
            std::vector<IndexEntry> index_entries;
            std::vector<size_t> string_entries;
            string_entries.reserve(obj.size());

            for (size_t i = 0; i < obj.size(); ++i) {
                uint32_t idx = 0;
                if (parse_array_index(obj[i].first, idx)) {
                    index_entries.push_back({idx, i});
                } else {
                    string_entries.push_back(i);
                }
            }
            std::sort(
                index_entries.begin(),
                index_entries.end(),
                [](const IndexEntry& a, const IndexEntry& b) { return a.idx < b.idx; }
            );

            bool first = true;
            for (const auto& entry : index_entries) {
                if (!first) out.push_back(',');
                first = false;
                append_escaped_js_string(out, obj[entry.pos].first);
                out.push_back(':');
                obj[entry.pos].second.append_js_to(out);
            }
            for (size_t pos : string_entries) {
                if (!first) out.push_back(',');
                first = false;
                append_escaped_js_string(out, obj[pos].first);
                out.push_back(':');
                obj[pos].second.append_js_to(out);
            }
            out.push_back('}');
            return;
        }
    }
}

std::string JsonValue::stringify_js() const {
    std::string out;
    out.reserve(256);
    append_js_to(out);
    return out;
}

bool JsonValue::operator==(const JsonValue& rhs) const noexcept {
    if (kind() != rhs.kind()) return false;
    switch (kind()) {
        case Kind::Null: return true;
        case Kind::Bool: return as_bool() == rhs.as_bool();
        case Kind::Number: return as_number() == rhs.as_number();
        case Kind::String: return as_string() == rhs.as_string();
        case Kind::Array: return as_array() == rhs.as_array();
        case Kind::Object: {
            const auto& lhs_obj = as_object();
            const auto& rhs_obj = rhs.as_object();
            if (lhs_obj.size() != rhs_obj.size()) return false;
            for (const auto& [k, v] : lhs_obj) {
                const JsonValue* rv = rhs.find(k);
                if (!rv || *rv != v) return false;
            }
            return true;
        }
    }
    return false;
}

JsonParseResult parse_json(std::string_view text) {
    Parser parser(text);
    return parser.parse();
}

} // namespace cn::app
