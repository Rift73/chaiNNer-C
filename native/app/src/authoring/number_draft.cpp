#include "authoring/number_draft.hpp"

#include "authoring/input_values.hpp"
#include "core/migrations.hpp"
#include "core/schema_catalog.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>

namespace cn::app {
namespace {

constexpr size_t kDraftLimit = 256u;
constexpr int kMaxFixedPrecision = 100;

bool ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }
bool identifier_start(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

std::string_view identifier(std::string_view text) noexcept {
    size_t size = 0;
    if (!text.empty() && identifier_start(text.front())) {
        size = 1;
        while (size < text.size() && (identifier_start(text[size]) || ascii_digit(text[size]))) ++size;
    }
    return text.substr(0, size);
}

bool starts_symbol(std::string_view text) noexcept {
    const auto word = identifier(text);
    return !word.empty() && word != "mod" && word != "to" && word != "in"
        && word != "and" && word != "or" && word != "xor" && word != "not";
}

bool starts_number(std::string_view text) noexcept {
    return !text.empty() && (ascii_digit(text.front()) || (text.starts_with('.') && text.size() > 1u && ascii_digit(text[1])));
}

void skip_space(std::string_view& text) noexcept {
    while (!text.empty()) {
        if (text.front() == ' ' || (text.front() >= '\t' && text.front() <= '\r')) {
            text.remove_prefix(1);
        } else if (text.starts_with("\xC2\xA0")) {
            text.remove_prefix(2);
        } else if (text.starts_with("\xEF\xBB\xBF")) {
            text.remove_prefix(3);
        } else {
            break;
        }
    }
}

// from_chars deliberately accepts NaN/inf and rejects a leading plus. JS parseFloat
// accepts a sign and "Infinity" but otherwise requires a decimal mantissa.
std::optional<double> read_decimal(std::string_view& text) noexcept {
    if (text.empty()) return std::nullopt;
    const bool negative = text.front() == '-';
    const auto tail = negative || text.front() == '+' ? text.substr(1) : text;
    if (tail.starts_with("Infinity")) {
        text.remove_prefix(text.size() - tail.size() + 8u);
        const double infinite = std::numeric_limits<double>::infinity();
        return negative ? -infinite : infinite;
    }
    if (tail.empty() || (!ascii_digit(tail.front()) && tail.front() != '.')) return std::nullopt;
    double result = 0;
    const auto parsed = std::from_chars(tail.data(), tail.data() + tail.size(), result);
    const size_t count = static_cast<size_t>(parsed.ptr - tail.data());
    if (parsed.ec == std::errc::result_out_of_range && count <= kDraftLimit) {
        // Within the draft limit a mantissa alone cannot overflow or underflow a double.
        const size_t exponent = tail.substr(0, count).find_first_of("eE");
        if (exponent == std::string_view::npos) return std::nullopt;
        result = tail[exponent + 1u] == '-' ? 0.0 : std::numeric_limits<double>::infinity();
    } else if (parsed.ec != std::errc{}) {
        return std::nullopt;
    }
    text.remove_prefix(text.size() - tail.size() + count);
    return negative ? -result : result;
}

std::string_view sanitize_draft(std::string_view draft, std::array<char, kDraftLimit>& buffer) noexcept {
    if (draft.size() > kDraftLimit || std::ranges::all_of(draft, [](unsigned char c) { return is_number_draft_character(c); })) {
        return draft;
    }
    size_t size = 0;
    while (!draft.empty()) {
        // The stock Unicode case-insensitive word class also accepts long s and Kelvin sign.
        const size_t kept = draft.starts_with("\xC5\xBF") ? 2u : draft.starts_with("\xE2\x84\xAA") ? 3u
            : is_number_draft_character(static_cast<unsigned char>(draft.front())) ? 1u : 0u;
        std::copy_n(draft.data(), kept, buffer.data() + size);
        size += kept;
        draft.remove_prefix(std::max(kept, size_t{1}));
    }
    return {buffer.data(), size};
}

double round_js_integer(double value) noexcept {
    // Adding 0.5 before rounding would move the double just below 0.5 to 1.
    const double whole = std::floor(value);
    return value - whole >= 0.5 ? whole + 1.0 : whole;
}

std::to_chars_result write_fixed(char* first, char* last, double value, int precision) noexcept {
    const auto text = std::to_chars(first, last, value, std::chars_format::fixed, precision);
    if (text.ec != std::errc{}) return text;

    // Twice the scaled decimal magnitude is twice_units * 5^precision. Since
    // 5^precision is 1 modulo 4, remainder 1 identifies a tie where to_chars picked
    // the lower even magnitude. toFixed picks the higher, with no carry needed.
    const double twice_units = std::ldexp(std::abs(value), precision + 1);
    if (std::fmod(twice_units, 4.0) == 1.0) {
        ++text.ptr[-1];
    }
    return text;
}

double round_fixed(double value, int precision) noexcept {
    if (std::abs(value) >= 1e21) return value;
    char buffer[kMaxFixedPrecision + 24];
    const auto text = write_fixed(buffer, buffer + sizeof(buffer), value, precision);
    double rounded = value;
    if (text.ec == std::errc{}) std::from_chars(buffer, text.ptr, rounded, std::chars_format::fixed);
    return rounded;
}

std::string format_fixed(double value, int precision) {
    if (std::abs(value) >= 1e21) return format_js_number(value);
    char buffer[kMaxFixedPrecision + 24];
    const auto text = write_fixed(buffer, buffer + sizeof(buffer), value, precision);
    if (text.ec != std::errc{}) return format_js_number(value);
    return {buffer, text.ptr};
}

double counter_number(std::string_view draft) {
    // Chakra's spinbutton counter strips punctuation from its parseFloat input.
    std::string numeric;
    for (const char ch : draft) {
        if (ascii_digit(ch) || identifier_start(ch) || ch == '.' || ch == '-') numeric.push_back(ch);
    }
    std::string_view text(numeric);
    return read_decimal(text).value_or(std::numeric_limits<double>::quiet_NaN());
}

int counter_decimal_places(double value) noexcept {
    if (!std::isfinite(value)) return 0;
    double factor = 1.0;
    for (int places = 0; places < kMaxFixedPrecision; ++places) {
        if (round_js_integer(value * factor) / factor == value) return places;
        factor *= 10.0;
    }
    return kMaxFixedPrecision;
}

std::string format_counter_value(double value, double previous, double step) {
    if (std::isinf(value)) return value < 0.0 ? "-Infinity" : "Infinity";
    if (std::isnan(value)) value = 0.0;
    const int precision = std::max(counter_decimal_places(previous), counter_decimal_places(step));
    const double scale = std::pow(10.0, precision);
    return format_fixed(round_js_integer(value * scale) / scale, precision);
}

unsigned hex_digit(char c) noexcept {
    if (ascii_digit(c)) return static_cast<unsigned>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<unsigned>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<unsigned>(c - 'A' + 10);
    return 16u;
}

std::optional<double> read_radix_integer(std::string_view& text, unsigned base) noexcept {
    text.remove_prefix(2);
    const size_t start = text.size();
    double number = 0.0;
    while (!text.empty()) {
        const unsigned digit = hex_digit(text.front());
        if (digit >= base) break;
        number = number * base + digit;
        text.remove_prefix(1);
    }
    return text.size() < start ? std::optional<double>(number) : std::nullopt;
}

std::optional<double> read_expression_number(std::string_view& text) noexcept {
    const unsigned base = text.starts_with("0x") ? 16u : text.starts_with("0o") ? 8u : text.starts_with("0b") ? 2u : 0u;
    if (base == 0u) {
        auto value = read_decimal(text);
        if (text.starts_with('e') || text.starts_with('E')) {
            const auto exponent = text.substr(1);
            if (exponent.starts_with('.') || ((exponent.starts_with('+') || exponent.starts_with('-'))
                && (exponent.size() < 2u || !ascii_digit(exponent[1])))) return std::nullopt;
        }
        return value;
    }
    auto value = read_radix_integer(text, base);
    if (!value || (!text.empty() && hex_digit(text.front()) < 16u)) return std::nullopt;
    if (text.starts_with('.')) {
        text.remove_prefix(1);
        double place = 1.0 / base;
        while (!text.empty() && hex_digit(text.front()) < 16u) {
            const unsigned digit = hex_digit(text.front());
            if (digit >= base) return std::nullopt;
            *value += digit * place;
            place /= base;
            text.remove_prefix(1);
        }
    }
    return value;
}

class Calculator {
public:
    explicit Calculator(std::string_view expression) : rest_(expression) {}
    std::optional<double> evaluate() noexcept {
        auto value = expression(0);
        skip_space(rest_);
        return rest_.empty() ? value : std::nullopt;
    }

private:
    enum class Form { Operation, Number, SignedNumber, Atom, Percentage };
    struct Factor {
        double value;
        Form form = Form::Operation;
    };

    char peek() noexcept {
        skip_space(rest_);
        return rest_.empty() ? '\0' : rest_.front();
    }

    bool take(char c) noexcept {
        if (peek() != c) return false;
        rest_.remove_prefix(1);
        return true;
    }

    std::optional<double> expression(unsigned depth) noexcept {
        auto lhs = product(depth);
        while (lhs) {
            const char op = peek();
            if (op != '+' && op != '-') break;
            rest_.remove_prefix(1);
            const auto rhs = product(depth);
            if (!rhs) return std::nullopt;
            // Only a percentage at the root of the right operand is relative to the left value.
            const double amount = rhs->form == Form::Percentage ? lhs->value * rhs->value : rhs->value;
            lhs = Factor{op == '+' ? lhs->value + amount : lhs->value - amount};
        }
        return lhs ? std::optional<double>{lhs->value} : std::nullopt;
    }

    std::optional<Factor> product(unsigned depth) noexcept {
        auto lhs = implicit_product(depth);
        while (lhs) {
            const char op = peek();
            if (op != '*' && op != '/') break;
            rest_.remove_prefix(1);
            const auto rhs = implicit_product(depth);
            if (!rhs) return std::nullopt;
            lhs = Factor{op == '*' ? lhs->value * rhs->value : lhs->value / rhs->value};
        }
        return lhs;
    }

    std::optional<Factor> implicit_product(unsigned depth) noexcept {
        auto lhs = implicit_factor(depth);
        while (lhs) {
            const char next = peek();
            if (next != '(' && !starts_symbol(rest_) && !(lhs->form == Form::Atom && starts_number(rest_))) break;
            const auto rhs = implicit_factor(depth);
            if (!rhs) return std::nullopt;
            // The next implicit term depends on the last factor's syntax, not the product's value.
            lhs = Factor{lhs->value * rhs->value, rhs->form == Form::Atom ? Form::Atom : Form::Operation};
        }
        return lhs;
    }

    std::optional<Factor> implicit_factor(unsigned depth) noexcept {
        auto lhs = percentage(depth);
        if (!lhs || (lhs->form != Form::Number && lhs->form != Form::SignedNumber) || peek() != '/') return lhs;
        // mathjs binds literal "number / number" first when followed by a symbol or parenthesis.
        auto after = rest_.substr(1);
        skip_space(after);
        if (!starts_number(after)) return lhs;
        const auto denominator = read_expression_number(after);
        skip_space(after);
        if (!denominator || (!after.starts_with('(') && !starts_symbol(after))) return lhs;
        rest_ = after;
        return Factor{lhs->value / *denominator};
    }

    std::optional<Factor> percentage(unsigned depth) noexcept {
        auto lhs = unary(depth);
        while (lhs) {
            const bool percent = take('%');
            if (!percent && identifier(rest_) != "mod") break;
            if (!percent) rest_.remove_prefix(3);
            const char next = peek();
            if (percent && next != '(' && !starts_number(rest_) && !starts_symbol(rest_)) {
                lhs = Factor{lhs->value / 100.0, Form::Percentage};
            } else {
                const auto rhs = unary(depth);
                if (!rhs) return std::nullopt;
                const double y = rhs->value;
                lhs = Factor{y == 0.0 ? lhs->value : lhs->value - std::floor(lhs->value / y) * y};
            }
        }
        return lhs;
    }

    std::optional<Factor> unary(unsigned depth) noexcept {
        if (depth > 32u) return std::nullopt;
        const char op = peek();
        if (op == '+' || op == '-') {
            rest_.remove_prefix(1);
            auto rhs = unary(depth + 1u);
            if (!rhs) return std::nullopt;
            return Factor{op == '-' ? -rhs->value : rhs->value,
                rhs->form == Form::Number ? Form::SignedNumber : Form::Operation};
        }
        auto lhs = atom(depth);
        if (!lhs) return std::nullopt;
        const bool double_star = peek() == '*' && rest_.starts_with("**");
        if (double_star || peek() == '^') {
            rest_.remove_prefix(double_star ? 2u : 1u);
            const auto rhs = unary(depth + 1u);
            if (!rhs) return std::nullopt;
            lhs = Factor{std::pow(lhs->value, rhs->value)};
        }
        return lhs;
    }

    std::optional<Factor> atom(unsigned depth) noexcept {
        std::optional<double> value;
        Form form = Form::Atom;
        if (take('(')) {
            value = expression(depth + 1u);
            if (!take(')')) return std::nullopt;
        } else if (const auto name = identifier(rest_); !name.empty()) {
            rest_.remove_prefix(name.size());
            value = named_value(name, depth + 1u);
            if (name == "Infinity" || name == "NaN") form = Form::Number;
        } else if (starts_number(rest_)) {
            value = read_expression_number(rest_);
            form = Form::Number;
        }
        while (value && take('!')) {
            if (*value < 0 || !std::isfinite(*value)) return std::nullopt;
            *value = std::tgamma(*value + 1.0);
            form = Form::Atom;
        }
        return value ? std::optional<Factor>{{*value, form}} : std::nullopt;
    }

    std::optional<double> named_value(std::string_view name, unsigned depth) noexcept {
        if (name == "pi" || name == "PI") return std::numbers::pi;
        if (name == "e" || name == "E") return std::numbers::e;
        if (name == "Infinity") return std::numeric_limits<double>::infinity();
        if (name == "NaN") return std::numeric_limits<double>::quiet_NaN();
        if (!take('(')) return std::nullopt;
        const auto first = expression(depth);
        if (!first) return std::nullopt;
        const double x = *first;
        if (!take(')')) return std::nullopt;
        if (name == "min" || name == "max") return x;
        if (name == "abs") return std::abs(x);
        if (name == "sqrt") return x < 0 ? 0.0 : std::sqrt(x); // mathjs uses the complex result's real part
        if (name == "cbrt") return std::cbrt(x);
        if (name == "sin") return std::sin(x);
        if (name == "cos") return std::cos(x);
        if (name == "tan") return std::tan(x);
        if (name == "exp") return std::exp(x);
        if (name == "log") return std::log(x);
        if (name == "log10") return std::log10(x);
        if (name == "ceil") return std::ceil(x);
        if (name == "floor") return std::floor(x);
        if (name == "round") return std::floor(x + 0.5);
        return std::nullopt;
    }

    std::string_view rest_;
};

std::optional<double> parse_numeric_text(std::string_view draft) noexcept {
    auto remainder = draft;
    auto value = read_decimal(remainder);
    skip_space(remainder);
    if (draft.size() <= kDraftLimit && (!value || !remainder.empty())) {
        if (auto expression = Calculator(draft).evaluate()) value = expression;
    }
    return value;
}

} // namespace

bool is_number_draft_character(char32_t character) noexcept {
    if (character > 127u) return character == U'\u017f' || character == U'\u212a';
    const auto c = static_cast<char>(character);
    return ascii_digit(c) || identifier_start(c) || std::string_view(".+-*()^!%&|~ /").find(c) != std::string_view::npos;
}

bool is_blank_number_draft(std::string_view draft) noexcept {
    std::array<char, kDraftLimit> sanitized;
    draft = sanitize_draft(draft, sanitized);
    skip_space(draft);
    return draft.empty();
}

std::optional<double> parse_number_prefix(std::string_view draft) noexcept {
    skip_space(draft);
    return read_decimal(draft);
}

NumberDraftRules number_draft_rules(const InputSchema& input) noexcept {
    constexpr double infinity = std::numeric_limits<double>::infinity();
    return {input.min_value.value_or(-infinity), input.max_value.value_or(infinity),
            input.default_value.as_number(), input.controls_step, std::clamp(input.precision, 0, kMaxFixedPrecision),
            input.hide_trailing_zeros, input.optional && input.kind == "number"};
}

std::optional<double> normalize_number_draft(const NumberDraftRules& rules, double value) noexcept {
    if (rules.precision == 0) value = round_js_integer(value);
    if (value < rules.min) value = rules.min;
    else if (value > rules.max) value = rules.max;
    if (!std::isfinite(value)) return std::nullopt;
    return round_fixed(value, rules.precision);
}

NumberDraftValue read_number_draft(const NumberDraftRules& rules, std::string_view draft) noexcept {
    std::array<char, kDraftLimit> sanitized;
    draft = sanitize_draft(draft, sanitized);
    skip_space(draft);
    if (draft.empty() && rules.allow_clear) return {NumberDraftValue::Kind::Clear, 0.0};
    const auto parsed = draft.empty() ? std::optional{rules.default_value} : parse_numeric_text(draft);
    if (parsed) {
        if (const auto value = normalize_number_draft(rules, *parsed)) {
            return {NumberDraftValue::Kind::Number, *value};
        }
    }
    return {};
}

std::string format_number_draft(const NumberDraftRules& rules, double value) {
    if (!std::isfinite(value)) return {};
    if (value == 0.0) value = 0.0;
    return rules.hide_trailing_zeros ? format_js_number(value) : format_fixed(value, rules.precision);
}

std::string step_number_draft(const NumberDraftRules& rules, std::string_view draft, double steps) {
    const double current = counter_number(draft);
    const double delta = steps * rules.controls_step;
    const double next = std::min(std::max(draft.empty() ? delta : current + delta, rules.min), rules.max);
    return format_counter_value(next, current, rules.controls_step);
}

std::optional<std::string> cast_invalid_number_on_blur(const NumberDraftRules& rules, std::string_view draft) {
    // Chakra skips empty text. Its leading e/E case resets only the uncontrolled state.
    if (draft.empty() || draft.starts_with('e') || draft.starts_with('E')) return std::nullopt;
    const double current = counter_number(draft);
    if (std::isnan(current)) {
        return std::isfinite(rules.min) ? std::optional{format_js_number(rules.min)} : std::nullopt;
    }
    const double next = std::min(std::max(current, rules.min), rules.max);
    return format_counter_value(next, current, rules.controls_step);
}

std::optional<double> parse_number_draft(const InputSchema& input, std::string_view draft) noexcept {
    std::array<char, kDraftLimit> sanitized;
    draft = sanitize_draft(draft, sanitized);
    skip_space(draft);
    const auto value = parse_numeric_text(draft);
    return value ? normalize_number_draft(number_draft_rules(input), *value) : std::nullopt;
}

std::optional<double> parse_pasted_number(const InputSchema& input, std::string_view text) noexcept {
    text = trim_ecmascript_whitespace(text);
    if (text.empty()) return std::nullopt;
    const double value = ecmascript_string_to_number(text);
    if (!std::isfinite(value)
        || (input.min_value && value < *input.min_value) || (input.max_value && value > *input.max_value)) {
        return std::nullopt;
    }
    const int precision = std::clamp(input.precision, 0, kMaxFixedPrecision);
    return clamp_number_for_input(input, round_fixed(precision == 0 ? round_js_integer(value) : value, precision));
}

} // namespace cn::app
