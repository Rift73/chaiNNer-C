#include "builtin.hpp"

#include "core/json.hpp"
#include "core/migrations.hpp"
#include "evaluate.hpp"

#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

namespace cn::app::navi {
namespace {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

template<class F>
Type unary(const Type& value, F primitive) {
    return distribute(std::span(&value, 1), [&](auto args) { return primitive(args[0]); });
}

template<class F>
Type binary(const Type& left, const Type& right, F primitive) {
    const std::array args{left, right};
    return distribute(args, [&](auto values) { return primitive(values[0], values[1]); });
}

bool is_integer(double n) {
    return std::isfinite(n) && std::trunc(n) == n;
}

bool has_number(const Type& value, double n) {
    if (value.kind() != Kind::Union) return contains_number(value, n);
    return std::ranges::any_of(value->items, [&](const Type& item) { return contains_number(item, n); });
}

bool small_int_interval(const Type& value, double width = 10) {
    return value.kind() == Kind::IntInterval && value->range.max - value->range.min <= width;
}

template<class F>
Type map_integers(double min, double max, double step, F transform) {
    std::vector<Type> result;
    for (double n = min; n <= max;) {
        result.push_back(transform(n));
        if (n == max) break;
        const double next = n + step;
        n = next > n ? next : std::nextafter(n, inf);
    }
    return unite(std::move(result));
}

template<class F>
Type map_small_int_interval(const Type& value, F transform) {
    return map_integers(value->range.min, value->range.max, 1, transform);
}

double rounded_significand(double value, int precision) {
    std::array<char, 32> buffer;
    const auto printed = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                       std::chars_format::scientific, precision);
    double rounded = value;
    if (printed.ec == std::errc{}) {
        std::from_chars(buffer.data(), printed.ptr, rounded, std::chars_format::scientific);
    }
    return rounded;
}

double fix_rounding_error(double value) {
    if (!std::isfinite(value)) return value;

    std::array<char, 32> buffer;
    const auto printed = std::to_chars(buffer.data(), buffer.data() + buffer.size(), value,
                                       std::chars_format::scientific, 15);
    if (printed.ec == std::errc{}) {
        const std::string_view scientific(buffer.data(), static_cast<size_t>(printed.ptr - buffer.data()));
        const auto tail = scientific.substr(scientific.find('e') - 8, 8);
        if (tail.starts_with("000000") && tail[6] <= '3') {
            // The exponential form rounds to 13 significant digits in this case.
            return rounded_significand(value, 12);
        }
    }

    if (is_integer(value)) return value;
    const auto text = JsonValue(value).stringify_js();
    if (text.size() >= 8) {
        const std::string_view tail(text.data() + text.size() - 8, 8);
        const bool close_to_integer = (tail.starts_with("999999") && tail[6] >= '6') ||
                                      (tail.starts_with("000000") && tail[6] <= '3');
        if (close_to_integer && tail.back() >= '0' && tail.back() <= '9') {
            return rounded_significand(value, 11);
        }
    }
    return value;
}

double round_js(double value) {
    if (!std::isfinite(value) || value == 0) return value;
    const double floor = std::floor(value);
    const double rounded = value - floor < 0.5 ? floor : floor + 1;
    return rounded == 0 ? std::copysign(0.0, value) : rounded;
}

struct Point {
    double value;
    bool open;
};

Type combine_points(std::span<const Point> points) {
    Range bounds{inf, -inf, true, true};
    for (const auto [value, open] : points) {
        if (std::isnan(value)) continue;
        if (value < bounds.min) {
            bounds.min = value;
            bounds.open_min = open;
        } else if (value == bounds.min) {
            bounds.open_min = bounds.open_min && open;
        }
        if (bounds.max < value) {
            bounds.max = value;
            bounds.open_max = open;
        } else if (value == bounds.max) {
            bounds.open_max = bounds.open_max && open;
        }
    }
    if (bounds.min > bounds.max) return {};
    return interval(bounds.min, bounds.max, bounds.open_min, bounds.open_max);
}

Type negate_primitive(const Type& value) {
    const auto& r = value->range;
    switch (value.kind()) {
    case Kind::NumberLiteral: return literal(-r.min);
    case Kind::IntInterval: return int_interval(-r.max, -r.min);
    case Kind::NonIntInterval: return non_int_interval(-r.max, -r.min);
    case Kind::Interval: return interval(-r.max, -r.min, r.open_max, r.open_min);
    default: return number();
    }
}

Type negate(const Type& value) {
    return unary(value, negate_primitive);
}

Type add_literal(const Type& a, const Type& b) {
    const double x = a->range.min;
    const auto& r = b->range;
    if (std::isnan(x)) return a;
    if (b.kind() == Kind::NumberLiteral) return literal(fix_rounding_error(x + r.min));
    if (!std::isfinite(x)) return contains_number(b, -x) ? unite(literal(nan), a) : a;
    if (b.kind() == Kind::Number) return b;

    const double min = fix_rounding_error(x + r.min);
    const double max = fix_rounding_error(x + r.max);
    if (min == max) return literal(min);
    if (b.kind() == Kind::IntInterval) {
        if (is_integer(x)) return int_interval(min, max);
        if (small_int_interval(b)) {
            return map_small_int_interval(b, [&](double i) { return literal(fix_rounding_error(i + x)); });
        }
        return interval(min, max);
    }
    if (b.kind() == Kind::NonIntInterval && is_integer(x)) return non_int_interval(min, max);
    return interval(min, max, r.open_min, r.open_max);
}

Type add_primitive(const Type& a, const Type& b) {
    if (a.kind() > b.kind()) return add_primitive(b, a);
    if (a.kind() == Kind::NumberLiteral) return add_literal(a, b);
    if (b.kind() == Kind::Number) return b;

    const auto& x = a->range;
    const auto& y = b->range;
    if (a.kind() == Kind::IntInterval) {
        if (b.kind() == Kind::IntInterval) return int_interval(x.min + y.min, x.max + y.max);
        if (b.kind() == Kind::NonIntInterval) return non_int_interval(x.min + y.min, x.max + y.max);
        if (y.max - y.min < 1 && small_int_interval(a)) {
            return map_small_int_interval(a, [&](double i) { return add_literal(literal(i), b); });
        }
    }

    const double min = fix_rounding_error(x.min + y.min);
    const double max = fix_rounding_error(x.max + y.max);
    if (min == max) return literal(min);
    const bool include_min = contains_number(a, -inf) || contains_number(b, -inf) ||
                             (!x.open_min && !y.open_min);
    const bool include_max = contains_number(a, inf) || contains_number(b, inf) ||
                             (!x.open_max && !y.open_max);
    return interval(min, max, !include_min, !include_max);
}

Type subtract(const Type& a, const Type& b) {
    return binary(a, negate(b), add_primitive);
}

Type multiply_literal(const Type& a, const Type& b) {
    const double x = a->range.min;
    const auto& r = b->range;
    if (std::isnan(x)) return a;
    if (x == 1) return b;
    if (x == -1) return negate_primitive(b);
    if (b.kind() == Kind::NumberLiteral) return literal(fix_rounding_error(x * r.min));

    if (!std::isfinite(x)) {
        std::vector<Type> parts;
        if (contains_number(b, 0)) parts.push_back(literal(nan));
        if (r.min < 0) parts.push_back(literal(-x));
        if (r.max > 0) parts.push_back(a);
        return unite(std::move(parts));
    }
    if (x == 0) {
        const Type zero = literal(0.0);
        return contains_number(b, -inf) || contains_number(b, inf) ? unite(literal(nan), zero) : zero;
    }
    if (b.kind() == Kind::Number) return b;

    Range bounds{fix_rounding_error(r.min * x), fix_rounding_error(r.max * x), r.open_min, r.open_max};
    if (x < 0) {
        std::swap(bounds.min, bounds.max);
        std::swap(bounds.open_min, bounds.open_max);
    }
    if (b.kind() == Kind::IntInterval) {
        if (small_int_interval(b)) {
            return map_small_int_interval(b, [&](double i) { return literal(fix_rounding_error(i * x)); });
        }
        if (is_integer(x)) return int_interval(bounds.min, bounds.max);
    }
    return interval(bounds.min, bounds.max, bounds.open_min, bounds.open_max);
}

Type multiply_primitive(const Type& a, const Type& b) {
    if (a.kind() > b.kind()) return multiply_primitive(b, a);
    if (a.kind() == Kind::NumberLiteral) return multiply_literal(a, b);
    if (b.kind() == Kind::Number) return b;

    const auto& x = a->range;
    const auto& y = b->range;
    const std::array points{
        Point{fix_rounding_error(x.min * y.min), x.open_min || y.open_min},
        Point{fix_rounding_error(x.min * y.max), x.open_min || y.open_max},
        Point{fix_rounding_error(x.max * y.min), x.open_max || y.open_min},
        Point{fix_rounding_error(x.max * y.max), x.open_max || y.open_max},
    };
    if (a.kind() == Kind::IntInterval && b.kind() == Kind::IntInterval) {
        double min = inf;
        double max = -inf;
        for (const auto& point : points) {
            if (std::isnan(point.value)) continue;
            min = std::min(min, point.value);
            max = std::max(max, point.value);
        }
        return int_interval(min, max);
    }
    const Type result = combine_points(points);
    const bool include_nan = (contains_number(a, 0) && (contains_number(b, inf) || contains_number(b, -inf))) ||
                             (contains_number(b, 0) && (contains_number(a, inf) || contains_number(a, -inf)));
    return include_nan ? unite(literal(nan), result) : result;
}

Type multiply(const Type& a, const Type& b) {
    return binary(a, b, multiply_primitive);
}

Type reciprocal_literal(double value) {
    if (value == 0) return unite(literal(-inf), literal(inf));
    return literal(1 / value);
}

Type reciprocal_positive_interval(double min, double max, bool open_min, bool open_max) {
    return interval(1 / max, min == 0 ? inf : 1 / min, open_max, open_min);
}

Type reciprocal_primitive(const Type& value) {
    const auto& r = value->range;
    if (value.kind() == Kind::Number) return value;
    if (value.kind() == Kind::NumberLiteral) return reciprocal_literal(r.min);
    if (value.kind() == Kind::IntInterval) {
        if (small_int_interval(value)) return map_small_int_interval(value, reciprocal_literal);
        std::vector<Type> parts;
        if (contains_number(value, 0)) {
            parts.push_back(literal(-inf));
            parts.push_back(literal(inf));
        }
        if (r.min < 0) {
            const double min = 1 / std::min(-1.0, r.max);
            parts.push_back(r.min == -inf ? interval(min, 0, false, true) : interval(min, 1 / r.min));
        }
        if (r.max > 0) {
            const double max = 1 / std::max(1.0, r.min);
            parts.push_back(r.max == inf ? interval(0, max, true, false) : interval(1 / r.max, max));
        }
        return unite(std::move(parts));
    }

    if (r.min == -inf && r.max == inf) {
        if (r.open_min && r.open_max) {
            return unite(interval(-inf, 0, false, true), interval(0, inf, true, false));
        }
        return interval(-inf, inf);
    }

    // Navi uses the enclosing real range for reciprocals of non-integers.
    std::vector<Type> parts;
    if ((r.min < 0 || (r.min == 0 && !r.open_min)) && (r.max > 0 || (r.max == 0 && !r.open_max))) {
        parts.push_back(literal(-inf));
        parts.push_back(literal(inf));
    }
    if (r.max > 0) {
        parts.push_back(reciprocal_positive_interval(std::max(0.0, r.min), r.max,
                                                     r.min < 0 ? false : r.open_min, r.open_max));
    }
    if (r.min < 0) {
        parts.push_back(negate(reciprocal_positive_interval(std::max(0.0, -r.max), -r.min,
                                                            r.max > 0 ? false : r.open_max, r.open_min)));
    }
    return unite(std::move(parts));
}

Type reciprocal(const Type& value) {
    return unary(value, reciprocal_primitive);
}

Type divide(const Type& a, const Type& b) {
    return multiply(a, reciprocal(b));
}

Type round_primitive(const Type& value, bool round) {
    if (value.kind() == Kind::Number) return unite({literal(nan), literal(-inf), literal(inf), int_interval(-inf, inf)});
    if (value.kind() == Kind::IntInterval) return value;
    const auto& r = value->range;
    const auto operation = round ? round_js : static_cast<double (*)(double)>(std::floor);
    const double min = operation(r.min);
    if (value.kind() == Kind::NumberLiteral) return literal(min);
    double max = operation(r.max);
    if (r.open_max && (round ? std::abs(r.max - max) == 0.5 : is_integer(r.max))) --max;
    if (min == max) return literal(min);
    const Type integers = int_interval(min, max);
    if (std::isfinite(min) && std::isfinite(max)) return integers;
    std::vector<Type> parts{integers};
    if (min == -inf && !r.open_min) parts.push_back(literal(-inf));
    if (max == inf && !r.open_max) parts.push_back(literal(inf));
    return unite(std::move(parts));
}

Type floor_primitive(const Type& value) {
    return round_primitive(value, false);
}

Type floor(const Type& value) {
    return unary(value, floor_primitive);
}

Type modulo_literal(const Type& a, const Type& b) {
    const double divisor = b->range.min;
    const Type result = subtract(a, multiply(b, floor(divide(a, b))));
    if (divisor > 0) return intersect(result, interval(0, divisor, false, true));
    if (divisor < 0) return intersect(result, interval(divisor, 0, true, false));
    return result;
}

Type modulo_primitive(const Type& a, const Type& b) {
    if (b.kind() == Kind::NumberLiteral) return modulo_literal(a, b);
    if (small_int_interval(b)) {
        return map_small_int_interval(b, [&](double i) { return modulo_literal(a, literal(i)); });
    }
    const Type result = subtract(a, multiply(b, floor(divide(a, b))));
    const auto& r = b->range;
    if (r.min >= 0 && r.max > 0) return intersect(result, interval(0, r.max, false, true));
    if (r.min < 0 && r.max <= 0) return intersect(result, interval(r.min, 0, true, false));
    if (r.min < 0 && r.max > 0) return intersect(result, interval(r.min, r.max, true, true));
    return result;
}

Type modulo(Type a, Type b) {
    b = without(b, literal(0.0));
    if (a.kind() == Kind::Never || b.kind() == Kind::Never) return {};

    std::vector<Type> parts;
    if (has_number(a, nan) || has_number(a, inf) || has_number(a, -inf) || has_number(b, nan)) {
        parts.push_back(literal(nan));
        a = without(a, unite({literal(nan), literal(-inf), literal(inf)}));
        b = without(b, literal(nan));
        if (a.kind() == Kind::Never || b.kind() == Kind::Never) return unite(std::move(parts));
    }

    if (has_number(b, inf)) {
        parts.push_back(intersect(a, interval(0, inf, false, true)));
        if (intersect(a, interval(-inf, 0, true, true)).kind() != Kind::Never) parts.push_back(literal(inf));
        b = without(b, literal(inf));
        if (b.kind() == Kind::Never) return unite(std::move(parts));
    }
    if (has_number(b, -inf)) {
        if (intersect(a, interval(0, inf, true, true)).kind() != Kind::Never) parts.push_back(literal(-inf));
        parts.push_back(intersect(a, interval(-inf, 0, true, false)));
        b = without(b, literal(-inf));
        if (b.kind() == Kind::Never) return unite(std::move(parts));
    }

    parts.insert(parts.begin(), binary(a, b, modulo_primitive));
    return unite(std::move(parts));
}

Type minimum_primitive(const Type& a, const Type& b) {
    const auto& x = a->range;
    const auto& y = b->range;
    if (a.kind() == Kind::NumberLiteral && std::isnan(x.min)) return a;
    if (b.kind() == Kind::NumberLiteral && std::isnan(y.min)) return b;
    if (a.kind() == Kind::NumberLiteral && b.kind() == Kind::NumberLiteral) {
        if (x.min == 0 && y.min == 0) return std::signbit(x.min) ? a : b;
        return x.min <= y.min ? a : b;
    }
    if (a.kind() == Kind::Number || b.kind() == Kind::Number) {
        if (a.kind() == b.kind()) return number();
        const auto& bound = a.kind() == Kind::Number ? y : x;
        return unite(literal(nan), interval(-inf, bound.max, false, bound.open_max));
    }
    if (x.max <= y.min) return a;
    if (y.max <= x.min) return b;

    // Either argument can furnish the minimum up to the other's upper bound.
    return unite(intersect(a, interval(-inf, y.max, false, y.open_max)),
                 intersect(b, interval(-inf, x.max, false, x.open_max)));
}

Type maximum_primitive(const Type& a, const Type& b) {
    return negate(minimum_primitive(negate_primitive(a), negate_primitive(b)));
}

int complexity(const Type& value) {
    switch (value.kind()) {
    case Kind::NumberLiteral: return 10;
    case Kind::IntInterval: return 20;
    case Kind::NonIntInterval: return 21;
    case Kind::Interval: return 30;
    case Kind::Number: return 40;
    case Kind::Union: {
        int largest = 0;
        for (const auto& item : value->items) largest = std::max(largest, complexity(item));
        return 5 + largest;
    }
    default: return 0;
    }
}

using Binary = Type (*)(const Type&, const Type&);

Type reduce(std::span<const Type> args, Binary operation, double identity) {
    if (args.empty()) return literal(identity);
    Type result = args.front();
    for (const auto& argument : args.subspan(1)) result = binary(result, argument, operation);
    return result;
}

Type reduce_commutative(std::span<const Type> args, Binary operation, double identity) {
    if (args.size() < 3) return reduce(args, operation, identity);
    std::vector<Type> ordered(args.begin(), args.end());
    std::ranges::stable_sort(ordered, std::ranges::less{}, complexity);
    return reduce(ordered, operation, identity);
}

Type trig_primitive(const Type& value, bool cosine) {
    const auto fn = cosine ? static_cast<double (*)(double)>(std::cos)
                           : static_cast<double (*)(double)>(std::sin);
    const auto& r = value->range;
    if (value.kind() == Kind::NumberLiteral) return literal(fn(r.min));
    if (small_int_interval(value)) {
        return map_small_int_interval(value, [&](double i) { return literal(fn(i)); });
    }

    auto result = interval(-1, 1);
    if (r.max - r.min < 2 * std::numbers::pi) {
        const double tau = 2 * std::numbers::pi;
        const double offset = std::floor(r.max / tau) * tau;
        const double min = r.min - offset;
        const double max = r.max - offset;
        std::vector<Point> points{{fn(min), r.open_min}, {fn(max), r.open_max}};
        for (int i = cosine ? -2 : -3; i <= (cosine ? 2 : 3); i += 2) {
            const double extremum = i * std::numbers::pi / 2;
            if (min < extremum && extremum < max) points.push_back({round_js(fn(extremum)), false});
        }
        result = combine_points(points);
    }
    if (contains_number(value, -inf) || contains_number(value, inf)) return unite(literal(nan), result);
    return result;
}

Type exp_primitive(const Type& value) {
    if (value.kind() == Kind::Number) return unite(literal(nan), interval(0, inf));
    const auto fn = [](double n) { return fix_rounding_error(std::exp(n)); };
    const auto& r = value->range;
    if (value.kind() == Kind::NumberLiteral) return literal(fn(r.min));
    if (small_int_interval(value)) {
        return map_small_int_interval(value, [&](double i) { return literal(fn(i)); });
    }
    return interval(fn(r.min), fn(r.max));
}

Type log_literal(double n) {
    return n <= 0 ? Type{} : literal(fix_rounding_error(std::log(n)));
}

Type log_primitive(const Type& value) {
    if (value.kind() == Kind::Number) return value;
    const auto& r = value->range;
    if (value.kind() == Kind::NumberLiteral) return log_literal(r.min);
    if (r.max <= 0) return {};
    if (small_int_interval(value)) return map_small_int_interval(value, log_literal);
    return interval(fix_rounding_error(std::log(std::max(0.0, r.min))), fix_rounding_error(std::log(r.max)));
}

Type compare_primitive(const Type& a, const Type& b, bool inclusive) {
    const auto& left = a->range;
    const auto& right = b->range;
    const bool could_be_true = left.min < right.max ||
        (inclusive && left.min == right.max && !left.open_min && !right.open_max);
    if (!could_be_true) return builtin_boolean(false);
    const bool could_be_false = contains_number(a, nan) || contains_number(b, nan) ||
        (right.min < left.max) || (!inclusive && right.min == left.max && !right.open_min && !left.open_max);
    const Type truth = builtin_boolean(true);
    return could_be_false ? unite(builtin_boolean(false), truth) : truth;
}

bool continuation_byte(char value) {
    return (static_cast<unsigned char>(value) & 0xC0u) == 0x80u;
}

size_t whitespace_prefix_length(std::string_view text) {
    if (text.empty()) return 0;
    const auto first = static_cast<unsigned char>(text.front());
    if (first < 0x80u) return is_ecmascript_whitespace(first) ? 1 : 0;
    if (first < 0xC2u || first >= 0xF0u) return 0;

    const size_t length = first < 0xE0u ? 2 : 3;
    if (text.size() < length) return 0;
    char32_t codepoint = first & (length == 2 ? 0x1Fu : 0x0Fu);
    for (size_t i = 1; i < length; ++i) {
        if (!continuation_byte(text[i])) return 0;
        codepoint = (codepoint << 6) | (static_cast<unsigned char>(text[i]) & 0x3Fu);
    }
    if (length == 3 && codepoint < 0x800u) return 0;
    return is_ecmascript_whitespace(codepoint) ? length : 0;
}

std::string_view trim_js(std::string_view text) {
    while (const size_t leading = whitespace_prefix_length(text)) text.remove_prefix(leading);
    while (!text.empty()) {
        size_t start = text.size() - 1;
        while (start > 0 && text.size() - start < 3 && continuation_byte(text[start])) --start;
        const auto last = text.substr(start);
        if (whitespace_prefix_length(last) != last.size()) break;
        text.remove_suffix(last.size());
    }
    return text;
}

char lower_ascii(char ch) {
    return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch + ('a' - 'A')) : ch;
}

Type parse_integer(std::string_view text, double base) {
    if (base < 2 || base > 36) return literal(nan);
    const bool negative = text.starts_with('-');
    if (negative || text.starts_with('+')) text.remove_prefix(1);
    if (text.size() >= 2 && text.front() == '0') {
        const char prefix = lower_ascii(text[1]);
        if ((base == 2 && prefix == 'b') || (base == 8 && prefix == 'o') || (base == 16 && prefix == 'x')) {
            text.remove_prefix(2);
        }
    }
    if (text.empty()) return literal(nan);

    double value = 0;
    for (const char ch : text) {
        const char lower = lower_ascii(ch);
        const int digit = lower >= '0' && lower <= '9' ? lower - '0' : lower - 'a' + 10;
        if (digit < 0 || digit >= base || (lower > '9' && lower < 'a')) return literal(nan);
        value = value * base + digit;
    }
    // Decimal and hexadecimal conversions round wide integers as a whole.
    if (base == 10 || base == 16) {
        const auto format = base == 10 ? std::chars_format::general : std::chars_format::hex;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, value, format);
        if (parsed.ec == std::errc::result_out_of_range) value = inf;
    }
    return literal(negative ? -value : value);
}

Type parse_int_primitive(const Type& value, const Type& base) {
    if (value.kind() == Kind::StringLiteral) {
        const auto text = trim_js(value->text);
        if (base.kind() == Kind::NumberLiteral) return parse_integer(text, base->range.min);
        if (small_int_interval(base)) {
            return map_small_int_interval(base, [&](double n) { return parse_integer(text, n); });
        }
    }
    return unite(int_interval(-inf, inf), literal(nan));
}

double integer_power_at(double base, double exponent, bool odd) {
    if (base == 0) return 0;
    if (exponent == inf) {
        if (odd) {
            if (base == 1 || base == -1) return base;
            if (std::abs(base) < 1) return 0;
            return std::copysign(inf, base);
        }
        if (base == 1) return 1;
        return base < 1 ? 0 : inf;
    }
    return fix_rounding_error(std::pow(base, exponent));
}

Type integer_power(const Type& base, double min_exp, double max_exp, bool odd) {
    if (min_exp > max_exp) return {};
    const auto& r = base->range;
    const auto pow = [&](double b, double e) { return integer_power_at(b, e, odd); };

    if (base.kind() == Kind::NumberLiteral) {
        if (max_exp - min_exp <= 6) {
            return map_integers(min_exp, max_exp, 2, [&](double e) { return literal(pow(r.min, e)); });
        }
        const double low_exp = pow(r.min, min_exp);
        const double high_exp = pow(r.min, max_exp);
        const double min = std::min(low_exp, high_exp);
        const double max = std::max(low_exp, high_exp);
        if (min == max) return literal(min);
        return is_integer(r.min) ? int_interval(min, max) : interval(min, max);
    }
    if (base.kind() == Kind::IntInterval) {
        if (min_exp == max_exp && small_int_interval(base, 6)) {
            return map_small_int_interval(base, [&](double x) { return literal(pow(x, min_exp)); });
        }
        const auto values = {pow(r.min, min_exp), pow(r.max, min_exp), pow(r.min, max_exp), pow(r.max, max_exp)};
        const auto [min, max] = std::minmax(values);
        if (min == max) return literal(min);
        return int_interval(min, max);
    }

    const auto point = [&](double b, double e, bool open) {
        const double value = pow(b, e);
        return Point{value, open && (!std::isfinite(b) || std::isfinite(value))};
    };
    const std::array points{
        point(r.min, min_exp, r.open_min), point(r.max, min_exp, r.open_max),
        point(r.min, max_exp, r.open_min), point(r.max, max_exp, r.open_max),
    };
    return combine_points(points);
}

bool even_integer(double value) {
    return std::fmod(value, 2) == 0;
}

Type positive_integer_power(const Type& base, const Type& exp) {
    const auto& e = exp->range;
    if (exp.kind() == Kind::NumberLiteral) {
        if (!even_integer(e.min)) return integer_power(base, e.min, e.min, true);
        return integer_power(maximum_primitive(base, negate_primitive(base)), e.min, e.min, false);
    }

    const double even_min = even_integer(e.min) ? e.min : e.min + 1;
    const double even_max = even_integer(e.max) ? e.max : e.max - 1;
    const double odd_min = even_integer(e.min) ? e.min + 1 : e.min;
    const double odd_max = even_integer(e.max) ? e.max - 1 : e.max;
    return unite(integer_power(maximum_primitive(base, negate_primitive(base)), even_min, even_max, false),
                 integer_power(base, odd_min, odd_max, true));
}

Type positive_power(const Type& base, const Type& exp) {
    const Type integer_exponents = intersect(exp, int_interval(-inf, inf));
    const Type fractional_exponents = intersect(exp, non_int_interval(0, inf));
    const Type integers = binary(base, integer_exponents, positive_integer_power);

    const Type positive_base = intersect(base, interval(0, inf, true, true));
    const Type fractions = unary(multiply(unary(positive_base, log_primitive), fractional_exponents), exp_primitive);
    return unite(integers, fractions);
}

Type pow_to_infinity(const Type& base, bool negative) {
    const double inside_unit = negative ? inf : 0;
    const double outside_unit = negative ? 0 : inf;
    const auto& r = base->range;
    if (base.kind() == Kind::NumberLiteral) {
        const double magnitude = std::abs(r.min);
        if (magnitude == 1) return literal(1.0);
        return literal(magnitude < 1 ? inside_unit : outside_unit);
    }

    std::vector<Type> parts;
    if (contains_number(base, -1) || contains_number(base, 1)) parts.push_back(literal(1.0));
    if (r.min < -1 || r.max > 1) parts.push_back(literal(outside_unit));
    if (r.min < 1 && r.max > -1) parts.push_back(literal(inside_unit));
    return unite(std::move(parts));
}

Type pow_of_infinity(const Type& exp, bool negative) {
    const auto& e = exp->range;
    if (exp.kind() == Kind::NumberLiteral) {
        if (e.min < 0) return literal(0.0);
        if (negative && e.min >= 3 && std::fmod(e.min, 2) == 1) return literal(-inf);
        return literal(inf);
    }

    std::vector<Type> parts;
    if (e.min < 0) parts.push_back(literal(0.0));
    if (negative && (contains_number(exp, 3) ||
                     (e.min > 3 && contains_number(exp, std::floor(e.min / 2) * 2 + 1)))) {
        parts.push_back(literal(-inf));
    }
    if (e.max > 0) parts.push_back(literal(inf));
    return unite(std::move(parts));
}

template<class F>
void add_power_case(std::vector<Type>& parts, Type& values, double value, const Type& other, F calculate) {
    if (other.kind() == Kind::Never || !has_number(values, value)) return;
    parts.push_back(calculate(other));
    values = without(values, literal(value));
}

Type power(Type base, Type exp) {
    if (base.kind() == Kind::Never || exp.kind() == Kind::Never) return {};

    // Strip the special values in the same order as Navi's model of Python's power operator.
    const auto one = [](const Type&) { return literal(1.0); };
    const auto not_a_number = [](const Type&) { return literal(nan); };
    const auto identity = [](const Type& v) { return v; };
    std::vector<Type> parts;
    add_power_case(parts, exp, 0, base, one);
    add_power_case(parts, base, 1, exp, one);
    add_power_case(parts, exp, nan, base, not_a_number);
    add_power_case(parts, base, nan, exp, not_a_number);
    add_power_case(parts, exp, 1, base, identity);
    add_power_case(parts, exp, inf, base, [](const Type& b) {
        return unary(b, [](const Type& x) { return pow_to_infinity(x, false); });
    });
    add_power_case(parts, exp, -inf, base, [](const Type& b) {
        return unary(b, [](const Type& x) { return pow_to_infinity(x, true); });
    });
    add_power_case(parts, base, inf, exp, [](const Type& e) {
        return unary(e, [](const Type& x) { return pow_of_infinity(x, false); });
    });
    add_power_case(parts, base, -inf, exp, [](const Type& e) {
        return unary(e, [](const Type& x) { return pow_of_infinity(x, true); });
    });
    add_power_case(parts, base, 0, exp, [](const Type& e) {
        return unary(e, [](const Type& x) { return x->range.max > 0 ? literal(0.0) : Type{}; });
    });
    add_power_case(parts, exp, -1, base, reciprocal);

    const Type positive = intersect(exp, interval(0, inf, true, true));
    const Type negative = intersect(exp, interval(-inf, 0, true, true));
    const Type direct = positive_power(base, positive);
    const Type inverse = reciprocal(positive_power(base, negate(negative)));
    parts.insert(parts.begin(), {direct, inverse});
    return unite(std::move(parts));
}

} // namespace

std::optional<Type> call_number_builtin(std::string_view name, std::span<const Type> args, const Scope&) {
    if (name == "number::neg") return negate(args[0]);
    if (name == "number::add") return reduce_commutative(args, add_primitive, 0);
    if (name == "number::sub") return subtract(args[0], args[1]);
    if (name == "number::mul") return reduce_commutative(args, multiply_primitive, 1);
    if (name == "number::div") return divide(args[0], args[1]);
    if (name == "number::rec") return reciprocal(args[0]);
    if (name == "number::mod") return modulo(args[0], args[1]);
    if (name == "number::lt" || name == "number::lte") {
        return binary(args[0], args[1], [&](const Type& a, const Type& b) {
            return compare_primitive(a, b, name == "number::lte");
        });
    }

    if (name == "min") return reduce(args, minimum_primitive, inf);
    if (name == "max") return reduce(args, maximum_primitive, -inf);
    if (name == "round") return unary(args[0], [](const Type& x) { return round_primitive(x, true); });
    if (name == "floor") return floor(args[0]);
    if (name == "ceil") return negate(floor(negate(args[0])));
    if (name == "number::sin" || name == "number::cos") {
        return unary(args[0], [&](const Type& x) { return trig_primitive(x, name == "number::cos"); });
    }

    if (name == "number::exp") return unary(args[0], exp_primitive);
    if (name == "number::log") return unary(args[0], log_primitive);
    if (name == "number::pow") return power(args[0], args[1]);
    if (name == "number::parseInt") return binary(args[0], args[1], parse_int_primitive);
    return std::nullopt;
}

} // namespace cn::app::navi
