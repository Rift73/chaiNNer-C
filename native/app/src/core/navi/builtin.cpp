#include "core/navi/builtin.hpp"

#include "core/json.hpp"
#include "core/navi/evaluate.hpp"

#include <array>
#include <cmath>
#include <limits>

namespace cn::app::navi {
namespace {

constexpr auto infinity = std::numeric_limits<double>::infinity();
constexpr auto nan = std::numeric_limits<double>::quiet_NaN();

bool single_value(const Type& v) {
    if (v.kind() == Kind::Instance) return std::ranges::all_of(v->items, single_value);
    return v.kind() == Kind::NumberLiteral || v.kind() == Kind::StringLiteral;
}

bool is_count(const Type& type, double n) {
    return type.kind() == Kind::NumberLiteral && type->range.min == n;
}

template<class F>
Type counts(const Type& count, F fn) {
    if (count.kind() == Kind::NumberLiteral) return fn(count->range.min);
    if (count.kind() != Kind::IntInterval || count->range.max - count->range.min > 10) return string();
    std::vector<Type> values;
    for (double n = count->range.min;; ++n) {
        values.push_back(fn(n));
        if (n >= count->range.max || n + 1 == n) break;
    }
    return unite(std::move(values));
}

std::vector<size_t> boundaries(std::string_view s) {
    std::vector<size_t> result;
    for (size_t i = 0; i < s.size(); ++i)
        if ((static_cast<unsigned char>(s[i]) & 0xc0) != 0x80) result.push_back(i);
    result.push_back(s.size());
    return result;
}

bool excludes(const Type& type, std::string_view s) {
    return type.kind() == Kind::ExceptStrings && std::ranges::find(type->strings, s) != type->strings.end();
}

Type string_length(const Type& text) {
    if (text.kind() == Kind::StringLiteral) return literal(static_cast<double>(boundaries(text->text).size() - 1));
    return int_interval(excludes(text, "") ? 1 : 0, infinity);
}

Type index_of(const Type& text, const Type& needle) {
    if (needle.kind() == Kind::StringLiteral && needle->text.empty()) return literal(0);
    if (text.kind() != Kind::StringLiteral) return unite(int_interval(0, infinity), literal(nan));
    const auto offsets = boundaries(text->text);
    if (needle.kind() == Kind::StringLiteral) {
        const size_t pos = text->text.find(needle->text);
        if (pos == std::string::npos) return literal(nan);
        return literal(static_cast<double>(std::lower_bound(offsets.begin(), offsets.end(), pos) - offsets.begin()));
    }
    if (excludes(needle, "")) {
        bool all = true;
        const std::string_view value = text->text;
        for (size_t i = 0; all && i + 1 < offsets.size(); ++i)
            for (size_t j = i + 1; all && j < offsets.size(); ++j)
                all = excludes(needle, value.substr(offsets[i], offsets[j] - offsets[i]));
        if (all) return literal(nan);
    }
    return unite(int_interval(0, std::max(0., static_cast<double>(offsets.size()) - 2)), literal(nan));
}

Type slice(const Type& text, const Type& start, const Type& length) {
    if (is_count(length, 0)) return literal(std::string{});
    if (is_count(start, 0) && is_count(length, infinity)) return text;
    if (text.kind() != Kind::StringLiteral) return string();
    const auto offsets = boundaries(text->text);
    const auto total = static_cast<double>(offsets.size() - 1);
    const double first = std::clamp(start->range.min, -total, total);
    const double last = std::min(std::clamp(start->range.max, -total, total), first + total);
    if (last - first >= 10 || (length.kind() != Kind::NumberLiteral && length.kind() != Kind::IntInterval))
        return string();
    std::vector<Type> values;
    for (double n = first; n <= last; ++n) {
        const auto offset = static_cast<size_t>(n < 0 ? n + total : n);
        const auto remaining = total - static_cast<double>(offset);
        const double low = std::min(remaining, length->range.min), high = std::min(remaining, length->range.max);
        if (high - low >= 10) return string();
        for (double len = low; len <= high; ++len) {
            const auto end = offset + static_cast<size_t>(len);
            values.push_back(literal(text->text.substr(offsets[offset], offsets[end] - offsets[offset])));
        }
    }
    return unite(std::move(values));
}

Type repeat(const Type& text, const Type& count) {
    if (text.kind() == Kind::StringLiteral && text->text.empty()) return text;
    return counts(count, [&](double n) {
        if (n == 0) return literal(std::string{});
        if (n == 1) return text;
        if (text.kind() != Kind::StringLiteral) return string();
        std::string result;
        if (n < 0 || n > static_cast<double>(result.max_size() / text->text.size()))
            throw std::length_error("Invalid string length");
        const auto size = static_cast<size_t>(n);
        result.reserve(size * text->text.size());
        for (size_t i = 0; i < size; ++i) result += text->text;
        return literal(std::move(result));
    });
}

std::string replace_text(std::string_view text, std::string_view old, std::string_view replacement, double count) {
    std::string result;
    size_t start = 0;
    if (old.empty()) {
        for (const size_t at : boundaries(text)) {
            if (count-- <= 0) break;
            result.append(text.substr(start, at - start));
            result.append(replacement);
            start = at;
        }
    } else {
        while (count-- > 0) {
            const size_t at = text.find(old, start);
            if (at == text.npos) break;
            result.append(text.substr(start, at - start));
            result.append(replacement);
            start = at + old.size();
        }
    }
    result.append(text.substr(start));
    return result;
}

Type string_primitive(std::string_view name, std::span<const Type> args) {
    const auto& text = args[0];
    if (name == "toString") {
        if (is_string(text)) return text;
        const auto n = text->range.min;
        if (text.kind() == Kind::NumberLiteral && std::trunc(n) == n && std::abs(n) <= 9007199254740991.)
            return literal(format_js_number(n));
        return string();
    }
    if (name == "string::len") return string_length(text);
    if (name == "string::indexOf") return index_of(text, args[1]);
    if (name == "string::repeat") return repeat(text, args[1]);
    if (name == "string::slice") return slice(text, args[1], args[2]);
    if (name == "string::replace") {
        if (is_count(args[3], 0)) return text;
        const auto& from = args[1];
        const auto& to = args[2];
        if (from.kind() == Kind::StringLiteral && to.kind() == Kind::StringLiteral) {
            if (from->text == to->text) return text;
            if (text.kind() == Kind::StringLiteral) return counts(args[3], [&](double n) {
                return literal(replace_text(text->text, from->text, to->text, n));
            });
        }
        return string();
    }
    throw std::logic_error("Unknown string intrinsic");
}

Type reduce(std::string_view name, std::span<const Type> args) {
    const bool concat = name == "string::concat", conjunction = name == "bool::and";
    if (args.empty()) return concat ? literal(std::string{}) : builtin_boolean(conjunction);
    Type result = args.front();
    for (const Type& next : args.subspan(1)) {
        const std::array pair{result, next};
        result = distribute(std::span<const Type>(pair), [&](std::span<const Type> p) {
            if (concat) return p[0].kind() == Kind::StringLiteral && p[1].kind() == Kind::StringLiteral
                ? literal(p[0]->text + p[1]->text) : string();
            const auto& t = builtin_boolean(true)->descriptor;
            const bool a = p[0]->descriptor == t, b = p[1]->descriptor == t;
            return builtin_boolean(conjunction ? a && b : a || b);
        });
    }
    return result;
}

} // namespace

std::optional<Type> call_builtin(std::string_view name, std::span<const Type> args, const Scope& scope) {
    if (name == "any::eq") {
        if (args[0].kind() == Kind::Never || args[1].kind() == Kind::Never) return Type{};
        if (intersect(args[0], args[1]).kind() == Kind::Never) return builtin_boolean(false);
        if (single_value(args[0]) && single_value(args[1])) return builtin_boolean(true);
        return unite(builtin_boolean(false), builtin_boolean(true));
    }
    if (name == "bool::and" || name == "bool::or" || name == "string::concat") return reduce(name, args);
    if (name.starts_with("string::") || name == "toString")
        return distribute(args, [&](std::span<const Type> p) { return string_primitive(name, p); });
    return call_number_builtin(name, args, scope);
}

} // namespace cn::app::navi
