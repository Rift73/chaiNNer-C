#include "type.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace cn::app::navi {
namespace {

constexpr double infinity = std::numeric_limits<double>::infinity();

bool is_integer(double value) {
    return std::isfinite(value) && std::trunc(value) == value;
}

Range integer_bounds(const Range& range) {
    double min = std::ceil(range.min);
    double max = std::floor(range.max);
    if (range.open_min && min == range.min) ++min;
    if (range.open_max && max == range.max) --max;
    return {min, max};
}

Type intersect_non_int(const Type& a, const Type& b, double min, double max) {
    if (min >= max) return {};
    if (b.kind() == Kind::NonIntInterval) return non_int_interval(min, max);

    const double first_int = std::ceil(min);
    const double last_int = std::floor(max);
    if (first_int == min && last_int == max) return non_int_interval(min, max);
    if (first_int >= max || last_int <= min) {
        return interval(min, max, !contains_number(a, min) || !contains_number(b, min),
                        !contains_number(a, max) || !contains_number(b, max));
    }

    // The fractional ends can extend beyond the part with integral bounds.
    std::vector<Type> items;
    if (first_int < last_int) items.push_back(non_int_interval(first_int, last_int));
    if (min < first_int) items.push_back(interval(min, first_int, b->range.open_min, true));
    if (last_int < max) items.push_back(interval(last_int, max, true, b->range.open_max));
    return unite(std::move(items));
}

std::optional<std::vector<Type>> merge_literal(const Type& a, const Type& b) {
    const double value = a->range.min;
    if (contains_number(b, value)) return std::vector{b.kind() == Kind::NumberLiteral ? a : b};
    const auto& range = b->range;

    if (b.kind() == Kind::Interval) {
        if (std::isnan(value) && range.min == -infinity && range.max == infinity &&
            !range.open_min && !range.open_max) {
            return std::vector{number()};
        }
        if (value == range.min || value == range.max) {
            return std::vector{interval(range.min, range.max, range.open_min && value != range.min,
                                        range.open_max && value != range.max)};
        }
        return std::nullopt;
    }

    if (!is_integer(value)) return std::nullopt;
    if (b.kind() == Kind::NumberLiteral) {
        if (!is_integer(range.min)) return std::nullopt;
        const double min = std::min(value, range.min);
        const double max = std::max(value, range.min);
        if (min + 1 == max) return std::vector{int_interval(min, max)};
        return std::nullopt;
    }
    if (b.kind() == Kind::IntInterval) {
        if (value == range.min - 1) return std::vector{int_interval(value, range.max)};
        if (value == range.max + 1) return std::vector{int_interval(range.min, value)};
        return std::nullopt;
    }

    if (value < range.min || range.max < value) return std::nullopt;
    // The integer fills a hole across the fractional parts on either side.
    const bool open_min = range.min < value;
    const bool open_max = value < range.max;
    const double min = open_min ? value - 1 : value;
    const double max = open_max ? value + 1 : value;
    if ((open_min && min == value) || (open_max && max == value)) return std::nullopt;

    std::vector<Type> items{interval(min, max, open_min, open_max)};
    if (range.min < min) items.push_back(non_int_interval(range.min, min));
    if (max < range.max) items.push_back(non_int_interval(max, range.max));
    return items;
}

std::optional<std::vector<Type>> merge_int_non_int(const Range& a, const Range& b) {
    if (b.max < a.min || a.max < b.min) return std::nullopt;

    const double overlap_min = std::max(a.min, b.min);
    const double overlap_max = std::min(a.max, b.max);
    const bool extend_min = b.min < overlap_min;
    const bool extend_max = overlap_max < b.max;
    const double min = extend_min ? overlap_min - 1 : overlap_min;
    const double max = extend_max ? overlap_max + 1 : overlap_max;
    if ((extend_min && min == overlap_min) || (extend_max && max == overlap_max)) {
        return std::nullopt;
    }

    std::vector<Type> items{interval(min, max, extend_min || min == -infinity,
                                     extend_max || max == infinity)};
    if (a.min < b.min) items.push_back(int_interval(a.min, b.min - 1));
    if (b.min < min) items.push_back(non_int_interval(b.min, min));
    if (max < b.max) items.push_back(non_int_interval(max, b.max));
    if (b.max < a.max) items.push_back(int_interval(b.max + 1, a.max));
    return items;
}

std::optional<std::vector<Type>> merge_int_interval(const Type& a, const Type& b) {
    const auto& integers = a->range;
    const auto& reals = b->range;
    const bool includes_min = integers.min == -infinity
        ? reals.min == -infinity : contains_number(b, integers.min);
    const bool includes_max = integers.max == infinity
        ? reals.max == infinity : contains_number(b, integers.max);
    if (includes_min && includes_max) return std::vector{b};
    if (reals.max < integers.min || integers.max < reals.min) return std::nullopt;

    // The integer interval can supply integer endpoints to the real interval.
    const double first_int = std::ceil(reals.min);
    const double last_int = std::floor(reals.max);
    if (first_int > last_int) return std::nullopt;
    const double left_max = first_int - 1;
    const double right_min = last_int + 1;
    const bool has_left = integers.min <= left_max && left_max != -infinity;
    const bool has_right = right_min <= integers.max && right_min != infinity;
    // A unit step can round back to its starting value for large doubles.
    if ((has_left && left_max == first_int) || (has_right && right_min == last_int)) {
        return std::nullopt;
    }

    std::vector<Type> items{interval(reals.min, reals.max,
                                     reals.open_min && !contains_number(a, reals.min),
                                     reals.open_max && !contains_number(a, reals.max))};
    if (has_left) items.push_back(int_interval(integers.min, left_max));
    if (has_right) items.push_back(int_interval(right_min, integers.max));
    return items;
}

std::optional<std::vector<Type>> merge_non_int_interval(const Type& a, const Type& b) {
    const auto& fractions = a->range;
    Range reals = b->range;
    if (reals.min <= fractions.min && fractions.max <= reals.max) return std::vector{b};

    const double lower_int = std::floor(reals.min);
    const bool has_integer = lower_int == -infinity || contains_number(b, lower_int) ||
                             contains_number(b, lower_int + 1);
    if (!has_integer && fractions.min <= reals.min && reals.max <= fractions.max) {
        return std::vector{a};
    }

    if (fractions.max < reals.min || reals.max < fractions.min) return std::nullopt;
    if (reals.max == fractions.min) {
        if (reals.open_max || reals.max + 1 == reals.max) return std::nullopt;
        ++reals.max;
        reals.open_max = true;
    }
    if (fractions.max == reals.min) {
        if (reals.open_min || reals.min - 1 == reals.min) return std::nullopt;
        --reals.min;
        reals.open_min = true;
    }

    // Extend the real interval across adjacent fractions and preserve the remaining tails.
    if (fractions.min < reals.min) {
        if (const double min = std::floor(reals.min); min < reals.min) {
            reals.min = min;
            reals.open_min = true;
        } else if (!reals.open_min && reals.min - 1 != reals.min) {
            --reals.min;
            reals.open_min = true;
        }
    }
    if (reals.max < fractions.max) {
        if (const double max = std::ceil(reals.max); reals.max < max) {
            reals.max = max;
            reals.open_max = true;
        } else if (!reals.open_max && reals.max + 1 != reals.max) {
            ++reals.max;
            reals.open_max = true;
        }
    }

    std::vector<Type> items{interval(reals.min, reals.max, reals.open_min, reals.open_max)};
    if (fractions.min < reals.min) items.push_back(non_int_interval(fractions.min, reals.min));
    if (reals.max < fractions.max) items.push_back(non_int_interval(reals.max, fractions.max));
    return items;
}

Type complement_number(const Type& value) {
    const Type nan = literal(std::numeric_limits<double>::quiet_NaN());
    const auto& bounds = value->range;
    switch (value.kind()) {
    case Kind::NumberLiteral:
        if (std::isnan(bounds.min)) return interval(-infinity, infinity);
        return unite({nan, interval(-infinity, bounds.min, false, true),
                      interval(bounds.min, infinity, true, false)});
    case Kind::IntInterval:
        return unite({nan, bounds.min == -infinity ? literal(-infinity)
                                                   : interval(-infinity, bounds.min, false, true),
                      bounds.max == infinity ? literal(infinity)
                                             : interval(bounds.max, infinity, true, false),
                      non_int_interval(bounds.min, bounds.max)});
    case Kind::NonIntInterval: {
        std::vector<Type> items{nan, interval(-infinity, bounds.min), interval(bounds.max, infinity)};
        if (bounds.max - bounds.min > 1) {
            items.push_back(int_interval(bounds.min + 1, bounds.max - 1));
        }
        return unite(std::move(items));
    }
    default:
        return unite({nan, interval(-infinity, bounds.min, false, !bounds.open_min),
                      interval(bounds.max, infinity, !bounds.open_max, false)});
    }
}

Type subtract_int_interval(const Type& a, const Type& b) {
    if (b.kind() == Kind::NonIntInterval) return a;
    const auto& left = a->range;
    Range right = b->range;
    if (b.kind() == Kind::NumberLiteral) {
        if (!is_integer(right.min)) return a;
        right.max = right.min;
    } else if (b.kind() == Kind::Interval) {
        right = integer_bounds(right);
        if (right.min > right.max) return a;
    }

    const double lower = std::max(left.min, right.max + 1);
    const double upper = std::min(left.max, right.min - 1);
    std::vector<Type> items;
    if (right.max < infinity && lower <= left.max) {
        items.push_back(int_interval(lower, left.max));
    }
    if (right.min > -infinity && left.min <= upper) {
        items.push_back(int_interval(left.min, upper));
    }
    return unite(std::move(items));
}

} // namespace

Type intersect_numbers(const Type& a, const Type& b) {
    if (a.kind() > b.kind()) return intersect_numbers(b, a);
    if (b.kind() == Kind::Number) return a;
    if (a.kind() == Kind::NumberLiteral) return contains_number(b, a->range.min) ? a : Type{};

    const auto& ar = a->range;
    const auto& br = b->range;
    if (a.kind() == Kind::IntInterval) {
        if (b.kind() == Kind::NonIntInterval) return {};
        const Range bounds = b.kind() == Kind::Interval ? integer_bounds(br) : br;
        const double min = std::max(ar.min, bounds.min);
        const double max = std::min(ar.max, bounds.max);
        return min <= max ? int_interval(min, max) : Type{};
    }

    const double min = std::max(ar.min, br.min);
    const double max = std::min(ar.max, br.max);
    if (min > max) return {};
    if (a.kind() == Kind::NonIntInterval) return intersect_non_int(a, b, min, max);
    return interval(min, max, !contains_number(a, min) || !contains_number(b, min),
                    !contains_number(a, max) || !contains_number(b, max));
}

std::optional<std::vector<Type>> merge_numbers(const Type& a, const Type& b) {
    if (a.kind() > b.kind()) return merge_numbers(b, a);
    if (b.kind() == Kind::Number) return std::vector{b};
    if (a.kind() == Kind::NumberLiteral) return merge_literal(a, b);

    const auto& ar = a->range;
    const auto& br = b->range;
    if (a.kind() == Kind::IntInterval) {
        if (b.kind() == Kind::NonIntInterval) return merge_int_non_int(ar, br);
        if (b.kind() == Kind::Interval) return merge_int_interval(a, b);
        if (std::max(ar.min, br.min) - 1 > std::min(ar.max, br.max)) return std::nullopt;
        return std::vector{int_interval(std::min(ar.min, br.min), std::max(ar.max, br.max))};
    }
    if (a.kind() == Kind::NonIntInterval && b.kind() == Kind::Interval) {
        return merge_non_int_interval(a, b);
    }

    const auto& left = ar.min < br.min ? ar : br;
    const auto& right = ar.min < br.min ? br : ar;
    if (left.max < right.min) return std::nullopt;
    const double max = std::max(left.max, right.max);
    if (a.kind() == Kind::NonIntInterval) return std::vector{non_int_interval(left.min, max)};

    if (left.max == right.min && left.open_max && right.open_min) return std::nullopt;
    return std::vector{interval(left.min, max,
                                !contains_number(a, left.min) && !contains_number(b, left.min),
                                !contains_number(a, max) && !contains_number(b, max))};
}

Type subtract_numbers(const Type& a, const Type& b) {
    if (b.kind() == Kind::Number) return {};
    if (a.kind() == Kind::Number) return complement_number(b);
    if (a.kind() == Kind::NumberLiteral) return contains_number(b, a->range.min) ? Type{} : a;
    if (a.kind() == Kind::IntInterval) return subtract_int_interval(a, b);
    return intersect(a, complement_number(b));
}

} // namespace cn::app::navi
