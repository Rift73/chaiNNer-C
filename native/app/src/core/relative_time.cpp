#include "core/relative_time.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstddef>

namespace cn::app {
namespace {

// javascript-time-ago@2.5.9 modules/steps/{units,round,getStepMinTime}.js
constexpr double kDay = 24.0 * 60.0 * 60.0;
constexpr std::array kUnitSeconds{
    1.0, 60.0, 3600.0, kDay, 7.0 * kDay, 30.44 * kDay, (146097.0 / 400.0) * kDay,
};
static_assert(kUnitSeconds.size() == static_cast<std::size_t>(RelativeTimeUnit::Year));

enum class PluralRule { Standard, EastSlavic, Polish };

struct FutureForms {
    std::string_view other;
    std::string_view one;
    std::string_view few;
    std::string_view many;
};

struct RelativeTimeLocale {
    std::string_view language;
    PluralRule plurals;
    std::string_view now;
    std::string_view group_separator;
    std::size_t min_group_digits;
    std::size_t secondary_group_size;
    std::array<FutureForms, kUnitSeconds.size()> future;
};

constexpr RelativeTimeLocale kLocales[]{
#include "core/relative_time_data.inc"
};
static_assert(kLocales[0].language == "en");

const RelativeTimeLocale& select_locale(std::string_view locale) {
    // Every registered stock data locale is a primary language tag. In
    // particular, zh-CN and pt-BR use zh and pt.
    const auto language = locale.substr(0, locale.find('-'));
    for (const auto& entry : kLocales) {
        if (entry.language == language) return entry;
    }
    return kLocales[0];
}

std::string_view future_pattern(const RelativeTimeLocale& locale, RelativeTimeStep step) {
    const auto& forms = locale.future[static_cast<std::size_t>(step.unit) - 1];
    auto pattern = forms.other;
    const auto last = step.count % 10;
    const auto last_two = step.count % 100;
    // The positive integer cases of relative-time-format@1.1.6's
    // PluralRuleFunctions. Other categories in these locales use the same
    // 'other' template (for example Spanish 'many' for multiples of a million).
    if (step.count == 1 ||
        (locale.plurals == PluralRule::EastSlavic && last == 1 && last_two != 11)) {
        pattern = forms.one;
    } else if (locale.plurals != PluralRule::Standard) {
        const bool few = last >= 2 && last <= 4 && (last_two < 12 || last_two > 14);
        pattern = few ? forms.few : forms.many;
    }
    return pattern.empty() ? forms.other : pattern;
}

void append_number(std::string& out, int64_t count, const RelativeTimeLocale& locale) {
    char digits[20]; // Enough for the decimal representation of an int64_t.
    const auto result = std::to_chars(digits, digits + sizeof(digits), count);
    std::string_view number(digits, static_cast<std::size_t>(result.ptr - digits));
    if (number.size() < locale.min_group_digits) {
        out.append(number);
        return;
    }

    // All supported locales group the last three digits, with secondary
    // groups of two in Hindi and three elsewhere.
    constexpr std::size_t primary_width = 3;
    const std::size_t secondary_width = locale.secondary_group_size;
    const std::size_t leading_width = (number.size() - primary_width - 1) % secondary_width + 1;
    out.append(number.substr(0, leading_width));
    number.remove_prefix(leading_width);
    while (number.size() > primary_width) {
        out.append(locale.group_separator).append(number.substr(0, secondary_width));
        number.remove_prefix(secondary_width);
    }
    out.append(locale.group_separator).append(number);
}

} // namespace

RelativeTimeStep select_round_future_relative_time(double seconds_from_now) noexcept {
    if (!std::isfinite(seconds_from_now) || seconds_from_now < 0.5) return {};

    std::size_t index = 0;
    while (index + 1 < kUnitSeconds.size() &&
           seconds_from_now >= kUnitSeconds[index + 1] - kUnitSeconds[index] / 2) {
        ++index;
    }
    // Positive Math.round rounds a tie up. Bound the conversion for offsets
    // beyond JavaScript's Date range.
    constexpr double kMaxSafeCount = 9'007'199'254'740'991.0;
    const double count = std::min(kMaxSafeCount, std::round(seconds_from_now / kUnitSeconds[index]));
    const double unit_threshold = index == 0 ? 0.5 : kUnitSeconds[index] - kUnitSeconds[index - 1] / 2;
    return {static_cast<RelativeTimeUnit>(index + 1), static_cast<int64_t>(count),
        std::max(unit_threshold, (count - 0.5) * kUnitSeconds[index])};
}

std::string format_round_future_relative_time(RelativeTimeStep step, std::string_view locale) {
    const auto& labels = select_locale(locale);
    if (step.unit == RelativeTimeUnit::Now) return std::string(labels.now);

    const auto pattern = future_pattern(labels, step);
    constexpr std::string_view placeholder = "{0}";
    const auto position = pattern.find(placeholder);
    if (position == std::string_view::npos) return std::string(pattern);
    std::string out(pattern.substr(0, position));
    append_number(out, step.count, labels);
    out.append(pattern.substr(position + placeholder.size()));
    return out;
}

} // namespace cn::app
