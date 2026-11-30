#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace cn::app {

enum class RelativeTimeUnit : uint8_t {
    Now,
    Second,
    Minute,
    Hour,
    Day,
    Week,
    Month,
    Year,
};

struct RelativeTimeStep {
    RelativeTimeUnit unit = RelativeTimeUnit::Now;
    int64_t count = 0;
    double lower_bound_seconds = 0.0;
};

// Stock javascript-time-ago round gradation. Expired intervals stay at Now.
RelativeTimeStep select_round_future_relative_time(double seconds_from_now) noexcept;

// Labels for the step selected above in the active stock UI language.
std::string format_round_future_relative_time(RelativeTimeStep step, std::string_view locale);

} // namespace cn::app
