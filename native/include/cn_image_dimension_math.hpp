#pragma once

#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace cn::image_dimension {

inline bool ends_in_run(std::string_view text, char run, char low, char high)
{
    const size_t size = text.size();
    if (size < 8 || text[size - 1] < '0' || text[size - 1] > '9' || text[size - 2] < low || text[size - 2] > high)
        return false;
    return text.substr(size - 8, 6).find_first_not_of(run) == std::string_view::npos;
}

// Navi cleans each exact product before it flows into the next arithmetic operation.
inline double fix_rounding_error(double n)
{
    if (!std::isfinite(n)) return n;
    char text[64];
    const int length = std::snprintf(text, sizeof text, "%.15e", n);
    const std::string_view digits(text, length);
    if (ends_in_run(digits.substr(0, digits.find('e')), '0', '0', '3')) {
        std::snprintf(text, sizeof text, "%.12e", n);
        return std::strtod(text, nullptr);
    }
    if (n == std::floor(n) || std::fabs(n) < 1e-6) return n;
    const std::string_view shortest(text, std::to_chars(text, text + sizeof text, n, std::chars_format::fixed).ptr);
    if (ends_in_run(shortest, '9', '6', '9') || ends_in_run(shortest, '0', '0', '3')) {
        std::snprintf(text, sizeof text, "%.11e", n);
        return std::strtod(text, nullptr);
    }
    return n;
}

inline double percent_of(double side, double scale)
{
    return fix_rounding_error(fix_rounding_error(side * scale) * (1.0 / 100));
}

} // namespace cn::image_dimension
