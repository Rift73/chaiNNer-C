#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace cn::app::preview::hdr {

using Rgb = std::array<float, 3>;
constexpr int kPq = 16;
constexpr int kHlg = 18;

inline float srgb_to_linear(float x) noexcept {
    return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f);
}

inline float linear_to_srgb(float x) noexcept {
    x = std::clamp(x, 0.0f, 1.0f);
    return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - 0.055f;
}

// BT.2100 PQ produces absolute luminance. HLG first produces scene-linear light.
inline float inverse_signal(double x, int transfer) noexcept {
    if (transfer == kHlg) {
        constexpr double a = 0.17883277, b = 0.28466892, c = 0.55991073;
        return float(x <= 0.5 ? x * x / 3.0 : (std::exp((x - c) / a) + b) / 12.0);
    }
    constexpr double m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0;
    constexpr double c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0, c3 = 2392.0 / 128.0;
    const double p = std::pow(x, 1.0 / m2);
    return float(125.0 * std::pow(std::max(p - c1, 0.0) / (c2 - c3 * p), 1.0 / m1));
}

using TransferTable = std::array<float, 65536>;
inline TransferTable make_table(int transfer) {
    TransferTable values;
    for (unsigned n = 0; n < values.size(); ++n) values[n] = inverse_signal(n / 65535.0, transfer);
    return values;
}
inline const TransferTable& transfer_table(int transfer) {
    if (transfer == kHlg) {
        static const auto hlg = make_table(kHlg);
        return hlg;
    }
    static const auto pq = make_table(kPq);
    return pq;
}

inline Rgb scrgb(const uint16_t* codes, const TransferTable& table, bool hlg) noexcept {
    const float r = table[codes[0]], g = table[codes[1]], b = table[codes[2]];
    // HLG reference display: 1000 cd/m² peak, system gamma 1.2. scRGB 1.0 = 80 cd/m².
    const float gain = hlg ? 12.5f * std::pow(0.2627f*r + 0.6780f*g + 0.0593f*b, 0.2f) : 1.0f;
    return {gain*(1.660491f*r - 0.587641f*g - 0.072850f*b),
            gain*(-0.124550f*r + 1.132900f*g - 0.008350f*b),
            gain*(-0.018151f*r - 0.100579f*g + 1.118730f*b)};
}

inline Rgb tone_map(const Rgb& value) noexcept {
    // Luminance-based Reinhard shoulder with 203 cd/m² reference white, followed by sRGB encoding.
    const float y = std::max(0.0f, 0.2126f*value[0] + 0.7152f*value[1] + 0.0722f*value[2]);
    const float scale = 1.0f / (203.0f/80.0f + y);
    return {linear_to_srgb(value[0]*scale), linear_to_srgb(value[1]*scale), linear_to_srgb(value[2]*scale)};
}
} // namespace cn::app::preview::hdr
