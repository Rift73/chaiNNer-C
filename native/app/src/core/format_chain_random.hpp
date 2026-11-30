#pragma once

#include <cstddef>
#include <cstdint>

namespace cn::app::format_chain_detail {

// ELK's layered phases share the Java Random sequence across components.
class LayoutRandom {
public:
    explicit LayoutRandom(uint64_t seed) { reset(seed); }

    void reset(uint64_t seed) { state_ = (seed ^ kMultiplier) & kMask; }
    uint64_t seed() const { return state_ ^ kMultiplier; }
    uint64_t bits(unsigned count) {
        state_ = (state_ * kMultiplier + 11u) & kMask;
        return state_ >> (48u - count);
    }
    size_t index(size_t count) {
        const uint64_t draw = bits(31);
        if ((count & (count - 1)) == 0) return static_cast<size_t>((count * draw) >> 31u);
        return static_cast<size_t>(draw % count);
    }
    uint64_t next_long() {
        const auto high = bits(32);
        const auto low = bits(32);
        // The low half of Java Random.nextLong() is a signed int.
        return (high << 32u) + low - ((low >> 31u) << 32u);
    }
    double fraction() { return static_cast<double>(bits(24)) / 16777216.0; }
    double precise_fraction() {
        const auto high = bits(26);
        return static_cast<double>((high << 27u) + bits(27)) / 9007199254740992.0;
    }

private:
    static constexpr uint64_t kMultiplier = 0x5DEECE66Dull;
    static constexpr uint64_t kMask = (1ull << 48u) - 1u;
    uint64_t state_ = 0;
};

} // namespace cn::app::format_chain_detail
