#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace cn::app {

// For a physical vertical wheel, Chromium uses Ctrl for a zoom request and Shift for horizontal scrolling.
inline bool wheel_scrolls_vertical_pane(UINT key_state) noexcept {
    return (key_state & (MK_SHIFT | MK_CONTROL)) == 0;
}

struct WindowsWheelDelta {
    double amount; // DIPs or page fractions, positive down or right.
    bool by_page;
};

inline WindowsWheelDelta windows_wheel_delta(int raw_delta, bool horizontal = false) noexcept {
    UINT units = horizontal ? 1u : 3u;
    ::SystemParametersInfoW(horizontal ? SPI_GETWHEELSCROLLCHARS : SPI_GETWHEELSCROLLLINES, 0, &units, 0);
    const double ticks = (horizontal ? 1.0 : -1.0) * raw_delta / WHEEL_DELTA;
    // Chromium's Windows wheel builder maps the default three lines to 100 DIPs.
    if (!horizontal && units == WHEEL_PAGESCROLL) return {ticks, true};
    return {ticks * units * (100.0 / 3.0), false};
}

} // namespace cn::app
