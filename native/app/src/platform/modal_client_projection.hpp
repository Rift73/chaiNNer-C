#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cn::app {

// The origin is in unscaled local pixels. Preserve that point in screen space.
inline RECT scale_anchored_bounds(const RECT& resting, POINT origin, float scale) noexcept {
    const LONG x = resting.left + origin.x;
    const LONG y = resting.top + origin.y;
    const LONG left = x - std::lround(origin.x * scale);
    const LONG top = y - std::lround(origin.y * scale);
    return {
        left, top,
        std::max(left + 1L, x + std::lround((resting.right - x) * scale)),
        std::max(top + 1L, y + std::lround((resting.bottom - y) * scale)),
    };
}

// Both sizes describe zero-origin client spaces for the same window.
struct ModalClientProjection {
    SIZE layout;
    SIZE presented;

    bool scaled() const noexcept { return layout.cx != presented.cx || layout.cy != presented.cy; }

    RECT to_presented(RECT rect) const noexcept {
        return {
            project_edge(rect.left, layout.cx, presented.cx),
            project_edge(rect.top, layout.cy, presented.cy),
            project_edge(rect.right, layout.cx, presented.cx),
            project_edge(rect.bottom, layout.cy, presented.cy),
        };
    }

private:
    static LONG project_edge(LONG edge, LONG from, LONG to) noexcept {
        return from > 0 && to > 0 && from != to ? ::MulDiv(edge, to, from) : edge;
    }
};

} // namespace cn::app
