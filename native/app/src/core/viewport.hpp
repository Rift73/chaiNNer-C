#pragma once

#include <algorithm>
#include <cmath>

namespace cn::app {

// Exact ReactFlow viewport convention:
//   screen_x = world_x * zoom + x
//   screen_y = world_y * zoom + y
struct Viewport {
    double x = 0.0;
    double y = 0.0;
    double zoom = 1.0;

    static constexpr double kMinZoom = 0.125;
    static constexpr double kMaxZoom = 8.0;

    double world_to_screen_x(double wx) const noexcept { return wx * zoom + x; }
    double world_to_screen_y(double wy) const noexcept { return wy * zoom + y; }
    double screen_to_world_x(double sx) const noexcept { return (sx - x) / zoom; }
    double screen_to_world_y(double sy) const noexcept { return (sy - y) / zoom; }

    void pan_by(double dx, double dy) noexcept {
        x += dx;
        y += dy;
    }

    bool zoom_around(double screen_x, double screen_y, double factor) noexcept {
        const double next_zoom = std::clamp(zoom * factor, kMinZoom, kMaxZoom);
        if (std::abs(next_zoom - zoom) < 1e-12) {
            return false;
        }
        const double wx = screen_to_world_x(screen_x);
        const double wy = screen_to_world_y(screen_y);
        zoom = next_zoom;
        x = screen_x - wx * zoom;
        y = screen_y - wy * zoom;
        return true;
    }

    bool operator==(const Viewport& rhs) const noexcept {
        return x == rhs.x && y == rhs.y && zoom == rhs.zoom;
    }
    bool operator!=(const Viewport& rhs) const noexcept { return !(*this == rhs); }
};

// Geometric zoom with translation proportional to the change in scale. If both
// endpoints share a cursor anchor, every intermediate transform shares it too.
inline Viewport interpolate_viewport_zoom(const Viewport& from, const Viewport& to, double progress) noexcept {
    if (progress <= 0.0) return from;
    if (progress >= 1.0) return to;
    const double zoom_change = (to.zoom - from.zoom) / from.zoom;
    const double change = std::expm1(std::log1p(zoom_change) * progress);
    const double translation = zoom_change == 0.0 ? progress : change / zoom_change;
    return {std::lerp(from.x, to.x, translation), std::lerp(from.y, to.y, translation), from.zoom * (1.0 + change)};
}

} // namespace cn::app
