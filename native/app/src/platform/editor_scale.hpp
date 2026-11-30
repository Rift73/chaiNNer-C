#pragma once

#include <algorithm>
#include <cmath>

namespace cn::app {

// Electron's View menu uses half-level steps. The levels correspond to the
// limits Chromium applies to the page zoom factor, not the graph viewport.
inline double clamp_editor_zoom_level(double level) noexcept {
    static const double min_level = std::log(0.25) / std::log(1.2);
    static const double max_level = std::log(5.0) / std::log(1.2);
    return std::isfinite(level) ? std::clamp(level, min_level, max_level) : 0.0;
}

inline float editor_zoom_factor(double level) noexcept {
    return static_cast<float>(std::pow(1.2, level));
}

// Native replacements for renderer dialogs use the actual monitor DPI and
// the editor zoom factor. OS dialogs still take their DPI from Windows.
inline unsigned editor_css_dpi(unsigned monitor_dpi, float zoom_factor) noexcept {
    return static_cast<unsigned>(std::lround(static_cast<float>(monitor_dpi ? monitor_dpi : 96u) * zoom_factor));
}

} // namespace cn::app
