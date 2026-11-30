#pragma once

#include "render/frame_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace cn::app {

// Inputs for building the stock startup splash scene (mirrors src/renderer/main.tsx
// and src/renderer/components/chaiNNerLogo.tsx).
struct StartupSplashParams {
    uint32_t viewport_width = 1600u;
    uint32_t viewport_height = 1000u;
    uint32_t content_top = 0u;
    float scale = 1.0f; // monitor_scale * renderer_zoom_factor
    double overall_progress = 0.0;              // Displayed red stroke fraction inside ChaiNNerLogo
    std::optional<double> status_progress;      // Bar shows only for positive progress
    float dash_phase = 0.0f;                    // [0, 1) continuous 0.5s linear logo-dashdraw loop
    std::string status_text;                    // exact localized stock status string (e.g. "Loading...")
    uint64_t bg_texture_generation = 0u;        // non-zero when kSplashBgTextureSlot is uploaded
    uint64_t front_texture_generation = 0u;     // non-zero when kSplashFrontTextureSlot is uploaded
};

// ChaiNNerLogo's 250 ms ease-in-out transition for stroke-dashoffset.
class StartupSplashProgress {
public:
    double sample(double target, uint64_t now_ms) noexcept;
    double displayed() const noexcept { return displayed_; }

private:
    double start_ = 0.0;
    double target_ = 0.0;
    double displayed_ = 0.0;
    uint64_t start_ms_ = 0u;
};

// Startup splash stack geometry in physical pixels.
struct StartupSplashLayout {
    preview::PaneRect logo_rect{};
    preview::PaneRect svg_rect{};
    preview::PaneRect text_rect{};
    preview::PaneRect progress_rect{};
    float font_px = 16.0f;
    float svg_scale = 1.0f;
};

StartupSplashLayout compute_startup_splash_layout(
    uint32_t viewport_width,
    uint32_t viewport_height,
    float scale,
    size_t status_line_count = 1u
) noexcept;

FrameScene build_startup_splash_scene(
    const FontAtlas& font,
    const StartupSplashParams& params,
    const ThemePalette& theme
);

} // namespace cn::app
