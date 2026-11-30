#pragma once

#include "core/viewport.hpp"
#include "preview/preview_types.hpp"

#include <cstdint>
#include <optional>

namespace cn::app::preview {

// Screen-space rectangle in pixels (top-left origin matching Win32 client coords & Vulkan NDC).
struct PaneRect {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;

    float width() const noexcept { return x1 > x0 ? (x1 - x0) : 0.0f; }
    float height() const noexcept { return y1 > y0 ? (y1 - y0) : 0.0f; }
    float center_x() const noexcept { return 0.5f * (x0 + x1); }
    float center_y() const noexcept { return 0.5f * (y0 + y1); }
    bool valid() const noexcept { return x1 > x0 && y1 > y0; }

    bool contains(float x, float y) const noexcept {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }

    bool operator==(const PaneRect& rhs) const noexcept {
        return x0 == rhs.x0 && y0 == rhs.y0 && x1 == rhs.x1 && y1 == rhs.y1;
    }
    bool operator!=(const PaneRect& rhs) const noexcept { return !(*this == rhs); }
};

// Inline viewers choose tiers in device pixels. Compare B uses the width it
// would occupy in A's aspect-ratio box at the node's requested preview width.
float inline_comparison_width_px(float requested_width, uint32_t a_width, uint32_t a_height,
                                uint32_t b_width, uint32_t b_height) noexcept;
bool inline_preview_is_pixelated(float requested_width, uint32_t texture_width, float graph_zoom) noexcept;

enum class PreviewZoomMode : uint8_t {
    Fit,        // Image fitted cleanly inside pane (tracks pane resizes automatically)
    ActualSize, // 1:1 true source pixels (1 source px == 1 physical device px)
    Custom,     // Explicit source-pixel scale and pan offset from pane center
};

// Resolved screen geometry for one frame of a preview pane.
struct PreviewLayout {
    bool valid = false;
    PaneRect pane_rect{};
    PaneRect image_rect{}; // full image bounds in screen coords (may extend outside pane_rect when zoomed)

    double source_scale = 1.0; // displayed pane units per 1 true source pixel
    double fit_scale = 1.0;    // source_scale corresponding to Fit mode
    double actual_scale = 1.0; // source_scale corresponding to 1:1 device-pixel scale
    double pan_x = 0.0;        // image center offset from pane center (screen px)
    double pan_y = 0.0;
    double dpi_scale = 1.0;    // device pixels per pane coordinate unit (1.0 when pane uses physical px)

    uint32_t source_width = 0;
    uint32_t source_height = 0;
};

struct SourcePixelCoord {
    double x = 0.0;   // continuous source coordinate in [0, source_width]
    double y = 0.0;   // continuous source coordinate in [0, source_height]
    uint32_t px = 0;  // integer pixel column in [0, source_width - 1]
    uint32_t py = 0;  // integer pixel row in [0, source_height - 1]
};

// Zoom/pan coordinate model for an image preview pane.
// Mirrors src/renderer/helpers/videoSeek.ts (zoomAt) & imageCompare.ts (realSizeView, isPixelated, realSizePercent).
class PreviewViewport {
public:
    static constexpr double kMaxZoomMultiplier = 32.0;

    PreviewViewport() noexcept = default;

    PreviewZoomMode mode() const noexcept { return mode_; }
    double custom_source_scale() const noexcept { return custom_source_scale_; }
    double pan_x() const noexcept { return pan_x_; }
    double pan_y() const noexcept { return pan_y_; }

    // Resets to Fit-to-pane centered view.
    void reset_fit() noexcept;

    // Switches to 1:1 true source scale (1 true source pixel == 1 physical device pixel),
    // keeping the point currently at the pane center anchored.
    bool set_actual_size_1to1(
        const PaneRect& pane,
        uint32_t source_width,
        uint32_t source_height,
        double dpi_scale = 1.0,
        bool clamp_pan = true
    ) noexcept;

    // Zooms by `factor` anchored around screen point (cursor_x, cursor_y) so the image
    // point beneath the cursor stays fixed. Returns true if state changed.
    bool zoom_at(
        const PaneRect& pane,
        uint32_t source_width,
        uint32_t source_height,
        double cursor_x,
        double cursor_y,
        double factor,
        double dpi_scale = 1.0,
        bool clamp_pan = true
    ) noexcept;

    // Pans the image by (dx, dy) screen pixels. Returns true if state changed.
    bool pan_by(
        const PaneRect& pane,
        uint32_t source_width,
        uint32_t source_height,
        double dx,
        double dy,
        double dpi_scale = 1.0,
        bool clamp_pan = true
    ) noexcept;

    // Computes current screen-space image rect and scales for rendering or hit testing.
    PreviewLayout resolve_layout(
        const PaneRect& pane,
        uint32_t source_width,
        uint32_t source_height,
        double dpi_scale = 1.0,
        bool clamp_pan = true
    ) const noexcept;

    // Recommended preview tier width (in physical device pixels) for current zoom/pane size.
    uint32_t recommended_tier_width_px(
        const PaneRect& pane,
        uint32_t source_width,
        uint32_t source_height,
        double dpi_scale = 1.0
    ) const noexcept;

    // True when nearest-neighbor sampling should be used (1 texture pixel covers >= 2 device pixels,
    // matching src/renderer/helpers/imageCompare.ts isPixelated).
    static bool is_pixelated(const PreviewLayout& layout, uint32_t texture_width) noexcept;

    // Rounded display percentage relative to true source dimensions (100 == 1:1 actual source scale).
    static int real_size_percent(const PreviewLayout& layout) noexcept;

    // Maps a screen point inside the pane & image back to true source pixel coordinates.
    static std::optional<SourcePixelCoord> screen_to_source_pixel(
        const PreviewLayout& layout,
        double screen_x,
        double screen_y
    ) noexcept;

    bool operator==(const PreviewViewport& rhs) const noexcept {
        return mode_ == rhs.mode_
            && custom_source_scale_ == rhs.custom_source_scale_
            && pan_x_ == rhs.pan_x_
            && pan_y_ == rhs.pan_y_;
    }
    bool operator!=(const PreviewViewport& rhs) const noexcept { return !(*this == rhs); }

private:
    PreviewZoomMode mode_ = PreviewZoomMode::Fit;
    double custom_source_scale_ = 1.0;
    double pan_x_ = 0.0;
    double pan_y_ = 0.0;
};

// Stock MaximizedImage's PanZoom stores magnification relative to fit and a
// translation in CSS pixels. Both survive resizing or replacing image A.
class MaximizedPreviewViewport {
public:
    const Viewport& view() const noexcept { return view_; }
    PreviewZoomMode mode() const noexcept { return view_.zoom == 1.0 ? PreviewZoomMode::Fit : PreviewZoomMode::Custom; }
    void reset_fit() noexcept { view_ = {}; }
    bool set_view(const Viewport& view) noexcept;
    bool set_actual_size_1to1(const PaneRect& pane, uint32_t source_width, uint32_t source_height) noexcept;
    bool pan_by(double dx_css, double dy_css) noexcept;
    PreviewLayout resolve_layout(const PaneRect& pane, uint32_t source_width, uint32_t source_height,
                                 double physical_pixels_per_css_pixel) const noexcept;
    static int real_size_percent(const PreviewLayout& layout) noexcept;

    // Cursor offsets from the picture area center, in CSS pixels.
    static bool zoom_around(Viewport& view, double cursor_x, double cursor_y, double factor) noexcept;

private:
    Viewport view_;
};

// Per-draw parameters for rendering the shared preview texture inside a pane or node card.
// Pure CPU description consumed by VulkanRenderer / VulkanPreviewRenderer.
struct PreviewDrawParams {
    uint32_t viewport_width = 0;
    uint32_t viewport_height = 0;
    PaneRect pane_rect{};
    PaneRect image_rect{};

    PreviewLayer layer = PreviewLayer::AboveChrome;
    PreviewBackdrop backdrop = PreviewBackdrop::Theme;
    bool image_has_alpha = false;
    bool nearest_filter = false;
    bool draw_empty_background = true;
    bool apply_scissor = true; // clips preview draw strictly to pane_rect
    bool checker_centered_on_image = false;

    float checker_size_px = 10.0f;
    float corner_radius_px = 0.0f;
    float border_width_px = 0.0f;
    float opacity = 1.0f;

    float theme_bg_color[4] = {0.118f, 0.133f, 0.165f, 1.0f};
    bool theme_bg_from_scene = false; // Match a native canvas fill on the same attachment.
    float border_color[4] = {0.25f, 0.29f, 0.36f, 1.0f};

    // An embedding canvas can clip the pane without changing the image's original placement.
    std::optional<PaneRect> scissor_rect;
};

// Convenience helper assembling PreviewDrawParams from a resolved PreviewLayout and texture metadata.
PreviewDrawParams make_preview_draw_params(
    uint32_t viewport_width,
    uint32_t viewport_height,
    const PreviewLayout& layout,
    const PreviewTextureMetadata& meta,
    PreviewBackdrop backdrop = PreviewBackdrop::Theme,
    bool draw_empty_background = true,
    float corner_radius_px = 0.0f,
    float border_width_px = 0.0f,
    PreviewLayer layer = PreviewLayer::AboveChrome,
    bool apply_scissor = true
) noexcept;

} // namespace cn::app::preview
