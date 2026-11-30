#include "preview/preview_viewport.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cn::app::preview {
namespace {

double safe_dpi(double dpi_scale) noexcept {
    if (!std::isfinite(dpi_scale) || dpi_scale <= 0.0) {
        return 1.0;
    }
    return dpi_scale;
}

bool valid_geometry(const PaneRect& pane, uint32_t source_width, uint32_t source_height) noexcept {
    return pane.valid() && source_width > 0u && source_height > 0u;
}

double compute_fit_scale(const PaneRect& pane, uint32_t source_width, uint32_t source_height) noexcept {
    const double sx = static_cast<double>(pane.width()) / static_cast<double>(source_width);
    const double sy = static_cast<double>(pane.height()) / static_cast<double>(source_height);
    return std::min(sx, sy);
}

void resolve_image_bounds(PreviewLayout& layout, double scale, double fit_scale, double pan_x, double pan_y) noexcept {
    const double half_width = 0.5 * (static_cast<double>(layout.source_width) * scale);
    const double half_height = 0.5 * (static_cast<double>(layout.source_height) * scale);
    const double cx = static_cast<double>(layout.pane_rect.center_x()) + pan_x;
    const double cy = static_cast<double>(layout.pane_rect.center_y()) + pan_y;
    layout.valid = true;
    layout.source_scale = scale;
    layout.fit_scale = fit_scale;
    layout.actual_scale = 1.0 / layout.dpi_scale;
    layout.pan_x = pan_x;
    layout.pan_y = pan_y;
    layout.image_rect = {static_cast<float>(cx - half_width), static_cast<float>(cy - half_height),
        static_cast<float>(cx + half_width), static_cast<float>(cy + half_height)};
}

void clamp_pan_offsets(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double scale,
    double& io_pan_x,
    double& io_pan_y
) noexcept {
    const double disp_w = static_cast<double>(source_width) * scale;
    const double disp_h = static_cast<double>(source_height) * scale;
    const double pane_w = static_cast<double>(pane.width());
    const double pane_h = static_cast<double>(pane.height());

    const double max_x = std::max(0.0, 0.5 * (disp_w - pane_w));
    const double max_y = std::max(0.0, 0.5 * (disp_h - pane_h));
    io_pan_x = std::clamp(io_pan_x, -max_x, max_x);
    io_pan_y = std::clamp(io_pan_y, -max_y, max_y);
}

} // namespace

void PreviewViewport::reset_fit() noexcept {
    mode_ = PreviewZoomMode::Fit;
    custom_source_scale_ = 1.0;
    pan_x_ = 0.0;
    pan_y_ = 0.0;
}

bool PreviewViewport::set_actual_size_1to1(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double dpi_scale,
    bool clamp_pan
) noexcept {
    if (!valid_geometry(pane, source_width, source_height)) {
        return false;
    }
    const double dpr = safe_dpi(dpi_scale);
    const PreviewLayout prev = resolve_layout(pane, source_width, source_height, dpr, clamp_pan);
    const double next_scale = 1.0 / dpr;

    double next_pan_x = 0.0;
    double next_pan_y = 0.0;
    if (prev.source_scale > 0.0) {
        const double ratio = next_scale / prev.source_scale;
        next_pan_x = prev.pan_x * ratio;
        next_pan_y = prev.pan_y * ratio;
    }
    if (clamp_pan) {
        clamp_pan_offsets(pane, source_width, source_height, next_scale, next_pan_x, next_pan_y);
    }

    const bool changed = (mode_ != PreviewZoomMode::ActualSize)
        || std::abs(custom_source_scale_ - next_scale) > 1e-12
        || std::abs(pan_x_ - next_pan_x) > 1e-9
        || std::abs(pan_y_ - next_pan_y) > 1e-9;

    mode_ = PreviewZoomMode::ActualSize;
    custom_source_scale_ = next_scale;
    pan_x_ = next_pan_x;
    pan_y_ = next_pan_y;
    return changed;
}

bool PreviewViewport::zoom_at(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double cursor_x,
    double cursor_y,
    double factor,
    double dpi_scale,
    bool clamp_pan
) noexcept {
    if (!valid_geometry(pane, source_width, source_height) || !std::isfinite(factor) || factor <= 0.0) {
        return false;
    }

    const double dpr = safe_dpi(dpi_scale);
    const PreviewLayout cur = resolve_layout(pane, source_width, source_height, dpr, clamp_pan);
    if (!cur.valid || cur.source_scale <= 0.0) {
        return false;
    }

    const double min_scale = std::max(1e-4, std::min(cur.fit_scale, cur.actual_scale));
    const double max_scale = std::max(cur.fit_scale, cur.actual_scale) * kMaxZoomMultiplier;

    const double target_scale = std::clamp(cur.source_scale * factor, min_scale, max_scale);
    if (std::abs(target_scale - cur.source_scale) < 1e-12) {
        return false;
    }

    // Snap cleanly back to Fit centered when zooming out to Fit scale from above.
    const double fit_tol = cur.fit_scale * 1e-4;
    if (factor < 1.0 && cur.source_scale > cur.fit_scale && std::abs(target_scale - cur.fit_scale) <= fit_tol) {
        reset_fit();
        return true;
    }

    const double px = cursor_x - static_cast<double>(pane.center_x());
    const double py = cursor_y - static_cast<double>(pane.center_y());
    const double ratio = target_scale / cur.source_scale;

    double next_pan_x = px - (px - cur.pan_x) * ratio;
    double next_pan_y = py - (py - cur.pan_y) * ratio;
    if (clamp_pan) {
        clamp_pan_offsets(pane, source_width, source_height, target_scale, next_pan_x, next_pan_y);
    }

    mode_ = PreviewZoomMode::Custom;
    custom_source_scale_ = target_scale;
    pan_x_ = next_pan_x;
    pan_y_ = next_pan_y;
    return true;
}

bool PreviewViewport::pan_by(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double dx,
    double dy,
    double dpi_scale,
    bool clamp_pan
) noexcept {
    if (!valid_geometry(pane, source_width, source_height) || (dx == 0.0 && dy == 0.0)) {
        return false;
    }
    if (!std::isfinite(dx) || !std::isfinite(dy)) {
        return false;
    }

    const double dpr = safe_dpi(dpi_scale);
    const PreviewLayout cur = resolve_layout(pane, source_width, source_height, dpr, clamp_pan);
    if (!cur.valid) {
        return false;
    }

    double next_pan_x = cur.pan_x + dx;
    double next_pan_y = cur.pan_y + dy;
    if (clamp_pan) {
        clamp_pan_offsets(pane, source_width, source_height, cur.source_scale, next_pan_x, next_pan_y);
    }

    if (std::abs(next_pan_x - cur.pan_x) < 1e-9 && std::abs(next_pan_y - cur.pan_y) < 1e-9) {
        return false;
    }

    if (mode_ == PreviewZoomMode::Fit) {
        mode_ = PreviewZoomMode::Custom;
        custom_source_scale_ = cur.source_scale;
    }
    pan_x_ = next_pan_x;
    pan_y_ = next_pan_y;
    return true;
}

PreviewLayout PreviewViewport::resolve_layout(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double dpi_scale,
    bool clamp_pan
) const noexcept {
    PreviewLayout out{};
    out.pane_rect = pane;
    out.source_width = source_width;
    out.source_height = source_height;
    out.dpi_scale = safe_dpi(dpi_scale);

    if (!valid_geometry(pane, source_width, source_height)) {
        return out;
    }

    const double fit_s = compute_fit_scale(pane, source_width, source_height);
    const double actual_s = 1.0 / out.dpi_scale;
    double scale = fit_s;
    double px = 0.0;
    double py = 0.0;

    switch (mode_) {
        case PreviewZoomMode::Fit:
            scale = fit_s;
            px = 0.0;
            py = 0.0;
            break;
        case PreviewZoomMode::ActualSize:
            scale = actual_s;
            px = pan_x_;
            py = pan_y_;
            break;
        case PreviewZoomMode::Custom: {
            const double min_s = std::max(1e-4, std::min(fit_s, actual_s));
            const double max_s = std::max(fit_s, actual_s) * kMaxZoomMultiplier;
            scale = std::clamp(custom_source_scale_, min_s, max_s);
            px = pan_x_;
            py = pan_y_;
            break;
        }
    }

    if (clamp_pan) {
        clamp_pan_offsets(pane, source_width, source_height, scale, px, py);
    }

    resolve_image_bounds(out, scale, fit_s, px, py);
    return out;
}

bool MaximizedPreviewViewport::set_view(const Viewport& view) noexcept {
    if (view_ == view) return false;
    view_ = view;
    return true;
}

bool MaximizedPreviewViewport::zoom_around(Viewport& view, double cursor_x, double cursor_y, double factor) noexcept {
    if (std::isnan(factor) || factor < 0.0) return false;
    const double minimum = std::min(1.0, view.zoom);
    const double scale = std::clamp(view.zoom * factor, minimum, 32.0);
    if (scale == 1.0) {
        if (view == Viewport{}) return false;
        view = {};
        return true;
    }
    if (view.zoom == scale) return false;
    const double ratio = scale / view.zoom;
    view = {cursor_x - (cursor_x - view.x) * ratio, cursor_y - (cursor_y - view.y) * ratio, scale};
    return true;
}

bool MaximizedPreviewViewport::set_actual_size_1to1(
    const PaneRect& pane, uint32_t source_width, uint32_t source_height
) noexcept {
    if (!valid_geometry(pane, source_width, source_height)) return false;
    // The pane rectangle is in physical pixels, so actual size is one source pixel per pane pixel.
    const double scale = 1.0 / compute_fit_scale(pane, source_width, source_height);
    const double factor = scale / view_.zoom;
    if (scale >= 1.0) return zoom_around(view_, 0.0, 0.0, factor);
    return set_view({view_.x * factor, view_.y * factor, scale});
}

bool MaximizedPreviewViewport::pan_by(double dx_css, double dy_css) noexcept {
    if (view_.zoom == 1.0 || (dx_css == 0.0 && dy_css == 0.0)) return false;
    view_.pan_by(dx_css, dy_css);
    return true;
}

PreviewLayout MaximizedPreviewViewport::resolve_layout(
    const PaneRect& pane, uint32_t source_width, uint32_t source_height, double physical_pixels_per_css_pixel
) const noexcept {
    PreviewLayout out{};
    out.pane_rect = pane;
    out.source_width = source_width;
    out.source_height = source_height;
    if (!valid_geometry(pane, source_width, source_height)) return out;
    const double fit = compute_fit_scale(pane, source_width, source_height);
    resolve_image_bounds(out, fit * view_.zoom, fit,
        view_.x * physical_pixels_per_css_pixel, view_.y * physical_pixels_per_css_pixel);
    return out;
}

int MaximizedPreviewViewport::real_size_percent(const PreviewLayout& layout) noexcept {
    if (!layout.valid) return 100;
    const double upper = static_cast<double>(std::numeric_limits<int>::max());
    return static_cast<int>(std::lround(std::min(layout.source_scale * 100.0, upper)));
}

uint32_t PreviewViewport::recommended_tier_width_px(
    const PaneRect& pane,
    uint32_t source_width,
    uint32_t source_height,
    double dpi_scale
) const noexcept {
    if (!pane.valid()) {
        return 1024u;
    }
    const double dpr = safe_dpi(dpi_scale);
    if (source_width == 0u || source_height == 0u) {
        const double est = std::ceil(static_cast<double>(pane.width()) * dpr);
        return static_cast<uint32_t>(std::clamp(est, 1.0, 65536.0));
    }
    const PreviewLayout layout = resolve_layout(pane, source_width, source_height, dpr, true);
    if (!layout.valid) {
        return 1024u;
    }
    const double disp_device_w = static_cast<double>(layout.image_rect.width()) * dpr;
    if (disp_device_w >= static_cast<double>(source_width)) {
        return 0u; // request largest eligible tier (up to full-size)
    }
    return static_cast<uint32_t>(std::clamp(std::ceil(disp_device_w), 1.0, 65536.0));
}

bool PreviewViewport::is_pixelated(const PreviewLayout& layout, uint32_t texture_width) noexcept {
    if (!layout.valid || texture_width == 0u) {
        return false;
    }
    const double display_device_w = static_cast<double>(layout.image_rect.width()) * layout.dpi_scale;
    return display_device_w >= 2.0 * static_cast<double>(texture_width);
}

float inline_comparison_width_px(float requested_width, uint32_t a_width, uint32_t a_height,
                                uint32_t b_width, uint32_t b_height) noexcept {
    if (a_width == 0u || a_height == 0u || b_width == 0u || b_height == 0u) return requested_width;
    const double relative = (static_cast<double>(a_height) * b_width) / (static_cast<double>(a_width) * b_height);
    return static_cast<float>(static_cast<double>(requested_width) * std::min(1.0, relative));
}

bool inline_preview_is_pixelated(float requested_width, uint32_t texture_width, float graph_zoom) noexcept {
    constexpr float kStockPreviewWidth = 216.0f;
    return graph_zoom > 1.0f && requested_width > kStockPreviewWidth
        && texture_width != 0u && static_cast<float>(texture_width) < requested_width;
}

int PreviewViewport::real_size_percent(const PreviewLayout& layout) noexcept {
    if (!layout.valid || layout.source_width == 0u) {
        return 100;
    }
    const double pct = layout.source_scale * layout.dpi_scale * 100.0;
    if (!std::isfinite(pct)) {
        return 100;
    }
    return static_cast<int>(std::llround(std::clamp(pct, 1.0, 100000.0)));
}

std::optional<SourcePixelCoord> PreviewViewport::screen_to_source_pixel(
    const PreviewLayout& layout,
    double screen_x,
    double screen_y
) noexcept {
    if (!layout.valid || layout.source_width == 0u || layout.source_height == 0u) {
        return std::nullopt;
    }
    const double img_w = static_cast<double>(layout.image_rect.width());
    const double img_h = static_cast<double>(layout.image_rect.height());
    if (img_w <= 0.0 || img_h <= 0.0) {
        return std::nullopt;
    }
    if (screen_x < static_cast<double>(layout.pane_rect.x0)
        || screen_x > static_cast<double>(layout.pane_rect.x1)
        || screen_y < static_cast<double>(layout.pane_rect.y0)
        || screen_y > static_cast<double>(layout.pane_rect.y1)) {
        return std::nullopt;
    }
    const double u = (screen_x - static_cast<double>(layout.image_rect.x0)) / img_w;
    const double v = (screen_y - static_cast<double>(layout.image_rect.y0)) / img_h;
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        return std::nullopt;
    }
    const double sx = u * static_cast<double>(layout.source_width);
    const double sy = v * static_cast<double>(layout.source_height);
    const uint32_t ix = static_cast<uint32_t>(
        std::clamp(std::floor(sx), 0.0, static_cast<double>(layout.source_width - 1u))
    );
    const uint32_t iy = static_cast<uint32_t>(
        std::clamp(std::floor(sy), 0.0, static_cast<double>(layout.source_height - 1u))
    );
    return SourcePixelCoord{sx, sy, ix, iy};
}

PreviewDrawParams make_preview_draw_params(
    uint32_t viewport_width,
    uint32_t viewport_height,
    const PreviewLayout& layout,
    const PreviewTextureMetadata& meta,
    PreviewBackdrop backdrop,
    bool draw_empty_background,
    float corner_radius_px,
    float border_width_px,
    PreviewLayer layer,
    bool apply_scissor
) noexcept {
    PreviewDrawParams p{};
    p.viewport_width = viewport_width;
    p.viewport_height = viewport_height;
    p.pane_rect = layout.pane_rect;
    p.image_rect = layout.image_rect;
    p.layer = layer;
    p.backdrop = backdrop;
    p.image_has_alpha = meta.has_alpha || (meta.source_channels == 4u);
    p.nearest_filter = PreviewViewport::is_pixelated(layout, meta.texture_width);
    p.draw_empty_background = draw_empty_background;
    p.apply_scissor = apply_scissor;
    p.corner_radius_px = corner_radius_px;
    p.border_width_px = border_width_px;
    return p;
}

} // namespace cn::app::preview
