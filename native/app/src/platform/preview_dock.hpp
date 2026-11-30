#pragma once

#include "preview/preview_host.hpp"
#include "preview/preview_types.hpp"
#include "preview/preview_viewport.hpp"
#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"
#include "render/stock_icons.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>

namespace cn::app {

enum class PreviewDockButton : uint8_t {
    None,
    Fit,
    Actual,
    PrevOutput,
    NextOutput,
    Backdrop,
    Hide,
    Fullscreen,
    PickA,
    PickB,
    Swap,
};

inline constexpr bool is_comparison_select(PreviewDockButton button) noexcept {
    return button == PreviewDockButton::PickA || button == PreviewDockButton::PickB;
}

inline constexpr size_t kPreviewDockButtonCount = static_cast<size_t>(PreviewDockButton::Swap) + 1u;
using ViewerButtonTints = std::array<PreviewButtonTint, kPreviewDockButtonCount>;

struct PreviewHeaderButtonRect {
    PreviewDockButton action = PreviewDockButton::None;
    preview::PaneRect rect{};
    const char* label = "";
    bool enabled = true;
    bool active = false;
};

struct PreviewDockLayout {
    static constexpr float kHeaderHeight = 34.0f;
    static constexpr float kFooterHeightCompact = 42.0f;
    static constexpr float kFooterHeightExpanded = 58.0f;
    static constexpr float kMinPaneWidth = 240.0f;
    static constexpr float kMinCanvasWidth = 260.0f;
    static constexpr float kSplitterHalfWidth = 4.0f;

    bool visible = false;
    bool maximized = false;
    bool has_reason_line = false;
    preview::PaneRect outer_rect{};
    preview::PaneRect splitter_rect{};
    preview::PaneRect header_rect{};
    preview::PaneRect image_rect{};
    preview::PaneRect footer_rect{};
    float canvas_width = 0.0f;
    float scale = 1.0f;

    std::array<PreviewHeaderButtonRect, 6> buttons{};

    bool contains_outer(float x, float y) const noexcept {
        return visible && outer_rect.contains(x, y);
    }
    bool contains_splitter(float x, float y) const noexcept {
        return visible && splitter_rect.contains(x, y);
    }
    bool contains_image(float x, float y) const noexcept {
        return visible && image_rect.contains(x, y);
    }

    PreviewDockButton hit_test_button(float x, float y) const noexcept {
        if (!visible || !header_rect.contains(x, y)) {
            return PreviewDockButton::None;
        }
        for (const auto& b : buttons) {
            if (b.enabled && b.rect.contains(x, y)) {
                return b.action;
            }
        }
        return PreviewDockButton::None;
    }
};

inline bool preview_has_footer_reason(const preview::PreviewDisplayInfo& info) noexcept {
    return !info.resolution_reason.empty() || !info.preview_unavailable.empty();
}

inline void layout_preview_surface(PreviewDockLayout& lay, const preview::PreviewDisplayInfo& info) noexcept {
    const auto& bounds = lay.outer_rect;
    const float scale = lay.scale;
    lay.has_reason_line = preview_has_footer_reason(info);
    const float footer_h = scale * (lay.has_reason_line
        ? PreviewDockLayout::kFooterHeightExpanded
        : PreviewDockLayout::kFooterHeightCompact);
    lay.header_rect = {bounds.x0, bounds.y0, bounds.x1, bounds.y0 + PreviewDockLayout::kHeaderHeight * scale};
    lay.footer_rect = {bounds.x0, bounds.y1 - footer_h, bounds.x1, bounds.y1};
    lay.image_rect = {
        bounds.x0 + 6.0f * scale,
        lay.header_rect.y1 + 4.0f * scale,
        bounds.x1 - 6.0f * scale,
        lay.footer_rect.y0 - 4.0f * scale
    };

    // Compact right-aligned header buttons: [Fit] [1:1] [<] [>] [BG] [X]
    const float btn_y0 = lay.header_rect.y0 + 5.0f * scale;
    const float btn_y1 = lay.header_rect.y1 - 5.0f * scale;
    const float gap = 4.0f * scale;
    float right_x = bounds.x1 - 6.0f * scale;

    auto place_right = [&](PreviewDockButton act, const char* lbl, float w, bool en, bool active) {
        PreviewHeaderButtonRect br{};
        br.action = act;
        br.label = lbl;
        br.enabled = en;
        br.active = active;
        br.rect = {right_x - w * scale, btn_y0, right_x, btn_y1};
        right_x = br.rect.x0 - gap;
        return br;
    };

    const bool multi_out = info.available_outputs.size() > 1u;
    lay.buttons[5] = place_right(PreviewDockButton::Hide, "X", 24.0f, true, false);
    lay.buttons[4] = place_right(PreviewDockButton::Backdrop, "BG", 30.0f, true, info.backdrop != preview::PreviewBackdrop::Theme);
    if (!lay.maximized) {
        lay.buttons[3] = place_right(PreviewDockButton::NextOutput, ">", 22.0f, multi_out, false);
        lay.buttons[2] = place_right(PreviewDockButton::PrevOutput, "<", 22.0f, multi_out, false);
    }
    lay.buttons[1] = place_right(
        PreviewDockButton::Actual, "1:1", 32.0f, info.has_image,
        info.has_image && info.zoom_mode == preview::PreviewZoomMode::ActualSize
    );
    lay.buttons[0] = place_right(
        PreviewDockButton::Fit, "Fit", 30.0f, info.has_image,
        info.has_image && info.zoom_mode == preview::PreviewZoomMode::Fit
    );
}

inline PreviewDockLayout compute_preview_dock_layout(
    const preview::PaneRect& area,
    bool pane_open,
    float preferred_pane_dip,
    bool has_error_banner,
    const preview::PreviewDisplayInfo& info,
    float scale
) noexcept {
    PreviewDockLayout lay{};
    lay.scale = scale;
    const float vw = area.x1;
    lay.canvas_width = area.width();
    const float top_y = area.y0 + (has_error_banner ? 42.0f * scale : 0.0f);
    const float bot_y = area.y1;
    const float footer_h = preview_has_footer_reason(info)
        ? PreviewDockLayout::kFooterHeightExpanded : PreviewDockLayout::kFooterHeightCompact;
    if (!pane_open
        || area.width() < (PreviewDockLayout::kMinPaneWidth + PreviewDockLayout::kMinCanvasWidth) * scale
        || bot_y - top_y < (PreviewDockLayout::kHeaderHeight + footer_h + 40.0f) * scale) {
        return lay;
    }

    const float min_pane_w = PreviewDockLayout::kMinPaneWidth * scale;
    const float max_pane_w = std::max(min_pane_w, area.width() - PreviewDockLayout::kMinCanvasWidth * scale);
    const float pane_w = std::clamp(preferred_pane_dip * scale, min_pane_w, max_pane_w);
    const float x0 = vw - pane_w;
    lay.visible = true;
    lay.canvas_width = x0 - area.x0;
    lay.outer_rect = {x0, top_y, vw, bot_y};
    lay.splitter_rect = {x0 - PreviewDockLayout::kSplitterHalfWidth * scale, top_y,
        x0 + PreviewDockLayout::kSplitterHalfWidth * scale, bot_y};
    layout_preview_surface(lay, info);
    return lay;
}

inline constexpr float kMaximizedPreviewCaptionSize = 14.0f;

inline PreviewDockLayout compute_maximized_preview_layout(
    const preview::PaneRect& bounds, float scale, float size_caption_width
) noexcept {
    PreviewDockLayout lay{};
    lay.visible = bounds.valid();
    lay.maximized = true;
    lay.scale = scale;
    lay.outer_rect = bounds;
    lay.header_rect = {bounds.x0, bounds.y0, bounds.x1, bounds.y0 + 40.0f * scale};
    lay.image_rect = {bounds.x0, lay.header_rect.y1, bounds.x1, bounds.y1};
    float right = bounds.x1 - 8.0f * scale;
    const float button_size = 32.0f * scale;
    auto place = [&](size_t i, PreviewDockButton action, float width) {
        lay.buttons[i] = {action,
            {right - width, bounds.y0 + 4.0f * scale, right, bounds.y0 + 36.0f * scale},
            "", true, false};
        right = lay.buttons[i].rect.x0 - 8.0f * scale;
    };
    place(5u, PreviewDockButton::Hide, button_size);
    place(4u, PreviewDockButton::Fullscreen, button_size);
    place(3u, PreviewDockButton::Fit, button_size);
    place(2u, PreviewDockButton::Backdrop, button_size);
    if (size_caption_width > 0.0f) {
        place(0u, PreviewDockButton::Actual, std::max(button_size, size_caption_width + 24.0f * scale));
    }
    return lay;
}

inline void append_viewer_rect(
    std::vector<RectInstance>& rects, const preview::PaneRect& rect,
    float red, float green, float blue, float alpha = 1.0f, float corner = 0.0f
) {
    if (!rect.valid()) return;
    rects.push_back({{rect.x0, rect.y0, rect.x1, rect.y1}, {red, green, blue, alpha}, {},
        {corner, 0.0f, 1.0f, 0.0f}});
}

inline void append_viewer_label(
    FrameScene& scene, const FontAtlas& font, std::string_view label,
    const preview::PaneRect& rect, float size, RgbaColor ink, TextWeight weight = TextWeight::Regular
) {
    if (label.empty() || size < 5.0f || !rect.valid()) return;
    const float line_h = (font.base_px > 0.0f && font.line_height > 0.0f)
        ? (font.line_height * (size / font.base_px))
        : (size * 1.36f);
    UiTextStyle style{};
    style.weight = weight;
    style.align = TextAlign::Center;
    style.ellipsis = TextEllipsisMode::None;
    append_chrome_text(
        scene, font, label,
        rect.center_x(),
        rect.center_y() - line_h * 0.5f,
        size, ink.r, ink.g, ink.b, ink.a,
        style
    );
}

inline void append_viewer_icon(
    FrameScene& scene, const FontAtlas& font, PreviewDockButton action, const preview::PaneRect& rect,
    float scale, RgbaColor ink, bool fullscreen
) {
    std::string_view icon;
    switch (action) {
        case PreviewDockButton::Backdrop: icon = "MdContrast"; break;
        case PreviewDockButton::Fit: icon = "MdFitScreen"; break;
        case PreviewDockButton::Fullscreen: icon = fullscreen ? "MdFullscreenExit" : "MdFullscreen"; break;
        case PreviewDockButton::Hide: icon = "MdClose"; break;
        default: return;
    }
    const float half = 7.0f * scale;
    const float x = rect.center_x();
    const float y = rect.center_y();
    append_stock_icon(scene.chrome_glyphs, font, icon, {x - half, y - half, x + half, y + half},
        {ink.r, ink.g, ink.b, ink.a});
}

inline void append_maximized_preview_chrome(
    FrameScene& scene, const FontAtlas& font, const PreviewDockLayout& layout,
    const preview::PreviewDisplayInfo& info, const ViewerButtonTints& tints, float scale,
    const ThemePalette& theme, bool fullscreen, std::string_view size_caption
) {
    if (!scene.chrome_rects.empty() || !scene.chrome_glyphs.empty() || !scene.chrome_text_runs.empty()) {
        scene.chrome_z_layers.push_back({
            scene.chrome_rects.size(),
            scene.chrome_glyphs.size(),
            scene.chrome_text_runs.size(),
        });
    }
    const auto background = theme.window_bg;
    const auto ink = theme.is_light ? theme.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f};
    append_viewer_rect(scene.chrome_rects, layout.header_rect, background.r, background.g, background.b);
    if (!info.has_image) {
        append_viewer_rect(scene.chrome_rects, layout.image_rect, background.r, background.g, background.b);
        append_viewer_label(scene, font, info.is_loading ? "Loading image..." : "Image not available.",
            layout.image_rect, 14.0f * scale, ink);
    }
    for (const auto& button : layout.buttons) {
        if (!button.rect.valid() || !button.enabled) continue;
        const auto fill = preview_ghost_background(theme, false, tints[static_cast<size_t>(button.action)]);
        if (fill.a > 0.0f) append_viewer_rect(scene.chrome_rects, button.rect, fill.r, fill.g, fill.b, fill.a, 6.0f * scale);
        if (button.action == PreviewDockButton::Actual) {
            // Bundled Open Sans uses tabular lining digits by default.
            append_viewer_label(scene, font, size_caption, button.rect,
                kMaximizedPreviewCaptionSize * scale, ink, TextWeight::SemiBold);
        } else {
            append_viewer_icon(scene, font, button.action, button.rect, scale, ink, fullscreen);
        }
    }
}

inline const char* preview_backdrop_name(preview::PreviewBackdrop b) noexcept {
    switch (b) {
        case preview::PreviewBackdrop::Theme: return "Theme";
        case preview::PreviewBackdrop::White: return "White";
        case preview::PreviewBackdrop::Black: return "Black";
        case preview::PreviewBackdrop::Checker: return "Checker";
        case preview::PreviewBackdrop::DarkChecker: return "Dark Checker";
        case preview::PreviewBackdrop::Transparent: return "Transparent";
    }
    return "Theme";
}

// Appends the docked preview pane chrome (opaque frame, splitter border, header bar + buttons,
// empty-state message when no image is ready, and readable Node ID + source dimensions footer)
// into FrameScene::chrome_rects / chrome_glyphs.
// Rendered in Pass 3 immediately beneath VulkanRenderer's Pass 4 AboveChrome preview image quad.
inline void append_preview_dock_chrome(
    FrameScene& scene,
    const FontAtlas& font,
    const PreviewDockLayout& lay,
    const preview::PreviewDisplayInfo& info,
    std::string_view display_node_title,
    PreviewDockButton hovered,
    PreviewDockButton pressed,
    const ThemePalette* theme_opt = nullptr
) {
    if (!lay.visible) {
        return;
    }
    const float scale = lay.scale;
    const ThemePalette* active_theme = theme_opt;
    ThemePalette fallback_theme;
    if (!active_theme) {
        fallback_theme = resolve_theme_palette("default-dark", false);
        active_theme = &fallback_theme;
    }
    const ThemePalette& theme = *active_theme;

    // Flush any earlier chrome (such as an error banner) beneath this opaque preview panel / modal backdrop.
    scene.chrome_z_layers.push_back({
        scene.chrome_rects.size(),
        scene.chrome_glyphs.size(),
        scene.chrome_text_runs.size(),
    });

    auto push_rect = [&](
        float x0, float y0, float x1, float y1,
        float fr, float fg, float fb, float fa,
        float br = 0.0f, float bg = 0.0f, float bb = 0.0f, float ba = 0.0f,
        float radius = 0.0f, float border_w = 0.0f
    ) {
        if (x1 <= x0 || y1 <= y0) return;
        RectInstance r{};
        r.bounds[0] = x0; r.bounds[1] = y0; r.bounds[2] = x1; r.bounds[3] = y1;
        r.fill[0] = fr; r.fill[1] = fg; r.fill[2] = fb; r.fill[3] = fa;
        r.border[0] = br; r.border[1] = bg; r.border[2] = bb; r.border[3] = ba;
        r.params[0] = radius; r.params[1] = border_w; r.params[2] = 1.0f; r.params[3] = 0.0f;
        scene.chrome_rects.push_back(r);
    };

    // Opaque docked panel backdrop (masks underlying graph nodes cleanly).
    push_rect(
        lay.outer_rect.x0, lay.outer_rect.y0, lay.outer_rect.x1, lay.outer_rect.y1,
        theme.node_selector_bg.r, theme.node_selector_bg.g, theme.node_selector_bg.b, 1.0f,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
        0.0f, scale
    );

    // Visible left splitter accent line.
    push_rect(
        lay.outer_rect.x0, lay.outer_rect.y0, lay.outer_rect.x0 + 2.0f * scale, lay.outer_rect.y1,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f
    );

    // Header bar.
    push_rect(
        lay.header_rect.x0 + scale, lay.header_rect.y0, lay.header_rect.x1, lay.header_rect.y1,
        theme.header_bg.r, theme.header_bg.g, theme.header_bg.b, 1.0f,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
        0.0f, scale
    );

    const float title_max_w = std::max(0.0f, lay.buttons[0].rect.x0 - (lay.header_rect.x0 + 14.0f * scale));
    std::string header_title = lay.maximized ? "Image preview" : info.auto_follow ? "Preview (Auto)" : "Preview (Pinned)";
    if (info.is_upgrading) {
        header_title += " [Upgrading...]";
    } else if (info.is_loading && !info.has_image) {
        header_title += " [Loading...]";
    }
    UiTextStyle hdr_style{};
    hdr_style.role = TextFontRole::Heading;
    hdr_style.weight = TextWeight::SemiBold;
    hdr_style.align = TextAlign::Left;
    hdr_style.max_width = title_max_w;
    append_chrome_text(
        scene, font,
        header_title,
        lay.header_rect.x0 + 10.0f * scale,
        lay.header_rect.y0 + 9.0f * scale,
        13.0f * scale,
        theme.fg_000.r, theme.fg_000.g, theme.fg_000.b, 1.0f,
        hdr_style
    );

    for (const auto& b : lay.buttons) {
        if (!b.rect.valid()) continue;
        const bool is_hov = (hovered == b.action && b.enabled);
        const bool is_prs = (pressed == b.action && b.enabled);
        float fr = theme.bg_700.r, fg = theme.bg_700.g, fb = theme.bg_700.b;
        float tr = theme.fg_000.r, tg = theme.fg_000.g, tb = theme.fg_000.b;
        if (b.active && b.enabled) {
            fr = theme.accent.r; fg = theme.accent.g; fb = theme.accent.b;
            tr = theme.accent_fg.r; tg = theme.accent_fg.g; tb = theme.accent_fg.b;
        }
        if (is_prs) {
            fr = theme.bg_800.r; fg = theme.bg_800.g; fb = theme.bg_800.b;
            tr = theme.fg_000.r; tg = theme.fg_000.g; tb = theme.fg_000.b;
        } else if (is_hov) {
            if (b.active) {
                fr = theme.accent_hover.r; fg = theme.accent_hover.g; fb = theme.accent_hover.b;
            } else {
                fr = theme.bg_600.r; fg = theme.bg_600.g; fb = theme.bg_600.b;
            }
        }
        push_rect(
            b.rect.x0, b.rect.y0, b.rect.x1, b.rect.y1,
            fr, fg, fb, b.enabled ? 1.0f : 0.42f,
            theme.divider.r, theme.divider.g, theme.divider.b, b.enabled ? 0.85f : 0.30f,
            4.0f * scale, scale
        );
        UiTextStyle btn_style{};
        btn_style.role = TextFontRole::Body;
        btn_style.weight = TextWeight::Medium;
        btn_style.align = TextAlign::Center;
        btn_style.ellipsis = TextEllipsisMode::None;
        append_chrome_text(
            scene, font,
            b.label,
            b.rect.center_x(),
            b.rect.y0 + (b.rect.height() - 12.0f * scale) * 0.45f,
            11.5f * scale,
            tr, tg, tb, b.enabled ? 1.0f : 0.45f,
            btn_style
        );
    }

    // Image interior frame (drawn beneath Pass 4 preview quad; stays visible when empty).
    push_rect(
        lay.image_rect.x0, lay.image_rect.y0, lay.image_rect.x1, lay.image_rect.y1,
        theme.window_bg.r, theme.window_bg.g, theme.window_bg.b, 1.0f,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
        4.0f * scale, scale
    );
    if (!info.has_image) {
        std::string empty_msg;
        bool is_err = false;
        if (!info.preview_unavailable.empty()) {
            empty_msg = "Preview unavailable: " + info.preview_unavailable;
            is_err = true;
        } else if (!info.last_error.empty()) {
            empty_msg = "Preview error: " + info.last_error;
            is_err = true;
        } else if (info.is_loading) {
            if (info.source_width > 0u && info.source_height > 0u) {
                empty_msg = "Loading preview (" + std::to_string(info.source_width)
                    + "x" + std::to_string(info.source_height) + ")...";
            } else {
                empty_msg = "Loading preview...";
            }
        } else {
            empty_msg = "No preview image yet - run a View Image node";
        }
        const float max_w = std::max(0.0f, lay.image_rect.width() - 24.0f * scale);
        append_ui_text(
            scene.chrome_glyphs, scene.chrome_text_runs, font,
            empty_msg,
            lay.image_rect.center_x(),
            lay.image_rect.center_y() - 7.0f * scale,
            12.5f * scale,
            is_err ? 0.95f : (info.is_loading ? 0.78f : 0.62f),
            is_err ? 0.48f : (info.is_loading ? 0.86f : 0.68f),
            is_err ? 0.48f : (info.is_loading ? 0.96f : 0.78f),
            0.95f,
            max_w,
            TextAlign::Center
        );
    }

    // Footer metadata bar: keeps original Node ID, output #, true source dimensions,
    // actual decoded texture dimensions when different, zoom %, and resolution/upgrade reason readable.
    push_rect(
        lay.footer_rect.x0 + scale, lay.footer_rect.y0, lay.footer_rect.x1, lay.footer_rect.y1,
        theme.header_bg.r, theme.header_bg.g, theme.header_bg.b, 1.0f,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
        0.0f, scale
    );

    const float meta_w = std::max(0.0f, lay.footer_rect.width() - 18.0f * scale);
    std::string line1;
    if (!info.node_id.empty()) {
        // Keep original Node ID at the front so narrow panes never clip it behind long titles.
        line1 = "ID: " + info.node_id;
        if (!display_node_title.empty() && display_node_title != info.node_id) {
            line1 += "  (" + std::string(display_node_title) + ")";
        }
    } else {
        line1 = "Target: Auto-follow View Image output";
    }
    UiTextStyle line1_style{};
    line1_style.role = TextFontRole::Body;
    line1_style.weight = TextWeight::Medium;
    line1_style.align = TextAlign::Left;
    line1_style.max_width = meta_w;
    append_chrome_text(
        scene, font,
        line1,
        lay.footer_rect.x0 + 9.0f * scale,
        lay.footer_rect.y0 + 5.0f * scale,
        11.5f * scale,
        theme.fg_000.r, theme.fg_000.g, theme.fg_000.b, 0.94f,
        line1_style
    );

    std::string line2;
    if (info.has_image) {
        const bool tex_differs = (info.texture_width > 0u && info.texture_height > 0u)
            && (info.texture_width != info.source_width || info.texture_height != info.source_height);
        const char* mode_str = info.zoom_mode == preview::PreviewZoomMode::Fit
            ? "Fit"
            : (info.zoom_mode == preview::PreviewZoomMode::ActualSize ? "1:1" : "Custom");
        std::string out_tag = "Out #" + std::to_string(info.output_id);
        if (info.available_outputs.size() > 1u) {
            out_tag += " (" + std::to_string(info.available_outputs.size()) + ")";
        }

        char buf[256]{};
        if (tex_differs) {
            std::snprintf(
                buf,
                sizeof(buf),
                "%s  |  Src %ux%u (%uch)  |  Shown %ux%u  |  %d%% (%s)  |  %s",
                out_tag.c_str(),
                info.source_width,
                info.source_height,
                info.source_channels,
                info.texture_width,
                info.texture_height,
                info.zoom_percent,
                mode_str,
                preview_backdrop_name(info.backdrop)
            );
        } else {
            std::snprintf(
                buf,
                sizeof(buf),
                "%s  |  %ux%u (%uch)  |  %d%% (%s)  |  %s",
                out_tag.c_str(),
                info.source_width,
                info.source_height,
                info.source_channels,
                info.zoom_percent,
                mode_str,
                preview_backdrop_name(info.backdrop)
            );
        }
        line2 = buf;
    } else if (info.has_available_preview && info.source_width > 0u && info.source_height > 0u) {
        char buf[224]{};
        const char* state_lbl = !info.preview_unavailable.empty()
            ? "Unavailable"
            : (info.is_loading ? "Loading..." : "Available");
        std::snprintf(
            buf,
            sizeof(buf),
            "Out #%d  |  Src %ux%u (%uch)  |  %s  |  BG: %s",
            info.output_id,
            info.source_width,
            info.source_height,
            info.source_channels,
            state_lbl,
            preview_backdrop_name(info.backdrop)
        );
        line2 = buf;
    } else if (!info.node_id.empty()) {
        line2 = "Out #" + std::to_string(info.output_id)
            + "  |  Wheel: zoom  |  Drag: pan  |  BG: " + preview_backdrop_name(info.backdrop);
    } else {
        line2 = std::string("Wheel: zoom at cursor  |  Drag: pan  |  BG: ") + preview_backdrop_name(info.backdrop);
    }
    append_ui_text(
        scene.chrome_glyphs, scene.chrome_text_runs, font,
        line2,
        lay.footer_rect.x0 + 9.0f * scale,
        lay.footer_rect.y0 + 22.0f * scale,
        11.5f * scale,
        theme.fg_300.r, theme.fg_300.g, theme.fg_300.b, 1.0f,
        meta_w,
        TextAlign::Left
    );

    if (lay.has_reason_line) {
        const std::string& reason = !info.resolution_reason.empty()
            ? info.resolution_reason
            : info.preview_unavailable;
        const bool is_warn = !info.is_upgrading;
        append_ui_text(
            scene.chrome_glyphs, scene.chrome_text_runs, font,
            reason,
            lay.footer_rect.x0 + 9.0f * scale,
            lay.footer_rect.y0 + 39.0f * scale,
            11.0f * scale,
            is_warn ? 0.94f : 0.72f,
            is_warn ? 0.78f : 0.86f,
            is_warn ? 0.44f : 0.98f,
            0.96f,
            meta_w,
            TextAlign::Left
        );
    }
}

} // namespace cn::app
