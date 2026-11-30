#include "render/startup_splash.hpp"

#include "preview/preview_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cn::app {
namespace {

// Exact SVG viewBox and path parameters from src/renderer/components/chaiNNerLogo.tsx:
//   viewBox="0 0 780.92 352.18"
//   height = 0.35 * 256 = 89.6 CSS px
//   d="M98.9 11.9s-327.3 42.2 288.52 159.66 301.07 168.78 301.07 168.78"
constexpr float kLogoSizeCss = 256.0f;
constexpr float kSvgViewBoxW = 780.92f;
constexpr float kSvgViewBoxH = 352.18f;
constexpr float kSvgHeightRatio = 0.35f;
constexpr float kTextTopOffsetCss = 32.0f;  // Chakra top={8} => 8 * 4px
constexpr float kStatusLineHeightCss = 24.0f; // 16px body line-height 1.5
constexpr float kVStackSpacingCss = 8.0f;   // Chakra spacing={2} => 2 * 4px
constexpr float kProgressWidthCss = 350.0f; // Chakra w={350}
constexpr float kProgressHeightCss = 12.0f; // Chakra Progress default md = 0.75rem
constexpr float kStatusFontSizeCss = 16.0f;
constexpr uint64_t kStrokeTransitionMs = 250u;

float splash_scale(float scale) noexcept {
    return std::isfinite(scale) && scale > 0.0f ? scale : 1.0f;
}

double progress_fraction(double progress) noexcept {
    return std::isfinite(progress) ? std::clamp(progress, 0.0, 1.0) : 0.0;
}

double ease_in_out(double time) noexcept {
    // CSS ease-in-out is cubic-bezier(0.42, 0, 0.58, 1). Find the parameter with X = time.
    double lower = 0.0;
    double upper = 1.0;
    for (int i = 0; i < 16; ++i) {
        const double t = (lower + upper) * 0.5;
        const double u = 1.0 - t;
        const double x = 3.0 * u * t * (0.42 * u + 0.58 * t) + t * t * t;
        if (x < time) lower = t;
        else upper = t;
    }
    const double t = (lower + upper) * 0.5;
    return t * t * (3.0 - 2.0 * t);
}

struct Vec2 {
    float x = 0.0f;
    float y = 0.0f;
};

struct SampledCurvePoint {
    float x = 0.0f;
    float y = 0.0f;
    float u = 0.0f; // normalized arc length in [0, 100] matching SVG pathLength="100"
};

Vec2 eval_cubic(Vec2 p0, Vec2 c1, Vec2 c2, Vec2 p1, float t) noexcept {
    const float it = 1.0f - t;
    const float b0 = it * it * it;
    const float b1 = 3.0f * it * it * t;
    const float b2 = 3.0f * it * t * t;
    const float b3 = t * t * t;
    return {
        b0 * p0.x + b1 * c1.x + b2 * c2.x + b3 * p1.x,
        b0 * p0.y + b1 * c1.y + b2 * c2.y + b3 * p1.y,
    };
}

// Samples the two-segment smooth cubic Bezier from chaiNNerLogo.tsx into viewport coordinates
// with normalized arc-length parameter u in [0, 100].
std::vector<SampledCurvePoint> sample_logo_curve(const StartupSplashLayout& layout) {
    // Segment 1: M98.9 11.9 s -327.3 42.2 288.52 159.66
    constexpr Vec2 p0{98.9f, 11.9f};
    constexpr Vec2 c1_1 = p0;
    constexpr Vec2 c2_1{98.9f - 327.3f, 11.9f + 42.2f};      // (-228.4, 54.1)
    constexpr Vec2 p1{98.9f + 288.52f, 11.9f + 159.66f};     // (387.42, 171.56)

    // Segment 2: implicit s 301.07 168.78 301.07 168.78 (C1 is reflection of C2_1 across P1)
    constexpr Vec2 c1_2{2.0f * p1.x - c2_1.x, 2.0f * p1.y - c2_1.y}; // (1003.24, 289.02)
    constexpr Vec2 c2_2{p1.x + 301.07f, p1.y + 168.78f};             // (688.49, 340.34)
    constexpr Vec2 p2 = c2_2;

    constexpr int kSegSteps = 80;
    std::vector<SampledCurvePoint> pts;
    pts.reserve(static_cast<size_t>(kSegSteps * 2 + 1));

    auto push_svg = [&](Vec2 svg_pt) {
        const float sx = layout.svg_rect.x0 + svg_pt.x * layout.svg_scale;
        const float sy = layout.svg_rect.y0 + svg_pt.y * layout.svg_scale;
        float arc = 0.0f;
        if (!pts.empty()) {
            const float dx = sx - pts.back().x;
            const float dy = sy - pts.back().y;
            arc = pts.back().u + std::hypot(dx, dy);
        }
        pts.push_back({sx, sy, arc});
    };

    for (int i = 0; i <= kSegSteps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSegSteps);
        push_svg(eval_cubic(p0, c1_1, c2_1, p1, t));
    }
    for (int i = 1; i <= kSegSteps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(kSegSteps);
        push_svg(eval_cubic(p1, c1_2, c2_2, p2, t));
    }

    const float total = pts.empty() ? 0.0f : pts.back().u;
    if (total > 1e-5f) {
        const float inv = 100.0f / total;
        for (auto& pt : pts) {
            pt.u *= inv;
        }
        pts.back().u = 100.0f;
    }
    return pts;
}

Vec2 lerp_curve_at_u(const std::vector<SampledCurvePoint>& pts, float target_u) noexcept {
    if (pts.empty()) return {};
    if (target_u <= pts.front().u) return {pts.front().x, pts.front().y};
    if (target_u >= pts.back().u) return {pts.back().x, pts.back().y};
    const auto it = std::lower_bound(
        pts.begin(), pts.end(), target_u,
        [](const SampledCurvePoint& p, float u) noexcept { return p.u < u; }
    );
    if (it == pts.begin()) return {it->x, it->y};
    if (it == pts.end()) return {pts.back().x, pts.back().y};
    const auto prev = it - 1;
    const float span = it->u - prev->u;
    const float alpha = span > 1e-6f ? std::clamp((target_u - prev->u) / span, 0.0f, 1.0f) : 0.0f;
    return {
        prev->x + (it->x - prev->x) * alpha,
        prev->y + (it->y - prev->y) * alpha,
    };
}

// Appends a butt-capped anti-aliased polyline ribbon along sub-interval [u0, u1] of `curve`.
void append_curve_subspan(
    std::vector<EdgeVertex>& out_edges,
    const std::vector<SampledCurvePoint>& curve,
    float u0,
    float u1,
    float half_width_px,
    const float rgba[4]
) {
    u0 = std::clamp(u0, 0.0f, 100.0f);
    u1 = std::clamp(u1, 0.0f, 100.0f);
    if (u1 - u0 <= 1e-4f || curve.size() < 2u || half_width_px <= 0.0f) return;

    std::vector<Vec2> sub;
    sub.reserve(curve.size());
    sub.push_back(lerp_curve_at_u(curve, u0));
    for (const auto& pt : curve) {
        if (pt.u > u0 + 1e-4f && pt.u < u1 - 1e-4f) {
            sub.push_back({pt.x, pt.y});
        }
    }
    const Vec2 end_pt = lerp_curve_at_u(curve, u1);
    if (std::hypot(end_pt.x - sub.back().x, end_pt.y - sub.back().y) > 1e-3f) {
        sub.push_back(end_pt);
    }
    if (sub.size() < 2u) return;

    const float pad_half = half_width_px + 1.0f;
    std::vector<Vec2> normals(sub.size());
    for (size_t i = 0; i < sub.size(); ++i) {
        Vec2 tangent{0.0f, 0.0f};
        if (i > 0u) {
            const float dx = sub[i].x - sub[i - 1u].x;
            const float dy = sub[i].y - sub[i - 1u].y;
            const float len = std::hypot(dx, dy);
            if (len > 1e-5f) {
                tangent.x += dx / len;
                tangent.y += dy / len;
            }
        }
        if (i + 1u < sub.size()) {
            const float dx = sub[i + 1u].x - sub[i].x;
            const float dy = sub[i + 1u].y - sub[i].y;
            const float len = std::hypot(dx, dy);
            if (len > 1e-5f) {
                tangent.x += dx / len;
                tangent.y += dy / len;
            }
        }
        const float tlen = std::hypot(tangent.x, tangent.y);
        if (tlen > 1e-5f) {
            normals[i] = {-tangent.y / tlen, tangent.x / tlen};
        } else if (i > 0u) {
            normals[i] = normals[i - 1u];
        } else {
            normals[i] = {0.0f, 1.0f};
        }
    }

    auto make_vert = [&](float x, float y, float signed_dist) noexcept -> EdgeVertex {
        EdgeVertex v{};
        v.pos[0] = x;
        v.pos[1] = y;
        v.color[0] = rgba[0];
        v.color[1] = rgba[1];
        v.color[2] = rgba[2];
        v.color[3] = rgba[3];
        v.metrics[0] = signed_dist;
        v.metrics[1] = half_width_px;
        v.metrics[2] = 0.0f;
        v.metrics[3] = 0.0f; // solid AA fast path in ui_edge.frag
        return v;
    };

    out_edges.reserve(out_edges.size() + (sub.size() - 1u) * 6u);
    for (size_t i = 0; i + 1u < sub.size(); ++i) {
        const Vec2 a = sub[i];
        const Vec2 b = sub[i + 1u];
        const Vec2 na = normals[i];
        const Vec2 nb = normals[i + 1u];

        const EdgeVertex al = make_vert(a.x - na.x * pad_half, a.y - na.y * pad_half, -pad_half);
        const EdgeVertex ar = make_vert(a.x + na.x * pad_half, a.y + na.y * pad_half, pad_half);
        const EdgeVertex bl = make_vert(b.x - nb.x * pad_half, b.y - nb.y * pad_half, -pad_half);
        const EdgeVertex br = make_vert(b.x + nb.x * pad_half, b.y + nb.y * pad_half, pad_half);

        out_edges.push_back(al);
        out_edges.push_back(ar);
        out_edges.push_back(bl);
        out_edges.push_back(ar);
        out_edges.push_back(br);
        out_edges.push_back(bl);
    }
}

// Clips a convex polygon against a vertical half-plane (x >= bound when keep_right, else x <= bound).
void clip_polygon_x(std::vector<Vec2>& poly, float bound, bool keep_right) {
    if (poly.empty()) return;
    std::vector<Vec2> out;
    out.reserve(poly.size() + 2u);
    auto inside = [&](Vec2 p) noexcept {
        return keep_right ? (p.x >= bound) : (p.x <= bound);
    };
    for (size_t i = 0; i < poly.size(); ++i) {
        const Vec2 a = poly[i];
        const Vec2 b = poly[(i + 1u) % poly.size()];
        const bool a_in = inside(a);
        const bool b_in = inside(b);
        if (a_in && b_in) {
            out.push_back(b);
        } else if (a_in && !b_in) {
            const float dx = b.x - a.x;
            const float t = std::abs(dx) > 1e-6f ? (bound - a.x) / dx : 0.0f;
            out.push_back({bound, a.y + (b.y - a.y) * t});
        } else if (!a_in && b_in) {
            const float dx = b.x - a.x;
            const float t = std::abs(dx) > 1e-6f ? (bound - a.x) / dx : 0.0f;
            out.push_back({bound, a.y + (b.y - a.y) * t});
            out.push_back(b);
        }
    }
    poly = std::move(out);
}

// Appends exact 45-degree Chakra Progress diagonal stripes strictly clipped to `fill_rect`.
void append_clipped_progress_stripes(
    std::vector<EdgeVertex>& out_edges,
    const preview::PaneRect& fill_rect,
    float scale,
    bool is_dark
) {
    if (!fill_rect.valid()) return;
    const float period = 16.0f * scale; // Chakra 1rem stripe repeat
    const float stripe_w = period * 0.5f;               // 50% duty cycle matching CSS linear-gradient(45deg)
    const float h = fill_rect.height();

    // Chakra generateStripe: light mode rgba(255,255,255,0.15), dark mode rgba(0,0,0,0.10)
    const std::array<float, 4> rgba = is_dark
        ? std::array<float, 4>{0.0f, 0.0f, 0.0f, 0.10f}
        : std::array<float, 4>{1.0f, 1.0f, 1.0f, 0.15f};
    auto make_flat = [&](Vec2 p) noexcept -> EdgeVertex {
        EdgeVertex v{};
        v.pos[0] = p.x;
        v.pos[1] = p.y;
        v.color[0] = rgba[0];
        v.color[1] = rgba[1];
        v.color[2] = rgba[2];
        v.color[3] = rgba[3];
        v.metrics[0] = 0.0f;
        v.metrics[1] = 100.0f; // deep inside half-width => alpha = 1.0 exact clipped polygon
        v.metrics[2] = 0.0f;
        v.metrics[3] = 0.0f;
        return v;
    };

    const float start_x = fill_rect.x0 - h - period;
    const float end_x = fill_rect.x1 + period;
    std::vector<Vec2> poly;
    poly.reserve(6u);

    for (float x = start_x; x < end_x; x += period) {
        poly.clear();
        poly.push_back({x, fill_rect.y1});
        poly.push_back({x + stripe_w, fill_rect.y1});
        poly.push_back({x + stripe_w + h, fill_rect.y0});
        poly.push_back({x + h, fill_rect.y0});

        clip_polygon_x(poly, fill_rect.x0, true);
        clip_polygon_x(poly, fill_rect.x1, false);
        if (poly.size() < 3u) continue;

        const EdgeVertex v0 = make_flat(poly[0]);
        for (size_t i = 1; i + 1u < poly.size(); ++i) {
            out_edges.push_back(v0);
            out_edges.push_back(make_flat(poly[i]));
            out_edges.push_back(make_flat(poly[i + 1u]));
        }
    }
}

void append_solid_rect(
    std::vector<RectInstance>& out,
    const preview::PaneRect& r,
    float red, float green, float blue, float alpha
) {
    if (!r.valid()) return;
    RectInstance inst{};
    inst.bounds[0] = r.x0;
    inst.bounds[1] = r.y0;
    inst.bounds[2] = r.x1;
    inst.bounds[3] = r.y1;
    inst.fill[0] = red;
    inst.fill[1] = green;
    inst.fill[2] = blue;
    inst.fill[3] = alpha;
    inst.params[0] = 0.0f;
    inst.params[1] = 0.0f;
    inst.params[2] = 0.0f;
    inst.params[3] = 0.0f;
    out.push_back(inst);
}

} // namespace

double StartupSplashProgress::sample(double target, uint64_t now_ms) noexcept {
    if (start_ != target_) {
        const uint64_t elapsed_ms = now_ms - start_ms_;
        if (elapsed_ms >= kStrokeTransitionMs) {
            start_ = displayed_ = target_;
        } else if (elapsed_ms != 0u) {
            const double time = static_cast<double>(elapsed_ms) / static_cast<double>(kStrokeTransitionMs);
            displayed_ = std::lerp(start_, target_, ease_in_out(time));
        }
    }
    target = progress_fraction(target);
    if (target != target_) {
        start_ = displayed_;
        target_ = target;
        start_ms_ = now_ms;
    }
    return displayed_;
}

StartupSplashLayout compute_startup_splash_layout(
    uint32_t viewport_width,
    uint32_t viewport_height,
    float scale,
    size_t status_line_count
) noexcept {
    StartupSplashLayout out{};
    const float s = splash_scale(scale);
    const float vw = static_cast<float>(std::max(viewport_width, 1u));
    const float vh = static_cast<float>(std::max(viewport_height, 1u));

    const float logo_side = kLogoSizeCss * s;
    const float text_height_css = kStatusLineHeightCss * static_cast<float>(status_line_count);
    // The row still occupies its height when the progress bar is transparent.
    const float flex_h = (kLogoSizeCss + text_height_css + kVStackSpacingCss + kProgressHeightCss) * s;
    const float flex_top = (vh - flex_h) * 0.5f;
    const float cx = vw * 0.5f;

    out.logo_rect = {
        cx - logo_side * 0.5f,
        flex_top,
        cx + logo_side * 0.5f,
        flex_top + logo_side,
    };

    const float svg_h = kSvgHeightRatio * logo_side;
    out.svg_scale = svg_h / kSvgViewBoxH;
    const float svg_w = kSvgViewBoxW * out.svg_scale;
    const float logo_cy = out.logo_rect.center_y();
    out.svg_rect = {
        cx - svg_w * 0.5f,
        logo_cy - svg_h * 0.5f,
        cx + svg_w * 0.5f,
        logo_cy + svg_h * 0.5f,
    };

    const float text_y0 = out.logo_rect.y1 + kTextTopOffsetCss * s;
    const float text_h = text_height_css * s;
    out.text_rect = {0.0f, text_y0, vw, text_y0 + text_h};

    const float bar_w = kProgressWidthCss * s;
    const float bar_h = kProgressHeightCss * s;
    const float bar_y0 = out.text_rect.y1 + kVStackSpacingCss * s;
    out.progress_rect = {
        cx - bar_w * 0.5f,
        bar_y0,
        cx + bar_w * 0.5f,
        bar_y0 + bar_h,
    };

    out.font_px = kStatusFontSizeCss * s;
    return out;
}

FrameScene build_startup_splash_scene(
    const FontAtlas& font,
    const StartupSplashParams& params,
    const ThemePalette& theme
) {
    FrameScene scene{};
    scene.viewport_width = std::max(params.viewport_width, 1u);
    scene.viewport_height = std::max(params.viewport_height, 1u);
    scene.draw_canvas_grid = false;

    const float vw = static_cast<float>(scene.viewport_width);
    const float vh = static_cast<float>(scene.viewport_height);

    // Chakra's body surface is white in light mode and gray.800 in dark mode.
    const bool is_dark = !theme.is_light;
    const RgbaColor body_bg = is_dark ? theme.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 1.0f};
    scene.window_bg_rgba[0] = body_bg.r;
    scene.window_bg_rgba[1] = body_bg.g;
    scene.window_bg_rgba[2] = body_bg.b;
    scene.window_bg_rgba[3] = 1.0f;

    const auto content_top = std::min(params.content_top, scene.viewport_height - 1u);
    const float top = static_cast<float>(content_top);
    scene.canvas_bounds = preview::PaneRect{0.0f, top, vw, vh};

    scene.edge_pc.viewport_w = vw;
    scene.edge_pc.viewport_h = vh;
    scene.edge_pc.underlay_rgba[0] = body_bg.r;
    scene.edge_pc.underlay_rgba[1] = body_bg.g;
    scene.edge_pc.underlay_rgba[2] = body_bg.b;
    scene.edge_pc.underlay_rgba[3] = 1.0f;

    const float scale = splash_scale(params.scale);
    const auto paragraph = layout_ui_text_paragraph(params.status_text, kStatusFontSizeCss, vw / scale);
    StartupSplashLayout layout = compute_startup_splash_layout(
        scene.viewport_width, scene.viewport_height - content_top, scale, paragraph.lines.size()
    );
    for (auto* rect : {&layout.logo_rect, &layout.svg_rect, &layout.text_rect, &layout.progress_rect}) {
        rect->y0 += top;
        rect->y1 += top;
    }

    auto make_logo_draw = [&](uint32_t slot, uint64_t gen) -> ScenePreviewDraw {
        preview::PreviewDrawParams dp{};
        dp.viewport_width = scene.viewport_width;
        dp.viewport_height = scene.viewport_height;
        dp.pane_rect = layout.logo_rect;
        dp.image_rect = layout.logo_rect;
        dp.layer = preview::PreviewLayer::InsideCanvasCard;
        dp.backdrop = preview::PreviewBackdrop::Transparent;
        dp.image_has_alpha = true;
        dp.nearest_filter = false;
        dp.draw_empty_background = false;
        dp.apply_scissor = false;
        dp.opacity = 1.0f;
        return ScenePreviewDraw{slot, gen, dp};
    };

    // Layer 1: background.png (drawn before Bezier strokes).
    if (params.bg_texture_generation != 0u) {
        const size_t first_draw = scene.preview_draws.size();
        scene.preview_draws.push_back(
            make_logo_draw(preview::kSplashBgTextureSlot, params.bg_texture_generation)
        );
        scene.canvas_preview_insertions.push_back(CanvasPreviewInsertion{
            /*rect_count=*/0u,
            /*glyph_count=*/0u,
            /*text_run_count=*/0u,
            /*first_draw=*/first_draw,
            /*draw_count=*/1u,
            /*edge_count=*/0u,
        });
    }

    // Layers 2 and 3: animated gray.500 dashes and the red.600 progress stroke.
    const std::vector<SampledCurvePoint> curve = sample_logo_curve(layout);
    const auto gray = theme.shade_500;
    const float gray_rgba[4] = {gray.r, gray.g, gray.b, gray.a};
    const float red_rgba[4] = {197.0f / 255.0f, 48.0f / 255.0f, 48.0f / 255.0f, 1.0f};
    const float gray_half_w = 10.0f * layout.svg_scale;
    const float red_half_w = 12.0f * layout.svg_scale;

    float phase = std::fmod(params.dash_phase, 1.0f);
    if (!std::isfinite(phase)) phase = 0.0f;
    if (phase < 0.0f) phase += 1.0f;
    // SVG logo-dashdraw animates stroke-dashoffset 10 -> 0 over 0.5s with dasharray=5, pathLength=100.
    // Dashes march forward along u in [0, 100]: [m*10 + phase*10, m*10 + phase*10 + 5].
    const float shift = phase * 10.0f;
    for (int m = -1; m <= 10; ++m) {
        const float u0 = static_cast<float>(m) * 10.0f + shift;
        const float u1 = u0 + 5.0f;
        if (u1 <= 0.0f || u0 >= 100.0f) continue;
        append_curve_subspan(scene.canvas_edges, curve, std::max(0.0f, u0), std::min(100.0f, u1), gray_half_w, gray_rgba);
    }

    const double clamped_overall = progress_fraction(params.overall_progress);
    if (clamped_overall > 1e-4) {
        append_curve_subspan(
            scene.canvas_edges,
            curve,
            0.0f,
            static_cast<float>(clamped_overall * 100.0),
            red_half_w,
            red_rgba
        );
    }

    const size_t bezier_edge_end = scene.canvas_edges.size();

    // Layer 4: front.png composited ON TOP of both Bezier strokes.
    if (params.front_texture_generation != 0u) {
        const size_t first_draw = scene.preview_draws.size();
        scene.preview_draws.push_back(
            make_logo_draw(preview::kSplashFrontTextureSlot, params.front_texture_generation)
        );
        scene.canvas_preview_insertions.push_back(CanvasPreviewInsertion{
            /*rect_count=*/0u,
            /*glyph_count=*/0u,
            /*text_run_count=*/0u,
            /*first_draw=*/first_draw,
            /*draw_count=*/1u,
            /*edge_count=*/bezier_edge_end,
        });
    }

    // The centered block uses normal start alignment when the paragraph wraps.
    if (!paragraph.lines.empty()) {
        UiTextStyle style{};
        const bool wraps = paragraph.lines.size() > 1u;
        style.align = wraps ? TextAlign::Left : TextAlign::Center;
        style.ellipsis = TextEllipsisMode::None;

        const float font_line_height = font.base_px > 0.0f && font.line_height > 0.0f
            ? font.line_height * (layout.font_px / font.base_px) : layout.font_px;
        const float line_height = kStatusLineHeightCss * scale;
        const float text_x = layout.text_rect.center_x() - (wraps ? paragraph.width * scale * 0.5f : 0.0f);
        float text_y = layout.text_rect.y0 + (line_height - font_line_height) * 0.5f;
        for (const auto line : paragraph.lines) {
            append_canvas_text(scene, font, line, text_x, text_y, layout.font_px,
                gray.r, gray.g, gray.b, gray.a, style);
            text_y += line_height;
        }
    }

    // Optional striped Chakra progress bar (shown ONLY when status_progress is present).
    std::optional<preview::PaneRect> fill_rect;
    if (params.status_progress && *params.status_progress > 0.0
        && std::isfinite(*params.status_progress) && layout.progress_rect.valid()) {
        // Chakra's whiteAlpha.300 track in dark mode and gray.100 in light mode.
        if (is_dark) {
            append_solid_rect(scene.canvas_rects, layout.progress_rect, 1.0f, 1.0f, 1.0f, 0.16f);
        } else {
            const RgbaColor track = theme.shade_100;
            append_solid_rect(scene.canvas_rects, layout.progress_rect, track.r, track.g, track.b, track.a);
        }

        const float fill_w = layout.progress_rect.width() * static_cast<float>(std::min(*params.status_progress, 1.0));
        if (fill_w > 0.0f) {
            // Fill: dark blue.200 #90CDF4; light blue.500 #3182CE.
            const float fill_r = is_dark ? (144.0f / 255.0f) : (49.0f / 255.0f);
            const float fill_g = is_dark ? (205.0f / 255.0f) : (130.0f / 255.0f);
            const float fill_b = is_dark ? (244.0f / 255.0f) : (206.0f / 255.0f);
            preview::PaneRect fr = layout.progress_rect;
            fr.x1 = fr.x0 + fill_w;
            append_solid_rect(scene.canvas_rects, fr, fill_r, fill_g, fill_b, 1.0f);
            fill_rect = fr;
        }
    }

    // Flush rects + text BEFORE drawing clipped diagonal stripes on top of the progress fill bar.
    scene.canvas_z_layers.push_back(CanvasPreviewInsertion{
        /*rect_count=*/scene.canvas_rects.size(),
        /*glyph_count=*/scene.canvas_glyphs.size(),
        /*text_run_count=*/scene.canvas_text_runs.size(),
        /*first_draw=*/0u,
        /*draw_count=*/0u,
        /*edge_count=*/bezier_edge_end,
    });

    if (fill_rect.has_value()) {
        append_clipped_progress_stripes(scene.canvas_edges, *fill_rect, scale, is_dark);
    }

    return scene;
}

} // namespace cn::app
