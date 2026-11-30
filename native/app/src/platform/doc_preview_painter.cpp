#include "platform/doc_preview_painter.hpp"

#include "render/font_atlas.hpp"
#include "render/stock_icons.hpp"
#include <gdiplus.h>

#include <algorithm>
#include <bit>
#include <cmath>

namespace cn::app {
namespace {
using namespace Gdiplus;

// RectInstance modes used by editable node cards, as defined in ui_rect.frag.
constexpr int kHeaderGradient = 1;
constexpr int kSocket = 3;
constexpr int kSliderRail = 5;
constexpr int kSliderGradientRail = 6;
constexpr int kLeftInputAddon = 7;
constexpr int kRightRoundedInput = 8;
constexpr int kColorSwatch = 9;
constexpr int kAttachedChoice = 16;

BYTE byte(float value) { return static_cast<BYTE>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f)); }
Color rgba(const float* c) { return {byte(c[3]), byte(c[0]), byte(c[1]), byte(c[2])}; }
Color packed(float rgb, BYTE alpha = 255) { return Color((static_cast<ARGB>(alpha) << 24) | static_cast<ARGB>(rgb)); }
Color mix(Color a, Color b, float t) {
    const auto channel = [t](BYTE u, BYTE v) { return static_cast<BYTE>(std::lround(std::lerp(float(u), float(v), t))); };
    return {channel(a.GetA(), b.GetA()), channel(a.GetR(), b.GetR()), channel(a.GetG(), b.GetG()), channel(a.GetB(), b.GetB())};
}

RectF bounds(const float* v) { return {v[0], v[1], v[2] - v[0], v[3] - v[1]}; }

struct SocketAccent {
    ARGB regular;
    ARGB comfort;
};

constexpr SocketAccent kSocketAccents[] = {
#define SOCKET_ACCENT(type, regular, comfort) {regular, comfort},
#include "../../shaders/socket_colors.inc"
#undef SOCKET_ACCENT
};

// ui_rect.frag's socketAccent: border = accent mask, palette (0 dark, 1 light, 2 ComfortUI), grey amount, inset.
Color socket_accent(unsigned index, int palette) {
    if (index >= std::size(kSocketAccents)) return packed(0x718096);
    if (palette == 1 && index == 5) return Color::Black;
    return packed(static_cast<float>(palette == 2 ? kSocketAccents[index].comfort : kSocketAccents[index].regular));
}

void outline(GraphicsPath& path, RectF b, float radius, unsigned corners) {
    const float d = std::clamp(2 * radius, 0.0f, (std::min)(b.Width, b.Height));
    if (!corners || d <= 0) {
        path.AddRectangle(b);
        return;
    }
    const float x = b.X, y = b.Y, r = b.GetRight(), bot = b.GetBottom();
    const auto corner = [&](unsigned mask, float ax, float ay, float angle, float px, float py) {
        if (corners & mask) path.AddArc(ax, ay, d, d, angle, 90);
        else path.AddLine(px, py, px, py);
    };
    path.StartFigure();
    corner(1, x, y, 180, x, y);
    corner(2, r - d, y, 270, r, y);
    corner(4, r - d, bot - d, 0, r, bot);
    corner(8, x, bot - d, 90, x, bot);
    path.CloseFigure();
}

void fill(Graphics& g, const RectF& box, Color color) {
    SolidBrush brush(color);
    if (box.Width > 0 && box.Height > 0) g.FillRectangle(&brush, box);
}

void paint_shape(Graphics& g, const RectInstance& r) {
    const RectF b = bounds(r.bounds);
    if (b.Width <= 0 || b.Height <= 0) return;
    const int mode = static_cast<int>(r.params[3]);
    const float scale = r.params[0];
    const bool rail = mode == kSliderRail || mode == kSliderGradientRail;
    const bool swatch = mode == kColorSwatch;
    const bool choice = mode >= kAttachedChoice;
    const unsigned flags = choice ? static_cast<unsigned>(mode - kAttachedChoice) : 0;
    unsigned corners = 15u;
    if (choice) corners = flags & 15u;
    else if (mode == kHeaderGradient) corners = 3u;
    else if (mode == kLeftInputAddon) corners = 9u;
    else if (mode == kRightRoundedInput) corners = 6u;
    const float radius = rail ? 6 * scale : swatch ? 8 * scale : r.params[0];
    const float softness = r.params[2];
    if (mode == 0 && softness > 1.5f) {
        // A soft shape fades across `softness` pixels centred on its edge, as ui_rect.frag's coverage does.
        const int layers = static_cast<int>(std::ceil(softness));
        const float step = softness / layers;
        const float layer_alpha = 1.0f - std::pow(1.0f - std::clamp(r.fill[3], 0.0f, 1.0f), 1.0f / layers);
        const Color color(byte(layer_alpha), byte(r.fill[0]), byte(r.fill[1]), byte(r.fill[2]));
        for (int i = 0; i < layers; ++i) {
            const float grow = 0.5f * softness - (i + 0.5f) * step;
            GraphicsPath layer;
            outline(layer, {b.X - grow, b.Y - grow, b.Width + 2 * grow, b.Height + 2 * grow}, radius + grow, corners);
            SolidBrush brush(color);
            g.FillPath(&brush, &layer);
        }
        return;
    }
    GraphicsPath path;
    outline(path, b, radius, corners);
    const auto state = g.Save();
    g.SetClip(&path, CombineModeIntersect);
    Color edge = rgba(r.border);
    float stroke = r.params[1];
    if (rail) {
        stroke = r.fill[2];
        const float opacity = std::abs(r.params[2]);
        const auto body = packed(r.fill[0]), track = packed(r.fill[1]);
        edge = packed(r.params[2] < 0 ? 0xe2e8f0 : 0x4f5765);
        const float fraction = std::clamp(r.params[1], 0.0f, 1.0f);
        const float w = b.Width * fraction;
        fill(g, b, mix(body, track, opacity));
        fill(g, {b.X, b.Y, w, b.Height}, mix(body, edge, opacity));
        if (mode == kSliderGradientRail) {
            const float inner = b.Width - 2 * stroke;
            const float x = b.X + stroke + inner * r.border[2], end = b.X + stroke + inner * r.border[3];
            if (end > x) {
                const RectF strip{x, b.GetBottom() - 4 * scale, end - x, 4 * scale};
                LinearGradientBrush gradient(PointF(x, strip.Y), PointF(end, strip.Y),
                    mix(body, packed(r.border[0]), opacity), mix(body, packed(r.border[1]), opacity));
                g.FillRectangle(&gradient, strip);
            }
        }
        if (fraction > 0 && fraction < 1) {
            const auto ink = r.params[2] < 0 ? Color::Black : Color::White;
            fill(g, {b.X + w - stroke, b.Y, stroke, b.Height}, mix(edge, Color(ink), 0.5f * opacity));
        }
        edge = mix(body, edge, opacity);
    } else if (swatch) {
        const float tile = 10 * scale;
        if (r.fill[3] < 1 && tile > 0) {
            fill(g, b, Color::White);
            for (int row = 0; row * tile < b.Height; ++row) {
                const float start_x = b.X + (1 - row % 2) * tile;
                for (float x = start_x; x < b.GetRight(); x += 2 * tile)
                    fill(g, {x, b.Y + row * tile, tile, tile}, Color(255, 204, 204, 204));
            }
        }
        fill(g, b, rgba(r.fill));
    } else if (mode == kSocket) {
        // The type colours: one, or the CSS conic-gradient's sectors clockwise from the right.
        unsigned mask = static_cast<unsigned>(r.border[0]);
        const int palette = static_cast<int>(r.border[1]);
        const int count = std::popcount(mask);
        const float grey = std::clamp(r.border[2], 0.0f, 1.0f);
        const BYTE alpha = byte(r.fill[3]);
        const auto shade = [grey, alpha](Color c) {
            const auto luma = static_cast<BYTE>(std::lround(0.2126f * c.GetR() + 0.7152f * c.GetG() + 0.0722f * c.GetB()));
            return mix(Color(alpha, c.GetR(), c.GetG(), c.GetB()), Color(alpha, luma, luma, luma), grey);
        };
        if (count <= 1) {
            fill(g, b, shade(socket_accent(mask ? static_cast<unsigned>(std::countr_zero(mask)) : 99u, palette)));
        } else {
            for (int i = 0; i < count; ++i, mask &= mask - 1u) {
                SolidBrush brush(shade(socket_accent(static_cast<unsigned>(std::countr_zero(mask)), palette)));
                g.FillPie(&brush, b.X - b.Width, b.Y - b.Height, 3 * b.Width, 3 * b.Height,
                    360.0f * i / count, 360.0f / count);
            }
        }
        if (const float inset = r.border[3]; inset > 0) {
            GraphicsPath inner;
            outline(inner, {b.X + inset, b.Y + inset, b.Width - 2 * inset, b.Height - 2 * inset}, r.params[1], corners);
            SolidBrush brush(rgba(r.fill));
            g.FillPath(&brush, &inner);
        }
        stroke = 0;
    } else if (mode == kHeaderGradient) {
        LinearGradientBrush gradient(PointF(b.X, b.Y), PointF(b.GetRight(), b.Y), rgba(r.fill), edge);
        g.FillRectangle(&gradient, b);
        stroke = 0;
    } else {
        fill(g, b, rgba(r.fill));
    }
    g.Restore(state);
    if (stroke <= 0 || !edge.GetA()) return;
    const auto stroke_state = g.Save();
    if (choice || mode == kLeftInputAddon) {
        // Attached controls omit the border on the sides they share with their neighbours.
        const unsigned sides = choice ? flags >> 4 : 11u;
        Region visible(&path);
        if (!(sides & 1)) visible.Exclude(RectF(b.X - 1, b.Y, stroke + 1, b.Height));
        if (!(sides & 2)) visible.Exclude(RectF(b.X, b.Y - 1, b.Width, stroke + 1));
        if (!(sides & 4)) visible.Exclude(RectF(b.GetRight() - stroke, b.Y, stroke + 1, b.Height));
        if (!(sides & 8)) visible.Exclude(RectF(b.X, b.GetBottom() - stroke, b.Width, stroke + 1));
        g.SetClip(&visible, CombineModeIntersect);
    }
    Pen pen(edge, stroke);
    pen.SetAlignment(PenAlignmentInset);
    g.DrawPath(&pen, &path);
    g.Restore(stroke_state);
}

struct Mask {
    RectF target;
    std::optional<RectF> clip;
    UINT width = 0, height = 0;
    std::vector<ARGB> pixels;
};

Mask tinted(std::span<const uint8_t> coverage, UINT width, UINT height, RectF target, const float* color) {
    Mask mask{target, std::nullopt, width, height, {}};
    mask.pixels.reserve(coverage.size());
    for (BYTE alpha : coverage) {
        const auto a = static_cast<ARGB>(std::lround(alpha * std::clamp(color[3], 0.0f, 1.0f)));
        const auto component = [a](float c) { return (a * byte(c) + 127u) / 255u; };
        mask.pixels.push_back((a << 24) | (component(color[0]) << 16) | (component(color[1]) << 8) | component(color[2]));
    }
    return mask;
}

void paint_mask(Graphics& g, const Mask& mask) {
    if (!mask.width || !mask.height) return;
    const auto state = g.Save();
    if (mask.clip) g.SetClip(*mask.clip, CombineModeIntersect);
    // GDI+ reads the supplied PARGB storage for the duration of this draw.
    Bitmap bitmap(mask.width, mask.height, int(mask.width * sizeof(ARGB)), PixelFormat32bppPARGB,
        reinterpret_cast<BYTE*>(const_cast<ARGB*>(mask.pixels.data())));
    g.DrawImage(&bitmap, mask.target, 0, 0, float(mask.width), float(mask.height), UnitPixel);
    g.Restore(state);
}
} // namespace

struct DocPreviewPainter::Impl {
    ULONG_PTR gdiplus = 0;
    TextShaper shaper;
    std::string error;
    FrameScene scene;
    std::vector<Mask> icons, text;

    Impl() {
        Gdiplus::GdiplusStartupInput startup;
        if (Gdiplus::GdiplusStartup(&gdiplus, &startup, nullptr) != Gdiplus::Ok) error = "The card painter could not start.";
        else if (!shaper.initialize(error) && error.empty()) error = "The card fonts could not be loaded.";
    }
    ~Impl() { if (gdiplus) Gdiplus::GdiplusShutdown(gdiplus); }
};

DocPreviewPainter::DocPreviewPainter() = default;
DocPreviewPainter::~DocPreviewPainter() = default;

void DocPreviewPainter::update(FrameScene frame, const FontAtlas& atlas, std::span<const uint8_t> packed_icons) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    auto& p = *impl_;
    if (!p.gdiplus || !p.shaper.is_initialized()) return;
    p.error.clear();
    p.scene = std::move(frame);
    p.icons.clear();
    p.text.clear();
    for (const auto& icon : p.scene.canvas_glyphs) {
        const auto index = stock_icon_at_uv(atlas, icon.uv[0], icon.uv[1]);
        if (!index) continue;
        const auto mask = stock_icon_pixels(packed_icons, *index);
        if (!mask.empty()) p.icons.push_back(tinted(mask, kStockIconSide, kStockIconSide, bounds(icon.bounds), icon.color));
    }
    for (const auto& run : p.scene.canvas_text_runs) {
        ShapedTextBitmap bmp;
        const TextStyleSpec style{run.font_role, run.weight, run.style, run.ellipsis};
        if (!p.shaper.shape_and_rasterize(run.text, style, run.font_px, run.max_width,
            TextShaper::kDefaultMaxRasterWidth, TextShaper::kDefaultMaxRasterHeight, bmp, p.error)) return;
        if (bmp.coverage.empty()) continue;
        float x = run.anchor_x - run.scroll_x;
        if (run.align == TextAlign::Center) x = run.anchor_x - bmp.advance_width * 0.5f;
        if (run.align == TextAlign::Right) x = run.anchor_x - bmp.advance_width;
        RectF destination{std::floor(x + 0.5f) + bmp.offset_x, std::floor(run.y + 0.5f) + bmp.offset_y,
            float(bmp.width), float(bmp.height)};
        auto mask = tinted(bmp.coverage, bmp.width, bmp.height, destination, run.color);
        if (run.force_clip_rect) mask.clip = bounds(run.clip_rect);
        if (run.ellipsis == TextEllipsisMode::HardClip && run.max_width > 0) {
            float left = run.anchor_x;
            if (run.align == TextAlign::Center) left -= run.max_width * 0.5f;
            if (run.align == TextAlign::Right) left -= run.max_width;
            RectF clip{left, destination.Y, run.max_width, destination.Height};
            if (mask.clip && !clip.Intersect(*mask.clip)) continue;
            mask.clip = clip;
        }
        p.text.push_back(std::move(mask));
    }
}

void DocPreviewPainter::draw(HDC dc, int x, int y) const {
    if (!impl_) return;
    const auto& p = *impl_;
    if (!p.error.empty()) {
        const auto message = decode_utf8_to_utf16_checked(p.error).utf16;
        ::TextOutW(dc, x, y, message.data(), static_cast<int>(message.size()));
        return;
    }
    Graphics graphics(dc);
    graphics.SetPageUnit(UnitPixel);
    graphics.TranslateTransform(float(x), float(y));
    graphics.SetSmoothingMode(SmoothingModeAntiAlias);
    graphics.SetPixelOffsetMode(PixelOffsetModeHalf);
    for (const auto& shape : p.scene.canvas_rects) {
        if (shape.params[3] != kSliderGradientRail) {
            paint_shape(graphics, shape);
            continue;
        }
        // Each gradient command covers one interval of a rail with the same outer bounds.
        const auto box = bounds(shape.bounds);
        const float inset = shape.fill[2];
        const float inside = box.Width - 2.0f * inset;
        const float left = shape.border[2] == 0 ? box.X : box.X + inset + shape.border[2] * inside;
        const float right = shape.border[3] == 1 ? box.GetRight() : box.X + inset + shape.border[3] * inside;
        const auto saved = graphics.Save();
        graphics.SetClip(RectF(left, box.Y, right - left, box.Height), CombineModeIntersect);
        paint_shape(graphics, shape);
        graphics.Restore(saved);
    }
    graphics.SetInterpolationMode(InterpolationModeHighQualityBilinear);
    for (const auto& icon : p.icons) paint_mask(graphics, icon);
    graphics.SetInterpolationMode(InterpolationModeNearestNeighbor);
    for (const auto& run : p.text) paint_mask(graphics, run);
}

} // namespace cn::app
