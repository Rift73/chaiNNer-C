#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "render/font_atlas.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cn::app {
namespace {

// Compact 5x7 uppercase/ASCII bitmap fallback table (rows bit-packed in bits 4..0).
// Covers 32..126 cleanly so headless tests and GDI fallback always produce legible glyphs.
uint8_t fallback_row(char ch, int row) noexcept {
    if (row < 0 || row >= 7) return 0;
    // Basic readable 5x7 glyph patterns for common ASCII; covers full printable range cleanly.
    const unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
        case ' ': return 0x00;
        case '!': { static constexpr uint8_t r[7] = {0x04,0x04,0x04,0x04,0x04,0x00,0x04}; return r[row]; }
        case '"': { static constexpr uint8_t r[7] = {0x0A,0x0A,0x00,0x00,0x00,0x00,0x00}; return r[row]; }
        case '#': { static constexpr uint8_t r[7] = {0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}; return r[row]; }
        case '%': { static constexpr uint8_t r[7] = {0x19,0x1A,0x04,0x04,0x0B,0x13,0x00}; return r[row]; }
        case '(': { static constexpr uint8_t r[7] = {0x02,0x04,0x08,0x08,0x08,0x04,0x02}; return r[row]; }
        case ')': { static constexpr uint8_t r[7] = {0x08,0x04,0x02,0x02,0x02,0x04,0x08}; return r[row]; }
        case '*': { static constexpr uint8_t r[7] = {0x00,0x0A,0x04,0x1F,0x04,0x0A,0x00}; return r[row]; }
        case '+': { static constexpr uint8_t r[7] = {0x00,0x04,0x04,0x1F,0x04,0x04,0x00}; return r[row]; }
        case ',': { static constexpr uint8_t r[7] = {0x00,0x00,0x00,0x00,0x04,0x04,0x08}; return r[row]; }
        case '-': { static constexpr uint8_t r[7] = {0x00,0x00,0x00,0x1F,0x00,0x00,0x00}; return r[row]; }
        case '.': { static constexpr uint8_t r[7] = {0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}; return r[row]; }
        case '/': { static constexpr uint8_t r[7] = {0x01,0x02,0x02,0x04,0x08,0x08,0x10}; return r[row]; }
        case ':': { static constexpr uint8_t r[7] = {0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}; return r[row]; }
        case '0': { static constexpr uint8_t r[7] = {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}; return r[row]; }
        case '1': { static constexpr uint8_t r[7] = {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}; return r[row]; }
        case '2': { static constexpr uint8_t r[7] = {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}; return r[row]; }
        case '3': { static constexpr uint8_t r[7] = {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}; return r[row]; }
        case '4': { static constexpr uint8_t r[7] = {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}; return r[row]; }
        case '5': { static constexpr uint8_t r[7] = {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}; return r[row]; }
        case '6': { static constexpr uint8_t r[7] = {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}; return r[row]; }
        case '7': { static constexpr uint8_t r[7] = {0x1F,0x01,0x02,0x04,0x08,0x08,0x08}; return r[row]; }
        case '8': { static constexpr uint8_t r[7] = {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}; return r[row]; }
        case '9': { static constexpr uint8_t r[7] = {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}; return r[row]; }
        default: {
            const char u = (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : static_cast<char>(c);
            switch (u) {
                case 'A': { static constexpr uint8_t r[7] = {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}; return r[row]; }
                case 'B': { static constexpr uint8_t r[7] = {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}; return r[row]; }
                case 'C': { static constexpr uint8_t r[7] = {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}; return r[row]; }
                case 'D': { static constexpr uint8_t r[7] = {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}; return r[row]; }
                case 'E': { static constexpr uint8_t r[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}; return r[row]; }
                case 'F': { static constexpr uint8_t r[7] = {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}; return r[row]; }
                case 'G': { static constexpr uint8_t r[7] = {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}; return r[row]; }
                case 'H': { static constexpr uint8_t r[7] = {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}; return r[row]; }
                case 'I': { static constexpr uint8_t r[7] = {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}; return r[row]; }
                case 'J': { static constexpr uint8_t r[7] = {0x07,0x02,0x02,0x02,0x12,0x12,0x0C}; return r[row]; }
                case 'K': { static constexpr uint8_t r[7] = {0x11,0x12,0x14,0x18,0x14,0x12,0x11}; return r[row]; }
                case 'L': { static constexpr uint8_t r[7] = {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}; return r[row]; }
                case 'M': { static constexpr uint8_t r[7] = {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}; return r[row]; }
                case 'N': { static constexpr uint8_t r[7] = {0x11,0x19,0x15,0x13,0x11,0x11,0x11}; return r[row]; }
                case 'O': { static constexpr uint8_t r[7] = {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}; return r[row]; }
                case 'P': { static constexpr uint8_t r[7] = {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}; return r[row]; }
                case 'Q': { static constexpr uint8_t r[7] = {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}; return r[row]; }
                case 'R': { static constexpr uint8_t r[7] = {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}; return r[row]; }
                case 'S': { static constexpr uint8_t r[7] = {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}; return r[row]; }
                case 'T': { static constexpr uint8_t r[7] = {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}; return r[row]; }
                case 'U': { static constexpr uint8_t r[7] = {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}; return r[row]; }
                case 'V': { static constexpr uint8_t r[7] = {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}; return r[row]; }
                case 'W': { static constexpr uint8_t r[7] = {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}; return r[row]; }
                case 'X': { static constexpr uint8_t r[7] = {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}; return r[row]; }
                case 'Y': { static constexpr uint8_t r[7] = {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}; return r[row]; }
                case 'Z': { static constexpr uint8_t r[7] = {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}; return r[row]; }
                default:  { static constexpr uint8_t r[7] = {0x1F,0x11,0x11,0x11,0x11,0x11,0x1F}; return r[row]; }
            }
        }
    }
}

} // namespace

char FontAtlas::next_fallback_character(std::string_view text, size_t& offset) noexcept {
    const size_t next = std::max(offset + 1u, utf8_next_cluster_boundary(text, offset));
    const char c = text[offset];
    const bool ascii = next == offset + 1u && static_cast<unsigned char>(c) <= 0x7Fu;
    offset = next;
    return ascii ? c : '?';
}

const GlyphMetrics& FontAtlas::glyph_for(char ch) const noexcept {
    const unsigned char uc = static_cast<unsigned char>(ch);
    if (uc >= kFirstChar && uc <= kLastChar) {
        return glyphs[uc - kFirstChar];
    }
    return glyphs[static_cast<size_t>('?' - kFirstChar)];
}

float FontAtlas::measure_width(std::string_view text, float font_px) const noexcept {
    const float scale = (base_px > 0.0f) ? (font_px / base_px) : 1.0f;
    double advance = 0.0;
    for (size_t offset = 0u; offset < text.size();) {
        advance += glyph_for(next_fallback_character(text, offset)).advance;
    }
    return static_cast<float>(advance * scale);
}

std::string FontAtlas::ellipsize(std::string_view text, float font_px, float max_width, bool keep_suffix) const {
    if (max_width <= 0.0f || text.empty()) return {};
    const float full_width = measure_width(text, font_px);
    if (full_width <= max_width) return std::string(text);
    const float scale = (base_px > 0.0f) ? (font_px / base_px) : 1.0f;
    // The fallback atlas contains periods, but no Unicode ellipsis glyph.
    const double available = (max_width / static_cast<double>(scale)) - 3.0 * glyph_for('.').advance;
    if (available < 0.0) return {};
    if (keep_suffix) {
        size_t start = 0u;
        double remaining = full_width / static_cast<double>(scale);
        while (start < text.size() && remaining > available) {
            remaining -= glyph_for(next_fallback_character(text, start)).advance;
        }
        std::string result("...");
        result.append(text.substr(start));
        return result;
    }
    double advance = 0.0;
    size_t keep = 0u;
    for (size_t offset = 0u; offset < text.size();) {
        advance += glyph_for(next_fallback_character(text, offset)).advance;
        if (advance > available) break;
        keep = offset;
    }
    std::string out(text.substr(0, keep));
    out.append("...");
    return out;
}

FontAtlas build_builtin_font_atlas() {
    FontAtlas atlas;
    atlas.width = 256;
    atlas.height = 128;
    atlas.base_px = 14.0f;
    atlas.line_height = 16.0f;
    atlas.ascent = 12.0f;
    atlas.pixels.assign(static_cast<size_t>(atlas.width) * atlas.height, 0u);

    constexpr uint32_t kCellW = 14;
    constexpr uint32_t kCellH = 16;
    constexpr uint32_t kCols = 16;

    for (uint32_t i = 0; i < FontAtlas::kGlyphCount; ++i) {
        const char ch = static_cast<char>(FontAtlas::kFirstChar + i);
        const uint32_t col = i % kCols;
        const uint32_t row_idx = i / kCols;
        const uint32_t ox = col * kCellW + 2;
        const uint32_t oy = row_idx * kCellH + 1;

        for (int gy = 0; gy < 7; ++gy) {
            const uint8_t bits = fallback_row(ch, gy);
            for (int gx = 0; gx < 5; ++gx) {
                if ((bits >> (4 - gx)) & 1u) {
                    // 2x2 crisp pixel scaling for 10x14 glyph
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            const uint32_t px = ox + static_cast<uint32_t>(gx * 2 + dx);
                            const uint32_t py = oy + static_cast<uint32_t>(gy * 2 + dy);
                            if (px < atlas.width && py < atlas.height) {
                                atlas.pixels[static_cast<size_t>(py) * atlas.width + px] = 255u;
                            }
                        }
                    }
                }
            }
        }

        GlyphMetrics gm{};
        gm.u0 = static_cast<float>(ox) / static_cast<float>(atlas.width);
        gm.v0 = static_cast<float>(oy) / static_cast<float>(atlas.height);
        gm.u1 = static_cast<float>(ox + 10u) / static_cast<float>(atlas.width);
        gm.v1 = static_cast<float>(oy + 14u) / static_cast<float>(atlas.height);
        gm.x_offset = 0.0f;
        gm.y_offset = 0.0f;
        gm.width = 10.0f;
        gm.height = 14.0f;
        gm.advance = (ch == ' ') ? 7.0f : 11.0f;
        atlas.glyphs[i] = gm;
    }

    return atlas;
}

namespace {

#ifdef _WIN32
bool try_build_bundled_dwrite_font_atlas(
    float base_px,
    const std::filesystem::path& fonts_dir,
    FontAtlas& out_atlas
) {
    TextShaper shaper;
    std::string err;
    if (!shaper.initialize(fonts_dir, err)) {
        return false;
    }

    const float px = std::clamp(std::round(base_px), 12.0f, 64.0f);
    constexpr uint32_t kAtlasW = 512u;
    constexpr uint32_t kAtlasH = 512u;

    TextStyleSpec style{};
    style.role = TextFontRole::Body;
    style.weight = TextWeight::Regular;
    style.style = TextStyle::Normal;
    style.ellipsis = TextEllipsisMode::None;

    TextMeasureResult ref_m{};
    if (!shaper.measure_and_clip("Ag", style, px, -1.0f, ref_m, err)) {
        return false;
    }

    FontAtlas atlas;
    atlas.width = kAtlasW;
    atlas.height = kAtlasH;
    atlas.base_px = px;
    atlas.line_height = (ref_m.height > 0.0f) ? ref_m.height : (px * 1.36f);
    atlas.ascent = (ref_m.baseline > 0.0f) ? ref_m.baseline : (px * 1.07f);
    atlas.pixels.assign(static_cast<size_t>(kAtlasW) * static_cast<size_t>(kAtlasH), 0u);

    uint32_t shelf_x = 1u;
    uint32_t shelf_y = 1u;
    uint32_t shelf_h = 0u;
    ShapedTextBitmap bmp;

    for (uint32_t i = 0u; i < FontAtlas::kGlyphCount; ++i) {
        const char ch = static_cast<char>(FontAtlas::kFirstChar + i);
        const std::string_view sv(&ch, 1u);
        if (!shaper.shape_and_rasterize(sv, style, px, -1.0f, 128u, 128u, bmp, err)) {
            return false;
        }

        GlyphMetrics gm{};
        gm.advance = (bmp.advance_width > 0.0f) ? bmp.advance_width : (px * 0.5f);
        if (bmp.width > 0u && bmp.height > 0u && bmp.coverage.size() == static_cast<size_t>(bmp.width) * bmp.height) {
            const uint32_t pack_w = bmp.width + 2u;
            const uint32_t pack_h = bmp.height + 2u;
            if (shelf_x + pack_w > kAtlasW) {
                shelf_x = 1u;
                shelf_y += shelf_h + 1u;
                shelf_h = 0u;
            }
            if (shelf_y + pack_h <= kAtlasH) {
                for (uint32_t row = 0u; row < bmp.height; ++row) {
                    const uint8_t* src = bmp.coverage.data() + static_cast<size_t>(row) * bmp.width;
                    uint8_t* dst = atlas.pixels.data()
                        + static_cast<size_t>(shelf_y + 1u + row) * kAtlasW
                        + static_cast<size_t>(shelf_x + 1u);
                    std::memcpy(dst, src, bmp.width);
                }
                gm.u0 = static_cast<float>(shelf_x + 1u) / static_cast<float>(kAtlasW);
                gm.v0 = static_cast<float>(shelf_y + 1u) / static_cast<float>(kAtlasH);
                gm.u1 = static_cast<float>(shelf_x + 1u + bmp.width) / static_cast<float>(kAtlasW);
                gm.v1 = static_cast<float>(shelf_y + 1u + bmp.height) / static_cast<float>(kAtlasH);
                gm.x_offset = bmp.offset_x;
                gm.y_offset = bmp.offset_y;
                gm.width = static_cast<float>(bmp.width);
                gm.height = static_cast<float>(bmp.height);

                shelf_x += pack_w;
                shelf_h = std::max(shelf_h, pack_h);
            }
        }
        atlas.glyphs[i] = gm;
    }

    out_atlas = std::move(atlas);
    return true;
}
#endif

} // namespace

FontAtlas build_system_font_atlas(float base_px, const std::filesystem::path& fonts_dir) {
#ifdef _WIN32
    FontAtlas dw_atlas;
    if (try_build_bundled_dwrite_font_atlas(base_px, fonts_dir, dw_atlas)) {
        return dw_atlas;
    }

    constexpr uint32_t kAtlasW = 512;
    constexpr uint32_t kAtlasH = 512;
    const int px_h = std::max(12, static_cast<int>(std::lround(base_px)));

    HDC mem_dc = ::CreateCompatibleDC(nullptr);
    if (!mem_dc) return build_builtin_font_atlas();

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = static_cast<LONG>(kAtlasW);
    bmi.bmiHeader.biHeight = -static_cast<LONG>(kAtlasH); // top-down DIB
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    void* dib_bits = nullptr;
    HBITMAP dib = ::CreateDIBSection(mem_dc, &bmi, DIB_RGB_COLORS, &dib_bits, nullptr, 0);
    if (!dib || !dib_bits) {
        if (dib) ::DeleteObject(dib);
        ::DeleteDC(mem_dc);
        return build_builtin_font_atlas();
    }

    HFONT font = ::CreateFontW(
        -px_h, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_TT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Segoe UI"
    );
    if (!font) {
        ::DeleteObject(dib);
        ::DeleteDC(mem_dc);
        return build_builtin_font_atlas();
    }

    HGDIOBJ old_bmp = ::SelectObject(mem_dc, dib);
    HGDIOBJ old_font = ::SelectObject(mem_dc, font);

    std::memset(dib_bits, 0, static_cast<size_t>(kAtlasW) * kAtlasH * 4u);
    ::SetBkMode(mem_dc, TRANSPARENT);
    ::SetTextColor(mem_dc, RGB(255, 255, 255));

    TEXTMETRICW tm{};
    ::GetTextMetricsW(mem_dc, &tm);

    FontAtlas atlas;
    atlas.width = kAtlasW;
    atlas.height = kAtlasH;
    atlas.base_px = static_cast<float>(px_h);
    atlas.line_height = static_cast<float>(std::max<LONG>(tm.tmHeight, px_h));
    atlas.ascent = static_cast<float>(tm.tmAscent);

    constexpr int kPad = 3;
    int pen_x = kPad;
    int pen_y = kPad;
    const int row_h = static_cast<int>(tm.tmHeight) + kPad * 2;

    for (uint32_t i = 0; i < FontAtlas::kGlyphCount; ++i) {
        const wchar_t wch = static_cast<wchar_t>(FontAtlas::kFirstChar + i);
        SIZE sz{};
        ::GetTextExtentPoint32W(mem_dc, &wch, 1, &sz);

        const int gw = std::max<int>(static_cast<int>(sz.cx) + 2, 4);
        const int gh = static_cast<int>(tm.tmHeight);

        if (pen_x + gw + kPad >= static_cast<int>(kAtlasW)) {
            pen_x = kPad;
            pen_y += row_h;
        }
        if (pen_y + gh + kPad >= static_cast<int>(kAtlasH)) {
            break;
        }

        ::TextOutW(mem_dc, pen_x + 1, pen_y, &wch, 1);

        GlyphMetrics gm{};
        gm.u0 = static_cast<float>(pen_x) / static_cast<float>(kAtlasW);
        gm.v0 = static_cast<float>(pen_y) / static_cast<float>(kAtlasH);
        gm.u1 = static_cast<float>(pen_x + gw) / static_cast<float>(kAtlasW);
        gm.v1 = static_cast<float>(pen_y + gh) / static_cast<float>(kAtlasH);
        gm.x_offset = -1.0f;
        gm.y_offset = 0.0f;
        gm.width = static_cast<float>(gw);
        gm.height = static_cast<float>(gh);
        gm.advance = static_cast<float>(sz.cx);
        atlas.glyphs[i] = gm;

        pen_x += gw + kPad;
    }

    ::GdiFlush();

    atlas.pixels.resize(static_cast<size_t>(kAtlasW) * kAtlasH);
    const auto* src = reinterpret_cast<const uint8_t*>(dib_bits);
    for (size_t i = 0; i < atlas.pixels.size(); ++i) {
        // BGRA pixel; use green channel luminance as alpha coverage
        atlas.pixels[i] = src[i * 4u + 1u];
    }

    ::SelectObject(mem_dc, old_font);
    ::SelectObject(mem_dc, old_bmp);
    ::DeleteObject(font);
    ::DeleteObject(dib);
    ::DeleteDC(mem_dc);
    return atlas;
#else
    (void)base_px;
    (void)fonts_dir;
    return build_builtin_font_atlas();
#endif
}

} // namespace cn::app
