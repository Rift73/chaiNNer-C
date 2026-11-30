#include "platform/stock_icon_painter.hpp"

#include "platform/editor_shell_assets.h"
#include "render/stock_icons.hpp"

#include <algorithm>
#include <cstring>

namespace cn::app {
namespace {

constexpr int kLogoSide = 256;
constexpr size_t kLogoBytes = kLogoSide * kLogoSide * 4u;

std::span<const uint8_t> resource_bytes(HINSTANCE instance, int id, LPCWSTR kind) noexcept {
    const HRSRC resource = ::FindResourceW(instance, MAKEINTRESOURCEW(id), kind);
    if (!resource) return {};
    const HGLOBAL loaded = ::LoadResource(instance, resource);
    if (!loaded) return {};
    const auto* const bits = static_cast<const uint8_t*>(::LockResource(loaded));
    return bits ? std::span(bits, static_cast<std::size_t>(::SizeofResource(instance, resource)))
                : std::span<const uint8_t>{};
}

template<typename ReadPixel>
void scale_coverage(uint32_t* pixels, int stride, int width, int height, int side, ReadPixel pixel) {
    // Box-filter coverage before sending a same-size DIB to GDI. Coordinates and
    // overlap weights are integral in units of the destination width/height.
    const unsigned area = static_cast<unsigned>(side * side);
    for (int y = 0; y < height; ++y) {
        const int y0 = y * side;
        const int y1 = y0 + side;
        for (int x = 0; x < width; ++x) {
            const int x0 = x * side;
            const int x1 = x0 + side;
            unsigned a = 0, r = 0, g = 0, b = 0;
            for (int sy = y0 / height; sy <= (y1 - 1) / height; ++sy) {
                const int dy = std::min(y1, (sy + 1) * height) - std::max(y0, sy * height);
                for (int sx = x0 / width; sx <= (x1 - 1) / width; ++sx) {
                    const int dx = std::min(x1, (sx + 1) * width) - std::max(x0, sx * width);
                    const auto weight = static_cast<unsigned>(dx * dy);
                    const uint32_t c = pixel(sx, sy);
                    a += (c >> 24u) * weight;
                    r += ((c >> 16u) & 255u) * weight;
                    g += ((c >> 8u) & 255u) * weight;
                    b += (c & 255u) * weight;
                }
            }
            const auto average = [area](unsigned sum) { return (sum + area / 2u) / area; };
            pixels[static_cast<size_t>(y) * stride + x] = (average(a) << 24u)
                | (average(r) << 16u) | (average(g) << 8u) | average(b);
        }
    }
}

uint32_t premultiplied_bgra(uint32_t r, uint32_t g, uint32_t b, uint32_t a) noexcept {
    return (a << 24u) | (((r * a + 127u) / 255u) << 16u)
        | (((g * a + 127u) / 255u) << 8u) | ((b * a + 127u) / 255u);
}

} // namespace

std::span<const uint8_t> load_stock_icon_masks(HINSTANCE instance) noexcept {
    return resource_bytes(instance, IDR_STOCK_ICON_MASKS, RT_RCDATA);
}

std::span<const uint8_t> load_stock_header_logo(HINSTANCE instance) noexcept {
    const auto group = resource_bytes(instance, IDI_CHAINNER, RT_GROUP_ICON);
    if (group.size() < 6u) return {};
    const int id = ::LookupIconIdFromDirectoryEx(
        const_cast<BYTE*>(group.data()), TRUE, kLogoSide, kLogoSide, LR_DEFAULTCOLOR);
    if (!id) return {};
    const auto image = resource_bytes(instance, id, RT_ICON);
    BITMAPINFOHEADER header{};
    if (image.size() < sizeof(header) + kLogoBytes) return {};
    std::memcpy(&header, image.data(), sizeof(header));
    // An icon frame stores a bottom-up BGRA color bitmap before its optional mask.
    if (header.biSize != sizeof(header) || header.biWidth != kLogoSide || header.biHeight != 2 * kLogoSide
        || header.biPlanes != 1 || header.biBitCount != 32 || header.biCompression != BI_RGB) return {};
    return image.subspan(sizeof(header), kLogoBytes);
}

std::span<const uint8_t> load_splash_logo_background(HINSTANCE instance) noexcept {
    return resource_bytes(instance, IDR_SPLASH_LOGO_BG, RT_RCDATA);
}

std::span<const uint8_t> load_splash_logo_front(HINSTANCE instance) noexcept {
    return resource_bytes(instance, IDR_SPLASH_LOGO_FRONT, RT_RCDATA);
}

std::span<const uint8_t> resolve_ui_icon_mask(
    std::span<const uint8_t> packed_masks,
    std::string_view name
) noexcept {
    const auto index = find_stock_icon(name);
    return index ? stock_icon_pixels(packed_masks, *index) : std::span<const uint8_t>{};
}

StockIconPainter::~StockIconPainter() { reset(); }

void StockIconPainter::reset() noexcept {
    if (previous_) ::SelectObject(dc_, previous_);
    if (bitmap_) ::DeleteObject(bitmap_);
    if (dc_) ::DeleteDC(dc_);
    dc_ = nullptr;
    bitmap_ = nullptr;
    previous_ = nullptr;
    pixels_ = nullptr;
    bitmap_side_ = 0;
    scaled_ = {};
}

bool StockIconPainter::ensure_bitmap(HDC target, int side) {
    if (pixels_ && bitmap_side_ >= side) return true;
    reset();
    dc_ = ::CreateCompatibleDC(target);
    if (!dc_) return false;
    BITMAPINFO info{};
    info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    const int size = std::max(side, static_cast<int>(kStockIconSide));
    info.bmiHeader.biWidth = size;
    info.bmiHeader.biHeight = -size;
    info.bmiHeader.biPlanes = 1;
    info.bmiHeader.biBitCount = 32;
    info.bmiHeader.biCompression = BI_RGB;
    void* bits = nullptr;
    bitmap_ = ::CreateDIBSection(dc_, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (bitmap_ && bits) {
        previous_ = ::SelectObject(dc_, bitmap_);
        if (previous_ && previous_ != HGDI_ERROR) {
            pixels_ = static_cast<uint32_t*>(bits);
            bitmap_side_ = size;
            return true;
        }
        previous_ = nullptr;
    }
    reset();
    return false;
}

bool StockIconPainter::paint(HDC target, std::span<const uint8_t> mask,
                              const RECT& bounds, COLORREF color, BYTE opacity) {
    return mask.size() == kStockIconBytes && paint_scaled(target, mask, bounds, color, opacity);
}

bool StockIconPainter::paint_logo(HDC target, std::span<const uint8_t> logo, const RECT& bounds) {
    return logo.size() == kLogoBytes && paint_scaled(target, logo, bounds, CLR_INVALID, 255);
}

bool StockIconPainter::paint_scaled(HDC target, std::span<const uint8_t> source,
                                    const RECT& bounds, COLORREF tint, BYTE opacity) {
    if (::IsRectEmpty(&bounds)) return false;
    const int width = bounds.right - bounds.left;
    const int height = bounds.bottom - bounds.top;
    if (!ensure_bitmap(target, std::max(width, height))) return false;
    const ScaledImage image{source.data(), width, height, tint};
    if (scaled_ != image) {
        if (source.size() == kStockIconBytes) {
            const uint32_t r = GetRValue(tint), g = GetGValue(tint), b = GetBValue(tint);
            scale_coverage(pixels_, bitmap_side_, width, height, kStockIconSide, [&](int sx, int sy) {
                return premultiplied_bgra(r, g, b, source[static_cast<size_t>(sy) * kStockIconSide + sx]);
            });
        } else {
            scale_coverage(pixels_, bitmap_side_, width, height, kLogoSide, [&](int sx, int sy) {
                const size_t offset = (static_cast<size_t>(kLogoSide - 1 - sy) * kLogoSide + sx) * 4u;
                return premultiplied_bgra(source[offset + 2u], source[offset + 1u], source[offset], source[offset + 3u]);
            });
        }
        scaled_ = image;
    }
    const BLENDFUNCTION blend{AC_SRC_OVER, 0, opacity, AC_SRC_ALPHA};
    const BOOL blended = ::AlphaBlend(target, bounds.left, bounds.top, width, height,
        dc_, 0, 0, width, height, blend);
    // The next paint rewrites this DIB's backing memory directly.
    ::GdiFlush();
    return blended != FALSE;
}

} // namespace cn::app
