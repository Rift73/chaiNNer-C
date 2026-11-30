#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdint>
#include <span>
#include <string_view>

namespace cn::app {

std::span<const uint8_t> load_stock_icon_masks(HINSTANCE instance) noexcept;

// The stock header artwork is the 256-pixel frame in the embedded app icon.
std::span<const uint8_t> load_stock_header_logo(HINSTANCE instance) noexcept;

// Stock startup splash PNG layers (src/public/splash_imgs/background.png & front.png).
std::span<const uint8_t> load_splash_logo_background(HINSTANCE instance) noexcept;
std::span<const uint8_t> load_splash_logo_front(HINSTANCE instance) noexcept;

// Resolves a 64x64 alpha mask in the packed stock icon bundle.
std::span<const uint8_t> resolve_ui_icon_mask(
    std::span<const uint8_t> packed_masks,
    std::string_view name
) noexcept;

class StockIconPainter {
public:
    StockIconPainter() = default;
    ~StockIconPainter();
    StockIconPainter(const StockIconPainter&) = delete;
    StockIconPainter& operator=(const StockIconPainter&) = delete;

    bool paint(HDC target, std::span<const uint8_t> mask, const RECT& bounds, COLORREF color, BYTE opacity = 255);
    bool paint_logo(HDC target, std::span<const uint8_t> logo, const RECT& bounds);
    void reset() noexcept;

private:
    bool paint_scaled(HDC target, std::span<const uint8_t> source, const RECT& bounds, COLORREF tint, BYTE opacity);
    bool ensure_bitmap(HDC target, int side);

    struct ScaledImage {
        const uint8_t* source = nullptr;
        int width = 0;
        int height = 0;
        COLORREF tint = CLR_INVALID;
        bool operator==(const ScaledImage&) const = default;
    };

    HDC dc_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ previous_ = nullptr;
    uint32_t* pixels_ = nullptr;
    int bitmap_side_ = 0;
    ScaledImage scaled_;
};

} // namespace cn::app
