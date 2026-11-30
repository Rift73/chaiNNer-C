#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

struct GlyphMetrics {
    float u0 = 0.0f;
    float v0 = 0.0f;
    float u1 = 0.0f;
    float v1 = 0.0f;
    float x_offset = 0.0f;
    float y_offset = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    float advance = 10.0f;
};

// Single-channel R8_UNORM glyph atlas for ASCII 32..126 rendered through Vulkan.
// Built on CPU memory using Windows GDI Segoe UI (with deterministic built-in bitmap fallback).
struct FontAtlas {
    static constexpr uint32_t kFirstChar = 32;
    static constexpr uint32_t kLastChar = 126;
    static constexpr uint32_t kGlyphCount = kLastChar - kFirstChar + 1;

    uint32_t width = 0;
    uint32_t height = 0;
    float base_px = 24.0f;
    float line_height = 28.0f;
    float ascent = 20.0f;
    std::vector<uint8_t> pixels; // width * height single-channel alpha
    std::array<GlyphMetrics, kGlyphCount> glyphs{};
    uint32_t stock_icon_top = 0; // First added row of immutable icon tiles, or zero without icons.

    // Advance one display cluster and return its character in the ASCII fallback.
    static char next_fallback_character(std::string_view text, size_t& offset) noexcept;
    const GlyphMetrics& glyph_for(char ch) const noexcept;
    float measure_width(std::string_view text, float font_px) const noexcept;
    std::string ellipsize(std::string_view text, float font_px, float max_width, bool keep_suffix = false) const;
};

// Builds an Open Sans ASCII fallback atlas via DirectWrite using private bundled fonts from
// `fonts_dir` (or <exe_dir>/resources/fonts when empty), falling back to Win32 GDI Segoe UI
// and finally the pure CPU built-in bitmap atlas if unavailable.
FontAtlas build_system_font_atlas(
    float base_px = 24.0f,
    const std::filesystem::path& fonts_dir = {}
);

// Pure CPU built-in bitmap atlas (zero OS dependencies, ideal for headless unit tests).
FontAtlas build_builtin_font_atlas();

} // namespace cn::app
