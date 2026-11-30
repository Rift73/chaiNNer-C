#pragma once

#include "preview/preview_viewport.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

namespace cn::app {

struct FontAtlas;
struct GlyphInstance;

inline constexpr uint32_t kStockIconSide = 64;
inline constexpr std::size_t kStockIconBytes = kStockIconSide * kStockIconSide;

std::optional<std::size_t> find_stock_icon(std::string_view name) noexcept;
std::optional<std::size_t> stock_icon_at_uv(const FontAtlas& atlas, float u, float v) noexcept;
std::span<const uint8_t> stock_icon_pixels(std::span<const uint8_t> masks, std::size_t index) noexcept;

// Extends the immutable R8 atlas before its initial upload, preserving all existing glyphs.
void append_stock_icon_masks(FontAtlas& atlas, std::span<const uint8_t> masks);

std::optional<std::array<float, 4>> stock_icon_uv(const FontAtlas& atlas, std::string_view name) noexcept;

// These glyph instances always sample the immutable atlas, including during shaped text rendering.
bool append_stock_icon(std::vector<GlyphInstance>& base_glyphs, const FontAtlas& atlas,
                       std::string_view name, const preview::PaneRect& bounds,
                       const std::array<float, 4>& color);

} // namespace cn::app
