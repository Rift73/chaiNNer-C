#include "render/stock_icons.hpp"

#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"

#include <algorithm>
#include <iterator>
#include <cmath>

namespace cn::app {
namespace {

constexpr std::string_view kNames[] = {
#include "../../assets/stock-icon-names.inc"
};

constexpr uint32_t kTileStride = kStockIconSide + 2u;

std::array<uint32_t, 2> tile_origin(uint32_t atlas_width, uint32_t icon_top, uint32_t index) noexcept {
    const uint32_t columns = atlas_width / kTileStride;
    return {(index % columns) * kTileStride + 1u, icon_top + (index / columns) * kTileStride + 1u};
}

} // namespace

std::optional<std::size_t> find_stock_icon(std::string_view name) noexcept {
    const auto found = std::lower_bound(std::begin(kNames), std::end(kNames), name);
    if (found == std::end(kNames) || *found != name) return std::nullopt;
    return static_cast<std::size_t>(found - std::begin(kNames));
}

std::optional<std::size_t> stock_icon_at_uv(const FontAtlas& atlas, float u, float v) noexcept {
    if (!atlas.stock_icon_top || atlas.width < kTileStride) return std::nullopt;
    const int x = static_cast<int>(std::lround(u * atlas.width)) - 1;
    const int y = static_cast<int>(std::lround(v * atlas.height)) - static_cast<int>(atlas.stock_icon_top) - 1;
    if (x < 0 || y < 0) return std::nullopt;
    const size_t index = static_cast<size_t>(y) / kTileStride * (atlas.width / kTileStride)
        + static_cast<size_t>(x) / kTileStride;
    return index < std::size(kNames) ? std::optional{index} : std::nullopt;
}

std::span<const uint8_t> stock_icon_pixels(std::span<const uint8_t> masks, std::size_t index) noexcept {
    if (masks.size() != std::size(kNames) * kStockIconBytes || index >= std::size(kNames)) return {};
    return masks.subspan(index * kStockIconBytes, kStockIconBytes);
}

void append_stock_icon_masks(FontAtlas& atlas, std::span<const uint8_t> masks) {
    if (atlas.stock_icon_top || atlas.width < kTileStride || !atlas.height
        || atlas.pixels.size() != static_cast<std::size_t>(atlas.width) * atlas.height
        || masks.size() != std::size(kNames) * kStockIconBytes) return;

    const uint32_t old_height = atlas.height;
    const uint32_t columns = atlas.width / kTileStride;
    const uint32_t count = static_cast<uint32_t>(std::size(kNames));
    const uint32_t rows = (count + columns - 1u) / columns;
    const uint32_t height = old_height + rows * kTileStride;
    atlas.pixels.resize(static_cast<std::size_t>(atlas.width) * height, 0);
    const float v_scale = static_cast<float>(old_height) / static_cast<float>(height);
    for (auto& glyph : atlas.glyphs) {
        glyph.v0 *= v_scale;
        glyph.v1 *= v_scale;
    }
    for (uint32_t index = 0; index < count; ++index) {
        const auto [x, y] = tile_origin(atlas.width, old_height, index);
        const auto src = stock_icon_pixels(masks, index);
        auto* dst = atlas.pixels.data() + static_cast<std::size_t>(y) * atlas.width + x;
        for (uint32_t row = 0; row < kStockIconSide; ++row) {
            std::copy_n(src.data() + row * kStockIconSide, kStockIconSide,
                        dst + static_cast<std::size_t>(row) * atlas.width);
        }
    }
    atlas.stock_icon_top = old_height;
    atlas.height = height;
}

std::optional<std::array<float, 4>> stock_icon_uv(const FontAtlas& atlas, std::string_view name) noexcept {
    if (!atlas.stock_icon_top) return std::nullopt;
    const auto index = find_stock_icon(name);
    if (!index) return std::nullopt;
    const auto [x, y] = tile_origin(atlas.width, atlas.stock_icon_top, static_cast<uint32_t>(*index));
    const float inv_w = 1.0f / static_cast<float>(atlas.width);
    const float inv_h = 1.0f / static_cast<float>(atlas.height);
    return std::array{
        static_cast<float>(x) * inv_w, static_cast<float>(y) * inv_h,
        static_cast<float>(x + kStockIconSide) * inv_w, static_cast<float>(y + kStockIconSide) * inv_h,
    };
}

bool append_stock_icon(std::vector<GlyphInstance>& base_glyphs, const FontAtlas& atlas,
                       std::string_view name, const preview::PaneRect& bounds,
                       const std::array<float, 4>& color) {
    if (!bounds.valid()) return false;
    const auto uv = stock_icon_uv(atlas, name);
    if (!uv) return false;
    base_glyphs.push_back({
        {bounds.x0, bounds.y0, bounds.x1, bounds.y1},
        {(*uv)[0], (*uv)[1], (*uv)[2], (*uv)[3]},
        {color[0], color[1], color[2], color[3]},
    });
    return true;
}

} // namespace cn::app
