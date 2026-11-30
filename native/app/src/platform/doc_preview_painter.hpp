#pragma once

#include "render/frame_builder.hpp"

#include <windows.h>
#include <memory>

namespace cn::app {

// Paints the card's vector primitives into the dialog. Only glyph and icon masks are raster assets.
class DocPreviewPainter {
public:
    DocPreviewPainter();
    ~DocPreviewPainter();
    void update(FrameScene scene, const FontAtlas& atlas, std::span<const uint8_t> icons);
    void draw(HDC dc, int x, int y) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
