#pragma once

#include "render/frame_builder.hpp"

namespace cn::app {

// Rows refer to the synchronized one-node geometry until the next edit or resize.
struct DocPreviewRow {
    const NodeGeometryPort& port;
    NodeInputScreenLayout layout;
    std::string_view label;
    std::string_view kind;
    std::string_view unit;
    bool output;
    bool hint;
    std::span<const NodeCardState::Output::Tag> tags;
};

class DocNodePreview {
public:
    void reset();
    void sync(const SchemaCatalog& catalog, const NodeSchema& schema, const JsonValue& inputs, float scale);
    std::vector<DocPreviewRow> rows(const NodeSchema& schema, const Viewport& view) const;
    FrameScene paint(const SchemaCatalog& catalog, const UiChromeState& chrome, const FontAtlas& font, float scale) const;
    void resize(const SchemaCatalog& catalog, NodeWidgetKind kind, int id, NodeWidgetSize size);

    GraphSceneGeometry geometry;
    const GraphStore& store() const noexcept { return store_; }
    const NodeGeometryEntry& card() const { return geometry.nodes().at(0); }
private:
    GraphStore store_;
};

} // namespace cn::app
