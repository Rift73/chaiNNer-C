#pragma once

#include "core/json.hpp"
#include "preview/preview_viewport.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cn::app {

class GraphSceneGeometry;
class GraphStore;
class SchemaCatalog;
struct NodeInputScreenLayout;
struct RgbaColor;
struct RectInstance;
struct Viewport;

enum class NodeWidgetKind : uint8_t { MultilineInput, LargeImageOutput };
enum class WidgetResizeHandle : uint8_t { None, Right, Bottom, Corner };

struct NodeWidgetSize {
    double width = 0.0;
    double height = 0.0;
    bool operator==(const NodeWidgetSize&) const noexcept = default;
};

struct WidgetResizeLayout {
    preview::PaneRect right{};
    preview::PaneRect bottom{};
    preview::PaneRect corner{};
    preview::PaneRect corner_content{};
    preview::PaneRect grip{};

    WidgetResizeHandle hit(float x, float y) const noexcept;
};

struct NodeWidgetResizeHit {
    size_t node_index = 0;
    NodeWidgetKind kind = NodeWidgetKind::MultilineInput;
    int port_id = 0;
    bool input_has_handle = false;
    WidgetResizeHandle handle = WidgetResizeHandle::None;
    NodeWidgetSize start_size{};
};

struct NodeWidgetResizeDraft {
    uint64_t document_id = 0;
    std::string node_id;
    NodeWidgetKind kind = NodeWidgetKind::MultilineInput;
    int port_id = 0;
    NodeWidgetSize size{};
    bool operator==(const NodeWidgetResizeDraft&) const noexcept = default;
};

NodeWidgetSize default_node_widget_size(NodeWidgetKind kind, bool input_has_handle) noexcept;
std::optional<NodeWidgetSize> saved_node_widget_size(NodeWidgetKind kind, bool input_has_handle,
    std::optional<double> node_width, const JsonValue& heights, int port_id);
NodeWidgetSize resize_node_widget(NodeWidgetKind kind, WidgetResizeHandle handle, NodeWidgetSize start,
    double delta_x, double delta_y, bool input_has_handle, int output_grid) noexcept;
WidgetResizeLayout layout_widget_resize_handles(
    const NodeInputScreenLayout& row, NodeWidgetKind kind, bool locked, float projected_zoom
) noexcept;
std::optional<NodeWidgetResizeHit> hit_node_widget_resize(
    const GraphSceneGeometry& geometry, const GraphStore& store, const SchemaCatalog& catalog,
    const Viewport& viewport, size_t node_index, float x, float y
);
void append_widget_resize_grip(std::vector<RectInstance>& rects, const WidgetResizeLayout& handles,
    RgbaColor foreground, float opacity);

} // namespace cn::app
