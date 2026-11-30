#include "render/node_widget_resize.hpp"

#include "render/frame_builder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace cn::app {
namespace {

constexpr double kPreviewMin = 216.0;
constexpr double kPreviewMax = 1024.0;

double rounded_resize_dimension(double size, double delta, double minimum, double maximum, double grid) noexcept {
    return std::clamp(std::round((size + delta) / grid) * grid, minimum, maximum);
}

} // namespace

NodeWidgetSize default_node_widget_size(NodeWidgetKind kind, bool input_has_handle) noexcept {
    if (kind == NodeWidgetKind::LargeImageOutput) return {kPreviewMin, kPreviewMin};
    return {input_has_handle ? 214.0 : 222.0, 80.0};
}

std::optional<NodeWidgetSize> saved_node_widget_size(NodeWidgetKind kind, bool input_has_handle,
    std::optional<double> node_width, const JsonValue& heights, int port_id
) {
    constexpr double geometry_limit = static_cast<double>(std::numeric_limits<float>::max()) / 8.0;
    if (!node_width || !std::isfinite(*node_width) || *node_width <= 0.0 || *node_width > geometry_limit) {
        return std::nullopt;
    }
    const auto* height = heights.find(std::to_string(port_id));
    if (!height || !height->is_number() || height->as_number() <= 0.0
        || !std::isfinite(height->as_number()) || height->as_number() > geometry_limit) return std::nullopt;
    const auto minimum = default_node_widget_size(kind, input_has_handle);
    return NodeWidgetSize{std::max(minimum.width, *node_width), std::max(minimum.height, height->as_number())};
}

NodeWidgetSize resize_node_widget(NodeWidgetKind kind, WidgetResizeHandle handle, NodeWidgetSize start,
    double delta_x, double delta_y, bool input_has_handle, int output_grid
) noexcept {
    if (delta_x == 0.0 && delta_y == 0.0) return start;
    const auto minimum = default_node_widget_size(kind, input_has_handle);
    const bool output = kind == NodeWidgetKind::LargeImageOutput;
    const double grid = output ? static_cast<double>(std::max(1, output_grid)) : 1.0;
    const double maximum = output ? kPreviewMax : std::numeric_limits<double>::infinity();
    if ((handle == WidgetResizeHandle::Right && delta_x != 0.0) || handle == WidgetResizeHandle::Corner) {
        start.width = rounded_resize_dimension(start.width, delta_x, minimum.width, maximum, grid);
    }
    if ((handle == WidgetResizeHandle::Bottom && delta_y != 0.0) || handle == WidgetResizeHandle::Corner) {
        start.height = rounded_resize_dimension(start.height, delta_y, minimum.height, maximum, grid);
    }
    return start;
}

WidgetResizeHandle WidgetResizeLayout::hit(float x, float y) const noexcept {
    const auto contains = [x, y](const preview::PaneRect& bounds) {
        return x >= bounds.x0 && x < bounds.x1 && y >= bounds.y0 && y < bounds.y1;
    };
    if (contains(corner) || contains(corner_content)) return WidgetResizeHandle::Corner;
    if (contains(right)) return WidgetResizeHandle::Right;
    if (contains(bottom)) return WidgetResizeHandle::Bottom;
    return WidgetResizeHandle::None;
}

WidgetResizeLayout layout_widget_resize_handles(
    const NodeInputScreenLayout& row, NodeWidgetKind kind, bool locked, float zoom
) noexcept {
    WidgetResizeLayout layout{};
    const auto& field = row.field;
    if (!field.valid() || (locked && kind == NodeWidgetKind::MultilineInput)) return layout;

    // re-resizable uses a 20px corner. Its custom Chakra Center shifts left/up by 4px.
    const float corner_half = 10.0f * zoom;
    const float offset = 4.0f * zoom;
    const preview::PaneRect corner{field.x1 - corner_half, field.y1 - corner_half,
        field.x1 + corner_half, field.y1 + corner_half};
    const preview::PaneRect content{corner.x0 - offset, corner.y0 - offset,
        corner.x1 - offset, corner.y1 - offset};
    const float svg_half = 8.0f * zoom; // Chakra Icon defaults to 1em (16px).
    const float cx = content.center_x();
    const float cy = content.center_y();
    layout.grip = {cx - svg_half, cy - svg_half, cx + svg_half, cy + svg_half};

    if (kind == NodeWidgetKind::LargeImageOutput) {
        // The clipping Center shares the output caption's horizontal inset and ends at the preview bottom.
        const auto clip_to_output = [&](const preview::PaneRect& bounds) {
            return preview::PaneRect{std::max(bounds.x0, row.label.x0), bounds.y0,
                std::min(bounds.x1, row.label.x1), field.y1};
        };
        layout.corner = clip_to_output(corner);
        layout.corner_content = clip_to_output(content);
    } else {
        layout.corner = corner;
        layout.corner_content = content;
        const float side_half = 5.0f * zoom;
        layout.right = {field.x1 - side_half, field.y0, field.x1 + side_half, field.y1};
        layout.bottom = {field.x0, field.y1 - side_half, field.x1, field.y1 + side_half};
    }
    return layout;
}

std::optional<NodeWidgetResizeHit> hit_node_widget_resize(
    const GraphSceneGeometry& geometry, const GraphStore& store, const SchemaCatalog& catalog,
    const Viewport& viewport, size_t node_index, float x, float y
) {
    if (node_index >= geometry.nodes().size() || node_index >= store.nodes().size()
        || !store.envelope().can_edit_and_save()) return std::nullopt;
    const auto& entry = geometry.nodes()[node_index];
    if (entry.is_collapsed || entry.is_breakpoint) return std::nullopt;
    // A multiline corner can reach the card's right border, where overflow is clipped.
    const double content_right = viewport.world_to_screen_x(entry.box.x + entry.box.width - entry.card_border);
    if (x >= content_right) return std::nullopt;
    const auto& node = store.nodes()[node_index];
    if (is_note_schema(node.schema_id)) return std::nullopt;
    const auto* schema = catalog.find(node.schema_id);
    if (!schema) return std::nullopt;
    const auto hit = [&](const NodeGeometryPort& port, NodeWidgetKind kind)
        -> std::optional<NodeWidgetResizeHit> {
        const auto row = project_node_input_layout(entry, port, viewport);
        const auto handles = layout_widget_resize_handles(row, kind, node.is_locked, static_cast<float>(viewport.zoom));
        const auto grip = handles.hit(x, y);
        if (grip == WidgetResizeHandle::None) return std::nullopt;
        return NodeWidgetResizeHit{node_index, kind, port.port_id, port.has_handle, grip,
            {std::round(static_cast<double>(row.field.width()) / viewport.zoom),
             std::round(static_cast<double>(row.field.height()) / viewport.zoom)}};
    };
    for (uint32_t i = 0; i < entry.input_count; ++i) {
        const auto& port = geometry.input_ports()[entry.input_begin + i];
        const auto* input = schema->find_input(port.port_id);
        if (!input || !input->multiline || input->kind != "text") continue;
        if (auto picked = hit(port, NodeWidgetKind::MultilineInput)) return picked;
    }
    for (uint32_t i = 0; i < entry.output_count; ++i) {
        const auto& port = geometry.output_ports()[entry.output_begin + i];
        const auto* output = schema->find_output(port.port_id);
        if (!output || output->kind != "large-image") continue;
        if (auto picked = hit(port, NodeWidgetKind::LargeImageOutput)) return picked;
    }
    return std::nullopt;
}

void append_widget_resize_grip(std::vector<RectInstance>& rects, const WidgetResizeLayout& handles,
    RgbaColor foreground, float opacity
) {
    if (!handles.grip.valid()) return;
    // DragHandleSVG uses a 30×30 viewBox with r=1.5 and centers at 1.5, 7.5, and 13.5.
    const float unit = handles.grip.width() / 30.0f;
    const float radius = 1.5f * unit;
    constexpr float exact_rect_mode = 0.5f; // Keep dots smaller than a pixel at low zoom.
    for (int row = 0; row < 3; ++row) {
        const float cy = handles.grip.y0 + (13.5f - static_cast<float>(row) * 6.0f) * unit;
        for (int col = 0; col < 3 - row; ++col) {
            const float cx = handles.grip.x0 + (13.5f - static_cast<float>(col) * 6.0f) * unit;
            rects.push_back({{cx - radius, cy - radius, cx + radius, cy + radius},
                {foreground.r, foreground.g, foreground.b, foreground.a * opacity * 0.75f}, {},
                {radius, 0.0f, 1.0f, exact_rect_mode}});
        }
    }
}

} // namespace cn::app
