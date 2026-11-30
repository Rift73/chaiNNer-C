#include "platform/win32_app.hpp"

#include <cmath>
#include <utility>

namespace cn::app {
namespace {

std::pair<double, double> resize_pointer(float x, float y, double css_scale, double content_top) noexcept {
    if (css_scale == 0.0) return {x, y};
    return {std::floor(x / css_scale), std::floor((y - content_top) / css_scale)};
}

} // namespace

std::optional<NodeWidgetResizeHit> Win32App::widget_resize_at(float x, float y) {
    if (maximized_preview_ || !canvas_bounds().contains(x, y)) return std::nullopt;
    const auto node = canvas_node_at(x, y);
    if (!node) return std::nullopt;
    return hit_node_widget_resize(synced_scene_geometry(), controller_.store(), editor_catalog(),
        canvas_screen_viewport(), *node, x, y);
}

bool Win32App::begin_widget_resize(size_t node_index, float x, float y) {
    const auto hit = hit_node_widget_resize(synced_scene_geometry(), controller_.store(), editor_catalog(),
        canvas_screen_viewport(), node_index, x, y);
    if (!hit) return false;
    const auto& store = controller_.store();
    const auto& node = store.nodes()[hit->node_index];
    WidgetResizeGesture gesture{};
    gesture.document_id = store.document_id();
    gesture.node_id = node.id;
    gesture.field = *hit;
    gesture.current = hit->start_size;
    gesture.resize_scale = canvas_screen_viewport().zoom;
    if (hit->kind == NodeWidgetKind::LargeImageOutput && shell_.active()) {
        // re-resizable receives the renderer's last onMoveEnd zoom and integer mouse client coordinates.
        // Opening a saved graph restores its camera without changing the resize scale.
        INPUT_MESSAGE_SOURCE source{};
        const bool touch_or_pen = ::GetCurrentInputMessageSource(&source)
            && (source.deviceType == IMDT_TOUCH || source.deviceType == IMDT_PEN);
        gesture.mouse_css_scale = touch_or_pen ? 0.0 : shell_scale();
        gesture.resize_scale = controller_.last_viewport_move_zoom() * (touch_or_pen ? shell_scale() : 1.0);
    }
    const auto [px, py] = resize_pointer(x, y, gesture.mouse_css_scale, editor_content_area().y0);
    gesture.start_x = px;
    gesture.start_y = py;
    gesture.output_grid = chrome_.snap_to_grid ? chrome_.snap_to_grid_amount : 1;
    widget_resize_ = std::move(gesture);
    ::SetCapture(hwnd_);
    if (::GetCapture() != hwnd_) widget_resize_.reset();
    return true;
}

bool Win32App::widget_resize_pointer(float x, float y, bool release) {
    if (!widget_resize_) return false;
    const auto& store = controller_.store();
    auto& gesture = *widget_resize_;
    if (gesture.document_id != store.document_id() || !store.find_node(gesture.node_id)) {
        finish_widget_resize(false);
        return true;
    }
    const auto& field = gesture.field;
    const auto [px, py] = resize_pointer(x, y, gesture.mouse_css_scale, editor_content_area().y0);
    const double dx = (px - gesture.start_x) / gesture.resize_scale;
    const double dy = (py - gesture.start_y) / gesture.resize_scale;
    const auto size = resize_node_widget(field.kind, field.handle, field.start_size, dx, dy,
        field.input_has_handle, gesture.output_grid);
    if (size != gesture.current) {
        gesture.current = size;
        scene_geometry_.set_widget_resize(NodeWidgetResizeDraft{
            gesture.document_id, gesture.node_id, field.kind, field.port_id, size});
        force_present_ = true;
    }
    if (release) finish_widget_resize(true);
    return true;
}

bool Win32App::finish_widget_resize(bool commit) {
    const auto gesture = std::exchange(widget_resize_, std::nullopt);
    if (!gesture) return true;
    scene_geometry_.set_widget_resize(std::nullopt);
    if (::GetCapture() == hwnd_) ::ReleaseCapture();
    force_present_ = true;
    if (!commit || gesture->field.start_size == gesture->current) return true;

    const auto& store = controller_.store();
    const auto* node = gesture->document_id == store.document_id() ? store.find_node(gesture->node_id) : nullptr;
    const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
    const bool output = gesture->field.kind == NodeWidgetKind::LargeImageOutput;
    const int port = gesture->field.port_id;
    if (!node || !schema || node->is_collapsed || !store.envelope().can_edit_and_save()) return true;
    if (output) {
        const auto* field = schema->find_output(port);
        if (!field || field->kind != "large-image") return true;
    } else {
        const auto* field = schema->find_input(port);
        if (!field || !field->multiline || field->kind != "text" || node->is_locked) return true;
    }
    JsonValue heights = output ? node->output_height : node->input_height;
    heights.set(std::to_string(port), JsonValue(gesture->current.height));
    const auto property = output ? NodeAuthoringProperty::OutputHeight : NodeAuthoringProperty::InputHeight;
    const auto result = controller_.apply_authoring(AuthoringEdit::make_batch({
        AuthoringEdit::make_set_node_property(node->id, NodeAuthoringProperty::NodeWidth, JsonValue(gesture->current.width)),
        AuthoringEdit::make_set_node_property(node->id, property, std::move(heights)),
    }), editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not save the new field size." : result.error, true);
        return false;
    }
    if (result.changed) on_graph_mutated(false);
    return true;
}

bool Win32App::widget_resize_cursor(float x, float y) {
    if (!widget_resize_ && (drag_mode_ != DragMode::None || frame_seek_press_)) return false;
    const auto hit = widget_resize_ ? std::optional<NodeWidgetResizeHit>{widget_resize_->field} : widget_resize_at(x, y);
    if (!hit) return false;
    const auto cursor = hit->handle == WidgetResizeHandle::Corner ? IDC_SIZENWSE
        : hit->handle == WidgetResizeHandle::Right ? IDC_SIZEWE : IDC_SIZENS;
    ::SetCursor(::LoadCursorW(nullptr, cursor));
    return true;
}

} // namespace cn::app
