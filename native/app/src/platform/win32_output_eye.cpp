#include "platform/win32_app.hpp"

#include <algorithm>

namespace cn::app {

std::optional<PortRef> Win32App::output_eye_at(size_t index, float x, float y) {
    if (maximized_preview_ || chrome_.canvas_interaction_locked) return std::nullopt;
    const auto& store = controller_.store();
    const auto& geometry = synced_scene_geometry();
    const auto& entry = geometry.nodes()[index];
    if (entry.is_collapsed) return std::nullopt;
    const auto& node = store.nodes()[index];
    const auto& rows = geometry.card_state(index).output_sockets;
    const auto viewport = canvas_screen_viewport();
    const bool can_create = store.envelope().can_edit_and_save() && image_viewer_available(editor_catalog());
    for (uint32_t i = 0; i < entry.output_count; ++i) {
        const auto& port = geometry.output_ports()[entry.output_begin + i];
        if (port.schema_port_index >= rows.size() || !rows[port.schema_port_index].eye_enabled(can_create)) continue;
        if (project_output_eye(entry, port, viewport).contains(x, y)) return PortRef{node.id, port.port_id};
    }
    return std::nullopt;
}

std::optional<PortRef> Win32App::output_eye_at(float x, float y) {
    if (!canvas_bounds().contains(x, y) || canvas_control_at(x, y) != CanvasControlAction::None
        || minimap_at(x, y) || marquee_selection_contains(x, y)) return std::nullopt;
    const auto index = canvas_node_at(x, y);
    auto eye = index ? output_eye_at(*index, x, y) : std::nullopt;
    if (eye && hit_test_port(synced_scene_geometry(), controller_.store(),
        canvas_screen_viewport(), x, y, canvas_hit_height())) return std::nullopt;
    return eye;
}

void Win32App::set_output_eye_hover(std::optional<PortRef> output) {
    if (chrome_.hovered_output_eye == output) return;
    if (output && !chrome_.hovered_output_eye) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    chrome_.hovered_output_eye = std::move(output);
    force_present_ = true;
}

void Win32App::activate_output_eye(const PortRef& output, bool pointer) {
    if (output.direction != PortDirection::Output || maximized_preview_ || chrome_.canvas_interaction_locked
        || is_any_modal_open() || drag_mode_ != DragMode::None || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) return;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(output.node_id);
    if (!index) return;
    const auto& source = store.nodes()[*index];
    const auto* schema = editor_catalog().find(source.schema_id);
    if (!schema || source.is_collapsed) return;
    const auto port = std::ranges::find(schema->outputs, output.port_id, &OutputSchema::id);
    if (port == schema->outputs.end()) return;
    const size_t slot = static_cast<size_t>(port - schema->outputs.begin());
    const auto& geometry = synced_scene_geometry();
    const auto& data = geometry.card_state(*index).output_sockets[slot];
    const auto& entry = geometry.nodes()[*index];
    const auto presented = std::span(geometry.output_ports()).subspan(entry.output_begin, entry.output_count);
    const auto row = std::ranges::find(presented, output.port_id, &NodeGeometryPort::port_id);
    if (row == presented.end() || !project_output_eye(entry, *row, canvas_screen_viewport()).valid()) return;
    const bool can_create = store.envelope().can_edit_and_save() && image_viewer_available(editor_catalog());
    if (!data.eye_enabled(can_create)) return;

    GraphCommand selection;
    selection.type = GraphCommand::Type::SelectNodes;
    selection.old_selection = store.selected_node_ids();
    if (data.viewer) {
        selection.new_selection = {store.nodes()[*data.viewer].id};
        if (controller_.dispatch(selection)) on_graph_mutated(true);
        return;
    }

    // The stock node wrapper also selects a previously unselected source on the
    // initial pointer click. Selection never belongs to the durable edit.
    if (pointer && !source.selected) selection.new_selection.push_back(source.id);
    const double ordinal = static_cast<double>(slot);
    const auto edit = AuthoringEdit::make_add_image_viewer(output,
        entry.box.x + entry.box.width + 75.0 + 20.0 * ordinal, entry.box.y + 30.0 * ordinal);
    const auto result = controller_.apply_authoring(edit, editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not create a connected View Image node." : result.error, true);
        return;
    }
    if (result.changed) {
        selection.new_selection.insert(selection.new_selection.begin(), result.created_node_id);
        if (pointer && selection.new_selection.size() > 1u && (::GetKeyState(VK_CONTROL) & 0x8000) == 0) {
            chrome_.clear_edge_selection();
        }
        controller_.dispatch(selection);
        on_graph_mutated(true);
    }
}

} // namespace cn::app
