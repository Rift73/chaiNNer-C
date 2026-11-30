#include "platform/win32_app.hpp"

#include "authoring/edge_routing.hpp"
#include "platform/stock_context_menu.hpp"
#include "render/edge_geometry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace cn::app {
namespace {

enum EdgeMenuCmd : UINT {
    kEdgeCmdAddBreakpoint = 1,
    kEdgeCmdDelete = 2,
};

enum BreakpointMenuCmd : UINT {
    kBpCmdRemoveBreakpoint = 1,
    kBpCmdRemoveEdge = 2,
};

bool is_plain_alt_held() noexcept {
    return ((::GetKeyState(VK_MENU) & 0x8000) != 0) && !is_altgr_active();
}

} // namespace

void Win32App::clear_edge_routing_transient_state() noexcept {
    chrome_.hovered_breakpoint_node_id.clear();
    chrome_.hovered_edge_unlink = false;
    chrome_.colliding_edge_id.clear();
    chrome_.colliding_node_id.clear();
    chrome_.alt_held = false;
    pending_edge_insertion_.reset();
    suppress_next_alt_menu_ = false;
}

void Win32App::action_add_edge_breakpoint(const std::string& edge_id, double world_x, double world_y) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || edge_id.empty()) {
        return;
    }
    if (chrome_.canvas_interaction_locked) return;
    const auto& store = controller_.store();
    if (!store.envelope().can_edit_and_save()) {
        const auto& reason = store.envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    double bx = world_x;
    double by = world_y;
    if (settings_.snap_to_grid && settings_.snap_to_grid_amount >= 1) {
        bx = snap_coordinate_to_grid(bx, settings_.snap_to_grid_amount);
        by = snap_coordinate_to_grid(by, settings_.snap_to_grid_amount);
    }

    const AuthoringApplyResult res = controller_.apply_authoring(
        AuthoringEdit::make_add_edge_breakpoint(edge_id, bx, by),
        editor_catalog(),
        true
    );
    if (!res.ok) {
        set_notice(res.error.empty() ? "Could not add breakpoint." : res.error, true);
        return;
    }
    if (res.changed) {
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        on_graph_mutated(true);
    }
}

void Win32App::action_remove_edge_breakpoint(const std::string& node_id) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || node_id.empty()) {
        return;
    }
    if (chrome_.canvas_interaction_locked) return;
    const auto& store = controller_.store();
    if (!store.envelope().can_edit_and_save()) {
        const auto& reason = store.envelope().read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }

    const AuthoringApplyResult res = controller_.apply_authoring(
        AuthoringEdit::make_remove_edge_breakpoint(node_id),
        editor_catalog(),
        true
    );
    if (!res.ok) {
        set_notice(res.error.empty() ? "Could not remove breakpoint." : res.error, true);
        return;
    }
    if (res.changed) {
        chrome_.hovered_breakpoint_node_id.clear();
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        on_graph_mutated(true);
    }
}

void Win32App::show_edge_context_menu(
    std::string edge_id,
    double world_x,
    double world_y,
    POINT screen_point
) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || edge_id.empty()) {
        return;
    }
    const auto& store = controller_.store();
    const uint64_t document = store.document_id();
    const auto edge = std::ranges::find(store.edges(), edge_id, &EdgeRecord::id);
    if (edge == store.edges().end()) return;
    const auto* source = store.find_node(edge->source);
    const auto* target = store.find_node(edge->target);
    const bool editable = store.envelope().can_edit_and_save() && !chrome_.canvas_interaction_locked;
    const bool can_split = editable && source && target
        && ((!source->is_locked && !target->is_locked) || (!is_breakpoint_node(*source) && !is_breakpoint_node(*target)))
        && edge->source_output_id >= 0 && edge->target_input_id >= 0;
    const std::array menu{
        graph_context_item(kEdgeCmdAddBreakpoint, "edgeMenu.addBreakpoint", "Add Breakpoint", "AddIcon", can_split),
        graph_context_item(kEdgeCmdDelete, "edgeMenu.delete", "Delete", "DeleteIcon", editable),
    };
    const auto picked = static_cast<EdgeMenuCmd>(track_graph_context_menu(screen_point, menu));

    if (store.document_id() != document || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    if (std::ranges::find(store.edges(), edge_id, &EdgeRecord::id) == store.edges().end()) return;

    switch (picked) {
        case kEdgeCmdAddBreakpoint:
            action_add_edge_breakpoint(edge_id, world_x, world_y);
            break;
        case kEdgeCmdDelete:
            action_remove_edge(edge_id);
            break;
        default:
            break;
    }
}

void Win32App::show_breakpoint_context_menu(std::string node_id, POINT screen_point) {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || node_id.empty()) {
        return;
    }
    const auto& store = controller_.store();
    const NodeRecord* node = store.find_node(node_id);
    if (!node || !is_breakpoint_node(*node)) {
        return;
    }
    const uint64_t document = store.document_id();
    const bool editable = store.envelope().can_edit_and_save() && !node->is_locked;
    const bool can_join = editable && !chrome_.canvas_interaction_locked;
    const std::array menu{
        graph_context_item(kBpCmdRemoveBreakpoint, "breakpoint.removeBreakpoint", "Remove Breakpoint", "DeleteIcon", can_join),
        graph_context_item(kBpCmdRemoveEdge, "breakpoint.removeEdge", "Remove Edge", "DeleteIcon", editable),
    };
    const auto picked = static_cast<BreakpointMenuCmd>(track_graph_context_menu(screen_point, menu));

    if (store.document_id() != document || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) {
        return;
    }
    node = store.find_node(node_id);
    if (!node || !is_breakpoint_node(*node)) {
        return;
    }

    switch (picked) {
        case kBpCmdRemoveBreakpoint:
            action_remove_edge_breakpoint(node_id);
            break;
        case kBpCmdRemoveEdge: {
            if (!store.envelope().can_edit_and_save()) return;
            const AuthoringApplyResult res = controller_.apply_authoring(
                AuthoringEdit::make_delete_nodes({node_id}),
                editor_catalog(),
                true
            );
            if (!res.ok) {
                set_notice(res.error.empty() ? "Could not remove edge." : res.error, true);
            } else if (res.changed) {
                chrome_.hovered_edge_id.clear();
                chrome_.hovered_edge_unlink = false;
                chrome_.hovered_breakpoint_node_id.clear();
                on_graph_mutated(true);
            }
            break;
        }
        default:
            break;
    }
}

void Win32App::action_remove_edge(const std::string& edge_id) {
    if (chrome_.canvas_interaction_locked) return;
    const auto& envelope = controller_.store().envelope();
    if (!envelope.can_edit_and_save()) {
        const auto& reason = envelope.read_only_reason;
        set_notice(reason.empty() ? "This chain is view-only and cannot be edited." : reason, true);
        return;
    }
    if (drag_mode_ == DragMode::DragNode || controller_.has_active_move_gesture()) {
        cancel_active_interaction(/*release_capture=*/true, /*restore_selection_and_sync=*/true);
    }
    const auto result = controller_.apply_authoring(
        AuthoringEdit::make_disconnect_edge(edge_id), editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not remove edge." : result.error, true);
    } else if (result.changed) {
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        on_graph_mutated(true);
        if (const auto& focus = graph_accessibility_focus_;
            focus && std::ranges::find(result.removed_edge_ids, focus->id) != result.removed_edge_ids.end()
                && !describe_graph_accessibility(*focus)) {
            graph_accessibility_focus_.reset();
            graph_accessibility_show_focus_ = false;
            if (::GetFocus() == hwnd_) graph_accessibility_.focus_changed({});
        }
    }
}

bool Win32App::try_edge_routing_left_down(float mx, float my, bool alt, bool ctrl, bool shift) {
    if (chrome_.canvas_interaction_locked || !canvas_bounds().contains(mx, my)) {
        return false;
    }
    const auto& store = controller_.store();
    const auto& geom = synced_scene_geometry();
    const Viewport vp = canvas_screen_viewport();
    const float hit_h = canvas_hit_height();

    // 1. Arm the unlink button until a left release over the same edge.
    if (!alt && !ctrl && !shift) {
        if (const auto unlink_hit = hit_test_edge_unlink_button(geom, store, vp, chrome_, mx, my, hit_h);
            unlink_hit.has_value()) {
            pressed_edge_unlink_ = EdgeUnlinkPress{store.document_id(), unlink_hit->edge_id};
            drag_mode_ = DragMode::EdgeUnlink;
            ::SetCapture(hwnd_);
            if (::GetCapture() != hwnd_) {
                pressed_edge_unlink_.reset();
                drag_mode_ = DragMode::None;
            }
            return true;
        }
    }

    // 2. Stock Alt+Click on an edge inserts a breakpoint at the clicked world position.
    if (alt && !ctrl && !shift) {
        const CanvasHitResult hit = hit_test_canvas(geom, store, vp, mx, my, hit_h, chrome_.selected_edge_ids());
        if (hit.kind == CanvasHitResult::Kind::Edge) {
            suppress_next_alt_menu_ = true;
            action_add_edge_breakpoint(
                hit.edge.edge_id,
                vp.screen_to_world_x(static_cast<double>(mx)),
                vp.screen_to_world_y(static_cast<double>(my))
            );
            return true;
        }
    }

    return false;
}

bool Win32App::try_edge_routing_double_click(size_t node_index) {
    const auto& store = controller_.store();
    if (node_index >= store.nodes().size()) {
        return false;
    }
    const NodeRecord& node = store.nodes()[node_index];
    if (!is_breakpoint_node(node)) {
        return false;
    }
    action_remove_edge_breakpoint(node.id);
    return true;
}

void Win32App::update_edge_routing_hover(float mx, float my) {
    const bool alt = is_plain_alt_held();
    chrome_.alt_held = alt;

    const auto& store = controller_.store();
    const auto& geom = synced_scene_geometry();
    const Viewport vp = canvas_screen_viewport();
    const float hit_h = canvas_hit_height();

    (void)canvas_authoring_.on_mouse_move(
        store, editor_catalog(), vp, mx, my, hit_h, chrome_
    );
    if (!canvas_authoring_.is_dragging_connection() && chrome_.hovered_port) {
        const auto node = store.find_node_index(chrome_.hovered_port->node_id);
        if (node && slider_thumb_over_port(*node, mx, my)) chrome_.hovered_port.reset();
    }

    if (!chrome_.hovered_port && chrome_.hovered_edge_id.empty()) {
        if (const auto node_idx = hit_test_node(geom, vp, mx, my, hit_h);
            node_idx.has_value() && *node_idx < store.nodes().size()
            && is_breakpoint_node(store.nodes()[*node_idx])) {
            chrome_.hovered_breakpoint_node_id = store.nodes()[*node_idx].id;
            return;
        }
    }
    chrome_.hovered_breakpoint_node_id.clear();
}

void Win32App::update_alt_wire_insertion_preview(float mx, float my) {
    const bool alt = is_plain_alt_held();
    chrome_.alt_held = alt;

    auto clear_preview = [&]() {
        pending_edge_insertion_.reset();
        chrome_.colliding_edge_id.clear();
        chrome_.colliding_node_id.clear();
    };

    if (!alt || !drag_moved_ || drag_mode_ != DragMode::DragNode || drag_from_marquee_
        || node_drag_started_with_control_
        || !controller_.has_active_move_gesture()
        || !controller_.store().envelope().can_edit_and_save()) {
        clear_preview();
        return;
    }

    suppress_next_alt_menu_ = true;

    const auto& store = controller_.store();
    const auto& sel_indices = store.selected_node_indices();
    if (sel_indices.size() != 1u || sel_indices.front() >= store.nodes().size()) {
        clear_preview();
        return;
    }

    const size_t dragged_idx = sel_indices.front();
    const auto& geom = synced_scene_geometry();
    const Viewport vp = canvas_screen_viewport();
    const double wx = vp.screen_to_world_x(static_cast<double>(mx));
    const double wy = vp.screen_to_world_y(static_cast<double>(my));

    const auto cand = find_node_on_edge_insertion(
        store, geom, editor_catalog(), dragged_idx, wx, wy
    );
    if (!cand.has_value()) {
        clear_preview();
        return;
    }

    pending_edge_insertion_ = cand;
    chrome_.colliding_edge_id = cand->edge_id;
    chrome_.colliding_node_id = store.nodes()[dragged_idx].id;
}

bool Win32App::try_commit_alt_wire_insertion_on_drop(float mx, float my) {
    const bool alt = is_plain_alt_held();
    chrome_.alt_held = alt;

    auto clear_preview = [&]() {
        pending_edge_insertion_.reset();
        chrome_.colliding_edge_id.clear();
        chrome_.colliding_node_id.clear();
    };

    if (!alt || drag_from_marquee_ || node_drag_started_with_control_ || !controller_.has_active_move_gesture()
        || !controller_.store().envelope().can_edit_and_save()) {
        clear_preview();
        return false;
    }

    const auto& store = controller_.store();
    const auto& sel_indices = store.selected_node_indices();
    if (sel_indices.size() != 1u || sel_indices.front() >= store.nodes().size()) {
        clear_preview();
        return false;
    }

    const size_t dragged_idx = sel_indices.front();
    const std::string node_id = store.nodes()[dragged_idx].id;
    const auto& geom = synced_scene_geometry();
    const Viewport vp = canvas_screen_viewport();
    const double wx = vp.screen_to_world_x(static_cast<double>(mx));
    const double wy = vp.screen_to_world_y(static_cast<double>(my));

    const auto cand = find_node_on_edge_insertion(
        store, geom, editor_catalog(), dragged_idx, wx, wy
    );
    clear_preview();
    if (!cand.has_value()) {
        return false;
    }

    const double final_x = store.nodes()[dragged_idx].x;
    const double final_y = store.nodes()[dragged_idx].y;

    // Cancel tentative drag (restoring pre-drag coordinates without touching undo/redo) and apply
    // move + wire rewiring as ONE single atomic undoable transaction.
    (void)controller_.cancel_move_gesture();

    const AuthoringEdit edit = AuthoringEdit::make_insert_node_on_edge(
        cand->edge_id,
        node_id,
        cand->target_input_id,
        cand->source_output_id,
        std::make_pair(final_x, final_y)
    );
    const AuthoringApplyResult res = controller_.apply_authoring(edit, editor_catalog(), true);
    if (!res.ok) {
        set_notice(res.error.empty() ? "Could not insert node onto edge." : res.error, true);
        return true;
    }
    if (res.changed) {
        suppress_next_alt_menu_ = true;
        chrome_.clear_edge_selection();
        chrome_.hovered_edge_id.clear();
        chrome_.hovered_edge_unlink = false;
        on_graph_mutated(true);
    }
    return true;
}

void Win32App::on_alt_key_transition(bool pressed) {
    const bool alt = pressed && !is_altgr_active();
    chrome_.alt_held = alt;

    if (drag_mode_ == DragMode::DragNode && controller_.has_active_move_gesture()) {
        if (alt) {
            suppress_next_alt_menu_ = true;
        }
        update_alt_wire_insertion_preview(drag_last_mx_, drag_last_my_);
        return;
    }

    const bool refresh_hover = !alt || chrome_.hovered_edge_unlink;
    if (alt) chrome_.hovered_edge_unlink = false;
    if (refresh_hover && hwnd_ && drag_mode_ == DragMode::None && !maximized_preview_ && !chrome_.canvas_interaction_locked) {
        POINT pt{};
        if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd_, &pt)) {
            const float x = static_cast<float>(pt.x);
            const float y = static_cast<float>(pt.y);
            if (canvas_bounds().contains(x, y) && !active_preview_layout().contains_outer(x, y)
                && !minimap_at(x, y) && canvas_control_at(x, y) == CanvasControlAction::None
                && !marquee_selection_contains(x, y)) {
                update_edge_routing_hover(x, y);
            }
        }
    }
}

} // namespace cn::app
