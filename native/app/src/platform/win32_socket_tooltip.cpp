#include "platform/win32_app.hpp"

#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kSocketTooltipTimer = 0x7415;
constexpr UINT kSocketTooltipDelayMs = 500;

} // namespace

void Win32App::clear_socket_tooltip() noexcept {
    if (!socket_tooltip_) return;
    if (socket_tooltip_->deadline && hwnd_) ::KillTimer(hwnd_, kSocketTooltipTimer);
    if (!socket_tooltip_->reason.empty()) force_present_ = true;
    socket_tooltip_.reset();
}

void Win32App::synchronize_socket_tooltip() {
    const auto& draft = chrome_.connection_draft;
    const auto& hovered = chrome_.hovered_port;
    if (drag_mode_ != DragMode::ConnectPort || !draft.active || !hovered
        || !canvas_authoring_.incompatible_socket_center() || !hwnd_ || ::GetCapture() != hwnd_
        || !::IsWindowVisible(hwnd_) || ::GetActiveWindow() != hwnd_ || client_w_ == 0 || client_h_ == 0
        || maximized_preview_ || chrome_.canvas_interaction_locked || pane_search_.visible()
        || is_any_modal_open() || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || !canvas_bounds().contains(draft.cursor_x, draft.cursor_y)
        || minimap_at(draft.cursor_x, draft.cursor_y)
        || canvas_control_at(draft.cursor_x, draft.cursor_y) != CanvasControlAction::None) {
        clear_socket_tooltip();
        return;
    }

    if (!socket_tooltip_ || socket_tooltip_->anchor != draft.anchor || socket_tooltip_->target != *hovered) {
        clear_socket_tooltip();
        const auto deadline = ::GetTickCount64() + kSocketTooltipDelayMs;
        if (::SetTimer(hwnd_, kSocketTooltipTimer, kSocketTooltipDelayMs, nullptr)) {
            socket_tooltip_.emplace(SocketTooltip{draft.anchor, *hovered, deadline, {}, {}});
        }
        return;
    }
    auto& tooltip = *socket_tooltip_;
    if (tooltip.deadline) return;

    const auto& store = controller_.store();
    const std::array revision{store.content_revision(), store.topology_revision(),
        store.runtime_output_revision(), editor_catalog().generation()};
    if (tooltip.reason_revision == revision) return;
    tooltip.reason_revision = revision;
    std::string reason;
    if (tooltip.anchor.direction == tooltip.target.direction) {
        reason = tooltip.target.direction == PortDirection::Input
            ? "Cannot create an input-to-input connection" : "Cannot create an output-to-output connection";
    } else {
        const bool input_first = tooltip.anchor.direction == PortDirection::Input;
        const auto check = can_connect(store, editor_catalog(), input_first ? tooltip.target : tooltip.anchor,
            input_first ? tooltip.anchor : tooltip.target);
        if (!check.valid) reason = check.reason;
    }
    if (!reason.empty()) reason = "Unable to connect: " + reason;
    if (tooltip.reason != reason) {
        tooltip.reason = std::move(reason);
        force_present_ = true;
    }
}

bool Win32App::on_socket_tooltip_timer(UINT_PTR timer) {
    if (timer != kSocketTooltipTimer) return false;
    if (!socket_tooltip_ || socket_tooltip_->deadline > ::GetTickCount64()) return true;
    ::KillTimer(hwnd_, kSocketTooltipTimer);
    socket_tooltip_->deadline = 0;
    canvas_authoring_.refresh_connection_draft(controller_.store(), editor_catalog(),
        canvas_screen_viewport(), canvas_hit_height(), chrome_);
    synchronize_socket_tooltip();
    return true;
}

void Win32App::append_socket_tooltip(FrameScene& scene) const {
    const auto& center = canvas_authoring_.incompatible_socket_center();
    if (!center || !socket_tooltip_ || socket_tooltip_->reason.empty()) return;
    const auto [x, y] = *center;
    const float half = 11.0f * static_cast<float>(canvas_screen_viewport().zoom);
    append_connection_error_tooltip(scene, font_atlas_, resolved_theme_, shell_scale(),
        canvas_bounds(), {x - half, y - half, x + half, y + half}, socket_tooltip_->reason);
}

} // namespace cn::app
