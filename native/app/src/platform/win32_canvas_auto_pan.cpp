#include "platform/win32_app.hpp"

#include <algorithm>
#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kCanvasAutoPanTimer = 0x7414;
constexpr UINT kCanvasAutoPanIntervalMs = 16;

// React Flow 11.10.1 calcAutoPanVelocity, in CSS pixels per animation frame.
double edge_pan_step(double position, double extent) noexcept {
    constexpr double border = 35.0;
    if (position < border) return std::clamp(border - position, 1.0, 50.0) * (20.0 / 50.0);
    if (position > extent - border) return -std::clamp(position - (extent - border), 1.0, 50.0) * (20.0 / 50.0);
    return 0.0;
}

} // namespace

std::pair<double, double> Win32App::canvas_drag_pan_step(float x, float y) const {
    const bool moving_node = drag_mode_ == DragMode::DragNode && drag_moved_ && controller_.has_active_move_gesture();
    const bool moving_wire = drag_mode_ == DragMode::ConnectPort && canvas_authoring_.is_dragging_connection();
    if ((!moving_node && !moving_wire) || !hwnd_ || ::GetCapture() != hwnd_ || !::IsWindowVisible(hwnd_)
        || client_w_ == 0 || client_h_ == 0 || closing_for_render_release_ || destroy_window_called_
        || fatal_exit_pending_ || chrome_.canvas_interaction_locked || maximized_preview_
        || is_any_modal_open() || pane_search_.visible()) return {};
    const auto canvas = canvas_bounds();
    // The captured node or wire keeps panning past the pane boundary. The
    // velocity already saturates there, and re-entering the center stops it.
    if (!canvas.valid()) return {};
    const double scale = shell_scale();
    return {edge_pan_step((x - canvas.x0) / scale, canvas.width() / scale),
            edge_pan_step((y - canvas.y0) / scale, canvas.height() / scale)};
}

void Win32App::update_canvas_drag_auto_pan(float x, float y) {
    const auto [dx, dy] = canvas_drag_pan_step(x, y);
    if (dx == 0.0 && dy == 0.0) {
        stop_canvas_drag_auto_pan();
        return;
    }
    if (!canvas_auto_pan_pointer_ && !::SetTimer(hwnd_, kCanvasAutoPanTimer, kCanvasAutoPanIntervalMs, nullptr)) return;
    canvas_auto_pan_pointer_.emplace(x, y);
}

void Win32App::stop_canvas_drag_auto_pan() noexcept {
    if (std::exchange(canvas_auto_pan_pointer_, std::nullopt) && hwnd_) ::KillTimer(hwnd_, kCanvasAutoPanTimer);
}

bool Win32App::on_canvas_drag_auto_pan_timer(UINT_PTR timer) {
    if (timer != kCanvasAutoPanTimer) return false;
    if (!canvas_auto_pan_pointer_) return true;
    const auto [x, y] = *canvas_auto_pan_pointer_;
    const auto [dx, dy] = canvas_drag_pan_step(x, y);
    if (!controller_.pan_viewport(dx, dy)) {
        stop_canvas_drag_auto_pan();
        return true;
    }
    // Reproject the same client point through the new viewport. This keeps the node
    // under the pointer, and retargets a wire as its destination passes underneath it.
    on_mouse_move(x, y);
    force_present_ = true;
    return true;
}

} // namespace cn::app
