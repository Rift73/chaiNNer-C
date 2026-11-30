#include "platform/win32_app.hpp"

#include <algorithm>
#include <cmath>

namespace cn::app {
namespace {

constexpr auto kLeftButton = 1;
constexpr auto kRightButton = 2;
constexpr auto kMiddleButton = 4;

bool key_down(int code) noexcept { return (::GetKeyState(code) & 0x8000) != 0; }

int32_t pointer_modifiers(UINT key_state) noexcept {
    return ((key_state & MK_LBUTTON) ? kLeftButton : 0)
        | ((key_state & MK_RBUTTON) ? kRightButton : 0)
        | ((key_state & MK_MBUTTON) ? kMiddleButton : 0)
        | ((key_state & MK_SHIFT) ? 8 : 0)
        | ((key_state & MK_CONTROL) ? 16 : 0)
        | (key_down(VK_MENU) ? 32 : 0)
        | (key_down(VK_LWIN) || key_down(VK_RWIN) ? 64 : 0);
}

int32_t normalized(float position, float start, float span) noexcept {
    const auto ratio = static_cast<double>(position - start) / span;
    return static_cast<int32_t>(std::lround(std::clamp(ratio, -16.0, 17.0) * 65535.0));
}

bool intersects(const preview::PaneRect& a, const preview::PaneRect& b) noexcept {
    return a.valid() && a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

preview::PaneRect picture_bounds(const VsviewCardLayout& layout, const VsviewState& state) noexcept {
    if (!state.has_picture()) return {};
    return preview::PreviewViewport{}.resolve_layout(layout.pane, state.width, state.height).image_rect;
}

std::string card_status(const VsviewState& state) {
    switch (state.mode) {
        case VsviewMode::Starting: return "Connecting to vsview";
        case VsviewMode::Maximized: return "vsview is maximized";
        case VsviewMode::Standalone:
        case VsviewMode::Failed:
        case VsviewMode::NoSlot: return "Preview is in the separate vsview window";
        case VsviewMode::InUse: return "Preview is in another editor window";
        case VsviewMode::Missing: return "Run to open vsview";
        case VsviewMode::Embedded:
            if (!state.has_picture()) return "Waiting for vsview";
            std::string text;
            if (state.frame >= 0) text = "Frame " + std::to_string(state.frame);
            if (state.output >= 0) {
                if (!text.empty()) text += "  \u00b7  ";
                text += "Output " + std::to_string(static_cast<int64_t>(state.output));
            }
            return text;
    }
    return {};
}

} // namespace

void Win32App::update_vsview_cards(const Viewport& viewport) {
    chrome_.vsview_previews.clear();
    const auto indices = scene_geometry_.vsview_nodes();
    if (indices.empty() && !vsview_timer_interval_) return;
    const auto& nodes = controller_.store().nodes();
    const auto& geometry = scene_geometry_.nodes();
    const auto clip = canvas_bounds();
    std::vector<VsviewRequest> requests;
    requests.reserve(indices.size());
    for (const auto index : indices) {
        const auto layout = project_vsview_card(geometry[index], viewport);
        const bool visible = !maximized_preview_ && (intersects(layout.pane, clip) || intersects(layout.toggle, clip));
        requests.push_back({nodes[index].id, visible});
    }
    if (vsview_bridge_.synchronize(requests, pending_render_preview_updates_)) poll_vsview();
    else update_vsview_timer();
    if (!vsview_focus_node_.empty() && !vsview_has_keyboard_focus()) focus_vsview();

    for (size_t i = 0; i < requests.size(); ++i) {
        const auto& request = requests[i];
        if (!request.visible) continue;
        const auto* state = vsview_bridge_.state(request.node_id);
        if (!state) continue;
        auto& visual = chrome_.vsview_previews.emplace_back();
        visual.node_index = indices[i];
        visual.status = card_status(*state);
        visual.focused = vsview_focus_node_ == request.node_id;
        visual.can_toggle = state->can_toggle();
        visual.maximized = state->mode == VsviewMode::Maximized;
        visual.toggle_tint = {vsview_toggle_hover_ == request.node_id ? 1.0f : 0.0f,
            vsview_pointer_ && vsview_pointer_->toggle && vsview_pointer_->node_id == request.node_id ? 1.0f : 0.0f};
        const auto layout = project_vsview_card(geometry[indices[i]], viewport);
        const auto picture = picture_bounds(layout, *state);
        if (!picture.valid()) continue;
        preview::PreviewDrawParams params;
        params.pane_rect = layout.pane;
        params.image_rect = picture;
        params.scissor_rect = clip;
        params.layer = preview::PreviewLayer::InsideCanvasCard;
        params.image_has_alpha = false;
        params.draw_empty_background = false;
        params.corner_radius_px = 6.0f * static_cast<float>(viewport.zoom);
        visual.draw = ScenePreviewDraw{state->texture_slot, state->generation, params};
    }
}

void Win32App::clear_vsview_document() {
    focus_vsview();
    release_vsview_capture();
    set_vsview_toggle_hover();
    vsview_bridge_.synchronize({}, pending_render_preview_updates_);
    update_vsview_timer();
}

void Win32App::update_vsview_timer() {
    const auto interval = vsview_bridge_.service_interval_ms();
    if (interval == vsview_timer_interval_) return;
    if (!interval) ::KillTimer(hwnd_, kTimerVsview);
    else if (!::SetTimer(hwnd_, kTimerVsview, interval, nullptr)) return;
    vsview_timer_interval_ = interval;
}

void Win32App::poll_vsview(bool frames_only) {
    const bool draw = !closing_for_render_release_ && !maximized_preview_ && !::IsIconic(hwnd_);
    if (!frames_only && draw && vsview_bridge_.refresh_display_color(hwnd_, true)) {
        render_worker_.notify_resize(client_w_, client_h_, true);
        force_present_ = true;
    }
    force_present_ |= vsview_bridge_.poll(hwnd_, draw, frames_only, pending_render_preview_updates_);
    update_vsview_timer();
    if (!vsview_focus_node_.empty() && !vsview_has_keyboard_focus()) focus_vsview();
}

std::optional<Win32App::VsviewHit> Win32App::vsview_at(float x, float y) {
    if (scene_geometry_.vsview_nodes().empty() || maximized_preview_ || startup_splash_active_
        || startup_failure_exit_pending_ || closing_for_render_release_ || fatal_exit_pending_
        || is_any_modal_open() || pane_search_.visible() || drag_mode_ != DragMode::None
        || active_preview_layout().contains_outer(x, y) || minimap_at(x, y)
        || canvas_control_at(x, y) != CanvasControlAction::None) return {};
    const auto index = canvas_node_at(x, y);
    if (!index) return {};
    const auto layout = project_vsview_card(scene_geometry_.nodes()[*index], canvas_screen_viewport());
    if (!layout.pane.valid()) return {};
    const auto& node_id = controller_.store().nodes()[*index].id;
    const auto* state = vsview_bridge_.state(node_id);
    if (!state) return {};
    if (state->can_toggle() && layout.toggle.contains(x, y)) return VsviewHit{&node_id, {}, true};
    const auto picture = picture_bounds(layout, *state);
    if (picture.valid() && picture.contains(x, y)) return VsviewHit{&node_id, picture, false};
    return {};
}

void Win32App::set_vsview_toggle_hover(std::string_view node_id) {
    if (vsview_toggle_hover_ == node_id) return;
    vsview_toggle_hover_ = node_id;
    force_present_ = true;
}

void Win32App::toggle_vsview(const std::string& node_id) {
    const auto* state = vsview_bridge_.state(node_id);
    if (!state || !state->can_toggle() || state->viewer_popup) return;
    const bool maximize = state->mode == VsviewMode::Embedded;
    focus_vsview();
    if (maximize) ::AllowSetForegroundWindow(state->producer_pid);
    (void)vsview_bridge_.send(node_id, {maximize ? VsviewInputKind::Maximize : VsviewInputKind::Embed});
}

void Win32App::release_vsview_capture() {
    if (!vsview_pointer_) return;
    vsview_pointer_.reset();
    force_present_ = true;
    if (::GetCapture() == hwnd_) {
        vsview_releasing_capture_ = true;
        ::ReleaseCapture();
        vsview_releasing_capture_ = false;
    }
}

void Win32App::focus_vsview(std::string node_id) {
    if (vsview_focus_node_ == node_id) return;
    if (!vsview_focus_node_.empty()) {
        (void)vsview_bridge_.send(vsview_focus_node_, {VsviewInputKind::ReleaseFocus});
    }
    release_vsview_capture();
    vsview_focus_node_ = std::move(node_id);
    vsview_high_surrogate_ = 0;
    force_present_ = true;
}

bool Win32App::on_vsview_pointer(VsviewInputKind kind, float x, float y, int32_t value, UINT key_state, bool horizontal) {
    const bool press = kind == VsviewInputKind::Down || kind == VsviewInputKind::Double;
    const auto send_pointer = [&](const std::string& node, const preview::PaneRect& picture) {
        return vsview_bridge_.send(node, {kind, normalized(x, picture.x0, picture.width()),
            normalized(y, picture.y0, picture.height()), value, pointer_modifiers(key_state), horizontal ? 1 : 0});
    };
    if (vsview_pointer_) {
        auto& capture = *vsview_pointer_;
        if (capture.toggle) {
            const auto hit = vsview_at(x, y);
            const bool over = hit && hit->toggle && *hit->node_id == capture.node_id;
            set_vsview_toggle_hover(over ? std::string_view(capture.node_id) : std::string_view{});
            if (kind == VsviewInputKind::Up && value == kLeftButton) {
                auto target = capture.node_id;
                release_vsview_capture();
                if (over) toggle_vsview(target);
            }
            return true;
        }
        if (press) capture.buttons |= value;
        (void)send_pointer(capture.node_id, capture.picture);
        if (kind == VsviewInputKind::Up) {
            capture.buttons &= ~value;
            if (!capture.buttons) release_vsview_capture();
        }
        return true;
    }

    if (kind == VsviewInputKind::Up) return false;
    if (key_down(VK_SPACE)) {
        if (press) focus_vsview();
        return false;
    }
    const auto hit = vsview_at(x, y);
    if (kind == VsviewInputKind::Move) {
        set_vsview_toggle_hover(hit && hit->toggle ? std::string_view(*hit->node_id) : std::string_view{});
        if (hit && !hit->toggle) (void)send_pointer(*hit->node_id, hit->picture);
        return false; // Let the canvas finish its normal hover updates.
    }
    if (!hit || (hit->toggle && (value != kLeftButton || !press))) {
        if (press) focus_vsview();
        return false;
    }
    if (kind == VsviewInputKind::Wheel) {
        // Ctrl+wheel zooms the graph until the user focuses this viewer.
        if ((key_state & MK_CONTROL) && vsview_focus_node_ != *hit->node_id) return false;
        return send_pointer(*hit->node_id, hit->picture);
    }

    auto node_id = *hit->node_id;
    if (!inline_node_editor_.finish_for_command(*this, false)) return true;
    ::SetFocus(hwnd_);
    if (hit->toggle) {
        focus_vsview();
    } else {
        focus_vsview(node_id);
        (void)focus_graph_accessibility({}, false);
        if (!send_pointer(node_id, hit->picture)) {
            focus_vsview();
            return true;
        }
    }
    stop_viewport_zoom_motion();
    vsview_pointer_.emplace(VsviewPointerCapture{std::move(node_id), hit->picture, value, hit->toggle});
    ::SetCapture(hwnd_);
    if (::GetCapture() != hwnd_) {
        release_vsview_capture();
        focus_vsview();
    }
    force_present_ = true;
    return true;
}

bool Win32App::vsview_has_keyboard_focus() const {
    if (vsview_focus_node_.empty() || ::GetFocus() != hwnd_ || maximized_preview_ || is_any_modal_open()) return false;
    const auto* state = vsview_bridge_.state(vsview_focus_node_);
    return state && state->has_picture();
}

bool Win32App::on_vsview_key(UINT message, WPARAM key) {
    if (!vsview_has_keyboard_focus()) return false;
    const bool down = message == WM_KEYDOWN || message == WM_SYSKEYDOWN;
    const bool up = message == WM_KEYUP || message == WM_SYSKEYUP;
    if ((message == WM_SYSKEYDOWN || message == WM_SYSKEYUP) && key == VK_F4) return false;
    const bool viewer_popup = vsview_bridge_.state(vsview_focus_node_)->viewer_popup;
    if (down && key == VK_ESCAPE && !viewer_popup) {
        focus_vsview();
        return true;
    }
    if (down && key == VK_F11 && !viewer_popup) {
        const auto node_id = vsview_focus_node_;
        toggle_vsview(node_id);
        return true;
    }
    const int32_t mods = pointer_modifiers((key_down(VK_SHIFT) ? MK_SHIFT : 0) | (key_down(VK_CONTROL) ? MK_CONTROL : 0));
    if (down || up) {
        (void)vsview_bridge_.send(vsview_focus_node_,
            {down ? VsviewInputKind::KeyDown : VsviewInputKind::KeyUp, 0, 0, static_cast<int32_t>(key), mods});
        return true;
    }
    if (message != WM_CHAR && message != WM_SYSCHAR && message != WM_UNICHAR) return false;
    uint32_t scalar = static_cast<uint32_t>(key);
    const auto high = std::exchange(vsview_high_surrogate_, 0);
    if (scalar >= 0xd800 && scalar <= 0xdbff) {
        vsview_high_surrogate_ = static_cast<uint16_t>(scalar);
        return true;
    }
    if (scalar >= 0xdc00 && scalar <= 0xdfff) {
        if (!high) return true;
        scalar = 0x10000u + ((high - 0xd800u) << 10u) + (scalar - 0xdc00u);
    }
    if (scalar >= 32u && scalar != 127u && scalar <= 0x10ffffu) {
        (void)vsview_bridge_.send(vsview_focus_node_, {VsviewInputKind::Text, 0, 0, 0, mods, static_cast<int32_t>(scalar)});
    }
    return true;
}

} // namespace cn::app
