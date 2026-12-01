#include "platform/win32_app.hpp"

#include "render/inline_node_fields.hpp"
#include "render/stock_icons.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <array>
#include <string_view>

namespace cn::app {
namespace {

using editor_modal_motion::Clock;
using namespace std::chrono_literals;

constexpr UINT_PTR kEditorToastDeadlineTimer = 0x7420;
constexpr UINT_PTR kEditorToastMotionTimer = 0x7428;
constexpr auto kToastDuration = 5000ms;
constexpr auto kToastEnter = 400ms;
constexpr auto kToastExit = 200ms;
constexpr auto kToastReflow = 450ms;

// Chakra Alert solid uses the 600 color in light mode and the 200 color in dark mode.
constexpr RgbaColor kErrorToastLight{197.0f / 255.0f, 48.0f / 255.0f, 48.0f / 255.0f};
constexpr RgbaColor kErrorToastDark{254.0f / 255.0f, 178.0f / 255.0f, 178.0f / 255.0f};
constexpr RgbaColor kInfoToastLight{43.0f / 255.0f, 108.0f / 255.0f, 176.0f / 255.0f};
constexpr RgbaColor kInfoToastDark{144.0f / 255.0f, 205.0f / 255.0f, 244.0f / 255.0f};
constexpr RgbaColor kSolidWarningToastLight{192.0f / 255.0f, 86.0f / 255.0f, 33.0f / 255.0f};
constexpr RgbaColor kSolidWarningToastDark{251.0f / 255.0f, 211.0f / 255.0f, 141.0f / 255.0f};
// Chakra Alert's subtle warning uses orange.100 in light mode and orange.200 at 16% in dark mode.
constexpr RgbaColor kWarningToastLight{254.0f / 255.0f, 235.0f / 255.0f, 200.0f / 255.0f};
constexpr RgbaColor kWarningToastDark{251.0f / 255.0f, 211.0f / 255.0f, 141.0f / 255.0f, 0.16f};
constexpr RgbaColor kWarningIconLight{192.0f / 255.0f, 86.0f / 255.0f, 33.0f / 255.0f};

float toast_progress(Clock::duration elapsed, Clock::duration duration) {
    return std::clamp(std::chrono::duration<float>(elapsed).count()
        / std::chrono::duration<float>(duration).count(), 0.0f, 1.0f);
}

} // namespace

bool Win32App::is_live_catalog_pending() const noexcept {
    return editor_catalog_source_ != CatalogSource::LiveBackend
        && (backend_start_after_revision_.has_value() || cached_exec_snap_.lifecycle == BackendLifecycle::Starting
            || cached_exec_snap_.lifecycle == BackendLifecycle::LoadingNodes);
}

bool Win32App::request_catalog_for_open() {
    if (is_live_catalog_pending()) return true;
    if (startup_opts_.no_autostart_backend || backend_start_requested_
        || cached_exec_snap_.lifecycle != BackendLifecycle::Offline) return false;
    auto options = startup_opts_.backend;
    options.report_missing_as_error = true;
    start_backend(std::move(options));
    return true;
}

void Win32App::clear_pending_open() {
    deferred_open_.reset();
    if (pending_after_save_.kind == PendingAfterSave::Kind::OpenPath) pending_after_save_ = {};
    clear_open_information();
}

void Win32App::check_deferred_open() {
    if (!deferred_open_ || is_live_catalog_pending() || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || closing_after_saves_ || pending_after_save_.kind == PendingAfterSave::Kind::CloseWindow
        || drag_mode_ != DragMode::None || controller_.has_active_move_gesture()) return;
    auto result = std::move(*deferred_open_);
    deferred_open_.reset();
    handle_open_result(result);
}

void Win32App::track_staged_catalog_document() {
    const auto& store = controller_.store();
    catalog_revalidation_doc_id_ = editor_catalog_source_ == CatalogSource::OfflineManifest && store.envelope().can_run()
        ? store.document_id() : 0;
}

bool Win32App::check_live_catalog_revalidation() {
    const auto& store = controller_.store();
    if (catalog_revalidation_doc_id_ == 0 || catalog_revalidation_doc_id_ != store.document_id()
        || editor_catalog_source_ != CatalogSource::LiveBackend || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_ || closing_after_saves_
        || drag_mode_ != DragMode::None || controller_.has_active_move_gesture()
        || ::GetCapture() || has_unacknowledged_saves()) return false;
    if (!inline_node_editor_.flush(*this)) return false;
    catalog_revalidation_doc_id_ = 0;
    const auto revision = store.revision();
    const auto old_token = store.current_state_token();
    auto warnings = controller_.revalidate_editor_catalog(editor_catalog());
    if (store.revision() != revision) {
        if (warnings.empty() && pending_run_.expected_doc_id == store.document_id()
            && pending_run_.expected_state_token == old_token) {
            pending_run_.expected_state_token = store.current_state_token();
        }
        cancel_format_chain();
        on_graph_mutated(true);
        enqueue_document_warnings(std::move(warnings));
    }
    return true;
}

void Win32App::show_open_information(std::string message) {
    clear_open_information();
    show_editor_toast(std::move(message), EditorToastKind::OpenInformation);
}

void Win32App::clear_open_information() {
    const auto info = std::ranges::find(editor_toasts_, EditorToastKind::OpenInformation, &EditorToast::kind);
    if (info == editor_toasts_.end()) return;
    remove_editor_toast(info->id);
    schedule_editor_toast_timer(Clock::now());
}

void Win32App::show_editor_error_toast(std::string message, std::string title) {
    show_editor_toast(std::move(message), EditorToastKind::Error, std::move(title));
}

void Win32App::observe_authored_graph_change() {
    // Every edit, undo, redo and document replacement ends here: a node that left the chain frees its engines.
    for (std::string& id : settled_node_ids_.take_departed(controller_.store())) backend_.clear_node_cache(std::move(id));
    if (controller_.has_active_move_gesture()) return;
    const auto& store = controller_.store();
    const auto state = std::pair{store.document_id(), store.current_state_token()};
    const auto previous = std::exchange(observed_authored_graph_, state);
    if (!previous || *previous == state || cached_exec_snap_.frame_preview
        || cached_exec_snap_.lifecycle != BackendLifecycle::Ready) return;

    // A committed edit affects the editor immediately while the executor owns its original graph.
    const auto execution = cached_exec_snap_.exec_status;
    const bool paused = execution == ExecutionStatus::Paused;
    if (!paused && execution != ExecutionStatus::Running) return;
    const auto kind = paused ? EditorToastKind::ExecutionPaused : EditorToastKind::ExecutionRunning;
    if (std::ranges::find(editor_toasts_, kind, &EditorToast::kind) != editor_toasts_.end()) return;
    show_editor_toast(paused
        ? translate("execution.modifiedWhilePaused",
            "You are modifying the chain while it is paused. This will not modify the state of the execution once resumed.")
        : translate("execution.modifiedWhileRunning",
            "You are modifying the chain while it is running. This will not modify the state of the current execution."),
        kind);
}

void Win32App::show_editor_toast(std::string message, EditorToastKind kind, std::string title) {
    if (message.empty() || !hwnd_ || destroy_window_called_ || closing_for_render_release_
        || fatal_exit_pending_ || exiting_message_loop_ || repeats_shown_warning(editor_toasts_, kind, message)) return;
    const auto now = Clock::now();
    const auto id = next_editor_toast_id_++;
    const auto deadline = kind == EditorToastKind::Warning ? std::nullopt : std::optional{now + kToastDuration};
    editor_toasts_.push_back({id, kind, std::move(message), std::move(title), now, deadline, {},
        kind != EditorToastKind::OpenInformation && editor_modal_motion::enabled(), {}, {}});
    editor_toast_stack_changed_ = true;
    schedule_editor_toast_timer(now);
    if (kind == EditorToastKind::OpenInformation && !chrome_.has_local_error) {
        if (const auto* info = find_editor_toast(id)) set_notice(info->message, false);
    } else if (kind != EditorToastKind::OpenInformation && find_editor_toast(id)) {
        notify_editor_toast_added(id);
    }
    force_present_ = true;
}

Win32App::EditorToast* Win32App::find_editor_toast(uint32_t id) {
    const auto entry = std::ranges::find(editor_toasts_, id, &EditorToast::id);
    return entry == editor_toasts_.end() ? nullptr : &*entry;
}

const Win32App::EditorToast* Win32App::editor_toast_at(float x, float y) const {
    for (auto it = editor_toasts_.rbegin(); it != editor_toasts_.rend(); ++it) {
        if (it->bounds.valid() && it->bounds.contains(x, y)) return &*it;
    }
    return nullptr;
}

void Win32App::remove_editor_toast(uint32_t id) {
    const auto entry = std::ranges::find(editor_toasts_, id, &EditorToast::id);
    if (entry == editor_toasts_.end()) return;
    if (entry->kind == EditorToastKind::OpenInformation && !chrome_.has_local_error
        && chrome_.local_notice == entry->message) chrome_.local_notice.clear();
    if (hovered_editor_toast_ == id) {
        hovered_editor_toast_.reset();
        editor_toast_close_hovered_ = false;
    }
    if (pressed_editor_toast_close_ == id) pressed_editor_toast_close_.reset();
    const bool accessible = entry->has_accessible_close();
    editor_toasts_.erase(entry);
    editor_toast_stack_changed_ = true;
    if (accessible) notify_editor_toast_removed(id);
    force_present_ = true;
}

void Win32App::dismiss_editor_toast(EditorToast& toast, Clock::time_point now) {
    if (toast.closing_at) return;
    if (!toast.animate) {
        remove_editor_toast(toast.id);
        return;
    }
    toast.closing_at = now;
    toast.deadline.reset();
    force_present_ = true;
}

void Win32App::schedule_editor_toast_timer(Clock::time_point now) {
    if (!hwnd_ || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || exiting_message_loop_) return;
    std::optional<Clock::time_point> next_deadline;
    bool animating = false;
    for (const auto& toast : editor_toasts_) {
        if (toast.deadline && (!next_deadline || *toast.deadline < *next_deadline)) {
            next_deadline = toast.deadline;
        }
        animating |= toast.closing_at.has_value() || (toast.animate && now - toast.shown_at < kToastEnter)
            || (toast.reflow && now - toast.reflow->started_at < kToastReflow);
    }
    bool scheduled = true;
    if (next_deadline != editor_toast_deadline_) {
        if (next_deadline) {
            const auto delay = std::max(1ms, std::chrono::ceil<std::chrono::milliseconds>(*next_deadline - now));
            scheduled = ::SetTimer(hwnd_, kEditorToastDeadlineTimer, static_cast<UINT>(delay.count()), nullptr) != 0;
        } else {
            ::KillTimer(hwnd_, kEditorToastDeadlineTimer);
        }
        if (scheduled) editor_toast_deadline_ = next_deadline;
    }
    if (!animating) {
        editor_toast_tick_.stop();
    } else if (scheduled) {
        scheduled = editor_toast_tick_.active() ? editor_toast_tick_.request()
                                               : editor_toast_tick_.start(hwnd_, kEditorToastMotionTimer);
    }
    if (!scheduled) {
        stop_editor_toast_timers();
        while (!editor_toasts_.empty()) remove_editor_toast(editor_toasts_.back().id);
    }
}

void Win32App::stop_editor_toast_timers() noexcept {
    editor_toast_tick_.stop();
    if (hwnd_ && editor_toast_deadline_) ::KillTimer(hwnd_, kEditorToastDeadlineTimer);
    editor_toast_deadline_.reset();
}

bool Win32App::on_editor_toast_timer(UINT_PTR timer) {
    if (timer != kEditorToastDeadlineTimer && timer != kEditorToastMotionTimer) return false;
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_ || exiting_message_loop_) {
        stop_editor_toast_timers();
        return true;
    }
    if (timer == kEditorToastMotionTimer) {
        if (!editor_toast_tick_.consume()) return true;
    } else {
        if (!editor_toast_deadline_) return true;
        ::KillTimer(hwnd_, kEditorToastDeadlineTimer);
        editor_toast_deadline_.reset();
    }
    const auto now = Clock::now();
    for (auto i = editor_toasts_.size(); i > 0;) {
        auto& toast = editor_toasts_[--i];
        if (toast.closing_at && now - *toast.closing_at >= kToastExit) {
            remove_editor_toast(toast.id);
        } else if (toast.deadline && now >= *toast.deadline) {
            dismiss_editor_toast(toast, now);
        }
    }
    schedule_editor_toast_timer(now);
    force_present_ = true;
    return true;
}

bool Win32App::update_editor_toast_hover(std::optional<std::pair<float, float>> point) {
    const auto* hit = point ? editor_toast_at(point->first, point->second) : nullptr;
    const bool over_toast = hit != nullptr;
    const bool hoverable = hit && hit->has_accessible_close() && !hit->closing_at;
    const auto next = hoverable ? std::optional{hit->id} : std::nullopt;
    const bool close_hovered = hoverable && hit->close.contains(point->first, point->second);
    if (hovered_editor_toast_ != next) {
        const auto now = Clock::now();
        if (hovered_editor_toast_) {
            if (auto* prior = find_editor_toast(*hovered_editor_toast_);
                prior && !prior->closing_at && prior->kind != EditorToastKind::Warning) {
                prior->deadline = now + kToastDuration;
            }
        }
        if (next) {
            find_editor_toast(*next)->deadline.reset();
            TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
            ::TrackMouseEvent(&leave);
        }
        hovered_editor_toast_ = next;
        schedule_editor_toast_timer(now);
        force_present_ = true;
    }
    if (std::exchange(editor_toast_close_hovered_, close_hovered) != close_hovered) force_present_ = true;
    return over_toast;
}

bool Win32App::press_editor_toast(float x, float y) {
    if (pressed_editor_toast_close_) {
        pressed_editor_toast_close_.reset();
        force_present_ = true;
    }
    const auto* toast = editor_toast_at(x, y);
    if (!toast) return false;
    if (!toast->closing_at && toast->close.contains(x, y)) {
        if (toast->kind == EditorToastKind::OpenInformation) {
            clear_open_information();
        } else {
            const auto id = toast->id;
            if (focus_editor_toast_close(id, is_editor_toast_close_keyboard_focused(id)) && find_editor_toast(id)) {
                pressed_editor_toast_close_ = id;
                (void)update_editor_toast_hover(std::pair{x, y});
                force_present_ = true;
            }
        }
    }
    return true;
}

bool Win32App::release_editor_toast(float x, float y) {
    const auto id = std::exchange(pressed_editor_toast_close_, std::nullopt);
    if (!id) return false;
    const auto* hit = editor_toast_at(x, y);
    if (hit && hit->id == *id && hit->close.contains(x, y)) {
        const auto now = Clock::now();
        dismiss_editor_toast(*find_editor_toast(*id), now);
        schedule_editor_toast_timer(now);
    }
    force_present_ = true;
    return true;
}

void Win32App::append_editor_toasts(FrameScene& scene) {
    if (editor_toasts_.empty()) return;
    const auto now = Clock::now();
    const bool stack_changed = std::exchange(editor_toast_stack_changed_, false);
    const bool animate_reflow = stack_changed && editor_modal_motion::enabled();
    bool rehit_pointer = stack_changed;
    bool started_reflow = false;
    const auto presented_offset = [&](EditorToast& toast, float target) {
        float current = toast.stack_offset.value_or(target);
        if (stack_changed && !animate_reflow) toast.reflow.reset();
        if (toast.reflow) {
            const float progress = toast_progress(now - toast.reflow->started_at, kToastReflow);
            if (progress < 1.0f) {
                // Framer Motion 6's default layout transition.
                const float eased = editor_modal_motion::bezier_ease(progress, 0.4f, 0.0f, 0.1f, 1.0f);
                current = std::lerp(toast.reflow->from_stack_offset, current, eased);
            } else {
                toast.reflow.reset();
            }
        }
        if (toast.stack_offset && *toast.stack_offset != target) {
            if (animate_reflow && current != target) {
                toast.reflow = EditorToast::Reflow{current, now};
                started_reflow = true;
            } else {
                toast.reflow.reset();
                current = target;
            }
        }
        toast.stack_offset = target;
        return current;
    };
    struct ToastPaint {
        const EditorToast* toast;
        std::vector<std::string_view> lines;
        float scale;
        float opacity;
        float text_width;
    };
    std::vector<ToastPaint> painted_toasts;
    painted_toasts.reserve(editor_toasts_.size());
    constexpr float margin_dip = 8.0f;
    constexpr float line_height_dip = 24.0f;
    constexpr float title_end_margin_dip = 8.0f;
    const float scale = shell_scale();
    const float margin = margin_dip * scale;
    const float text_inset = 48.0f * scale;
    const float end_inset = 32.0f * scale;
    const float text_size = 16.0f * scale;
    const float line_height = line_height_dip * scale;
    const auto width_of = [&](std::string_view text, TextWeight weight = TextWeight::Regular) {
        return measure_node_header_text_width(text, text_size, font_atlas_, weight);
    };
    const float client_width = static_cast<float>(client_w_);
    const float client_bottom = static_cast<float>(client_h_) - margin;
    // CSS pixels measured up from the viewport's bottom. A window move or DPI change does not
    // create a stack transition.
    float right_stack_offset = 0.0f;
    float center_stack_offset = 0.0f;
    for (auto it = editor_toasts_.rbegin(); it != editor_toasts_.rend(); ++it) {
        auto& toast = *it;
        const bool centered = toast.is_execution_warning();
        float& stack_offset = centered ? center_stack_offset : right_stack_offset;
        rehit_pointer |= toast.reflow.has_value();
        toast.bounds = {};
        toast.close = {};
        const bool has_title = !toast.title.empty();
        const float title_height = has_title ? line_height : 0.0f;
        const float title_width = has_title ? width_of(toast.title, TextWeight::Bold) + title_end_margin_dip * scale : 0.0f;
        const float content_width = std::max(width_of(toast.message), title_width);
        const float width = std::min(client_width - margin * 2.0f,
            std::clamp(content_width + text_inset + end_inset, 300.0f * scale, 560.0f * scale));
        const float text_width = width - text_inset - end_inset;
        const float max_text_height = client_bottom - stack_offset * scale - margin - line_height - title_height;
        if (text_width < text_size || max_text_height < line_height) {
            toast.stack_offset.reset();
            toast.reflow.reset();
            continue;
        }

        constexpr std::string_view whitespace = " \t\r\n";
        std::vector<std::string_view> lines;
        auto remaining = std::string_view(toast.message);
        while (!remaining.empty()) {
            const auto start = remaining.find_first_not_of(whitespace);
            if (start == std::string_view::npos) break;
            remaining.remove_prefix(start);
            size_t end = 0;
            for (size_t word = 0; word != std::string_view::npos;) {
                const auto next = std::min(remaining.find_first_of(whitespace, word), remaining.size());
                if (width_of(remaining.substr(0, next)) > text_width) break;
                end = next;
                word = remaining.find_first_not_of(whitespace, end);
            }
            if (end == 0) {
                do {
                    const size_t next = utf8_next_cluster_boundary(remaining, end);
                    if (end > 0 && width_of(remaining.substr(0, next)) > text_width) break;
                    end = next;
                } while (end < remaining.size());
            }
            if (static_cast<float>(lines.size() + 2) * line_height > max_text_height) {
                lines.push_back(remaining);
                break;
            }
            lines.push_back(remaining.substr(0, end));
            remaining.remove_prefix(end);
        }
        if (lines.empty()) {
            toast.stack_offset.reset();
            toast.reflow.reset();
            continue;
        }

        const float height_dip = static_cast<float>(lines.size() + (has_title ? 2u : 1u)) * line_height_dip;
        const float height = height_dip * scale;
        const float bottom = client_bottom - presented_offset(toast, stack_offset) * scale;
        stack_offset += height_dip + 2.0f * margin_dip;
        const float entered = toast.animate ? editor_modal_motion::bezier_ease(
            toast_progress(toast.closing_at.value_or(now) - toast.shown_at, kToastEnter), 0.4f, 0.0f, 0.2f, 1.0f) : 1.0f;
        const float exited = toast.closing_at ? editor_modal_motion::bezier_ease(
            toast_progress(now - *toast.closing_at, kToastExit), 0.4f, 0.0f, 1.0f, 1.0f) : 0.0f;
        const float opacity = entered * (1.0f - exited);
        const float shrink = 0.15f * exited;
        const float arrive = 24.0f * scale * (1.0f - entered);
        const float right = centered ? (client_width + width) * 0.5f : client_width - margin + arrive;
        const float shift_y = centered ? arrive : 0.0f;
        const float paint_scale = (1.0f - shrink) * scale;
        toast.bounds = {right - width + width * shrink * 0.5f, bottom - height + shift_y + height * shrink * 0.5f,
            right - width * shrink * 0.5f, bottom + shift_y - height * shrink * 0.5f};
        const auto& r = toast.bounds;
        toast.close = {r.x1 - 28.0f * paint_scale, r.y0 + 4.0f * paint_scale,
            r.x1 - 4.0f * paint_scale, r.y0 + 28.0f * paint_scale};
        painted_toasts.push_back({&toast, std::move(lines), paint_scale, opacity, text_width * (1.0f - shrink)});
    }
    if (started_reflow) schedule_editor_toast_timer(now);
    if (rehit_pointer && !editor_toasts_.empty()) {
        std::optional<std::pair<float, float>> point;
        POINT cursor{};
        if (drag_mode_ == DragMode::None && !::GetCapture() && ::GetCursorPos(&cursor)
            && ::WindowFromPoint(cursor) == hwnd_ && ::ScreenToClient(hwnd_, &cursor)) {
            point = maximized_viewer_layout_point(static_cast<float>(cursor.x), static_cast<float>(cursor.y));
        }
        (void)update_editor_toast_hover(point);
    }
    // Timer failure clears all entries and invalidates the prepared views.
    if (editor_toasts_.empty()) return;

    // The incoming card overlaps the old bottom card early in a reflow.
    for (auto it = painted_toasts.rbegin(); it != painted_toasts.rend(); ++it) {
        const auto& [entry, lines, paint_scale, opacity, text_width] = *it;
        const auto& toast = *entry;
        const auto& r = toast.bounds;
        scene.chrome_z_layers.push_back({
            .rect_count = scene.chrome_rects.size(),
            .glyph_count = scene.chrome_glyphs.size(),
            .text_run_count = scene.chrome_text_runs.size(),
        });
        const bool light = resolved_theme_.is_light;
        const bool error = toast.kind == EditorToastKind::Error;
        const bool warning = toast.is_execution_warning();
        const RgbaColor foreground = warning
            ? (light ? resolved_theme_.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f})
            : (light ? RgbaColor{1.0f, 1.0f, 1.0f, 1.0f} : resolved_theme_.shade_900);
        const std::array<float, 4> ink{foreground.r, foreground.g, foreground.b,
                                       opacity * (warning ? foreground.a : 1.0f)};
        const auto background = warning ? (light ? kWarningToastLight : kWarningToastDark)
            : error ? (light ? kErrorToastLight : kErrorToastDark)
            : toast.kind == EditorToastKind::Warning ? (light ? kSolidWarningToastLight : kSolidWarningToastDark)
            : (light ? kInfoToastLight : kInfoToastDark);
        if (toast.has_accessible_close()) {
            // Approximate Chakra's two blurred shadows with soft rounded rectangles.
            const auto shadow = [&](float offset, float extent, float softness, float alpha) {
                scene.chrome_rects.push_back({{r.x0 - extent * paint_scale, r.y0 + (offset - extent) * paint_scale,
                    r.x1 + extent * paint_scale, r.y1 + (offset + extent) * paint_scale}, {0.0f, 0.0f, 0.0f, alpha * opacity},
                    {}, {(6.0f + extent) * paint_scale, 0.0f, softness * paint_scale, 0.0f}});
            };
            shadow(10.0f, 5.0f, 8.0f, 0.10f);
            shadow(4.0f, 1.0f, 4.0f, 0.05f);
        }
        scene.chrome_rects.push_back({{r.x0, r.y0, r.x1, r.y1}, {background.r, background.g, background.b, opacity * background.a},
            {}, {6.0f * paint_scale, 0.0f, 1.0f, 0.0f}});
        if (hovered_editor_toast_ == toast.id && editor_toast_close_hovered_) {
            const auto& close = toast.close;
            const float tint = light ? 0.0f : 1.0f;
            const float alpha = pressed_editor_toast_close_ == toast.id ? 0.08f : 0.06f;
            scene.chrome_rects.push_back({{close.x0, close.y0, close.x1, close.y1}, {tint, tint, tint, opacity * alpha},
                {}, {6.0f * paint_scale, 0.0f, 1.0f, 0.0f}});
        }
        if (toast.has_accessible_close() && is_editor_toast_close_keyboard_focused(toast.id))
            append_chakra_focus_shadow(scene, toast.close, paint_scale, 6.0f, opacity, true);
        const auto icon = [&](std::string_view name, float x, float y, float size, const std::array<float, 4>& color) {
            return append_stock_icon(scene.chrome_glyphs, font_atlas_, name, {x, y, x + size, y + size}, color);
        };
        const auto warning_color = light ? kWarningIconLight : kWarningToastDark;
        const auto icon_ink = warning ? std::array{warning_color.r, warning_color.g, warning_color.b, opacity} : ink;
        (void)icon(error || warning || toast.kind == EditorToastKind::Warning ? "WarningIcon" : "ImInfo",
            r.x0 + 16.0f * paint_scale, r.y0 + 14.0f * paint_scale, 20.0f * paint_scale, icon_ink);
        (void)icon("CloseIcon", toast.close.x0 + 7.0f * paint_scale, toast.close.y0 + 7.0f * paint_scale, 10.0f * paint_scale, ink);
        UiTextStyle style{};
        style.max_width = text_width;
        const float x = r.x0 + 48.0f * paint_scale;
        float y = r.y0 + 12.0f * paint_scale;
        if (!toast.title.empty()) {
            auto title_style = style;
            title_style.weight = TextWeight::Bold;
            title_style.max_width -= title_end_margin_dip * paint_scale;
            append_chrome_text(scene, font_atlas_, toast.title, x, y, 16.0f * paint_scale,
                foreground.r, foreground.g, foreground.b, opacity, title_style);
            y += line_height_dip * paint_scale;
        }
        for (const auto line : lines) {
            append_chrome_text(scene, font_atlas_, line, x, y, 16.0f * paint_scale,
                foreground.r, foreground.g, foreground.b, opacity, style);
            y += line_height_dip * paint_scale;
        }
    }
}

} // namespace cn::app
