#include "platform/win32_app.hpp"

#include "render/text_shaper.hpp"

#include <icu.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kFooterTooltipTimer = 0x7412;
constexpr UINT_PTR kFooterMenuMotionTimer = 0x7429;
constexpr float kFooterMenuEnterMs = 150.0f;

struct DurationUnit {
    std::u16string_view message_pattern;
    std::string_view english_name;
    double value;
};

struct DurationIcu {
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&::FreeLibrary)> module{nullptr, &::FreeLibrary};
    decltype(&::u_formatMessage) format_message = nullptr;
    decltype(&::ulistfmt_open) open_list = nullptr;
    decltype(&::ulistfmt_format) format_list = nullptr;
    decltype(&::ulistfmt_close) close_list = nullptr;
};

template <typename Proc>
Proc load_icu_proc(HMODULE module, const char* name) noexcept {
    return reinterpret_cast<Proc>(reinterpret_cast<uintptr_t>(::GetProcAddress(module, name)));
}

const DurationIcu& duration_icu() {
    // Resolve only on first use. Older Windows can still use the English units.
    static const DurationIcu functions = [] {
        for (const wchar_t* name : {L"icu.dll", L"icuin.dll"}) {
            DurationIcu api;
            api.module.reset(::LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
            const auto module = api.module.get();
            if (!module) continue;
            api.format_message = load_icu_proc<decltype(api.format_message)>(module, "u_formatMessage");
            api.open_list = load_icu_proc<decltype(api.open_list)>(module, "ulistfmt_open");
            api.format_list = load_icu_proc<decltype(api.format_list)>(module, "ulistfmt_format");
            api.close_list = load_icu_proc<decltype(api.close_list)>(module, "ulistfmt_close");
            if (api.format_message && api.open_list && api.format_list && api.close_list) return api;
        }
        return DurationIcu{};
    }();
    return functions;
}

template <typename Format>
std::u16string format_icu_text(Format format) {
    std::array<UChar, 128> buffer{};
    UErrorCode status = U_ZERO_ERROR;
    const int32_t capacity = static_cast<int32_t>(buffer.size());
    int32_t written = format(buffer.data(), capacity, &status);
    if (U_SUCCESS(status) && written > 0 && written <= capacity) {
        return {buffer.data(), static_cast<size_t>(written)};
    }
    if (status != U_BUFFER_OVERFLOW_ERROR || written <= 0 || written == std::numeric_limits<int32_t>::max()) return {};
    const int32_t needed = written + 1;
    std::u16string result(static_cast<size_t>(needed), u'\0');
    status = U_ZERO_ERROR;
    written = format(result.data(), needed, &status);
    if (U_FAILURE(status) || written <= 0 || written >= needed) return {};
    result.resize(static_cast<size_t>(written));
    return result;
}

std::u16string format_localized_duration(std::span<const DurationUnit> units, const char* locale) {
    const auto& api = duration_icu();
    if (!api.module) return {};
    std::array<std::u16string, 2> parts;
    for (size_t i = 0; i < units.size(); ++i) {
        const auto& unit = units[i];
        parts[i] = format_icu_text([&](UChar* buffer, int32_t capacity, UErrorCode* status) {
            return api.format_message(locale, unit.message_pattern.data(),
                static_cast<int32_t>(unit.message_pattern.size()), buffer, capacity, status, unit.value);
        });
        if (parts[i].empty()) return {};
    }
    if (units.size() == 1u) return std::move(parts[0]);

    UErrorCode status = U_ZERO_ERROR;
    const std::unique_ptr<UListFormatter, decltype(api.close_list)> list(api.open_list(locale, &status), api.close_list);
    if (U_FAILURE(status) || !list) return {};
    const std::array<const UChar*, 2> strings{parts[0].data(), parts[1].data()};
    const std::array<int32_t, 2> lengths{static_cast<int32_t>(parts[0].size()), static_cast<int32_t>(parts[1].size())};
    return format_icu_text([&](UChar* buffer, int32_t capacity, UErrorCode* error) {
        // The default list formatter uses long conjunctions.
        return api.format_list(list.get(), strings.data(), lengths.data(), static_cast<int32_t>(strings.size()),
            buffer, capacity, error);
    });
}

std::string describe_time(double seconds, const I18nTranslator& translator) {
    const auto duration = split_node_footer_duration(seconds);
    std::array<DurationUnit, 2> units{};
    size_t count = 0u;
    // Fixed number skeletons consume one double and preserve stock's unit, precision and grouping options.
    if (duration.hours > 0.0) {
        units[count++] = {u"{0,number,::measure-unit/duration-hour unit-width-full-name .###### group-off}",
            "hour", duration.hours};
    }
    if (duration.minutes > 0.0) {
        units[count++] = {u"{0,number,::measure-unit/duration-minute unit-width-full-name .###### group-off}",
            "minute", duration.minutes};
    }
    if (duration.hours == 0.0 && (count == 0u || duration.seconds > 0.0)) {
        units[count++] = {u"{0,number,::measure-unit/duration-second unit-width-full-name .###### group-off}",
            "second", duration.seconds == 0.0 ? 0.0 : duration.seconds};
    }
    const auto selected = std::span(units).first(count);
    const auto localized = format_localized_duration(selected, translator.language().c_str());
    std::string text;
    if (!localized.empty()) {
        text = encode_utf16_to_utf8(std::wstring(localized.begin(), localized.end()));
    } else {
        for (const auto& unit : selected) {
            if (!text.empty()) text += " and ";
            text += format_js_number(unit.value);
            text += ' ';
            text += unit.english_name;
            if (unit.value != 1.0) text += 's';
        }
    }
    return translator.translate_format("timer.executionTook", "Execution took approximately {{duration}}.",
        {{"duration", text}});
}

bool intersects(const preview::PaneRect& a, const preview::PaneRect& b) noexcept {
    return a.valid() && b.valid() && a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
}

std::optional<NodeMode> choice_at(const NodeModeMenu& menu, float x, float y) {
    for (size_t i = 0; i < menu.rows.size(); ++i) {
        const auto mode = static_cast<NodeMode>(i);
        if (mode != menu.current && menu.rows[i].valid() && menu.rows[i].contains(x, y)) return mode;
    }
    return std::nullopt;
}

std::optional<NodeMode> advance_choice(const NodeModeMenu& menu, bool backwards,
                                      std::optional<NodeMode> previous) {
    int i = previous ? static_cast<int>(*previous) : backwards ? 0 : 2;
    for (int step = 0; step < 3; ++step) {
        i = (i + (backwards ? 2 : 1)) % 3;
        if (menu.rows[static_cast<size_t>(i)].valid() && static_cast<NodeMode>(i) != menu.current) {
            return static_cast<NodeMode>(i);
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<NodeFooterInput::Location> NodeFooterInput::locate(Win32App& app, size_t index) {
    const auto& store = app.controller_.store();
    if (index >= store.nodes().size() || app.maximized_preview_ || app.is_any_modal_open()) return std::nullopt;
    const auto& node = store.nodes()[index];
    if (is_note_schema(node.schema_id) || is_breakpoint_node(node)) return std::nullopt;
    const auto& geometry = app.synced_scene_geometry();
    const auto& entry = geometry.nodes()[index];
    const auto& card = geometry.card_state(index);
    const bool current = app.cached_exec_snap_.document_revision == app.preview_host_.document_revision();
    const auto& progress = app.cached_exec_snap_.node_progress;
    const auto running = current ? progress.find(node.id) : progress.end();
    const auto status = running == progress.end() ? NodeExecStatus::NotExecuting : running->second.status;
    const auto& failures = app.chrome_.preview_failures();
    const auto preview = failures.find(node.id);
    const auto* failure = preview == failures.end() ? nullptr : &preview->second;
    const auto badge = node_footer_badge(card, entry.is_collapsed, status, app.cached_exec_snap_.exec_status,
        failure != nullptr, app.output_activity().individually_running(node.id));
    const NodeFooterTime* time = nullptr;
    if (!entry.is_collapsed && timing_document_ == store.document_id()) {
        const auto entry_time = times_.find(node.id);
        if (entry_time != times_.end()) time = &entry_time->second;
    }
    const auto viewport = app.canvas_screen_viewport();
    const float time_width = time
        ? measure_node_footer_timer_label(time->label, app.font_atlas_, static_cast<float>(viewport.zoom)) : 0.0f;
    return Location{index, &card, time, failure, badge, project_node_footer(entry, viewport, card.mode, badge, time_width)};
}

std::optional<NodeFooterInput::Location> NodeFooterInput::locate(Win32App& app, const Target& target) {
    const auto& store = app.controller_.store();
    if (target.document != store.document_id()) return std::nullopt;
    const auto index = store.find_node_index(target.node);
    return index ? locate(app, *index) : std::nullopt;
}

std::optional<NodeModeMenu> NodeFooterInput::project_menu(Win32App& app, const Target& target) {
    const auto location = locate(app, target);
    const auto canvas = app.canvas_bounds();
    if (!location || !intersects(location->layout.mode, canvas)
        || !app.controller_.store().envelope().can_edit_and_save()) return std::nullopt;
    const preview::PaneRect client{canvas.x0, canvas.y0, static_cast<float>(app.client_w_), static_cast<float>(app.client_h_)};
    const float opacity = menu_motion_ && menu_motion_->target == target ? menu_motion_->opacity : 1.0f;
    auto result = layout_node_mode_menu(location->layout.mode, client, app.shell_scale(), location->card->mode,
        editor_modal_motion::card_scale(opacity));
    if (!result.bounds.valid()) return std::nullopt;
    result.opacity = opacity;
    return result;
}

std::optional<NodeModeMenu> NodeFooterInput::menu(Win32App& app) {
    if (!menu_open_ || !focus_) return std::nullopt;
    auto result = project_menu(app, *focus_);
    if (result) result->highlighted = highlighted_;
    return result;
}

void NodeFooterInput::begin_press(Win32App& app, const Target& target, std::optional<NodeMode> choice) {
    press_ = Press{target, choice};
    app.drag_mode_ = Win32App::DragMode::NodeFooter;
    clear_hover(app);
    app.force_present_ = true;
    ::SetCapture(app.hwnd_);
}

bool NodeFooterInput::press_menu(Win32App& app, float x, float y) {
    if (!menu_open_) return false;
    const auto display = menu(app);
    if (display && display->bounds.contains(x, y)) {
        if (const auto mode = choice_at(*display, x, y)) begin_press(app, *focus_, mode);
        return true;
    }
    close_menu(app);
    return display && display->anchor.contains(x, y) && (::GetKeyState(VK_CONTROL) & 0x8000) == 0;
}

bool NodeFooterInput::press_mode(Win32App& app, size_t index, float x, float y) {
    const auto location = locate(app, index);
    if (!location) return false;
    const auto& button = location->layout.mode;
    if (!button.valid() || !button.contains(x, y)) {
        const auto& badge = location->layout.validity;
        const auto& time = location->layout.timer;
        return (badge.valid() && badge.contains(x, y)) || (time.valid() && time.contains(x, y));
    }
    if (focus(app, index, false)) begin_press(app, *focus_, std::nullopt);
    return true;
}

void NodeFooterInput::release(Win32App& app, float x, float y) {
    const auto pressed = std::exchange(press_, std::nullopt);
    app.force_present_ = true;
    if (!pressed) return;
    if (pressed->choice) {
        const auto display = menu(app);
        if (display && focus_ == pressed->target && choice_at(*display, x, y) == pressed->choice) {
            choose_mode(app, pressed->target, *pressed->choice);
        }
        return;
    }
    const auto location = locate(app, pressed->target);
    if (!location || !app.canvas_bounds().contains(x, y)
        || !location->layout.mode.valid() || !location->layout.mode.contains(x, y)) return;
    if ((::GetKeyState(VK_CONTROL) & 0x8000) != 0) {
        choose_mode(app, pressed->target, next_node_mode(location->card->mode));
    } else {
        open_menu(app, *location, false);
    }
}

void NodeFooterInput::cancel_press(Win32App& app) {
    if (std::exchange(press_, std::nullopt)) app.force_present_ = true;
}

bool NodeFooterInput::pointer_move(Win32App& app, float x, float y, bool allow_hover) {
    if (menu_open_) {
        const auto display = menu(app);
        const auto next = display ? choice_at(*display, x, y) : std::nullopt;
        if (std::exchange(highlighted_, next) != next) app.force_present_ = true;
        return true;
    }
    if (press_) return true;
    const auto& store = app.controller_.store();
    std::optional<Hover> next;
    if (allow_hover && !store.nodes().empty() && app.canvas_bounds().contains(x, y)) {
        const auto index = app.canvas_node_at(x, y);
        if (const auto location = index ? locate(app, *index) : std::nullopt) {
            const auto& layout = location->layout;
            std::optional<NodeFooterPart> part;
            if (layout.mode.valid() && layout.mode.contains(x, y)) part = NodeFooterPart::Mode;
            else if (layout.validity.valid() && layout.validity.contains(x, y)) part = NodeFooterPart::Validity;
            else if (layout.timer.valid() && layout.timer.contains(x, y)) part = NodeFooterPart::Time;
            if (part) next = Hover{{store.document_id(), store.nodes()[*index].id}, *part};
        }
    }
    if (hover_ != next) {
        clear_hover(app);
        hover_ = std::move(next);
        if (hover_) {
            TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, app.hwnd_, 0};
            ::TrackMouseEvent(&leave);
            const UINT delay = hover_->part == NodeFooterPart::Mode ? 500 : 150;
            tooltip_deadline_ = ::GetTickCount64() + delay;
            ::SetTimer(app.hwnd_, kFooterTooltipTimer, delay, nullptr);
        }
    }
    return hover_.has_value();
}

void NodeFooterInput::clear_hover(Win32App& app) {
    if (!hover_) return;
    if (app.hwnd_) ::KillTimer(app.hwnd_, kFooterTooltipTimer);
    hover_.reset();
    tooltip_deadline_ = 0;
    if (std::exchange(show_tip_, false)) app.force_present_ = true;
}

bool NodeFooterInput::on_timer(Win32App& app, uintptr_t timer) {
    if (timer == kFooterMenuMotionTimer) {
        if (menu_motion_ && menu_motion_tick_.consume()) {
            const auto sample = editor_modal_motion::sample(
                menu_motion_->fade, editor_modal_motion::Clock::now(), kFooterMenuEnterMs);
            menu_motion_->opacity = sample.opacity;
            if (sample.finished || !menu_motion_tick_.request()) stop_menu_motion();
            app.force_present_ = true;
        }
        return true;
    }
    if (timer != kFooterTooltipTimer) return false;
    if (tooltip_deadline_ > ::GetTickCount64()) return true;
    ::KillTimer(app.hwnd_, kFooterTooltipTimer);
    if (hover_ && !menu_open_ && !app.is_any_modal_open()) {
        show_tip_ = true;
        app.force_present_ = true;
    }
    return true;
}

bool NodeFooterInput::focus(Win32App& app, size_t index, bool keyboard) {
    const auto& store = app.controller_.store();
    const auto location = locate(app, index);
    if (!location || !intersects(location->layout.mode, app.canvas_bounds())
        || !store.envelope().can_edit_and_save()) return false;
    const Target target{store.document_id(), store.nodes()[index].id};
    if (focus_ != target) close_menu(app);
    if (focus_ != target || focus_visible_ != keyboard) {
        focus_ = target;
        focus_visible_ = keyboard;
        app.force_present_ = true;
    }
    return true;
}

void NodeFooterInput::clear_focus(Win32App& app) {
    close_menu(app);
    focus_visible_ = false;
    if (std::exchange(focus_, std::nullopt)) app.force_present_ = true;
}

std::optional<size_t> NodeFooterInput::focused_index(const Win32App& app) const {
    const auto& store = app.controller_.store();
    if (!focus_ || focus_->document != store.document_id()) return std::nullopt;
    return store.find_node_index(focus_->node);
}

void NodeFooterInput::open_menu(Win32App& app, const Location& location, bool highlight_first) {
    if (!focus(app, location.index, focus_visible_)) return;
    clear_hover(app);
    const bool was_open = std::exchange(menu_open_, true);
    if (const auto display = menu(app)) {
        highlighted_ = highlight_first ? advance_choice(*display, false, std::nullopt) : std::nullopt;
        if (!was_open) {
            const float opacity = menu_motion_ && menu_motion_->target == *focus_ ? menu_motion_->opacity : 0.0f;
            start_menu_motion(app, *focus_, false, opacity);
        }
    } else {
        close_menu(app);
    }
    app.force_present_ = true;
}

void NodeFooterInput::close_menu(Win32App& app) {
    highlighted_.reset();
    if (!std::exchange(menu_open_, false)) return;
    if (press_ && press_->choice) press_.reset();
    // The exit can still paint after the trigger loses focus. Only menu() exposes interactive rows.
    const auto display = focus_ ? project_menu(app, *focus_) : std::nullopt;
    if (display) start_menu_motion(app, *focus_, true, display->opacity);
    else stop_menu_motion();
    app.force_present_ = true;
}

void NodeFooterInput::start_menu_motion(Win32App& app, const Target& target, bool exiting, float opacity) {
    if (!app.hwnd_ || !app.client_w_ || !app.client_h_ || app.render_lifecycle_ != RenderLifecycle::Ready
        || ::IsIconic(app.hwnd_)
        || app.closing_for_render_release_ || app.destroy_window_called_ || app.fatal_exit_pending_
        || opacity == (exiting ? 0.0f : 1.0f) || !editor_modal_motion::enabled()
        || !(menu_motion_tick_.active() ? menu_motion_tick_.request()
                                       : menu_motion_tick_.start(app.hwnd_, kFooterMenuMotionTimer))) {
        stop_menu_motion();
        return;
    }
    menu_motion_ = MenuMotion{target, {editor_modal_motion::Clock::now(), opacity, exiting}, opacity};
}

void NodeFooterInput::stop_menu_motion() noexcept {
    menu_motion_tick_.stop();
    menu_motion_.reset();
}

void NodeFooterInput::choose_mode(Win32App& app, const Target& target, NodeMode mode) {
    close_menu(app);
    if (target.document == app.controller_.store().document_id()) app.set_node_mode(target.node, mode);
}

bool NodeFooterInput::on_key(Win32App& app, uintptr_t key, bool control, bool backwards) {
    if (press_ && key == VK_ESCAPE) {
        app.cancel_active_interaction(true, true);
        close_menu(app);
        return true;
    }
    if (menu_open_) {
        const auto display = menu(app);
        if (!display) {
            close_menu(app);
            return false;
        }
        if (key == VK_ESCAPE) close_menu(app);
        else if (key == VK_UP || key == VK_DOWN || key == VK_TAB || key == VK_HOME || key == VK_END) {
            const bool reverse = key == VK_UP || key == VK_END || (key == VK_TAB && backwards);
            highlighted_ = advance_choice(*display, reverse, key == VK_HOME || key == VK_END ? std::nullopt : highlighted_);
            app.force_present_ = true;
        } else if ((key == VK_RETURN || key == VK_SPACE) && highlighted_) {
            const auto target = *focus_;
            choose_mode(app, target, *highlighted_);
        }
        return true;
    }

    if (control || !focus_) return false;
    if (key == VK_ESCAPE) {
        clear_focus(app);
        return true;
    }
    if (key != VK_RETURN && key != VK_SPACE && key != VK_DOWN) return false;
    const auto location = locate(app, *focus_);
    if (!location || !intersects(location->layout.mode, app.canvas_bounds())) {
        clear_focus(app);
        return false;
    }
    open_menu(app, *location);
    return true;
}

void NodeFooterInput::reset(Win32App& app) {
    clear_focus(app);
    clear_hover(app);
    cancel_press(app);
    cached_time_tip_.reset();
}

const std::string& NodeFooterInput::time_tip_text(const Win32App& app, double seconds) {
    if (!cached_time_tip_ || cached_time_tip_->seconds != seconds) {
        cached_time_tip_ = CachedTimeTip{seconds, describe_time(seconds, app.translator())};
    }
    return cached_time_tip_->text;
}

void NodeFooterInput::invalidate_time_tip(Win32App& app) {
    if (!cached_time_tip_) return;
    cached_time_tip_.reset();
    if (show_tip_ && hover_ && hover_->part == NodeFooterPart::Time) app.force_present_ = true;
}

void NodeFooterInput::observe_times(Win32App& app, const ExecutionSnapshot& snapshot) {
    const auto& store = app.controller_.store();
    if (timing_document_ != store.document_id()) {
        timing_document_ = store.document_id();
        timing_revision_ = 0;
        times_.clear();
    }
    if (snapshot.document_revision != app.preview_host_.document_revision()
        || snapshot.node_timing_revision == timing_revision_) return;
    timing_revision_ = snapshot.node_timing_revision;
    for (const auto& [id, progress] : snapshot.node_progress) {
        if (!progress.execution_time || !store.find_node(id)) continue;
        set_execution_time(app, id, *progress.execution_time);
    }
}

void NodeFooterInput::set_execution_time(Win32App& app, const std::string& node, double seconds) {
    const auto previous = times_.find(node);
    if (previous == times_.end() || previous->second.seconds != seconds) {
        times_.insert_or_assign(node, format_node_footer_time(seconds));
        app.force_present_ = true;
    }
}

void NodeFooterInput::synchronize(Win32App& app) {
    observe_times(app, app.cached_exec_snap_);
    if (focus_) {
        const auto location = locate(app, *focus_);
        if (!location || !intersects(location->layout.mode, app.canvas_bounds())
            || !app.controller_.store().envelope().can_edit_and_save()) clear_focus(app);
    }
    app.chrome_.focused_node_footer = focus_visible_ ? focused_index(app) : std::nullopt;
    app.chrome_.pressed_node_footer.reset();
    if (press_ && !press_->choice) {
        if (const auto location = locate(app, press_->target)) app.chrome_.pressed_node_footer = location->index;
    }
    app.chrome_.node_footer_times = &times_;
    app.chrome_.node_timing_current = app.cached_exec_snap_.document_revision == app.preview_host_.document_revision();
}

void NodeFooterInput::append_overlays(Win32App& app, FrameScene& scene) {
    auto display = menu(app);
    if (!display && menu_open_) close_menu(app);
    if (!display && menu_motion_ && menu_motion_->fade.exiting) {
        display = project_menu(app, menu_motion_->target);
        if (!display) stop_menu_motion();
    }
    std::optional<NodeFooterTip> tip;
    const auto canvas = app.canvas_bounds();
    const preview::PaneRect client{canvas.x0, canvas.y0, static_cast<float>(app.client_w_), static_cast<float>(app.client_h_)};
    if (display) {
        display->labels = {app.translate("node.enable", "Enable"), app.translate("node.disable", "Disable"),
            app.translate("node.skip", "Skip")};
    } else if (show_tip_ && hover_) {
        if (const auto location = locate(app, hover_->target)) {
            switch (hover_->part) {
                case NodeFooterPart::Mode:
                    tip = NodeFooterTip{location->layout.mode, hover_->part,
                        node_footer_mode_tip(location->card->mode, app.translator())};
                    break;
                case NodeFooterPart::Validity:
                    tip = NodeFooterTip{location->layout.validity, hover_->part,
                        location->preview_failure && location->badge == NodeFooterBadge::Invalid
                            ? *location->preview_failure : node_footer_badge_tip(location->badge, *location->card)};
                    break;
                case NodeFooterPart::Time:
                    if (location->time && intersects(location->layout.timer, canvas)) {
                        tip = NodeFooterTip{location->layout.timer, hover_->part,
                            time_tip_text(app, location->time->seconds)};
                    }
                    break;
            }
            if (tip && !intersects(tip->anchor, canvas)) tip.reset();
        }
    }
    if (!display && !tip) return;
    append_node_footer_overlays(scene, app.font_atlas_, app.resolved_theme_, app.shell_scale(), client,
        display ? &*display : nullptr, tip ? &*tip : nullptr);
}

} // namespace cn::app
