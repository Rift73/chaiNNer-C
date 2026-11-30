#include "platform/win32_app.hpp"

#include "authoring/input_values.hpp"
#include "core/path_field_display.hpp"
#include "render/inline_node_fields.hpp"
#include "render/note_node.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kInputHintTimer = 0x7416;
constexpr UINT_PTR kSecondaryViewerHintTimer = 0x741F;
// LinkedInputsGroup.tsx opens its tooltip later than the other node controls.
constexpr UINT kLinkToggleHintDelayMs = 2000;

bool contains(const preview::PaneRect& rect, float x, float y) noexcept {
    return rect.valid() && rect.contains(x, y);
}

} // namespace

std::string_view Win32App::preview_control_hint_label(NodeHintKey::Kind kind) const noexcept {
    using Kind = NodeHintKey::Kind;
    switch (kind) {
        case Kind::PreviewBackdrop: return preview_backdrop_label();
        case Kind::PreviewMaximize: return preview_maximize_label_;
        case Kind::PreviewSwap: return preview_swap_label_;
        default: return {};
    }
}

std::optional<Win32App::NodeHintTarget> Win32App::preview_control_hint(
    const InlineCard& card, NodeHintKey::Kind kind
) const {
    using Kind = NodeHintKey::Kind;
    preview::PaneRect rect;
    switch (kind) {
        case Kind::PreviewBackdrop:
            rect = inline_preview_backdrop_rect_for_card(card);
            break;
        case Kind::PreviewMaximize:
            if (inline_preview_maximize_source(card)) rect = card.maximize_button();
            break;
        case Kind::PreviewSwap:
            if (card.secondary) rect = card.controls.swap;
            break;
        default:
            return std::nullopt;
    }
    if (!rect.valid()) return std::nullopt;
    const auto canvas = canvas_bounds();
    if (rect.x0 >= canvas.x1 || rect.x1 <= canvas.x0 || rect.y0 >= canvas.y1 || rect.y1 <= canvas.y0) {
        return std::nullopt;
    }
    return NodeHintTarget{{card.layout.node_index, card.layout.layout_output_id, kind},
        rect, std::string(preview_control_hint_label(kind))};
}

std::string_view Win32App::viewer_control_hint_label(PreviewDockButton button) const noexcept {
    switch (button) {
        case PreviewDockButton::Actual: return viewer_real_size_label_;
        case PreviewDockButton::Backdrop: return preview_backdrop_label();
        case PreviewDockButton::Fit: return viewer_fit_label_;
        case PreviewDockButton::Fullscreen: return viewer_fullscreen_label_;
        case PreviewDockButton::Hide: return viewer_close_label_;
        case PreviewDockButton::Swap: return preview_swap_label_;
        default: return {};
    }
}

std::string_view Win32App::visible_viewer_control_hint_label(PreviewDockButton button) const noexcept {
    for (const auto* slot : {&input_hint_, &secondary_viewer_hint_}) {
        if (!*slot) continue;
        const auto& hint = **slot;
        if (hint.key.is_viewer_control() && hint.key.viewer_action == button
            && hint.key.viewer_ticket == maximized_view_ticket_ && !hint.deadline && !hint.dismissed) {
            return viewer_control_hint_label(button);
        }
    }
    return {};
}

std::optional<Win32App::NodeHintTarget> Win32App::viewer_control_hint(PreviewDockButton button) const {
    if (!maximized_preview_ || !preview_modal_.visible) return std::nullopt;
    const auto text = viewer_control_hint_label(button);
    if (text.empty()) return std::nullopt;
    preview::PaneRect rect;
    if (button == PreviewDockButton::Swap) {
        if (inline_cards_.empty() || !controller_.store().envelope().can_edit_and_save()) return std::nullopt;
        const auto& card = inline_cards_.front();
        if (card.node_id != maximized_preview_->node_id || !card.secondary) return std::nullopt;
        rect = card.controls.swap;
    } else {
        const auto it = std::ranges::find(preview_modal_.buttons, button, &PreviewHeaderButtonRect::action);
        if (it == preview_modal_.buttons.end() || !it->enabled) return std::nullopt;
        rect = it->rect;
    }
    const auto header = preview_modal_.header_rect;
    rect = {std::max(rect.x0, header.x0), std::max(rect.y0, header.y0),
        std::min(rect.x1, header.x1), std::min(rect.y1, header.y1)};
    if (!rect.valid()) return std::nullopt;
    return NodeHintTarget{{.kind = NodeHintKey::Kind::ViewerControl, .viewer_action = button,
        .viewer_ticket = maximized_view_ticket_}, maximized_viewer_presented_rect(rect), std::string(text)};
}

std::optional<Win32App::NodeHintTarget> Win32App::hit_viewer_input_hint(float x, float y) const {
    return viewer_control_hint(maximized_viewer_button_at(x, y));
}

std::optional<Win32App::NodeHintTarget> Win32App::hit_input_hint(size_t node_index, float x, float y) {
    const auto& geometry = synced_scene_geometry();
    const auto& entry = geometry.nodes()[node_index];
    if (entry.is_collapsed || entry.is_breakpoint) return std::nullopt;
    const auto& store = controller_.store();
    const auto& node = store.nodes()[node_index];
    const auto viewport = canvas_screen_viewport();
    using Kind = NodeHintKey::Kind;
    // Disabled buttons show no tooltip, as in the Chakra interface.
    const bool editable = !node.is_locked && store.envelope().can_edit_and_save();
    if (editable && is_note_schema(node.schema_id)) {
        const auto layout = project_note_layout(entry, viewport);
        if (const auto mode = hit_test_note_mode_button(layout, static_cast<float>(viewport.zoom), x, y)) {
            return NodeHintTarget{{node_index, 0, Kind::NoteMode, static_cast<size_t>(*mode)},
                *mode == NoteEditorMode::Markdown ? layout.markdown_button : layout.edit_button,
                note_mode_button_tip(*mode, translator())};
        }
    }
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema) return std::nullopt;

    for (uint32_t i = 0; editable && i < entry.input_group_button_count; ++i) {
        const auto& button = geometry.input_group_buttons()[entry.input_group_button_begin + i];
        const auto rect = project_input_group_button(entry, button, viewport);
        if (!contains(rect, x, y)) continue;
        if (button.all_connected) return std::nullopt;
        const auto& group = schema->input_group_controls[button.schema_index];
        const bool seed = group.kind == InputGroupControlKind::Seed;
        const auto* link = seed ? nullptr : geometry.linked_input_state(node.id, group.group_id);
        return NodeHintTarget{{node_index, group.group_id, seed ? Kind::SeedButton : Kind::LinkToggle}, rect,
            input_group_button_tip(*schema, group, link && link->linked, translator())};
    }
    if (entry.output_count > 0u) {
        if (const auto hit = hit_test_output_tag(geometry, *schema, node_index, viewport, font_atlas_, x, y)) {
            return NodeHintTarget{{node_index, hit->port_id, Kind::OutputTag, hit->tag_index, true},
                hit->bounds, std::string(hit->hint)};
        }
        if (const auto* card = find_inline_card(node_index)) {
            for (const auto kind : {Kind::PreviewBackdrop, Kind::PreviewMaximize, Kind::PreviewSwap}) {
                if (const auto hint = preview_control_hint(*card, kind); hint && contains(hint->anchor, x, y)) {
                    return hint;
                }
            }
        }
    }
    const std::span ports{geometry.input_ports()};
    for (const auto& port : ports.subspan(entry.input_begin, entry.input_count)) {
        if (port.schema_port_index >= schema->inputs.size()) continue;
        const auto layout = project_node_input_layout(entry, port, viewport);
        if (!contains(layout.row, x, y)) continue;
        const auto& input = schema->inputs[port.schema_port_index];
        if (contains(layout.field, x, y) && (input.kind == "file" || input.kind == "directory")) {
            const auto display = resolve_path_field_display(
                *schema, node, input, port.schema_port_index, port.is_connected,
                geometry.card_state(node_index));
            if (!display.full_path.empty()) {
                return NodeHintTarget{{node_index, input.id, Kind::PathField, 0, port.is_connected},
                    layout.field, std::string(display.full_path)};
            }
        }
        const auto choice = inline_choice_layout(input);
        if (!port.is_connected && contains(layout.field, x, y)) {
            if (choice == InlineChoiceLayout::Tabs) {
                const DropdownOption* option = nullptr;
                for (size_t index = 0; index < input.options.size(); ++index) {
                    if (inline_choice_bounds(input, layout.field, index).contains(x, y)) {
                        option = &input.options[index];
                        break;
                    }
                }
                if (!option || option->description.empty()) {
                    const auto fallback = std::ranges::find_if(input.options, [](const DropdownOption& item) {
                        return !item.description.empty();
                    });
                    option = fallback != input.options.end() ? &*fallback : nullptr;
                }
                if (option) return NodeHintTarget{{node_index, input.id, Kind::Tabs}, layout.field, option->description};
            } else if (input.kind == "dropdown" && choice == InlineChoiceLayout::None && !is_inline_checkbox(input)
                && port.field_presentation == InputFieldPresentation::Regular) {
                const auto* value = resolve_effective_input_value(*schema, node.input_data, input.id);
                const auto* option = inline_dropdown_display_option(input, value);
                if (option && !option->description.empty()) {
                    return NodeHintTarget{{node_index, input.id, Kind::SelectedOption}, layout.field, option->description};
                }
            }
        }
        if (!has_inline_schema_hint(input) || port.field_presentation != InputFieldPresentation::Regular
            || !layout.label.valid()) continue;

        auto anchor = layout.label;
        if (layout.field.valid()) {
            if (is_inline_checkbox(input)) {
                // The tooltip wraps the row, while only the intrinsic checkbox label is clickable.
                anchor.x0 = layout.field.x0;
            } else if (layout.label.y1 > layout.field.y0) {
                anchor.x1 = layout.field.x1;
            }
        }
        if (contains(anchor, x, y)) {
            return NodeHintTarget{{node_index, input.id, Kind::Label}, anchor, input.description};
        }
    }
    return std::nullopt;
}

void Win32App::show_input_hint(const NodeHintTarget& target, bool secondary) {
    POINT top_left{std::lround(target.anchor.x0), std::lround(target.anchor.y0)};
    POINT bottom_right{std::lround(target.anchor.x1), std::lround(target.anchor.y1)};
    if (!::ClientToScreen(hwnd_, &top_left) || !::ClientToScreen(hwnd_, &bottom_right)) return;
    const RECT anchor{top_left.x, top_left.y, bottom_right.x, bottom_right.y};
    if (target.key.is_viewer_control()) {
        shell_.show_viewer_control_hint(anchor, target.text, secondary);
    } else if (target.key.is_preview_control()) {
        shell_.show_inline_preview_hint(anchor, target.text);
    } else if (target.key.kind == NodeHintKey::Kind::OutputTag) {
        shell_.show_output_tag_hint(anchor, target.text);
    } else if (target.key.kind == NodeHintKey::Kind::PathField) {
        shell_.show_path_field_hint(anchor, target.text);
    } else if (target.key.kind == NodeHintKey::Kind::SeedButton || target.key.kind == NodeHintKey::Kind::LinkToggle
               || target.key.kind == NodeHintKey::Kind::NoteMode) {
        shell_.show_node_control_hint(anchor, target.text);
    } else {
        shell_.show_input_hint(anchor, target.text, editor_catalog());
    }
}

void Win32App::clear_input_hint_slot(std::optional<InputHint>& slot, bool dismiss, bool animate_preview) noexcept {
    if (!slot) return;
    auto& hint = *slot;
    const bool secondary = &slot == &secondary_viewer_hint_;
    if (hint.deadline && hwnd_) ::KillTimer(hwnd_, secondary ? kSecondaryViewerHintTimer : kInputHintTimer);
    if (hint.key.is_viewer_control()) shell_.hide_viewer_control_hint(secondary);
    else if (hint.key.is_preview_control()) shell_.hide_inline_preview_hint(animate_preview);
    else shell_.hide_input_hint();
    if (dismiss) {
        hint.dismissed = true;
        hint.deadline = 0;
    } else {
        slot.reset();
    }
}

void Win32App::clear_input_hint(bool dismiss, bool animate_preview) noexcept {
    clear_input_hint_slot(input_hint_, dismiss, animate_preview);
    clear_input_hint_slot(secondary_viewer_hint_, dismiss);
    if (!animate_preview) shell_.hide_inline_preview_hint();
}

void Win32App::clear_pointer_input_hint() noexcept {
    if (maximized_preview_) leave_viewer_hint_source(NodeHintSource::Pointer);
    else if (input_hint_ && input_hint_->under_pointer) clear_input_hint(false, true);
}

std::optional<UiChromeState::InlineControlHover> Win32App::InlineFieldHit::hover_target(
    uint64_t document, const std::string& node_id) const {
    const bool dropdown = is_inline_dropdown_trigger(*input);
    if (connected || (!on_slider_track && !dropdown && !grouped_choice)) return {};
    return UiChromeState::InlineControlHover{.document_id = document, .node_id = node_id, .input_id = input->id,
        .is_dropdown = dropdown, .grouped_choice = grouped_choice};
}

void Win32App::set_inline_control_hover(std::optional<UiChromeState::InlineControlHover> hover) {
    if (chrome_.hovered_inline_control == hover) return;
    if (hover && hover->is_slider()) clear_pointer_input_hint();
    if (hover && !chrome_.hovered_inline_control) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    chrome_.hovered_inline_control = std::move(hover);
    force_present_ = true;
}

std::optional<UiChromeState::InlineControlHover> Win32App::frame_seek_slider_hover_at(
    const NodeRecord& node, float x, float y) {
    const auto& store = controller_.store();
    if (node.is_locked || !store.envelope().can_edit_and_save() || inline_node_editor_.slider_target_
        || !frame_seek_bounds().contains(x, y)) return {};
    const auto& press = frame_seek_press_;
    if (press && (press->document_id != store.document_id() || press->node != node.id)) return {};

    const auto rail = frame_seek_layout(node.id).slider;
    if (!rail.valid() || (!rail.contains(x, y) && !frame_seek_thumb_at(node, rail, x, y))) return {};
    // The seek painter already resolves this target's sources and checks whether the slider is enabled.
    return UiChromeState::InlineControlHover{.document_id = store.document_id(), .node_id = node.id,
        .input_id = std::nullopt, .maximized = maximized_preview_.has_value(), .pointer_drag = press.has_value(),
        .is_dropdown = false};
}

void Win32App::refresh_inline_control_hover(float x, float y) {
    if (frame_seek_press_ && (frame_seek_press_->control != FrameSeekControl::Slider
        || frame_seek_press_->scrub_picture)) {
        set_inline_control_hover({});
        return;
    }
    const auto& store = controller_.store();
    if (maximized_preview_) {
        const auto* node = store.find_node(maximized_preview_->node_id);
        set_inline_control_hover(node ? frame_seek_slider_hover_at(*node, x, y) : std::nullopt);
        return;
    }
    if (store.envelope().can_edit_and_save() && canvas_bounds().contains(x, y)
        && !minimap_at(x, y) && !marquee_selection_contains(x, y)
        && canvas_control_at(x, y) == CanvasControlAction::None
        && !active_preview_layout().contains_outer(x, y)) {
        auto hit = hit_test_canvas(synced_scene_geometry(), store, canvas_screen_viewport(),
            chrome_, x, y, canvas_hit_height());
        prefer_inline_slider_thumb(hit, x, y);
        if (hit.kind == CanvasHitResult::Kind::Node) {
            const auto& node = store.nodes()[hit.node_index];
            if (auto seek_hover = frame_seek_slider_hover_at(node, x, y)) {
                set_inline_control_hover(std::move(seek_hover));
                return;
            }
            if (!node.is_locked && !frame_seek_press_) {
                if (const auto field = inline_field_at(hit.node_index, x, y)) {
                    if (auto hover = field->hover_target(store.document_id(), node.id);
                        hover && (hover->is_slider() || !inline_node_editor_.slider_target_)
                        && (!hover->grouped_choice || !editor_toast_at(x, y))) {
                        set_inline_control_hover(std::move(hover));
                        return;
                    }
                }
            }
        }
    }
    set_inline_control_hover({});
}

void Win32App::synchronize_inline_control_hover() {
    if (!chrome_.hovered_inline_control) return;
    const auto& store = controller_.store();
    if (chrome_.hovered_inline_control->document_id != store.document_id() || drag_mode_ != DragMode::None
        || chrome_.hovered_inline_control->maximized != maximized_preview_.has_value()
        || modal_loop_depth_ > 0 || is_any_modal_open() || editor_alert_hwnd_
        || pane_search_.visible() || node_footer_input_.menu_open_) {
        set_inline_control_hover({});
        return;
    }
    // Re-hit stationary pointers only when the existing presentation snapshot's layout may have changed.
    if (last_submitted_.viewport == controller_.viewport()
        && last_submitted_.canvas_scroll == canvas_scroll_
        && last_submitted_.store_rev == store.revision()
        && last_submitted_.edge_selection_revision == chrome_.edge_selection_revision()
        && last_submitted_.catalog_rev == editor_catalog_rev_
        && (chrome_.hovered_inline_control->input_id || last_submitted_.seek_layout_revision == chrome_.seek_layout_revision())
        && last_submitted_.progress_layout_revision == synced_scene_geometry().progress_layout_revision()
        && last_submitted_.dpi_scale == chrome_.dpi_scale
        && last_submitted_.width == client_w_ && last_submitted_.height == client_h_
        && last_submitted_.canvas_right_inset == (preview_dock_.visible ? preview_dock_.outer_rect.width() : 0.0f)) return;
    POINT cursor{};
    if (::GetCursorPos(&cursor) && ::WindowFromPoint(cursor) == hwnd_ && ::ScreenToClient(hwnd_, &cursor)) {
        const auto [x, y] = maximized_viewer_layout_point(static_cast<float>(cursor.x), static_cast<float>(cursor.y));
        refresh_inline_control_hover(x, y);
    } else {
        set_inline_control_hover({});
    }
}

bool Win32App::input_hints_available() const noexcept {
    using Kind = NodeHintKey::Kind;
    const HWND capture = ::GetCapture();
    bool held_preview = false;
    if (maximized_preview_) {
        if (inline_select_popup_ || modal_loop_depth_ > 0
            || (maximized_viewer_motion_ && maximized_viewer_motion_->fade.exiting)) return false;
        held_preview = capture == hwnd_ && (drag_mode_ == DragMode::PreviewHeaderButton
            || (drag_mode_ == DragMode::PreviewComparisonButton && comparison_pressed_btn_ == PreviewDockButton::Swap
                && comparison_drag_node_ == maximized_preview_->node_id));
    } else if (capture == hwnd_ && input_hint_ && input_hint_->under_pointer) {
        const auto kind = input_hint_->key.kind;
        if (drag_mode_ == DragMode::MaximizePreview) {
            held_preview = kind == Kind::PreviewMaximize && pressed_preview_maximize_
                && pressed_preview_maximize_->node_id == input_hint_->preview_node_id;
        } else if (drag_mode_ == DragMode::PreviewComparisonButton
                   && comparison_drag_node_ == input_hint_->preview_node_id) {
            held_preview = (kind == Kind::PreviewBackdrop && comparison_pressed_btn_ == PreviewDockButton::Backdrop)
                || (kind == Kind::PreviewSwap && comparison_pressed_btn_ == PreviewDockButton::Swap);
        }
    }
    return shell_.active() && !startup_splash_active_ && !closing_for_render_release_
        && ::IsWindowVisible(hwnd_) && !::IsIconic(hwnd_) && ::GetActiveWindow() == hwnd_
        && ((drag_mode_ == DragMode::None && !capture) || held_preview) && !is_any_modal_open()
        && !pane_search_.visible();
}

bool Win32App::keep_preview_hint_on_press(float x, float y) {
    if (!input_hint_ || !input_hint_->key.is_preview_control() || !input_hint_->anchor.contains(x, y)
        || !input_hints_available()) return false;
    const auto hit = pointed_input_hint();
    if (!hit || hit->key != input_hint_->key
        || controller_.store().nodes()[hit->key.node_index].id != input_hint_->preview_node_id) return false;
    // Pointer focus takes over the same trigger. Close the hint on click or leave.
    auto& hint = *input_hint_;
    hint.from_focus = false;
    if (!hint.under_pointer) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
        hint.under_pointer = true;
    }
    return true;
}

void Win32App::set_input_hint(const NodeHintTarget& target, NodeHintSource source) {
    const auto& store = controller_.store();
    const auto runtime_revision = store.runtime_output_revision();
    const auto progress_revision = scene_geometry_.progress_layout_revision();
    const bool from_focus = source == NodeHintSource::Focus;
    const bool viewer = target.key.is_viewer_control();
    if (viewer) leave_viewer_hint_source(source, &target.key);
    // Hover and focus share a tooltip when they belong to the same viewer button.
    const bool secondary = viewer && ((secondary_viewer_hint_ && secondary_viewer_hint_->key == target.key)
        || (input_hint_ && input_hint_->key != target.key));
    auto& slot = secondary ? secondary_viewer_hint_ : input_hint_;
    const std::string_view preview_node_id = target.key.is_preview_control()
        ? std::string_view(store.nodes()[target.key.node_index].id) : std::string_view{};
    if (!from_focus && (!slot || !slot->under_pointer)) {
        TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd_, 0};
        ::TrackMouseEvent(&leave);
    }
    const bool same = slot && slot->key == target.key && slot->preview_node_id == preview_node_id
        && slot->document == store.document_id()
        && (!target.key.tracks_runtime || slot->runtime_revision == runtime_revision);
    if (same) {
        auto& hint = *slot;
        bool& source_active = from_focus ? hint.from_focus : hint.under_pointer;
        if (!hint.dismissed || source_active) {
            // Focus and pointer entry on the same field share the existing deadline.
            source_active = true;
            const bool refresh = !hint.deadline && !hint.dismissed
                && (hint.shown_text != target.text || hint.anchor != target.anchor);
            hint.anchor = target.anchor;
            hint.viewport = controller_.viewport();
            hint.graph_revision = store.revision();
            hint.progress_layout_revision = progress_revision;
            if (refresh) {
                hint.shown_text = target.text;
                show_input_hint(target, secondary);
            }
            return;
        }
    }

    const bool focus_retained = viewer && same && slot->from_focus;
    const bool pointer_retained = viewer && same && slot->under_pointer;
    clear_input_hint_slot(slot, false, true);
    const UINT delay = target.key.kind == NodeHintKey::Kind::LinkToggle ? kLinkToggleHintDelayMs : kInputHintDelayMs;
    const auto deadline = ::GetTickCount64() + delay;
    if (::SetTimer(hwnd_, secondary ? kSecondaryViewerHintTimer : kInputHintTimer, delay, nullptr)) {
        auto& hint = slot.emplace();
        hint.key = target.key;
        hint.preview_node_id = preview_node_id;
        hint.anchor = target.anchor;
        hint.viewport = controller_.viewport();
        hint.document = store.document_id();
        hint.graph_revision = store.revision();
        hint.runtime_revision = runtime_revision;
        hint.progress_layout_revision = progress_revision;
        hint.deadline = deadline;
        hint.from_focus = from_focus || focus_retained;
        hint.under_pointer = !from_focus || pointer_retained;
    }
}

void Win32App::update_input_hint(float x, float y, std::optional<size_t> node) {
    if (node && shell_.active() && !::GetCapture() && !is_any_modal_open() && !pane_search_.visible()) {
        if (const auto hit = hit_input_hint(*node, x, y)) {
            set_input_hint(*hit, NodeHintSource::Pointer);
            return;
        }
    }
    clear_pointer_input_hint();
}

void Win32App::update_viewer_pointer_hint(float x, float y) {
    if (input_hints_available()) {
        if (const auto hit = hit_viewer_input_hint(x, y)) {
            if (drag_mode_ == DragMode::None) {
                set_input_hint(*hit, NodeHintSource::Pointer);
                return;
            }
            const auto pressed = drag_mode_ == DragMode::PreviewHeaderButton
                ? preview_pressed_btn_ : comparison_pressed_btn_;
            if (hit->key.viewer_action == pressed) return;
        }
    }
    leave_viewer_hint_source(NodeHintSource::Pointer);
}

void Win32App::leave_viewer_hint_source(NodeHintSource source, const NodeHintKey* keep) noexcept {
    for (auto* slot : {&input_hint_, &secondary_viewer_hint_}) {
        if (!*slot) continue;
        auto& hint = **slot;
        if (!hint.key.is_viewer_control() || (keep && hint.key == *keep)) continue;
        bool& active = source == NodeHintSource::Focus ? hint.from_focus : hint.under_pointer;
        if (!std::exchange(active, false)) continue;
        clear_input_hint_slot(*slot, hint.from_focus || hint.under_pointer);
    }
}

void Win32App::dismiss_viewer_control_hint(PreviewDockButton button) noexcept {
    for (auto* slot : {&input_hint_, &secondary_viewer_hint_}) {
        if (*slot && (*slot)->key.is_viewer_control() && (*slot)->key.viewer_action == button
            && !(*slot)->deadline) {
            clear_input_hint_slot(*slot, true);
        }
    }
}

void Win32App::update_focused_input_hint() {
    if (input_hints_available()) {
        if (const auto hit = focused_input_hint()) {
            set_input_hint(*hit, NodeHintSource::Focus);
            return;
        }
    }
    if (maximized_preview_) leave_viewer_hint_source(NodeHintSource::Focus);
    else if (input_hint_ && input_hint_->from_focus) clear_input_hint(false, true);
}

void Win32App::synchronize_viewer_input_hints() {
    if (!input_hint_ && !secondary_viewer_hint_) return;
    if (!input_hints_available()) {
        clear_input_hint();
        return;
    }
    const auto document = controller_.store().document_id();
    for (auto* slot : {&input_hint_, &secondary_viewer_hint_}) {
        if (!*slot) continue;
        auto& hint = **slot;
        const auto target = viewer_control_hint(hint.key.viewer_action);
        if (hint.document != document || !target || target->key != hint.key) {
            clear_input_hint_slot(*slot);
            continue;
        }
        const bool moved = hint.anchor != target->anchor;
        if (moved && hint.under_pointer) {
            const auto hit = pointed_input_hint();
            if (!hit || hit->key != hint.key) {
                hint.under_pointer = false;
                clear_input_hint_slot(*slot, hint.from_focus);
                continue;
            }
        }
        hint.anchor = target->anchor;
        if (!hint.deadline && !hint.dismissed && (moved || hint.shown_text != target->text)) {
            hint.shown_text = target->text;
            show_input_hint(*target, slot == &secondary_viewer_hint_);
        }
    }
}

void Win32App::synchronize_input_hint() {
    if (maximized_preview_) {
        synchronize_viewer_input_hints();
        return;
    }
    if (!input_hint_) return;
    const auto& store = controller_.store();
    if (!input_hints_available() || input_hint_->document != store.document_id()
        || (input_hint_->key.tracks_runtime && input_hint_->runtime_revision != store.runtime_output_revision())) {
        clear_input_hint();
        return;
    }
    const auto& key = input_hint_->key;
    const bool preview_control = key.is_preview_control();
    bool preview_changed = false;
    if (preview_control) {
        const auto* card = find_inline_card(key.node_index);
        const auto target = card && card->node_id == input_hint_->preview_node_id
            ? preview_control_hint(*card, key.kind) : std::nullopt;
        if (!target || target->key != key) {
            clear_input_hint();
            return;
        }
        preview_changed = (!input_hint_->deadline && !input_hint_->dismissed
            && input_hint_->shown_text != target->text) || target->anchor != input_hint_->anchor;
    }
    if (!preview_changed && controller_.viewport() == input_hint_->viewport
        && synced_scene_geometry().progress_layout_revision() == input_hint_->progress_layout_revision
        && ((!input_hint_->from_focus && !preview_control) || store.revision() == input_hint_->graph_revision)) return;
    if (preview_control && controller_.viewport() == input_hint_->viewport) {
        const auto source = input_hint_->from_focus ? NodeHintSource::Focus : NodeHintSource::Pointer;
        const auto hit = input_hint_->from_focus ? focused_input_hint() : pointed_input_hint();
        if (hit && hit->key == input_hint_->key) {
            set_input_hint(*hit, source);
            return;
        }
    }
    if (input_hint_->from_focus && !preview_control) {
        if (const auto hit = focused_input_hint(); hit && hit->key == input_hint_->key) {
            set_input_hint(*hit, NodeHintSource::Focus);
            return;
        }
    }
    clear_input_hint();
}

std::optional<Win32App::NodeHintTarget> Win32App::pointed_input_hint() {
    POINT cursor{};
    if (!::GetCursorPos(&cursor) || ::WindowFromPoint(cursor) != hwnd_
        || !::ScreenToClient(hwnd_, &cursor)) {
        return std::nullopt;
    }
    const float x = static_cast<float>(cursor.x);
    const float y = static_cast<float>(cursor.y);
    if (maximized_preview_) {
        const auto [lx, ly] = maximized_viewer_layout_point(x, y);
        return hit_viewer_input_hint(lx, ly);
    }
    const auto node = canvas_node_at(x, y);
    if (!node || minimap_at(x, y) || marquee_selection_contains(x, y)
        || canvas_control_at(x, y) != CanvasControlAction::None || active_preview_layout().contains_outer(x, y)
        || (!chrome_.canvas_interaction_locked && hit_test_port(scene_geometry_, controller_.store(),
            canvas_screen_viewport(), x, y, canvas_hit_height()))) {
        return std::nullopt;
    }
    return hit_input_hint(*node, x, y);
}

bool Win32App::on_input_hint_timer(UINT_PTR timer) {
    if (timer != kInputHintTimer && timer != kSecondaryViewerHintTimer) return false;
    const bool secondary = timer == kSecondaryViewerHintTimer;
    auto& slot = secondary ? secondary_viewer_hint_ : input_hint_;
    if (!slot || !slot->deadline || slot->deadline > ::GetTickCount64()) return true;
    ::KillTimer(hwnd_, timer);
    auto& hint = *slot;
    hint.deadline = 0;

    const auto& store = controller_.store();
    if (!input_hints_available() || hint.document != store.document_id()
        || hint.key.is_viewer_control() != maximized_preview_.has_value()) {
        clear_input_hint_slot(slot);
        return true;
    }
    const auto hit = hint.from_focus ? focused_input_hint() : pointed_input_hint();
    if (!hit || hit->key != hint.key || (hint.key.is_preview_control()
        && store.nodes()[hit->key.node_index].id != hint.preview_node_id)) {
        clear_input_hint_slot(slot);
        return true;
    }
    hint.anchor = hit->anchor;
    hint.viewport = controller_.viewport();
    hint.shown_text = hit->text;
    hint.graph_revision = store.revision();
    hint.runtime_revision = store.runtime_output_revision();
    hint.progress_layout_revision = scene_geometry_.progress_layout_revision();
    show_input_hint(*hit, secondary);
    return true;
}

} // namespace cn::app
