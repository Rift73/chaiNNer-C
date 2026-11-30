#include "platform/win32_app.hpp"

#include "authoring/input_values.hpp"
#include "authoring/number_draft.hpp"
#include "core/connection_types.hpp"
#include "core/node_card_state.hpp"
#include "core/path_field_display.hpp"
#include "render/edge_geometry.hpp"
#include "render/inline_node_fields.hpp"
#include "render/note_node.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>

namespace cn::app {
namespace {

using accessibility::Action;
using accessibility::Command;
using accessibility::Element;
using accessibility::Key;

enum GraphElement : uint32_t {
    GraphNode = 101u, GraphEdge, GraphControl, CollapseNode, RenameNode, InputField, InputChoice,
    OutputLabel, OptionalInput, InputGroup, MaximizeImage, ViewerButton, CompareSplit, CompareButton, GraphMinimap,
    FooterMode, FooterModeChoice, FrameControl, OutputEye, NodeProgress, EdgeRemove, NoteMode, NoteLink,
    ToastStatus, ToastClose,
};

PreviewDockButton viewer_ghost_button(const Key& key) noexcept {
    const auto button = static_cast<PreviewDockButton>(key.part);
    if (key.kind == ViewerButton) return button;
    if (key.kind == CompareButton && button == PreviewDockButton::Swap) return button;
    return PreviewDockButton::None;
}

float note_scroll_offset(const UiChromeState& chrome, const std::string& node_id) {
    const auto scroll = chrome.note_scroll_offsets.find(node_id);
    return scroll == chrome.note_scroll_offsets.end() ? 0.0f : scroll->second;
}

std::wstring accessible_text(std::string_view value) {
    if (value.empty()) return {};
    const int length = static_cast<int>(value.size());
    const int needed = ::MultiByteToWideChar(CP_UTF8, 0, value.data(), length, nullptr, 0);
    if (needed <= 0) return {};
    std::wstring text(static_cast<size_t>(needed), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, value.data(), length, text.data(), needed);
    return text;
}

std::wstring accessible_input_value(const InputSchema& input, const JsonValue* value) {
    if (is_inline_dropdown_trigger(input)) {
        return accessible_text(inline_dropdown_display_label(input, value));
    }
    return value ? accessible_text(format_input_value_display(input, *value)) : std::wstring{};
}

bool is_simple_select(const InputSchema& input) noexcept {
    return is_inline_dropdown_trigger(input) && !inline_dropdown_use_list(input);
}

bool select_navigation_key(WPARAM key) noexcept {
    return key == VK_UP || key == VK_DOWN || key == VK_LEFT || key == VK_RIGHT
        || key == VK_HOME || key == VK_END || key == VK_PRIOR || key == VK_NEXT;
}

bool select_printable_key(WPARAM key) noexcept {
    if (key == VK_PACKET) return true;
    const UINT mapped = ::MapVirtualKeyExW(static_cast<UINT>(key), MAPVK_VK_TO_CHAR, ::GetKeyboardLayout(0));
    return (mapped & 0x80000000u) != 0u
        || SimpleSelectTypeAhead::accepts_character(static_cast<wchar_t>(LOWORD(mapped)));
}

bool select_option_enabled(const NodeSelectedInputState& state, size_t i) noexcept {
    return i >= state.option_active.size() || state.option_active[i];
}

std::optional<size_t> navigate_simple_select(const InputSchema& input, const NodeSelectedInputState& state,
                                             std::optional<size_t> selected, WPARAM key) {
    const int count = static_cast<int>(input.options.size());
    const bool backwards = key == VK_UP || key == VK_LEFT || key == VK_PRIOR || key == VK_END;
    const int direction = backwards ? -1 : 1;
    const int current = selected ? static_cast<int>(*selected) : -1;
    const int start = key == VK_HOME ? -1 : key == VK_END ? count : current;
    int skip = key == VK_PRIOR || key == VK_NEXT ? 3 : 1;
    std::optional<size_t> next;
    for (int i = start + direction; i >= 0 && i < count; i += direction) {
        // The HTML Select inserts one disabled row before each group's first option.
        // Blink counts those rows and unavailable options toward the page jump.
        const int group = backwards ? i + 1 : i;
        if (skip > 1 && group < count && std::ranges::any_of(input.dropdown_groups, [&](const auto& item) {
                return item.start_at == input.options[static_cast<size_t>(group)].value;
            })) --skip;
        --skip;
        if (!select_option_enabled(state, static_cast<size_t>(i))) continue;
        next = static_cast<size_t>(i);
        if (skip <= 0) break;
    }
    return next;
}

preview::PaneRect project_box(const NodeWorldBox& item, const Viewport& viewport) noexcept {
    return {static_cast<float>(viewport.world_to_screen_x(item.x)), static_cast<float>(viewport.world_to_screen_y(item.y)),
        static_cast<float>(viewport.world_to_screen_x(item.x + item.width)),
        static_cast<float>(viewport.world_to_screen_y(item.y + item.height))};
}

preview::PaneRect project_edge(const EdgeGeometryEntry& edge, const Viewport& viewport) noexcept {
    const float pad = std::max(3.0f, 4.0f * static_cast<float>(viewport.zoom));
    return {static_cast<float>(viewport.world_to_screen_x(edge.min_x)) - pad,
        static_cast<float>(viewport.world_to_screen_y(edge.min_y)) - pad,
        static_cast<float>(viewport.world_to_screen_x(edge.max_x)) + pad,
        static_cast<float>(viewport.world_to_screen_y(edge.max_y)) + pad};
}

preview::PaneRect intersect(preview::PaneRect rect, const preview::PaneRect& clip) noexcept {
    return {std::max(rect.x0, clip.x0), std::max(rect.y0, clip.y0),
        std::min(rect.x1, clip.x1), std::min(rect.y1, clip.y1)};
}

RECT native_rect(const preview::PaneRect& rect) noexcept {
    return rect.valid() && std::isfinite(rect.x0) && std::isfinite(rect.y0)
        && std::isfinite(rect.x1) && std::isfinite(rect.y1)
        ? RECT{static_cast<LONG>(std::floor(rect.x0)), static_cast<LONG>(std::floor(rect.y0)),
            static_cast<LONG>(std::ceil(rect.x1)), static_cast<LONG>(std::ceil(rect.y1))}
        : RECT{};
}

std::optional<POINT> keyboard_field_menu_anchor(const InputSchema& input, const preview::PaneRect& field,
    const preview::PaneRect& visible, float zoom) noexcept {
    const auto kind = classify_input_kind(input.kind);
    float x = visible.center_x();
    float y = visible.center_y();
    if (kind == InputEditorKind::Number || kind == InputEditorKind::Slider || kind == InputEditorKind::Text) {
        // Virtual focus has no caret. Anchor at the leading text position of the field.
        const auto edit = inline_input_edit_bounds(field, input, zoom);
        const auto clipped = intersect(edit, visible);
        if (clipped.valid()) {
            const float leading = kind == InputEditorKind::Slider ? 5.0f : 12.0f;
            x = std::clamp(edit.x0 + leading * zoom, clipped.x0, clipped.x1);
            const float first_line = input.multiline ? edit.y0 + 13.0f * zoom : edit.center_y();
            y = std::clamp(first_line, clipped.y0, clipped.y1);
        }
    } else if (kind != InputEditorKind::File && kind != InputEditorKind::Directory) {
        return std::nullopt;
    }
    return POINT{static_cast<LONG>(std::lround(x)), static_cast<LONG>(std::lround(y))};
}

bool visible_at(const RECT& rect, POINT point) noexcept { return ::PtInRect(&rect, point) != FALSE; }

constexpr std::array kControls{CanvasControlAction::ZoomIn, CanvasControlAction::ZoomOut,
    CanvasControlAction::Fit, CanvasControlAction::ToggleInteraction, CanvasControlAction::Export};

bool graph_edge_elevated(const EdgeGeometryEntry& edge, const GraphStore& store, const UiChromeState& chrome) {
    return store.nodes()[edge.src_node_index].selected || store.nodes()[edge.dst_node_index].selected
        || chrome.is_edge_selected(store.edges()[edge.edge_index].id);
}

constexpr std::array kCompareSelectors{PreviewDockButton::PickA, PreviewDockButton::Swap, PreviewDockButton::PickB};
constexpr std::array kFrameControls{FrameSeekControl::Slider, FrameSeekControl::First, FrameSeekControl::BackSecond,
    FrameSeekControl::Prev, FrameSeekControl::Next, FrameSeekControl::ForwardSecond, FrameSeekControl::Last,
    FrameSeekControl::Number, FrameSeekControl::SetStart, FrameSeekControl::SetEnd, FrameSeekControl::Run,
    FrameSeekControl::Read};

std::wstring_view mode_name(NodeMode mode) noexcept {
    switch (mode) {
        case NodeMode::Disabled: return L"Disabled";
        case NodeMode::Skipped: return L"Skipped";
        default: return L"Enabled";
    }
}

struct FrameControlDetails {
    preview::PaneRect shape{};
    std::wstring name;
    std::wstring help;
};

FrameControlDetails frame_control_details(const Win32App& app, const FrameSeekControlLayout& layout,
    const FrameSeekTarget& target, FrameSeekControl control, bool wide) {
    switch (control) {
        case FrameSeekControl::Slider: {
            const auto* seek = !target.sources.empty() ? target.sources.front().input : nullptr;
            return {layout.slider,
                seek && !seek->label.empty() ? accessible_text(seek->label) : std::wstring(L"Frame position"),
                {}};
        }
        case FrameSeekControl::First:
            return {layout.steps[0],
                accessible_text(app.translate("inputs.videoSeek.firstFrame", "First frame (Home)")), {}};
        case FrameSeekControl::BackSecond:
            return {layout.steps[1],
                accessible_text(wide
                    ? app.translate("inputs.videoSeek.tenBack", "Back 10 frames (Shift+Left)")
                    : app.translate("inputs.videoSeek.secondBack", "Back 1 second (Shift+Left)")),
                {}};
        case FrameSeekControl::Prev:
            return {layout.steps[2],
                accessible_text(app.translate("inputs.videoSeek.frameBack", "Previous frame (Left)")), {}};
        case FrameSeekControl::Next:
            return {layout.steps[3],
                accessible_text(app.translate("inputs.videoSeek.frameForward", "Next frame (Right)")), {}};
        case FrameSeekControl::ForwardSecond:
            return {layout.steps[4],
                accessible_text(wide
                    ? app.translate("inputs.videoSeek.tenForward", "Forward 10 frames (Shift+Right)")
                    : app.translate("inputs.videoSeek.secondForward", "Forward 1 second (Shift+Right)")),
                {}};
        case FrameSeekControl::Last:
            return {layout.steps[5],
                accessible_text(app.translate("inputs.videoSeek.lastFrame", "Last frame (End)")), {}};
        case FrameSeekControl::Number:
            return {layout.number, L"Frame number", {}};
        case FrameSeekControl::SetStart:
            return {layout.range_start,
                accessible_text(app.translate("inputs.videoSeek.in", "Set start")),
                accessible_text(app.translate("inputs.videoSeek.setIn", "Start the frame range here"))};
        case FrameSeekControl::SetEnd:
            return {layout.range_end,
                accessible_text(app.translate("inputs.videoSeek.out", "Set end")),
                accessible_text(app.translate("inputs.videoSeek.setOut", "End the frame range here"))};
        case FrameSeekControl::Run:
            return {layout.run,
                accessible_text(app.translate("inputs.videoSeek.runThisFrame", "Run this frame")), {}};
        case FrameSeekControl::Read:
            return {layout.run, L"Read video", {}};
        default: return {};
    }
}

bool comparison_bounds(const Win32App& app, Element& item, PreviewDockButton button,
    const PreviewComparisonControls& controls, const preview::PaneRect& backdrop_rect,
    const std::string& label_a, const std::string& label_b, std::string_view backdrop_label,
    preview::PaneRect& shape) {
    switch (button) {
        case PreviewDockButton::PickA:
            item.name = accessible_text(app.translate("outputs.largeImage.compareA", "Image on the left of the split (A)"));
            item.status = accessible_text(label_a);
            shape = controls.pick_a;
            break;
        case PreviewDockButton::PickB:
            item.name = accessible_text(app.translate("outputs.largeImage.compareB", "Image on the right of the split (B)"));
            item.status = accessible_text(label_b);
            shape = controls.pick_b;
            break;
        case PreviewDockButton::Swap:
            item.name = accessible_text(app.translate("outputs.largeImage.swap", "Swap A and B"));
            shape = controls.swap;
            break;
        case PreviewDockButton::Backdrop:
            item.name = accessible_text(backdrop_label);
            shape = backdrop_rect;
            break;
        default: return false;
    }
    item.type = UIA_ButtonControlTypeId;
    item.patterns = accessibility::Invoke;
    item.automation_id = L"Compare." + std::to_wstring(static_cast<int>(button));
    return shape.valid();
}

preview::PaneRect drawn_preview_backdrop(const InlinePreviewVisual& visual) noexcept {
    if (visual.comparison.backdrop.valid()) return visual.comparison.backdrop;
    return visual.draws.empty() ? preview::PaneRect{} : visual.backdrop_button;
}

} // namespace

void Win32App::bind_graph_accessibility() {
    accessibility::Callbacks callbacks{};
    callbacks.describe = [this](const Key& key) { return describe_graph_accessibility(key); };
    callbacks.children = [this](const Key& key) { return graph_accessibility_children(key); };
    callbacks.hit = [this](POINT point) { return graph_accessibility_hit(point); };
    callbacks.focus = [this]() -> std::optional<Key> {
        if (::GetFocus() != hwnd_) return std::nullopt;
        if (node_footer_input_.menu_open_ && node_footer_input_.focus_ && node_footer_input_.highlighted_) {
            const auto& target = *node_footer_input_.focus_;
            return Key{FooterModeChoice, target.node, static_cast<int>(*node_footer_input_.highlighted_), target.document};
        }
        if (graph_accessibility_focus_ && describe_graph_accessibility(*graph_accessibility_focus_))
            return graph_accessibility_focus_;
        return Key{};
    };
    callbacks.selection = [this](const Key& key) {
        const auto& store = controller_.store();
        std::vector<Key> selection;
        if (key.kind == 0u && !maximized_preview_) {
            for (const size_t index : store.selected_node_indices())
                selection.push_back({GraphNode, store.nodes()[index].id, 0, store.document_id()});
            for (const auto& id : chrome_.selected_edge_ids())
                selection.push_back({GraphEdge, id, 0, store.document_id()});
        } else if (key.kind == InputField) {
            for (const auto& child : graph_accessibility_children(key)) {
                const auto item = describe_graph_accessibility(child);
                if (item && item->selected) selection.push_back(child);
            }
        } else if (key.kind == FooterMode) {
            const auto menu = node_footer_input_.menu(*this);
            if (menu && node_footer_input_.focus_->node == key.id)
                selection.push_back({FooterModeChoice, key.id, static_cast<int>(menu->current), key.document});
        }
        return selection;
    };
    callbacks.act = [this](const Key& key, const Action& action) { perform_graph_accessibility(key, action); };
    graph_accessibility_.bind(hwnd_, std::move(callbacks));
}

void Win32App::notify_inline_select_expanded(
    uint64_t document, const std::string& node_id, int input_id, bool expanded
) {
    if (!::UiaClientsAreListening()) return;
    graph_accessibility_.expand_collapse_changed({InputField, node_id, input_id, document}, expanded);
    graph_accessibility_.structure_changed();
}

std::optional<Element> Win32App::describe_graph_accessibility(
    const Key& key, preview::PaneRect* projected, float* projected_control_border_px, bool viewer_layout_coordinates
) {
    const auto& store = controller_.store();
    if (key.kind != 0u && key.document != store.document_id()) return std::nullopt;
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return std::nullopt;
    const auto viewport = canvas_screen_viewport();
    const auto canvas = canvas_bounds();
    const bool modal = maximized_preview_.has_value();
    const bool edit = store.envelope().can_edit_and_save() && !is_any_modal_open() && !modal;
    Element item{};
    item.focused = ::GetFocus() == hwnd_
        && (graph_accessibility_focus_ ? *graph_accessibility_focus_ == key : key.kind == 0u);
    auto bounds = [&](const preview::PaneRect& shape, const preview::PaneRect& clip, float border_px = 0.0f) {
        if (projected) *projected = shape;
        if (projected_control_border_px) *projected_control_border_px = border_px;
        const auto clipped = intersect(shape, clip);
        item.bounds = native_rect(modal && !viewer_layout_coordinates ? maximized_viewer_presented_rect(clipped) : clipped);
        item.offscreen = ::IsRectEmpty(&item.bounds) || !::IsWindowVisible(hwnd_);
    };

    if (key.kind == 0u) {
        if (startup_splash_active_) {
            item.type = UIA_PaneControlTypeId;
            item.name = L"chaiNNer";
            item.automation_id = L"StartupSplash";
            item.status = accessible_text(current_splash_status_text());
            item.focusable = true;
            const preview::PaneRect full{0.0f, 0.0f, static_cast<float>(client_w_), static_cast<float>(client_h_)};
            bounds(full, full);
            return item;
        }
        item.type = UIA_PaneControlTypeId;
        item.name = modal ? L"Image viewer" : L"Chain editor";
        item.automation_id = L"ChainEditor";
        item.focusable = true;
        if (!modal) {
            item.patterns = accessibility::Selection;
            item.multi_select = true;
        }
        const auto extent = modal ? preview_modal_.outer_rect : canvas;
        bounds(extent, extent);
        return item;
    }
    if (startup_splash_active_) return std::nullopt;
    if (key.kind == ToastStatus || key.kind == ToastClose) {
        const auto* toast = find_editor_toast(static_cast<uint32_t>(key.part));
        if (!toast || !toast->has_accessible_close()) return std::nullopt;
        if (toast->kind == EditorToastKind::ExecutionRunning) item.automation_id = L"RunningGraphWarning";
        else if (toast->kind == EditorToastKind::ExecutionPaused) item.automation_id = L"PausedGraphWarning";
        else if (toast->kind == EditorToastKind::Warning) item.automation_id = L"BackendWarningToast";
        else item.automation_id = toast->title.empty() ? L"DropErrorToast" : L"EditorErrorToast";
        const preview::PaneRect full{0.0f, 0.0f, static_cast<float>(client_w_), static_cast<float>(client_h_)};
        if (key.kind == ToastStatus) {
            item.type = UIA_StatusBarControlTypeId;
            if (!toast->title.empty()) item.name = accessible_text(toast->title) + L"\n";
            item.name += accessible_text(toast->message);
            item.polite_live = true;
            bounds(toast->bounds, full);
        } else {
            item.type = UIA_ButtonControlTypeId;
            item.name = accessible_text(translate("common.close", "Close"));
            item.automation_id += L".Close";
            item.parent = {ToastStatus, {}, key.part, key.document};
            item.patterns = accessibility::Invoke;
            item.enabled = !toast->closing_at;
            item.focusable = item.enabled;
            bounds(toast->close, full);
        }
        return item;
    }
    if (key.kind == FrameControl) {
        if (modal && key.id != maximized_preview_->node_id) return std::nullopt;
        const auto index = store.find_node_index(key.id);
        if (!index) return std::nullopt;
        const auto target = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index);
        if (!target) return std::nullopt;
        const auto control = static_cast<FrameSeekControl>(key.part);
        auto details = frame_control_details(*this, frame_seek_layout(key.id), *target, control, modal);
        if (!details.shape.valid()) return std::nullopt;
        const auto& exec = cached_exec_snap_;
        const bool read = should_read_video_source(*target, exec.lifecycle) && can_read_video_source(*index);
        if ((control == FrameSeekControl::Read && !read) || (control == FrameSeekControl::Run && read)) return std::nullopt;
        const bool can_seek = target->can_seek() && store.envelope().can_edit_and_save() && !is_any_modal_open();
        const bool ready = exec.lifecycle == BackendLifecycle::Ready && (exec.exec_status == ExecutionStatus::Ready
            || (exec.exec_status == ExecutionStatus::Running && exec.frame_preview));
        if (!modal) item.parent = {GraphNode, key.id, 0, key.document};
        item.name = std::move(details.name);
        item.help = std::move(details.help);
        item.automation_id = L"FrameControl." + std::to_wstring(key.part);
        if (control == FrameSeekControl::Slider || control == FrameSeekControl::Number) {
            item.type = control == FrameSeekControl::Slider ? UIA_SliderControlTypeId : UIA_SpinnerControlTypeId;
            item.read_only = !can_seek;
            if (target->video) {
                item.patterns = accessibility::RangeValue;
                item.maximum = static_cast<double>(target->video->frame_count - 1);
                const auto frame = chrome_.seek_draft && chrome_.seek_draft->node == key.id ? chrome_.seek_draft->frame
                    : target->frame;
                item.number = static_cast<double>(frame);
                item.large_step = static_cast<double>(modal
                    ? int64_t{10} : std::max(int64_t{1}, round_seek_frame(target->video->fps)));
                item.status = accessible_text(format_seek_timecode(frame, target->video->fps));
            }
            item.enabled = can_seek && (control == FrameSeekControl::Number || item.maximum > 0.0);
            if (can_seek && control == FrameSeekControl::Number) item.patterns |= accessibility::Invoke;
        } else {
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke;
            item.enabled = can_seek;
            if (control == FrameSeekControl::Read) item.enabled = !is_any_modal_open()
                && (ready || exec.exec_status == ExecutionStatus::Ready);
            if (control == FrameSeekControl::Run) item.enabled &= ready && target->can_run()
                && (!pending_run_.active || (pending_run_.scoped && pending_run_.scoped->frame_preview()));
        }
        item.focusable = item.enabled;
        bounds(details.shape, frame_seek_bounds());
        return item;
    }
    if (key.kind == ViewerButton || (modal && (key.kind == CompareSplit || key.kind == CompareButton))) {
        if (!modal || !preview_modal_.visible || key.detail != -1) return std::nullopt;
        const auto button = static_cast<PreviewDockButton>(key.part);
        if (key.kind == CompareSplit) {
            const auto* node = store.find_node(key.id);
            if (!node || inline_cards_.empty() || inline_cards_.front().node_id != key.id
                || !inline_cards_.front().comparison_split.hit.valid()) return std::nullopt;
            item.type = UIA_SliderControlTypeId;
            item.name = accessible_text(translate("outputs.largeImage.split", "Split between A and B"));
            item.automation_id = L"ImageComparisonSplit";
            item.patterns = accessibility::RangeValue;
            item.read_only = !store.envelope().can_edit_and_save();
            item.number = std::round(100.0 * comparison_split_value(*node));
            item.maximum = 100.0;
            item.value = std::to_wstring(static_cast<int>(item.number)) + L" percent";
            item.focusable = !item.read_only;
            bounds(inline_cards_.front().comparison_split.hit, preview_modal_.image_rect);
            return item;
        }
        if (key.kind == CompareButton) {
            if (button == PreviewDockButton::Backdrop || inline_cards_.empty()
                || inline_cards_.front().node_id != key.id) return std::nullopt;
            const auto& card = inline_cards_.front();
            preview::PaneRect shape;
            if (!comparison_bounds(*this, item, button, card.controls, {}, card.label_a, card.label_b, {}, shape)) {
                return std::nullopt;
            }
            item.enabled = !is_any_modal_open() && store.envelope().can_edit_and_save();
            item.focusable = item.enabled;
            if (button == PreviewDockButton::Swap) {
                item.help = accessible_text(visible_viewer_control_hint_label(button));
            }
            bounds(shape, preview_modal_.header_rect);
            return item;
        }
        const auto it = std::find_if(preview_modal_.buttons.begin(), preview_modal_.buttons.end(),
            [button](const auto& entry) { return entry.action == button && entry.rect.valid(); });
        if (it == preview_modal_.buttons.end()) return std::nullopt;
        item.type = UIA_ButtonControlTypeId;
        item.patterns = accessibility::Invoke;
        item.enabled = it->enabled && !is_any_modal_open();
        item.focusable = item.enabled;
        const auto label = button == PreviewDockButton::Actual
            ? std::string_view(modal_preview_size_caption_) : viewer_control_hint_label(button);
        if (label.empty()) return std::nullopt;
        item.name = accessible_text(label);
        item.help = accessible_text(visible_viewer_control_hint_label(button));
        if (button == PreviewDockButton::Fullscreen) item.accelerator = L"F";
        if (button == PreviewDockButton::Hide) item.accelerator = L"Esc";
        item.automation_id = L"Viewer." + std::to_wstring(key.part);
        bounds(it->rect, preview_modal_.header_rect);
        return item;
    }
    if (modal && (key.kind == InputField || key.kind == InputChoice)) {
        if (key.id != maximized_preview_->node_id) return std::nullopt;
        const auto* row = maximized_frame_seek_.find_companion(key.part);
        const auto index = store.find_node_index(key.id);
        if (!row || !index) return std::nullopt;
        const auto& node = store.nodes()[*index];
        const auto* schema = editor_catalog().find(node.schema_id);
        const auto* input = schema ? schema->find_input(key.part) : nullptr;
        if (!input) return std::nullopt;
        const auto* value = row->connected ? nullptr : resolve_effective_input_value(*schema, node.input_data, input->id);
        const bool tabs = inline_choice_layout(*input) == InlineChoiceLayout::Tabs;
        item.name = accessible_text(input->label);
        item.help = accessible_text(input->description);
        item.automation_id = L"Input." + std::to_wstring(key.part);
        item.enabled = !row->connected && !row->inactive && !node.is_locked
            && store.envelope().can_edit_and_save() && !is_any_modal_open();
        item.read_only = !item.enabled;
        item.focusable = item.enabled;
        if (key.kind == InputChoice) {
            if (!tabs || !row->layout.field.valid() || key.detail < 0
                || static_cast<size_t>(key.detail) >= input->options.size()) return std::nullopt;
            const auto option = static_cast<size_t>(key.detail);
            item.name = accessible_text(input->options[option].label);
            item.automation_id += L".Option." + std::to_wstring(key.detail);
            item.parent = {InputField, key.id, key.part, key.document};
            item.type = UIA_TabItemControlTypeId;
            item.patterns = accessibility::Invoke | accessibility::SelectionItem;
            item.selected = value && *value == input->options[option].value;
            bounds(inline_choice_bounds(*input, row->layout.field, option), frame_seek_bounds());
            return item;
        }
        if (row->connected) item.status = row->inactive ? L"Connected inactive input" : L"Connected input";
        if (!row->layout.field.valid()) {
            item.type = UIA_TextControlTypeId;
            item.focusable = false;
            bounds(row->layout.label.valid() ? row->layout.label : row->layout.row, frame_seek_bounds());
            return item;
        }
        if (tabs) {
            item.type = UIA_TabControlTypeId;
            item.patterns = accessibility::Selection;
            item.focusable = false;
        } else {
            const bool number = input->kind == "number";
            item.type = number ? UIA_SpinnerControlTypeId : UIA_ComboBoxControlTypeId;
            item.patterns = accessibility::Value | (item.enabled ? accessibility::Invoke : 0u);
            if (is_simple_select(*input)) {
                item.patterns |= accessibility::ExpandCollapse;
                item.expanded = inline_select_is_open(key.document, key.id, key.part);
                item.enabled |= item.expanded;
            }
            item.value = accessible_input_value(*input, value);
            std::optional<double> connected_value;
            if (row->connected && number) {
                auto types = ConnectionTypes(store, editor_catalog());
                const auto assigned = types.assigned_input(*index, input->id);
                if (const auto* numeric = std::get_if<double>(&assigned.literal)) {
                    connected_value = *numeric;
                    item.value = accessible_text(format_number_for_input(*input, *numeric));
                }
            }
            if (number && input->min_value && input->max_value) {
                item.patterns |= accessibility::RangeValue;
                item.minimum = *input->min_value;
                item.maximum = *input->max_value;
                item.number = connected_value.value_or(value ? value->as_number(item.minimum) : item.minimum);
                item.small_step = input->controls_step;
                item.large_step = input->controls_step * 10.0;
            }
            if (number && item.enabled) {
                if (const auto* draft = chrome_.find_number_draft({key.document, key.id, key.part});
                    draft && draft->matches_effective(value)) {
                    item.value = accessible_text(draft->text);
                    item.status = L"Invalid number";
                }
            }
        }
        bounds(row->layout.field, frame_seek_bounds(), row->layout.control_border_px);
        return item;
    }
    if (modal) return std::nullopt;

    if (key.kind == GraphMinimap) {
        if (!chrome_.show_minimap) return std::nullopt;
        const auto shape = project_canvas_minimap_bounds(canvas_overlay_bounds(canvas), shell_scale());
        if (!shape.valid()) return std::nullopt;
        item.type = UIA_ImageControlTypeId;
        item.name = L"Minimap";
        item.automation_id = L"CanvasMinimap";
        item.help = L"Drag to pan the chain. Scroll to zoom around the center.";
        bounds(shape, canvas);
        return item;
    }
    if (key.kind == GraphControl) {
        const auto action = static_cast<CanvasControlAction>(key.part);
        const auto rect = project_canvas_control(canvas_overlay_bounds(canvas), shell_scale(), action);
        if (!rect.valid()) return std::nullopt;
        item.type = UIA_ButtonControlTypeId;
        item.patterns = accessibility::Invoke;
        item.enabled = !is_any_modal_open();
        switch (action) {
            case CanvasControlAction::ZoomIn:
                item.name = L"Zoom in";
                item.enabled &= controller_.viewport().zoom < Viewport::kMaxZoom;
                break;
            case CanvasControlAction::ZoomOut:
                item.name = L"Zoom out";
                item.enabled &= controller_.viewport().zoom > Viewport::kMinZoom;
                break;
            case CanvasControlAction::Fit: item.name = L"Fit view"; break;
            case CanvasControlAction::ToggleInteraction:
                item.name = chrome_.canvas_interaction_locked ? L"Unlock graph interaction" : L"Lock graph interaction";
                item.patterns |= accessibility::Toggle;
                item.toggled = chrome_.canvas_interaction_locked;
                break;
            case CanvasControlAction::Export:
                item.name = L"Export viewport as PNG file";
                item.help = L"Hold Control and click to export to the clipboard, or press Control Shift P.";
                item.accelerator = L"Ctrl+P";
                item.enabled &= !store.nodes().empty() && !pending_viewport_export_.active
                    && render_lifecycle_ == RenderLifecycle::Ready;
                break;
            default: return std::nullopt;
        }
        item.automation_id = L"CanvasControl." + std::to_wstring(key.part);
        item.focusable = item.enabled;
        bounds(rect, canvas);
        return item;
    }

    const auto& geometry = synced_scene_geometry();
    if (key.kind == GraphEdge || key.kind == EdgeRemove) {
        if (key.kind == EdgeRemove && (chrome_.alt_held || chrome_.canvas_interaction_locked
            || chrome_.connection_draft.active || !chrome_.colliding_edge_id.empty()
            || !store.envelope().can_edit_and_save())) return std::nullopt;
        for (const auto& path : geometry.edges()) {
            const auto& edge = store.edges()[path.edge_index];
            if (edge.id != key.id) continue;
            const auto& source = store.nodes()[path.src_node_index];
            const auto& target = store.nodes()[path.dst_node_index];
            if (key.kind == EdgeRemove) {
                item.parent = {GraphEdge, key.id, 0, key.document};
                item.type = UIA_ButtonControlTypeId;
                item.name = accessible_text(translate("edge.removeEdge", "Remove edge button"));
                item.automation_id = L"EdgeRemove." + accessible_text(edge.id);
                item.patterns = accessibility::Invoke;
                item.enabled = edit && !source.is_locked && !target.is_locked;
                item.focusable = item.enabled;
                bounds(project_edge_unlink_button(path.center_x, path.center_y, viewport), canvas);
                return item;
            }
            const bool src_bp = is_breakpoint_node(source);
            const bool dst_bp = is_breakpoint_node(target);
            const auto* from = src_bp ? nullptr : editor_catalog().find(source.schema_id);
            const auto* to = dst_bp ? nullptr : editor_catalog().find(target.schema_id);
            const auto* output = from ? from->find_output(edge.source_output_id) : nullptr;
            const auto* input = to ? to->find_input(edge.target_input_id) : nullptr;
            const std::wstring src_name = src_bp ? L"Breakpoint" : accessible_text(node_header_name(source, from));
            const std::wstring dst_name = dst_bp ? L"Breakpoint" : accessible_text(node_header_name(target, to));
            item.type = UIA_GroupControlTypeId;
            item.name = L"Connection from " + src_name
                + (output ? L" " + accessible_text(output->label) : L"")
                + L" to " + dst_name + (input ? L" " + accessible_text(input->label) : L"");
            item.help = L"Press Enter or Space to select the connection. Press Shift+F10 for its menu.";
            item.automation_id = L"Edge." + accessible_text(edge.id);
            if (!chrome_.canvas_interaction_locked)
                item.patterns = accessibility::SelectionItem | accessibility::Invoke;
            item.focusable = true;
            item.selected = chrome_.is_edge_selected(edge.id);
            bounds(project_edge(path, viewport), canvas);
            return item;
        }
        return std::nullopt;
    }

    const auto index = store.find_node_index(key.id);
    if (!index || *index >= geometry.nodes().size()) return std::nullopt;
    const auto& node = store.nodes()[*index];
    const auto& layout = geometry.nodes()[*index];
    const bool breakpoint = is_breakpoint_node(node);
    const bool note = is_note_schema(node.schema_id);
    const auto* schema = breakpoint ? nullptr : editor_catalog().find(node.schema_id);
    const auto node_name = breakpoint ? std::wstring(L"Breakpoint") : accessible_text(node_header_name(node, schema));
    const Key parent{GraphNode, node.id, 0, store.document_id()};
    item.parent = parent;
    const bool editable = edit && !node.is_locked && !breakpoint;
    const float zoom = static_cast<float>(viewport.zoom);
    if (key.kind == GraphNode) {
        item.parent = {};
        item.type = UIA_GroupControlTypeId;
        item.name = node_name;
        item.help = breakpoint ? L"Press Enter or Space to select the breakpoint."
                               : L"Press Enter or Space to select the node.";
        item.automation_id = L"Node." + accessible_text(node.id);
        if (!breakpoint) {
            if (node.is_locked) item.status = L"Locked";
            if (node.is_disabled) item.status += item.status.empty() ? L"Disabled" : L", disabled";
            const auto& failures = chrome_.preview_failures();
            if (const auto failure = failures.find(node.id); failure != failures.end()) {
                if (!item.status.empty()) item.status += L", ";
                item.status += L"Preview failed";
                item.help = accessible_text(failure->second);
            }
        }
        if (!chrome_.canvas_interaction_locked)
            item.patterns = accessibility::SelectionItem | accessibility::Invoke;
        if (edit && !breakpoint && !note) item.patterns |= accessibility::ExpandCollapse;
        item.expanded = !breakpoint && !node.is_collapsed;
        item.focusable = true;
        item.selected = node.selected;
        bounds(project_box(layout.box, viewport), canvas);
        return item;
    }
    if (breakpoint) return std::nullopt;
    if (note) {
        const auto note_layout = project_note_layout(layout, viewport);
        if (key.kind == NoteMode) {
            const bool markdown = key.part == static_cast<int>(NoteEditorMode::Markdown);
            if (!markdown && key.part != static_cast<int>(NoteEditorMode::Text)) return std::nullopt;
            item.type = UIA_ButtonControlTypeId;
            item.name = accessible_text(markdown ? translate("note.viewMarkdown", "View Markdown")
                                                : translate("note.editContent", "Edit Content"));
            // NoteNode.tsx's tooltips
            item.help = accessible_text(note_mode_button_tip(static_cast<NoteEditorMode>(key.part), translator()));
            item.automation_id = markdown ? L"NoteMarkdownMode" : L"NoteTextMode";
            item.enabled = editable;
            item.focusable = editable;
            if (editable) item.patterns = accessibility::Invoke;
            bounds(markdown ? note_layout.markdown_button : note_layout.edit_button, canvas);
            return item;
        }
        if (key.kind == InputField && key.part == 0 && resolve_note_mode(node) == NoteEditorMode::Text) {
            if (!schema || !schema->find_input(0)) return std::nullopt;
            item.type = UIA_EditControlTypeId;
            item.name = accessible_text(translate("node.note.placeholder", "Note Text"));
            item.automation_id = L"NoteText";
            item.enabled = editable;
            item.focusable = editable;
            item.read_only = !editable;
            if (editable) item.patterns = accessibility::Invoke;
            bounds(note_layout.body, canvas);
            return item;
        }
        if (key.kind != NoteLink || key.part < 0) return std::nullopt;
        const auto link = note_link_info(layout, node, editor_catalog(), font_atlas_, static_cast<size_t>(key.part));
        if (!link) return std::nullopt;
        const auto scroll = compute_note_scrollbar_layout(
            layout, node, viewport, editor_catalog(), font_atlas_, note_scroll_offset(chrome_, node.id), false);
        const auto& css = link->bounds_css;
        const float y = note_layout.content.y0 - scroll.clamped_scroll_css * zoom;
        item.type = UIA_HyperlinkControlTypeId;
        item.name = accessible_text(link->target.label);
        item.automation_id = L"NoteLink." + std::to_wstring(key.part);
        item.patterns = accessibility::Invoke;
        item.focusable = true;
        bounds({note_layout.content.x0 + css.x0 * zoom, y + css.y0 * zoom,
                note_layout.content.x0 + css.x1 * zoom, y + css.y1 * zoom},
            intersect(note_markdown_scrollport(note_layout, scroll), canvas));
        return item;
    }
    if (key.kind == NodeProgress) {
        const auto row = project_node_progress_row(layout, viewport);
        const auto progress = cached_exec_snap_.node_progress.find(node.id);
        if (!row.valid() || progress == cached_exec_snap_.node_progress.end() || !progress->second.has_progress)
            return std::nullopt;
        const auto text = node_progress_text(progress->second, cached_exec_snap_, chrome_, std::chrono::steady_clock::now());
        item.type = UIA_ProgressBarControlTypeId;
        item.name = node_name;
        item.automation_id = L"NodeProgress";
        item.patterns = accessibility::RangeValue;
        item.number = progress->second.progress * 100.0;
        item.maximum = 100.0;
        item.small_step = item.large_step = std::numeric_limits<double>::quiet_NaN();
        item.status = accessible_text(text.value);
        if (!text.status.empty()) item.status += L" " + accessible_text(text.status);
        bounds(row, canvas);
        return item;
    }
    if (key.kind == FooterMode || key.kind == FooterModeChoice) {
        const auto location = node_footer_input_.locate(*this, *index);
        if (!location || !location->layout.mode.valid()) return std::nullopt;
        const bool menu_owner = node_footer_input_.focus_ && node_footer_input_.focus_->node == key.id;
        const auto menu = menu_owner ? node_footer_input_.menu(*this) : std::nullopt;
        item.type = key.kind == FooterMode ? UIA_ComboBoxControlTypeId : UIA_MenuItemControlTypeId;
        item.enabled = edit;
        item.focusable = item.enabled;
        if (key.kind == FooterMode) {
            item.name = L"Node mode";
            item.automation_id = L"NodeMode";
            item.value = mode_name(location->card->mode.mode);
            item.status = item.value;
            item.help = accessible_text(node_footer_mode_tip(location->card->mode, translator()));
            item.patterns = accessibility::Invoke | accessibility::ExpandCollapse | accessibility::Value;
            if (menu) item.patterns |= accessibility::Selection;
            item.expanded = menu.has_value();
            item.focused |= menu_owner && !menu && ::GetFocus() == hwnd_;
            bounds(location->layout.mode, canvas);
            return item;
        }
        if (!menu || key.part < 0 || static_cast<size_t>(key.part) >= menu->rows.size()) return std::nullopt;
        const auto row = static_cast<size_t>(key.part);
        if (!menu->rows[row].valid()) return std::nullopt;
        const auto choice = static_cast<NodeMode>(key.part);
        item.parent = {FooterMode, key.id, 0, key.document};
        item.name = mode_name(choice);
        item.automation_id = L"NodeMode." + std::to_wstring(key.part);
        item.patterns = accessibility::Invoke | accessibility::SelectionItem;
        item.selected = choice == menu->current;
        item.enabled &= !item.selected;
        item.focusable = item.enabled;
        item.focused = menu->highlighted == choice && ::GetFocus() == hwnd_;
        bounds(menu->rows[row], menu->bounds);
        return item;
    }
    if (key.kind == CollapseNode || key.kind == RenameNode) {
        const bool collapse = key.kind == CollapseNode;
        preview::PaneRect rect;
        if (collapse) {
            rect = project_node_header_layout(layout, viewport, 0.0f).chevron;
        } else {
            if (is_note_schema(node.schema_id) || chrome_.renaming_header_id() == node.id) return std::nullopt;
            const float title_width = measure_node_header_text_width(
                node_header_label(node, schema), kNodeTitleTextSize * zoom, font_atlas_);
            const float key_width = measure_node_header_text_width(
                geometry.card_state(*index).key_info, kNodeKeyInfoTextSize * zoom, font_atlas_, TextWeight::Medium);
            rect = project_node_header_layout(layout, viewport, title_width, false, key_width).caption_bounds();
        }
        if (!rect.valid()) return std::nullopt;
        item.type = UIA_ButtonControlTypeId;
        item.name = (collapse ? (node.is_collapsed ? L"Expand " : L"Collapse ") : L"Rename ") + node_name;
        item.automation_id = collapse ? L"CollapseNode" : L"RenameNode";
        item.patterns = accessibility::Invoke;
        if (collapse && edit) item.patterns |= accessibility::ExpandCollapse;
        item.expanded = !node.is_collapsed;
        item.enabled = edit;
        item.focusable = edit;
        bounds(rect, canvas);
        return item;
    }
    if (key.kind == MaximizeImage || key.kind == CompareSplit || key.kind == CompareButton) {
        if (layout.is_collapsed) return std::nullopt;
        const bool inline_backdrop = key.kind == CompareButton
            && static_cast<PreviewDockButton>(key.part) == PreviewDockButton::Backdrop;
        if (key.kind != MaximizeImage && !inline_backdrop && !layout.has_image_comparison) return std::nullopt;
        const auto* rendered_card = find_inline_card(*index);
        const auto projected_card = graph_inline_preview_card(*index, geometry, viewport);
        const auto* card = projected_card ? &*projected_card : rendered_card;
        if (!card || card->layout.layout_output_id != key.detail) return std::nullopt;
        if (key.kind == CompareButton) {
            if (inline_backdrop && !card->secondary && !card->picture.valid()) return std::nullopt;
            const auto button = static_cast<PreviewDockButton>(key.part);
            preview::PaneRect shape;
            const auto backdrop = projected_card
                ? (card->secondary ? card->controls.backdrop : card->layout.backdrop_button)
                : inline_preview_backdrop_rect_for_card(*card);
            if (!comparison_bounds(*this, item, button, card->controls, backdrop, card->label_a, card->label_b,
                    button == PreviewDockButton::Backdrop ? preview_backdrop_label() : std::string_view{}, shape)) {
                return std::nullopt;
            }
            item.automation_id += L"." + std::to_wstring(key.detail);
            item.enabled = !is_any_modal_open() && (edit || button == PreviewDockButton::Backdrop);
            item.focusable = item.enabled;
            const bool drawable = !projected_card || card->secondary || card->slot_a != 0u;
            bounds(shape, drawable ? canvas : preview::PaneRect{});
            return item;
        }
        if (key.kind == MaximizeImage && !projected_card && (!card->picture.valid() || !inline_preview_has_image(*card))) {
            return std::nullopt;
        }
        item.type = key.kind == MaximizeImage ? UIA_ButtonControlTypeId : UIA_SliderControlTypeId;
        item.name = key.kind == MaximizeImage
            ? accessible_text(translate("outputs.largeImage.maximize", "Maximize"))
            : accessible_text(translate("outputs.largeImage.split", "Split between A and B"));
        item.automation_id = key.kind == MaximizeImage ? L"MaximizeImage" : L"ImageComparisonSplit";
        item.automation_id += L"." + std::to_wstring(key.detail);
        item.patterns = key.kind == MaximizeImage ? accessibility::Invoke : accessibility::RangeValue;
        item.focusable = key.kind == MaximizeImage || edit;
        item.read_only = !edit;
        if (key.kind == CompareSplit) item.number = std::round(100.0 * comparison_split_value(node));
        item.maximum = 100.0;
        const bool maximize = key.kind == MaximizeImage;
        const auto rect = maximize ? card->maximize_button() : card->comparison_split.hit;
        if (!rect.valid()) return std::nullopt;
        // The full projection drives reveal. Image controls expose visible bounds after decoding.
        const bool drawable = !projected_card || (card->slot_a != 0u && (maximize || card->slot_b != 0u));
        bounds(rect, drawable ? canvas : preview::PaneRect{});
        return item;
    }
    if (key.kind == OptionalInput) {
        for (uint32_t i = 0; i < layout.optional_button_count; ++i) {
            const auto& button = geometry.optional_input_buttons()[layout.optional_button_begin + i];
            if (button.group_id != key.part) continue;
            item.type = UIA_ButtonControlTypeId;
            item.name = accessible_text(translate("inputs.addInput", "Add Input"));
            item.automation_id = L"OptionalInput." + std::to_wstring(key.part);
            item.patterns = accessibility::Invoke;
            item.focusable = true;
            bounds(project_optional_input_button(layout, button, viewport), canvas);
            return item;
        }
        return std::nullopt;
    }
    if (!schema) return std::nullopt;
    if (key.kind == InputGroup) {
        for (uint32_t i = 0; i < layout.input_group_button_count; ++i) {
            const auto& button = geometry.input_group_buttons()[layout.input_group_button_begin + i];
            const auto& group = schema->input_group_controls[button.schema_index];
            if (group.group_id != key.part) continue;
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke;
            if (group.kind == InputGroupControlKind::Linked) {
                const auto* link = geometry.linked_input_state(node.id, group.group_id);
                item.toggled = link && link->linked;
                item.name = item.toggled ? L"Unlink inputs" : L"Link inputs";
                item.patterns |= accessibility::Toggle;
            } else {
                // SeedGroup.tsx: its aria-label, and its tooltip as the help text
                item.name = accessible_text(translate("groups.seed.randomSeedAria", "Random Seed"));
                item.help = accessible_text(input_group_button_tip(*schema, group, false, translator()));
            }
            item.enabled = editable && !button.all_connected;
            item.focusable = item.enabled;
            item.automation_id = L"InputGroup." + std::to_wstring(key.part);
            bounds(project_input_group_button(layout, button, viewport), canvas);
            return item;
        }
        return std::nullopt;
    }
    if (key.kind == OutputLabel || key.kind == OutputEye) {
        const auto* output = schema->find_output(key.part);
        if (!output) return std::nullopt;
        for (uint32_t i = 0; i < layout.output_count; ++i) {
            const auto& port = geometry.output_ports()[layout.output_begin + i];
            if (port.port_id != key.part || !port.row.valid()) continue;
            const auto row = project_node_input_layout(layout, port, viewport);
            const auto& outs = geometry.card_state(*index).output_sockets;
            const auto* data = port.schema_port_index < outs.size() ? &outs[port.schema_port_index] : nullptr;
            if (key.kind == OutputEye) {
                if (!data || !data->image_eye) return std::nullopt;
                item.type = UIA_ButtonControlTypeId;
                item.name = L"View Image";
                item.help = accessible_text(output->label);
                item.automation_id = L"ViewImage." + std::to_wstring(key.part);
                item.patterns = accessibility::Invoke;
                item.enabled = !chrome_.canvas_interaction_locked
                    && data->eye_enabled(edit && image_viewer_available(editor_catalog()));
                item.focusable = item.enabled;
                bounds(project_output_eye(layout, port, viewport), canvas);
                return item;
            }
            item.type = UIA_TextControlTypeId;
            item.name = accessible_text(output->label);
            item.status = port.is_connected ? L"Connected output" : L"Output";
            item.automation_id = L"Output." + std::to_wstring(key.part);
            const auto append = [&](std::string_view text) {
                if (text.empty()) return;
                if (!item.name.empty()) item.name += L". ";
                item.name += accessible_text(text);
            };
            if (output->kind == "tagged") {
                const auto* facts = store.runtime_output_types(node.id);
                const auto* fact = facts ? facts->find_port(port.port_id) : nullptr;
                if (output_activity().loading(node.id)) append("Loading...");
                else if (fact && fact->tags) {
                    for (const auto& tag : *fact->tags) append(tag);
                } else {
                    append(chrome_.model_data_unavailable);
                }
                bounds(row.row, canvas);
            } else if (output->kind == "large-image" && row.field.valid()) {
                const auto visual = std::ranges::find_if(chrome_.inline_previews, [&](const InlinePreviewVisual& preview) {
                    return preview.node_index == *index && preview.layout_output_id == port.port_id;
                });
                if (visual != chrome_.inline_previews.end() && !visual->draws.empty()) {
                    if (visual->stale) append(chrome_.image_outdated);
                } else if (visual != chrome_.inline_previews.end() && !visual->error.empty()) {
                    append(chrome_.image_unavailable);
                    item.help = accessible_text(visual->error);
                } else if ((visual != chrome_.inline_previews.end() && visual->loading)
                    || output_activity().loading(node.id)) {
                    append("Loading...");
                } else {
                    append(chrome_.image_unavailable);
                }
                bounds(row.row, canvas);
            } else {
                if (data) {
                    for (const auto& tag : data->tags) append(tag.text);
                }
                bounds(row.label.valid() ? row.label : row.row, canvas);
            }
            return item;
        }
        return std::nullopt;
    }
    if (key.kind != InputField && key.kind != InputChoice) return std::nullopt;
    const auto* input = schema->find_input(key.part);
    if (!input) return std::nullopt;
    for (uint32_t i = 0; i < layout.input_count; ++i) {
        const auto& port = geometry.input_ports()[layout.input_begin + i];
        if (port.port_id != key.part || !port.row.valid()) continue;
        const auto row = project_node_input_layout(layout, port, viewport);
        item.name = accessible_text(input->kind == "generic" ? generic_input_label(*schema, node, *input)
                                                             : std::string_view(input->label));
        item.help = accessible_text(input->description);
        item.automation_id = L"Input." + std::to_wstring(key.part);
        const auto* value = resolve_effective_input_value(*schema, node.input_data, input->id);
        if (port.field_presentation != InputFieldPresentation::Regular)
            value = grouped_dropdown_value(*input, value);
        const auto choices = inline_choice_layout(*input);
        if (key.kind == InputChoice) {
            if (port.is_connected || !row.field.valid() || choices == InlineChoiceLayout::None
                || key.detail < 0 || static_cast<size_t>(key.detail) >= input->options.size())
                return std::nullopt;
            const size_t option_index = static_cast<size_t>(key.detail);
            const auto& option = input->options[option_index];
            const auto choice_state = InlineNodeEditor::choice_state(*this, {key.document, node.id, key.part});
            item.parent = {InputField, node.id, key.part, key.document};
            item.type = choices == InlineChoiceLayout::Tabs ? UIA_TabItemControlTypeId : UIA_RadioButtonControlTypeId;
            item.name = accessible_text(option.label);
            item.automation_id += L".Option." + std::to_wstring(key.detail);
            item.enabled = editable && choice_state
                && (option_index >= choice_state->option_active.size() || choice_state->option_active[option_index]);
            item.focusable = item.enabled;
            item.patterns = accessibility::Invoke | accessibility::SelectionItem;
            item.selected = value && *value == option.value;
            bounds(inline_choice_bounds(*input, row.field, option_index), canvas);
            return item;
        }
        const auto kind = classify_input_kind(input->kind);
        const bool path_field = kind == InputEditorKind::File || kind == InputEditorKind::Directory;
        if (port.is_connected && kind == InputEditorKind::Number && row.field.valid()) {
            item.type = UIA_SpinnerControlTypeId;
            if (const auto number = geometry.card_state(*index).connected_number(port.schema_port_index)) {
                item.value = accessible_text(format_number_for_input(*input, *number));
            }
            item.status = L"Connected input";
            item.enabled = false;
            item.focused = false;
            item.read_only = true;
            item.patterns = accessibility::Value;
            bounds(row.field, canvas);
            return item;
        }
        if (port.is_connected && kind == InputEditorKind::Text && row.field.valid()) {
            auto types = ConnectionTypes(store, editor_catalog());
            std::string number_text;
            item.type = UIA_EditControlTypeId;
            item.value = accessible_text(types.connected_text(*index, input->id, number_text));
            item.status = L"Connected input";
            item.enabled = false;
            item.read_only = true;
            item.patterns = accessibility::Value;
            bounds(row.field, canvas);
            return item;
        }
        if ((port.is_connected && !path_field) || !row.field.valid() || !is_inline_input(*input)) {
            item.type = UIA_TextControlTypeId;
            item.status = port.is_connected ? L"Connected input" : L"Input";
            bounds(row.label.valid() ? row.label : row.row, canvas);
            return item;
        }
        const bool field_editable = editable && !port.is_connected;
        const auto* draft = field_editable && (kind == InputEditorKind::Number || kind == InputEditorKind::Slider)
            ? chrome_.find_number_draft({key.document, key.id, key.part}) : nullptr;
        if (draft && !draft->matches_effective(value)) draft = nullptr;
        if (!path_field) {
            item.value = accessible_input_value(*input, value);
            if (draft) {
                item.value = accessible_text(draft->text);
                if (!draft->normalized_on_blur) item.status = L"Invalid number";
            }
        }
        item.read_only = !field_editable;
        item.focusable = field_editable;
        item.patterns = accessibility::Value;
        if (!item.focused && inline_node_editor_.last_field_
            && inline_node_editor_.button_focused_ && ::GetFocus() == hwnd_) {
            const auto& focus = *inline_node_editor_.last_field_;
            item.focused = focus.document == key.document && focus.node == key.id && focus.input == key.part;
        }
        switch (kind) {
            case InputEditorKind::File:
            case InputEditorKind::Directory: {
                const auto display = resolve_path_field_display(
                    *schema, node, *input, port.schema_port_index, port.is_connected, geometry.card_state(*index));
                item.type = UIA_EditControlTypeId;
                item.name = accessible_text(kind == InputEditorKind::Directory
                    ? chrome_.directory_input_placeholder : chrome_.file_input_placeholder);
                item.value = accessible_text(display.display_text);
                item.status = port.is_connected ? L"Connected input" : accessible_text(display.full_path);
                item.enabled = field_editable;
                item.read_only = field_editable;
                item.focused = item.focused && field_editable;
                break;
            }
            case InputEditorKind::Text:
                item.type = UIA_EditControlTypeId;
                if (value && value->is_string()) item.value = accessible_text(value->as_string());
                item.patterns |= accessibility::Invoke;
                break;
            case InputEditorKind::Slider:
            case InputEditorKind::Number: {
                const bool slider = kind == InputEditorKind::Slider;
                item.type = slider ? UIA_SliderControlTypeId : UIA_SpinnerControlTypeId;
                item.patterns |= accessibility::Invoke;
                if (input->min_value && input->max_value) {
                    item.patterns |= accessibility::RangeValue;
                    item.minimum = *input->min_value;
                    item.maximum = *input->max_value;
                    item.number = value ? value->as_number(item.minimum) : item.minimum;
                    if (draft && draft->normalized_on_blur) {
                        if (const auto number = parse_number_prefix(draft->text); number && std::isfinite(*number)) {
                            item.number = std::clamp(*number, item.minimum, item.maximum);
                        }
                    }
                    item.small_step = input->controls_step;
                    item.large_step = input->controls_step * 10.0;
                }
                break;
            }
            case InputEditorKind::Dropdown:
                if (is_inline_checkbox(*input)) {
                    item.type = port.field_presentation == InputFieldPresentation::GroupedIcons
                        ? UIA_ButtonControlTypeId : UIA_CheckBoxControlTypeId;
                    item.patterns = accessibility::Toggle;
                    item.toggled = value && *value == input->options.front().value;
                    item.enabled = editable;
                } else if (choices == InlineChoiceLayout::None) {
                    item.type = UIA_ComboBoxControlTypeId;
                    item.patterns |= accessibility::Invoke;
                    if (is_simple_select(*input)) {
                        item.patterns |= accessibility::ExpandCollapse;
                        item.expanded = inline_select_is_open(key.document, key.id, key.part);
                        item.enabled = field_editable || item.expanded;
                    }
                } else {
                    item.type = choices == InlineChoiceLayout::Tabs ? UIA_TabControlTypeId : UIA_GroupControlTypeId;
                    item.patterns |= accessibility::Selection;
                    item.focusable = false;
                }
                break;
            default:
                item.type = UIA_ButtonControlTypeId;
                item.read_only = true;
                item.patterns = accessibility::Invoke;
                item.enabled = editable;
                if (!item.value.empty()) item.status = item.value;
                break;
        }
        if (!field_editable) {
            item.patterns &= ~accessibility::Invoke;
            // A disabled checkbox still exposes its checked state through Toggle.
            if (item.type != UIA_CheckBoxControlTypeId) item.patterns &= ~accessibility::Toggle;
        }
        const bool slider_track = kind == InputEditorKind::Slider && graph_accessibility_focus_ == key
            && is_focused_inline_slider_track(key);
        bounds(slider_track ? row.label : row.field, canvas, row.control_border_px);
        return item;
    }
    return std::nullopt;
}

std::vector<Key> Win32App::graph_accessibility_children(const Key& key, bool visible_only) {
    std::vector<Key> children;
    if (startup_splash_active_) return children;
    const auto& store = controller_.store();
    const auto document = store.document_id();
    const auto viewport = canvas_screen_viewport();
    const auto canvas = canvas_bounds();
    const bool modal = maximized_preview_.has_value();
    auto append = [&](Key child) {
        const auto data = describe_graph_accessibility(child);
        if (data && (!visible_only || !data->offscreen)) children.push_back(std::move(child));
    };
    if (key.kind != 0u && key.document != document) return children;
    if (key.kind == ToastStatus) {
        append({ToastClose, {}, key.part, document});
        return children;
    }
    const auto append_toast_status = [&] {
        for (const auto& toast : editor_toasts_) {
            if (toast.has_accessible_close())
                append({ToastStatus, {}, static_cast<int>(toast.id), document});
        }
    };
    if (key.kind == 0u && modal) {
        if (!inline_cards_.empty() && inline_cards_.front().secondary) {
            const auto& card = inline_cards_.front();
            for (const auto button : kCompareSelectors)
                append({CompareButton, card.node_id, static_cast<int>(button), document});
        }
        for (const auto& button : preview_modal_.buttons)
            if (button.rect.valid()) append({ViewerButton, {}, static_cast<int>(button.action), document});
        if (!inline_cards_.empty()) append({CompareSplit, inline_cards_.front().node_id, 0, document});
        if (maximized_frame_seek_.controls.slider.valid()) {
            for (const auto control : kFrameControls) {
                if (control == FrameSeekControl::SetStart) {
                    for (const auto& field : maximized_frame_seek_.companions) {
                        if (field.layout.row.valid()) append({InputField, maximized_preview_->node_id, field.input_id, document});
                    }
                }
                append({FrameControl, maximized_preview_->node_id, static_cast<int>(control), document});
            }
        }
        append_toast_status();
        return children;
    }
    if (modal) {
        if (key.kind == InputField && key.id == maximized_preview_->node_id
            && maximized_frame_seek_.find_companion(key.part)) {
            const auto* node = store.find_node(key.id);
            const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
            const auto* input = schema ? schema->find_input(key.part) : nullptr;
            if (input && inline_choice_layout(*input) == InlineChoiceLayout::Tabs) {
                for (size_t i = 0; i < input->options.size(); ++i)
                    append({InputChoice, key.id, key.part, document, static_cast<int>(i)});
            }
        }
        return children;
    }

    const auto& geometry = synced_scene_geometry();
    if (key.kind == 0u) {
        // Only the viewport contributes graph children to the screen-reader tree.
        // Keyboard traversal can also find and reveal an offscreen node or edge.
        for (const auto& node : geometry.nodes()) {
            if (!visible_only || intersect(project_box(node.box, viewport), canvas).valid())
                children.push_back({GraphNode, store.nodes()[node.box.node_index].id, 0, document});
        }
        for (const auto& path : geometry.edges()) {
            if (!visible_only || intersect(project_edge(path, viewport), canvas).valid())
                children.push_back({GraphEdge, store.edges()[path.edge_index].id, 0, document});
        }
        for (const auto control : kControls) append({GraphControl, {}, static_cast<int>(control), document});
        append({GraphMinimap, {}, 0, document});
        append_toast_status();
        return children;
    }

    if (key.kind == GraphEdge) {
        append({EdgeRemove, key.id, 0, document});
        return children;
    }
    const auto index = store.find_node_index(key.id);
    if (!index || *index >= geometry.nodes().size()) return children;
    const auto& layout = geometry.nodes()[*index];
    const auto* schema = editor_catalog().find(store.nodes()[*index].schema_id);
    if (key.kind == FooterMode) {
        const auto menu = node_footer_input_.menu(*this);
        if (!menu || node_footer_input_.focus_->node != key.id) return children;
        for (size_t i = 0; i < menu->rows.size(); ++i)
            if (menu->rows[i].valid()) append({FooterModeChoice, key.id, static_cast<int>(i), document});
        return children;
    }
    if (key.kind == InputField) {
        const auto* input = schema ? schema->find_input(key.part) : nullptr;
        if (!input || inline_choice_layout(*input) == InlineChoiceLayout::None) return children;
        for (size_t i = 0; i < input->options.size(); ++i)
            append({InputChoice, key.id, key.part, document, static_cast<int>(i)});
        return children;
    }
    if (key.kind != GraphNode) return children;
    const auto& node = store.nodes()[*index];
    if (is_breakpoint_node(node)) return children;
    if (is_note_schema(node.schema_id)) {
        // The Note has its own scrollport. Keep offscreen link children in markup order.
        children.push_back({NoteMode, node.id, static_cast<int>(NoteEditorMode::Text), document});
        children.push_back({NoteMode, node.id, static_cast<int>(NoteEditorMode::Markdown), document});
        if (resolve_note_mode(node) == NoteEditorMode::Text) {
            children.push_back({InputField, node.id, 0, document});
        } else {
            const auto links = note_link_bounds(layout, node, editor_catalog(), font_atlas_);
            for (size_t i = 0; i < links.size(); ++i) {
                if (links[i].valid()) children.push_back({NoteLink, node.id, static_cast<int>(i), document});
            }
        }
        return children;
    }
    append({CollapseNode, key.id, 0, document});
    append({RenameNode, key.id, 0, document});
    if (layout.has_progress_row) append({NodeProgress, key.id, 0, document});
    if (layout.is_collapsed) {
        append({FooterMode, key.id, 0, document});
        return children;
    }
    for (uint32_t i = 0; i < layout.output_count; ++i) {
        const auto& port = geometry.output_ports()[layout.output_begin + i];
        const auto& data = geometry.card_state(*index).output_sockets;
        if (port.schema_port_index < data.size() && data[port.schema_port_index].image_eye && port.row.valid()) {
            append({OutputEye, key.id, port.port_id, document});
        }
        append({OutputLabel, key.id, port.port_id, document});
    }
    const auto projected_preview = visible_only ? std::nullopt : graph_inline_preview_card(*index, geometry, viewport);
    if (const auto* card = projected_preview ? &*projected_preview : find_inline_card(*index)) {
        const int output = card->layout.layout_output_id;
        if (card->secondary) {
            for (const auto button : kCompareSelectors)
                append({CompareButton, key.id, static_cast<int>(button), document, output});
        }
        append({CompareButton, key.id, static_cast<int>(PreviewDockButton::Backdrop), document, output});
        append({MaximizeImage, key.id, 0, document, output});
        if (card->secondary) append({CompareSplit, key.id, 0, document, output});
    }
    for (uint32_t i = 0; i < layout.input_count; ++i) {
        const auto& port = geometry.input_ports()[layout.input_begin + i];
        append({InputField, key.id, port.port_id, document});
    }
    for (uint32_t i = 0; i < layout.optional_button_count; ++i) {
        const auto& button = geometry.optional_input_buttons()[layout.optional_button_begin + i];
        append({OptionalInput, key.id, button.group_id, document});
    }
    if (schema) {
        for (uint32_t i = 0; i < layout.input_group_button_count; ++i) {
            const auto& button = geometry.input_group_buttons()[layout.input_group_button_begin + i];
            append({InputGroup, key.id, schema->input_group_controls[button.schema_index].group_id, document});
        }
    }
    if (layout.seek_rows.valid()) {
        for (const auto control : kFrameControls)
            append({FrameControl, key.id, static_cast<int>(control), document});
    }
    append({FooterMode, key.id, 0, document});
    return children;
}

std::optional<Key> Win32App::graph_accessibility_child_at(const Key& parent, float x, float y, bool visible_only) {
    for (const auto& child : graph_accessibility_children(parent, visible_only)) {
        preview::PaneRect shape;
        const auto item = describe_graph_accessibility(child, &shape);
        if (!item) continue;
        const auto hit = visible_only ? preview::PaneRect{
            static_cast<float>(item->bounds.left), static_cast<float>(item->bounds.top),
            static_cast<float>(item->bounds.right), static_cast<float>(item->bounds.bottom)} : shape;
        if (hit.contains(x, y) && x < hit.x1 && y < hit.y1) return child;
    }
    return std::nullopt;
}

std::optional<Key> Win32App::graph_accessibility_hit(
    POINT point, std::optional<std::pair<double, double>>* node_offset
) {
    if (startup_splash_active_) return Key{};
    const auto& store = controller_.store();
    const auto document = store.document_id();
    const float x = static_cast<float>(point.x);
    const float y = static_cast<float>(point.y);
    if (!editor_toasts_.empty()) {
        const auto [toast_x, toast_y] = maximized_viewer_layout_point(x, y);
        if (const auto* toast = editor_toast_at(toast_x, toast_y); toast && toast->has_accessible_close()) {
            return Key{toast->close.contains(toast_x, toast_y) ? ToastClose : ToastStatus,
                {}, static_cast<int>(toast->id), document};
        }
    }
    const auto child_at = [&](const Key& parent) { return graph_accessibility_child_at(parent, x, y); };
    if (maximized_preview_) {
        const auto child = child_at({});
        if (child && child->kind == InputField) return child_at(*child).value_or(*child);
        return child.value_or(Key{});
    }
    if (const auto menu = node_footer_input_.menu(*this); menu && visible_at(native_rect(menu->bounds), point)) {
        const Key mode{FooterMode, node_footer_input_.focus_->node, 0, document};
        return node_offset ? mode : child_at(mode).value_or(mode);
    }
    if (!canvas_bounds().contains(x, y)) return std::nullopt;
    if (const auto control = canvas_control_at(x, y); control != CanvasControlAction::None)
        return Key{GraphControl, {}, static_cast<int>(control), document};
    if (minimap_at(x, y)) return Key{GraphMinimap, {}, 0, document};
    if (marquee_selection_contains(x, y)) return Key{};
    const auto& geometry = synced_scene_geometry();
    const auto viewport = canvas_screen_viewport();
    const float height = canvas_hit_height();
    const auto hit = hit_test_canvas(geometry, store, viewport, chrome_, x, y, height);
    if (hit.kind == CanvasHitResult::Kind::Edge)
        return Key{hit.edge.unlink_button ? EdgeRemove : GraphEdge, hit.edge.edge_id, 0, document};
    if (hit.kind == CanvasHitResult::Kind::Port) {
        const Key port{hit.port.direction == PortDirection::Input ? InputField : OutputLabel,
            hit.port.node_id, hit.port.port_id, document};
        return node_offset || describe_graph_accessibility(port)
            ? port : Key{GraphNode, hit.port.node_id, 0, document};
    }
    if (hit.kind != CanvasHitResult::Kind::Node) return Key{};
    const auto& record = store.nodes()[hit.node_index];
    const Key node{GraphNode, record.id, 0, document};
    const auto& layout = geometry.nodes()[hit.node_index];
    if (is_note_schema(record.schema_id)) {
        const auto note_layout = project_note_layout(layout, viewport);
        const bool editable = !record.is_locked && store.envelope().can_edit_and_save();
        if (!node_offset || editable) {
            if (const auto mode = hit_test_note_mode_button(note_layout, static_cast<float>(viewport.zoom), x, y))
                return Key{NoteMode, record.id, static_cast<int>(*mode), document};
            if (resolve_note_mode(record) == NoteEditorMode::Text && note_layout.body.contains(x, y)
                && (record.is_locked || !note_layout.resize_handle.contains(x, y)))
                return Key{InputField, record.id, 0, document};
        }
        // Ordinary clicks already hit-test the link in on_left_down.
        if (!node_offset) {
            if (const auto link = hit_test_note_link(layout, record, viewport, editor_catalog(), font_atlas_,
                    note_scroll_offset(chrome_, record.id), x, y))
                return Key{NoteLink, record.id, static_cast<int>(link->link_index), document};
        }
        return node;
    }
    if (node_offset) {
        // Capture the chevron directly because a click can change the card's size.
        if (!is_breakpoint_node(record)
            && project_node_header_layout(layout, viewport, 0.0f).chevron.contains(x, y)) {
            return Key{CollapseNode, record.id, 0, document};
        }
        *node_offset = std::pair{
            viewport.screen_to_world_x(x) - layout.box.x, viewport.screen_to_world_y(y) - layout.box.y};
        return node;
    }
    if (auto child = child_at(node)) {
        if (auto detail = child_at(*child)) return detail;
        return child;
    }
    return node;
}

std::optional<Key> Win32App::take_graph_pointer_tab_key() {
    auto anchor = std::exchange(graph_pointer_tab_anchor_, std::nullopt);
    const auto& store = controller_.store();
    if (!anchor || anchor->key.document != store.document_id()) return std::nullopt;
    auto key = std::move(anchor->key);
    if (anchor->node_offset && anchor->layout_revision == store.layout_revision()) {
        const auto index = store.find_node_index(key.id);
        const auto& nodes = synced_scene_geometry().nodes();
        if (!index || *index >= nodes.size()) return std::nullopt;
        const auto& box = nodes[*index].box;
        const auto viewport = canvas_screen_viewport();
        const float x = static_cast<float>(viewport.world_to_screen_x(box.x + anchor->node_offset->first));
        const float y = static_cast<float>(viewport.world_to_screen_y(box.y + anchor->node_offset->second));
        if (auto child = graph_accessibility_child_at(key, x, y, false))
            key = graph_accessibility_child_at(*child, x, y, false).value_or(std::move(*child));
    }
    const auto item = describe_graph_accessibility(key);
    return item && item->enabled && item->focusable ? std::optional{std::move(key)} : std::nullopt;
}

std::optional<Win32App::NodeHintTarget> Win32App::focused_input_hint() {
    const auto& focus = graph_accessibility_focus_;
    if (!focus || ::GetFocus() != hwnd_ || focus->document != controller_.store().document_id()) return std::nullopt;
    if (maximized_preview_) {
        const auto button = static_cast<PreviewDockButton>(focus->part);
        if (focus->kind == ViewerButton || (focus->kind == CompareButton && button == PreviewDockButton::Swap
            && focus->id == maximized_preview_->node_id)) {
            return viewer_control_hint(button);
        }
        return std::nullopt;
    }
    if (!graph_accessibility_show_focus_) return std::nullopt;
    using HintKind = NodeHintKey::Kind;
    std::optional<HintKind> preview_kind;
    if (focus->kind == MaximizeImage) {
        preview_kind = HintKind::PreviewMaximize;
    } else if (focus->kind == CompareButton) {
        const auto button = static_cast<PreviewDockButton>(focus->part);
        if (button == PreviewDockButton::Backdrop) preview_kind = HintKind::PreviewBackdrop;
        if (button == PreviewDockButton::Swap) preview_kind = HintKind::PreviewSwap;
    }
    if (preview_kind) {
        const auto index = controller_.store().find_node_index(focus->id);
        preview::PaneRect rect;
        const auto item = index ? describe_graph_accessibility(*focus, &rect) : std::nullopt;
        if (!item || !item->enabled || item->offscreen) return std::nullopt;
        return NodeHintTarget{
            {*index, focus->detail, *preview_kind},
            rect, std::string(preview_control_hint_label(*preview_kind))};
    }
    if (focus->kind == InputGroup || focus->kind == NoteMode) {
        // The focused button gets the tooltip the pointer would get on it.
        const auto index = controller_.store().find_node_index(focus->id);
        preview::PaneRect rect;
        const auto item = index ? describe_graph_accessibility(*focus, &rect) : std::nullopt;
        if (!item || !item->enabled || item->offscreen) return std::nullopt;
        auto hit = hit_input_hint(*index, rect.center_x(), rect.center_y());
        if (!hit || (hit->key.kind != HintKind::SeedButton && hit->key.kind != HintKind::LinkToggle
            && hit->key.kind != HintKind::NoteMode)) return std::nullopt;
        return hit;
    }
    if (focus->kind != InputField) return std::nullopt;
    const auto field = InlineNodeEditor::locate(*this, {focus->document, focus->id, focus->part});
    if (!field || (field->input->kind != "file" && field->input->kind != "directory")
        || !field->effective || !field->effective->is_string() || field->effective->as_string().empty()
        || !intersect(field->bounds, canvas_bounds()).valid()) {
        return std::nullopt;
    }
    const auto index = controller_.store().find_node_index(focus->id);
    if (!index) return std::nullopt;
    return NodeHintTarget{{*index, focus->part, NodeHintKey::Kind::PathField},
        field->bounds, field->effective->as_string()};
}

bool Win32App::focus_graph_accessibility(const Key& key, bool reveal, bool show_focus) {
    preview::PaneRect shape{};
    const auto item = describe_graph_accessibility(key, &shape);
    if (!item || !item->enabled || !item->focusable || is_any_modal_open()) return false;
    if (reveal && key.kind == NoteLink) {
        const auto& store = controller_.store();
        const auto index = store.find_node_index(key.id);
        if (!index) return false;
        const auto viewport = canvas_screen_viewport();
        const auto& node = store.nodes()[*index];
        const auto& layout = synced_scene_geometry().nodes()[*index];
        const auto note_layout = project_note_layout(layout, viewport);
        const auto scroll = compute_note_scrollbar_layout(
            layout, node, viewport, editor_catalog(), font_atlas_, note_scroll_offset(chrome_, node.id), false);
        const auto scrollport = note_markdown_scrollport(note_layout, scroll);
        const float zoom = static_cast<float>(viewport.zoom);
        float target = scroll.clamped_scroll_css;
        if (shape.y0 < scrollport.y0) {
            target += (shape.y0 - scrollport.y0) / zoom - 4.0f;
        } else if (shape.y1 > scrollport.y1) {
            target += (shape.y1 - scrollport.y1) / zoom + 4.0f;
        }
        target = std::clamp(target, 0.0f, scroll.max_scroll_css);
        stop_note_wheel_scroll();
        chrome_.note_scroll_offsets[node.id] = target;
        const float dy = (scroll.clamped_scroll_css - target) * zoom;
        shape.y0 += dy;
        shape.y1 += dy;
        shape = intersect(shape, scrollport);
    }
    if (reveal && !maximized_preview_) reveal_graph_keyboard_bounds(shape);
    if (key.kind == FooterMode) {
        const auto index = controller_.store().find_node_index(key.id);
        if (!index || !node_footer_input_.focus(*this, *index)) return false;
    } else if (key.kind == FooterModeChoice) {
        node_footer_input_.highlighted_ = static_cast<NodeMode>(key.part);
    } else node_footer_input_.clear_focus(*this);
    chrome_.focused_seek_node.clear();
    if (key.kind == NoteLink) {
        chrome_.focused_note_link = UiChromeState::NoteLinkRef{key.id, static_cast<size_t>(key.part)};
    } else {
        chrome_.focused_note_link.reset();
    }
    if (graph_accessibility_focus_ != key) {
        inline_node_editor_.checkbox_space_press_.reset();
        simple_select_typing_.reset();
        cancel_viewer_button_space();
    }
    graph_accessibility_focus_ = key.kind == 0u ? std::nullopt : std::optional{key};
    graph_pointer_tab_anchor_.reset();
    graph_accessibility_show_focus_ = key.kind != 0u && show_focus;
    const bool already_focused = ::GetFocus() == hwnd_;
    ::SetFocus(hwnd_);
    if (already_focused) update_focused_input_hint();
    force_present_ = true;
    graph_accessibility_.focus_changed(key);
    if (maximized_preview_ && show_focus && key.kind == InputField && item->type == UIA_SpinnerControlTypeId) {
        const InlineNodeEditor::Target target{key.document, key.id, key.part};
        if (const auto field = InlineNodeEditor::locate(*this, target)) {
            inline_node_editor_.begin(*this, target, *field, true);
        }
    }
    return true;
}

void Win32App::remember_maximized_preview_opener(const std::string& node_id, int layout_output_id) {
    Key opener{MaximizeImage, node_id, 0, controller_.store().document_id(), layout_output_id};
    graph_accessibility_show_focus_ = graph_accessibility_show_focus_ && graph_accessibility_focus_ == opener;
    graph_accessibility_preview_return_focus_ = std::move(opener);
    graph_accessibility_focus_.reset();
    graph_pointer_tab_anchor_.reset();
    maximized_preview_needs_initial_focus_ = true;
}

void Win32App::initialize_maximized_preview_focus() {
    if (!maximized_preview_ || !maximized_preview_needs_initial_focus_ || !preview_modal_.visible) return;
    maximized_preview_needs_initial_focus_ = false;
    const auto document = controller_.store().document_id();
    const bool show_focus = graph_accessibility_show_focus_;
    if (!inline_cards_.empty()) {
        const auto& card = inline_cards_.front();
        if (card.node_id == maximized_preview_->node_id && card.secondary
            && focus_graph_accessibility({CompareButton, card.node_id,
                static_cast<int>(PreviewDockButton::PickA), document}, false, show_focus)) return;
    }
    const auto focus_button = [&](PreviewDockButton button) {
        return focus_graph_accessibility({ViewerButton, {}, static_cast<int>(button), document}, false, show_focus);
    };
    // Stock retains the last measured picture area across opens of the same image output.
    const bool measured = graph_accessibility_preview_return_focus_
        && std::ranges::find(measured_maximized_preview_openers_, *graph_accessibility_preview_return_focus_)
            != measured_maximized_preview_openers_.end();
    if (!measured || !focus_button(PreviewDockButton::Actual)) focus_button(PreviewDockButton::Backdrop);
}

bool Win32App::focus_editor_toast_close(uint32_t id, bool keyboard) {
    return focus_graph_accessibility({ToastClose, {}, static_cast<int>(id), controller_.store().document_id()},
        false, keyboard);
}

bool Win32App::is_editor_toast_close_keyboard_focused(uint32_t id) const {
    return graph_accessibility_show_focus_ && ::GetFocus() == hwnd_ && graph_accessibility_focus_
        && graph_accessibility_focus_->kind == ToastClose && static_cast<uint32_t>(graph_accessibility_focus_->part) == id;
}

void Win32App::notify_editor_toast_added(uint32_t id) {
    graph_accessibility_.structure_changed();
    graph_accessibility_.live_region_changed({ToastStatus, {}, static_cast<int>(id), controller_.store().document_id()});
}

void Win32App::notify_editor_toast_removed(uint32_t id) {
    if (graph_accessibility_focus_ && graph_accessibility_focus_->kind == ToastClose
        && static_cast<uint32_t>(graph_accessibility_focus_->part) == id) {
        graph_accessibility_focus_.reset();
        graph_accessibility_show_focus_ = false;
        if (::GetFocus() == hwnd_) graph_accessibility_.focus_changed({});
    }
    graph_accessibility_.structure_changed();
}

bool Win32App::focus_graph_accessibility_input(uint64_t document, const std::string& node_id, int input_id,
                                               bool keyboard) {
    return focus_graph_accessibility({InputField, node_id, input_id, document}, keyboard, keyboard);
}

bool Win32App::focus_graph_accessibility_tab(uint64_t document, const std::string& node_id, int input_id,
                                          size_t choice, bool keyboard) {
    return focus_graph_accessibility({InputChoice, node_id, input_id, document, static_cast<int>(choice)},
        keyboard, keyboard);
}

std::optional<Key> Win32App::graph_choice_tab_stop(const Key& field, const Key* focused) {
    std::optional<Key> entry;
    for (const auto& choice : graph_accessibility_children(field, false)) {
        const auto option = describe_graph_accessibility(choice);
        if (!option || !option->focusable || !option->enabled) continue;
        if (focused && *focused == choice) return choice;
        if (!entry || option->selected) entry = choice;
    }
    return entry;
}

bool Win32App::is_focused_inline_slider_track(const Key& key) const noexcept {
    const auto& target = inline_node_editor_.last_field_;
    return key.kind == InputField && inline_node_editor_.slider_track_focused_ && target
        && key.document == target->document && key.id == target->node && key.part == target->input;
}

std::vector<Win32App::GraphTabStop> Win32App::graph_node_tab_stops(size_t index, const Key* from) {
    const auto& store = controller_.store();
    const auto document = store.document_id();
    const auto& node = store.nodes()[index];
    const auto& geometry = synced_scene_geometry();
    std::vector<GraphTabStop> stops;
    const auto append = [&](uint32_t kind, int part = 0, float row = 0.0f, int detail = -1) {
        stops.push_back({{kind, node.id, part, document, detail}, false, row});
    };
    append(GraphNode);
    if (index >= geometry.nodes().size() || is_breakpoint_node(node)) return stops;
    if (is_note_schema(node.schema_id)) {
        for (auto& child : graph_accessibility_children(stops.front().key, false))
            stops.push_back({std::move(child)});
        return stops;
    }
    const auto& layout = geometry.nodes()[index];
    append(CollapseNode);
    // The editor occupies this position only while a title is being renamed.
    append(RenameNode);
    if (layout.is_collapsed) return stops;

    const size_t body_start = stops.size();
    const auto* schema = editor_catalog().find(node.schema_id);
    if (schema) {
        for (uint32_t i = 0; i < layout.input_group_button_count; ++i) {
            const auto& button = geometry.input_group_buttons()[layout.input_group_button_begin + i];
            append(InputGroup, schema->input_group_controls[button.schema_index].group_id, button.row.y1);
        }
        for (uint32_t i = 0; i < layout.input_count; ++i) {
            const auto& port = geometry.input_ports()[layout.input_begin + i];
            if (port.schema_port_index >= schema->inputs.size() || !port.field.valid() || port.is_connected) continue;
            const auto& input = schema->inputs[port.schema_port_index];
            if (!is_inline_input(input)) continue;
            Key field{InputField, node.id, port.port_id, document};
            if (input.kind == "slider" && port.label.valid()) stops.push_back({field, true, port.row.y0});
            stops.push_back({std::move(field), false, port.row.y0});
        }
    }
    for (uint32_t i = 0; i < layout.optional_button_count; ++i) {
        const auto& button = geometry.optional_input_buttons()[layout.optional_button_begin + i];
        append(OptionalInput, button.group_id, button.row.y0);
    }
    if (from && from->kind == OutputEye) {
        const auto ports = std::span(geometry.output_ports()).subspan(layout.output_begin, layout.output_count);
        const auto port = std::ranges::find(ports, from->part, &NodeGeometryPort::port_id);
        if (port != ports.end()) append(OutputEye, from->part, port->row.y0);
    }
    if (const auto card = graph_inline_preview_card(index, geometry, canvas_screen_viewport())) {
        const auto output = card->layout.layout_output_id;
        const auto ports = std::span(geometry.output_ports()).subspan(layout.output_begin, layout.output_count);
        const auto port = std::ranges::find(ports, output, &NodeGeometryPort::port_id);
        if (port != ports.end()) {
            const auto row = port->row.y0;
            if (card->secondary) {
                for (const auto button : kCompareSelectors) append(CompareButton, static_cast<int>(button), row, output);
            }
            append(CompareButton, static_cast<int>(PreviewDockButton::Backdrop), row, output);
            append(MaximizeImage, 0, row, output);
            if (card->comparison_split.hit.valid()) append(CompareSplit, 0, row, output);
        }
    }
    if (layout.seek_rows.valid()) {
        const auto row = layout.seek_rows.y0;
        for (const auto control : kFrameControls) {
            if (control == FrameSeekControl::Number) continue;
            const bool run_row = control == FrameSeekControl::Run || control == FrameSeekControl::Read;
            append(FrameControl, static_cast<int>(control), run_row ? layout.seek_run.y0 : row);
        }
        append(FrameControl, static_cast<int>(FrameSeekControl::Number), row);
    }
    // Projected rows preserve the ordering of optional and grouped controls among ordinary inputs.
    std::stable_sort(stops.begin() + body_start, stops.end(), [](const GraphTabStop& a, const GraphTabStop& b) {
        return a.row < b.row;
    });
    return stops;
}

bool Win32App::focus_graph_tab_stop(const GraphTabStop& stop) {
    const auto& key = stop.key;
    if (key.kind == RenameNode || key.kind == OutputEye) return false;
    if (key.kind != InputField) {
        if (!focus_graph_accessibility(key, true)) return false;
        if (key.kind == FrameControl && key.part == static_cast<int>(FrameSeekControl::Number)) {
            const auto& store = controller_.store();
            const auto index = store.find_node_index(key.id);
            if (const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index)
                : std::nullopt) {
                execute_frame_seek_control(key.id, FrameSeekControl::Number, *target, frame_seek_layout(key.id), true);
            }
        }
        return true;
    }

    const InlineNodeEditor::Target target{key.document, key.id, key.part};
    const auto field = InlineNodeEditor::locate(*this, target);
    if (stop.slider_thumb) {
        if (!field || !field->track.valid() || !focus_graph_accessibility(key, false)) return false;
        reveal_graph_keyboard_bounds(field->track);
        const auto placed = InlineNodeEditor::locate(*this, target);
        return placed && inline_node_editor_.focus_slider_track(*this, target, *placed);
    }
    if (field && inline_choice_layout(*field->input) != InlineChoiceLayout::None) {
        const auto choice = graph_choice_tab_stop(key);
        return choice && focus_graph_accessibility(*choice, true);
    }
    if (field) {
        const auto kind = classify_input_kind(field->input->kind);
        if (kind == InputEditorKind::Text || kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
            reveal_graph_keyboard_bounds(field->bounds);
            const auto placed = InlineNodeEditor::locate(*this, target);
            if (!placed) return false;
            const auto editor = placed->is_note ? placed->bounds : inline_input_edit_bounds(
                placed->bounds, *placed->input, static_cast<float>(canvas_screen_viewport().zoom));
            if (!intersect(editor, canvas_bounds()).valid() || !focus_graph_accessibility(key, false)) return false;
            return inline_node_editor_.begin(*this, target, *placed, !placed->is_note);
        }
    }
    return focus_graph_accessibility(key, true);
}

bool Win32App::advance_graph_tab(const std::optional<GraphTabStop>& from, bool backwards) {
    if (::GetFocus() != hwnd_ || maximized_preview_ || is_any_modal_open() || modal_loop_depth_ > 0
        || drag_mode_ != DragMode::None || frame_seek_press_) return false;
    const auto& store = controller_.store();
    const auto document = store.document_id();
    const GraphTabStop* current = from && from->key.document == document ? &*from : nullptr;
    enum class Section { Wires, Cards, Controls, Toasts };
    Section section = backwards ? Section::Toasts : Section::Wires;
    if (current) {
        if (current->key.kind == GraphEdge || current->key.kind == EdgeRemove) section = Section::Wires;
        else if (current->key.kind == GraphControl || current->key.kind == GraphMinimap) section = Section::Controls;
        else if (current->key.kind == ToastClose) section = Section::Toasts;
        else section = Section::Cards;
    }

    const auto focus = [&](const GraphTabStop& stop) { return focus_graph_tab_stop(stop); };
    const auto walk_wires = [&] {
        const Key* cursor = current && section == Section::Wires ? &current->key : nullptr;
        const auto& edges = synced_scene_geometry().edges();
        const auto& records = store.edges();
        const auto order = [&](const EdgeGeometryEntry& wire) {
            return std::pair{graph_edge_elevated(wire, store, chrome_), std::string_view(records[wire.edge_index].id)};
        };
        const auto at = cursor ? std::ranges::find(edges, std::string_view(cursor->id), [&](const EdgeGeometryEntry& wire) {
            return std::string_view(records[wire.edge_index].id);
        }) : edges.end();
        const auto boundary = at != edges.end() ? std::optional{order(*at)} : std::nullopt;
        if (boundary) {
            if (backwards && cursor->kind == EdgeRemove
                && focus({{GraphEdge, cursor->id, 0, document}})) return true;
            if (!backwards && cursor->kind == GraphEdge
                && focus({{EdgeRemove, cursor->id, 0, document}})) return true;
        }
        const EdgeGeometryEntry* adjacent = nullptr;
        for (const auto& wire : edges) {
            const auto position = order(wire);
            if (boundary && (backwards ? position >= *boundary : position <= *boundary)) continue;
            if (!adjacent || (backwards ? position > order(*adjacent) : position < order(*adjacent))) adjacent = &wire;
        }
        if (!adjacent) return false;
        const auto& id = records[adjacent->edge_index].id;
        return (backwards && focus({{EdgeRemove, id, 0, document}})) || focus({{GraphEdge, id, 0, document}});
    };
    const auto walk_cards = [&] {
        const auto& nodes = store.nodes();
        const auto index = current && section == Section::Cards ? store.find_node_index(current->key.id) : std::nullopt;
        if (index) {
            const auto stops = graph_node_tab_stops(*index, &current->key);
            auto anchor = current->key;
            if (anchor.kind == InputChoice) {
                anchor.kind = InputField;
                anchor.detail = -1;
            }
            const auto at = std::ranges::find_if(stops, [&](const GraphTabStop& stop) {
                return stop.key == anchor && stop.slider_thumb == current->slider_thumb;
            });
            // The pointer-only mode trigger sits after the card's body controls.
            const auto fallback = current->key.kind == FooterMode ? stops.end() : std::next(stops.begin());
            if (backwards) {
                const auto first = std::make_reverse_iterator(at != stops.end() ? at : fallback);
                if (std::any_of(first, stops.rend(), focus)) return true;
            } else if (std::any_of(at != stops.end() ? std::next(at) : fallback, stops.end(), focus)) {
                return true;
            }
        }
        std::optional<size_t> adjacent;
        for (size_t i = 0; i < nodes.size(); ++i) {
            const auto& id = nodes[i].id;
            if (index && (backwards ? id >= nodes[*index].id : id <= nodes[*index].id)) continue;
            if (!adjacent || (backwards ? id > nodes[*adjacent].id : id < nodes[*adjacent].id)) adjacent = i;
        }
        if (!adjacent) return false;
        if (!backwards) return focus({{GraphNode, nodes[*adjacent].id, 0, document}});
        const auto stops = graph_node_tab_stops(*adjacent, nullptr);
        return std::any_of(stops.rbegin(), stops.rend(), focus);
    };
    const auto walk_controls = [&] {
        const auto at = current && section == Section::Controls
            ? std::ranges::find(kControls, static_cast<CanvasControlAction>(current->key.part)) : kControls.end();
        const auto focus_control = [&](CanvasControlAction control) {
            return focus({{GraphControl, {}, static_cast<int>(control), document}});
        };
        if (backwards)
            return std::any_of(std::make_reverse_iterator(at), kControls.rend(), focus_control);
        return std::any_of(at == kControls.end() ? kControls.begin() : std::next(at), kControls.end(), focus_control);
    };
    const auto walk_toasts = [&] {
        const auto at = current && section == Section::Toasts
            ? std::ranges::find(editor_toasts_, static_cast<uint32_t>(current->key.part), &EditorToast::id)
            : editor_toasts_.end();
        const auto focus_toast = [&](const EditorToast& toast) {
            return toast.has_accessible_close() && !toast.closing_at && toast.close.valid()
                && focus_editor_toast_close(toast.id, true);
        };
        if (backwards) {
            return std::any_of(std::make_reverse_iterator(at), editor_toasts_.rend(), focus_toast);
        }
        return std::any_of(at == editor_toasts_.end() ? editor_toasts_.begin() : std::next(at),
            editor_toasts_.end(), focus_toast);
    };
    // React Flow mounts wires, node wrappers and their controls, then the canvas buttons.
    // The portaled notification buttons follow the graph.
    if (backwards) {
        return (section >= Section::Toasts && walk_toasts()) || (section >= Section::Controls && walk_controls())
            || (section >= Section::Cards && walk_cards()) || walk_wires();
    }
    return (section <= Section::Wires && walk_wires()) || (section <= Section::Cards && walk_cards())
        || (section <= Section::Controls && walk_controls()) || walk_toasts();
}

bool Win32App::focus_after_header_rename(uint64_t document, const std::string& node_id, bool backwards) {
    return advance_graph_tab(GraphTabStop{{RenameNode, node_id, 0, document}}, backwards);
}

bool Win32App::focus_after_inline_input(uint64_t document, const std::string& node_id, int input_id, bool backwards) {
    return advance_graph_tab(GraphTabStop{{InputField, node_id, input_id, document}}, backwards);
}

void Win32App::perform_graph_accessibility(const Key& key, const Action& action) {
    const auto command = action.command;
    // The owning trigger remains available for dismissal while its popup owns the message pump.
    if (key.kind == InputField && command == Command::Collapse
        && close_inline_select(key.document, key.id, key.part)) return;
    if (startup_splash_active_ || is_any_modal_open() || modal_loop_depth_ > 0 || drag_mode_ != DragMode::None
        || frame_seek_press_ || accessibility::native_text_composing(::GetFocus())) return;
    if (key.kind == ToastClose) {
        if (key.document != controller_.store().document_id()) return;
        const auto id = static_cast<uint32_t>(key.part);
        auto* toast = find_editor_toast(id);
        if (!toast || !toast->has_accessible_close() || toast->closing_at || !toast->close.valid()) return;
        if (command == Command::Focus) {
            focus_editor_toast_close(id, true);
        } else if (command == Command::Invoke) {
            const auto now = editor_modal_motion::Clock::now();
            dismiss_editor_toast(*toast, now);
            schedule_editor_toast_timer(now);
        }
        return;
    }
    const bool setting_value = command == Command::SetTextValue || command == Command::SetNumberValue;
    const auto& draft = inline_node_editor_.last_field_;
    const bool replace_draft = setting_value && key.kind == InputField && inline_node_editor_.edit_
        && !inline_node_editor_.rename_target_ && !inline_node_editor_.seek_number_target_
        && draft && draft->document == key.document
        && draft->node == key.id && draft->input == key.part;
    const auto& seek_draft = inline_node_editor_.seek_number_target_;
    const bool replace_seek = setting_value && key.kind == FrameControl
        && key.part == static_cast<int>(FrameSeekControl::Number) && inline_node_editor_.edit_
        && seek_draft && seek_draft->document == key.document && seek_draft->node == key.id;
    if (!replace_draft && !replace_seek && (!inline_node_editor_.finish_for_command(*this) || inline_node_editor_.edit_)) return;
    preview::PaneRect projected;
    const auto item = describe_graph_accessibility(key, &projected);
    if (!item || !item->enabled) return;
    const auto& store = controller_.store();
    if (command == Command::Focus) {
        if (key.kind == InputField) {
            const auto* node = store.find_node(key.id);
            if (node && is_note_schema(node->schema_id)) {
                focus_graph_tab_stop({key});
                return;
            }
        }
        focus_graph_accessibility(key, true);
        return;
    }
    if (key.kind == EdgeRemove) {
        if (command == Command::Invoke) action_remove_edge(key.id);
        return;
    }
    if (key.kind == NoteLink) {
        if (command == Command::Invoke) {
            const auto index = store.find_node_index(key.id);
            if (!index) return;
            const auto& node = store.nodes()[*index];
            const auto& layout = synced_scene_geometry().nodes()[*index];
            if (const auto link = note_link_info(layout, node, editor_catalog(), font_atlas_, static_cast<size_t>(key.part)))
                activate_note_link(link->target);
        }
        return;
    }
    if (key.kind == GraphNode || key.kind == GraphEdge) {
        auto nodes = store.selected_node_ids();
        const auto selected = chrome_.selected_edge_ids();
        std::vector<std::string> edges(selected.begin(), selected.end());
        if (command == Command::Invoke || command == Command::Select) {
            nodes.clear();
            edges.clear();
        }
        if (command == Command::Invoke || command == Command::Select || command == Command::AddToSelection) {
            if (chrome_.canvas_interaction_locked) return;
            if (key.kind == GraphNode && std::find(nodes.begin(), nodes.end(), key.id) == nodes.end())
                nodes.push_back(key.id);
            if (key.kind == GraphEdge && std::find(edges.begin(), edges.end(), key.id) == edges.end())
                edges.push_back(key.id);
        } else if (command == Command::RemoveFromSelection) {
            if (chrome_.canvas_interaction_locked) return;
            if (key.kind == GraphNode) std::erase(nodes, key.id);
            if (key.kind == GraphEdge) std::erase(edges, key.id);
        } else if (command == Command::Expand || command == Command::Collapse) {
            if (key.kind != GraphNode || (item->patterns & accessibility::ExpandCollapse) == 0u) return;
            AuthoringAction edit;
            edit.kind = AuthoringAction::Kind::ApplyEdit;
            edit.edit = AuthoringEdit::make_set_node_property(key.id, NodeAuthoringProperty::Collapsed,
                JsonValue(command == Command::Collapse));
            dispatch_authoring_actions({std::move(edit)});
            return;
        } else return;
        AuthoringAction select_nodes;
        select_nodes.kind = AuthoringAction::Kind::SelectNodes;
        select_nodes.node_ids = std::move(nodes);
        set_selected_edges(std::move(edges));
        dispatch_authoring_actions({std::move(select_nodes)});
        force_present_ = true;
        return;
    }
    const bool inline_preview_control = !maximized_preview_
        && (key.kind == MaximizeImage || key.kind == CompareButton || key.kind == CompareSplit);
    // Keyboard actions can use the projected control while its first visible decode is pending.
    if (item->offscreen && (!inline_preview_control || !::IsWindowVisible(hwnd_)
        || !intersect(projected, canvas_bounds()).valid())) return;
    if (key.kind == OutputEye && command == Command::Invoke) {
        activate_output_eye({key.id, key.part}, false);
        return;
    }
    if (key.kind == GraphControl) {
        execute_canvas_control(static_cast<CanvasControlAction>(key.part));
        force_present_ = true;
        return;
    }
    if (key.kind == ViewerButton) {
        execute_preview_button(static_cast<PreviewDockButton>(key.part));
        force_present_ = true;
        return;
    }
    if (key.kind == FrameControl) {
        const auto index = store.find_node_index(key.id);
        const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
        if (!target) return;
        if (command == Command::SetNumberValue && !item->read_only) {
            if (set_frame_seek(key.id, round_seek_frame(action.amount))) {
                if (replace_seek && seek_draft) {
                    InlineNodeEditor::clear_invalid_number(*this, *seek_draft);
                    inline_node_editor_.close(*this, true);
                }
                preview_frame_seek(key.id);
            }
        } else if (command == Command::Invoke) {
            execute_frame_seek_control(key.id, static_cast<FrameSeekControl>(key.part), *target, frame_seek_layout(key.id));
        }
        return;
    }
    if (key.kind == MaximizeImage || key.kind == CompareButton || key.kind == CompareSplit) {
        std::optional<InlineCard> projected_card;
        preview::PreviewProducerIdentity source;
        const InlineCard* card = nullptr;
        const auto index = store.find_node_index(key.id);
        if (!index) return;
        if (inline_preview_control) {
            const auto& geometry = synced_scene_geometry();
            projected_card = graph_inline_preview_card(*index, geometry, canvas_screen_viewport(),
                key.kind == MaximizeImage ? &source : nullptr);
            card = projected_card ? &*projected_card : find_inline_card(*index);
            if (!card || card->layout.layout_output_id != key.detail) return;
        } else {
            card = find_inline_card(*index);
            if (!card) return;
        }
        if (key.kind == MaximizeImage) {
            if (projected_card) {
                open_maximized_preview(std::move(source), key.detail);
            } else if (const auto* ready = inline_preview_maximize_source(*card)) {
                open_maximized_preview(*ready, card->layout.layout_output_id);
            }
        } else if (key.kind == CompareButton) {
            execute_comparison_button(*card, static_cast<PreviewDockButton>(key.part));
        } else if (command == Command::SetNumberValue && !item->read_only) {
            set_comparison_split(*card, action.amount / 100.0);
        }
        return;
    }

    const auto index = store.find_node_index(key.id);
    if (!index) return;
    // Activating a node button closes its tooltip, as a click does.
    if ((key.kind == NoteMode || key.kind == InputGroup) && command == Command::Invoke) clear_input_hint(true);
    if (key.kind == NoteMode) {
        if (command == Command::Invoke)
            InlineNodeEditor::set_note_mode(*this, store.nodes()[*index], static_cast<NoteEditorMode>(key.part));
        return;
    }
    if (key.kind == FooterMode || key.kind == FooterModeChoice) {
        if (key.kind == FooterModeChoice) {
            if (command == Command::RemoveFromSelection || !node_footer_input_.focus_) return;
            const auto target = *node_footer_input_.focus_;
            node_footer_input_.choose_mode(*this, target, static_cast<NodeMode>(key.part));
            focus_graph_accessibility({FooterMode, key.id, 0, key.document}, false);
        } else if (command == Command::Collapse || (command == Command::Invoke && item->expanded)) {
            node_footer_input_.close_menu(*this);
        } else if (!item->expanded && focus_graph_accessibility(key, false)) {
            if (const auto location = node_footer_input_.locate(*this, *index)) node_footer_input_.open_menu(*this, *location);
        }
        return;
    }
    if (key.kind == CollapseNode && (command == Command::Expand || command == Command::Collapse)) {
        perform_graph_accessibility({GraphNode, key.id, 0, key.document}, action);
        return;
    }
    if (key.kind == RenameNode || key.kind == CollapseNode) {
        const auto visible = intersect(projected, canvas_bounds());
        if (visible.valid()) {
            inline_node_editor_.on_header_click(*this, *index, visible.center_x(), visible.center_y(), key.kind == RenameNode);
        }
        return;
    }
    const float x = (static_cast<float>(item->bounds.left) + static_cast<float>(item->bounds.right)) * 0.5f;
    const float y = (static_cast<float>(item->bounds.top) + static_cast<float>(item->bounds.bottom)) * 0.5f;
    if (key.kind == OptionalInput || key.kind == InputGroup) {
        inline_node_editor_.on_click(*this, *index, x, y, false);
        return;
    }
    const InlineNodeEditor::Target target{key.document, key.id, key.part};
    const auto field = InlineNodeEditor::locate(*this, target);
    if (!field) return;
    if (key.kind == InputChoice) {
        if (command == Command::RemoveFromSelection || key.detail < 0
            || static_cast<size_t>(key.detail) >= field->input->options.size()) return;
        InlineNodeEditor::choose_option(*this, target, field->input->options[static_cast<size_t>(key.detail)].value);
        graph_accessibility_.selection_changed(key);
    } else if (key.kind == InputField) {
        if (command == Command::Collapse) return;
        if (command == Command::Expand && (item->expanded || !(item->patterns & accessibility::ExpandCollapse))) return;
        if (setting_value) {
            if (!item->read_only) {
                const bool applied = inline_node_editor_.apply_accessible_value(*this, target, action.value,
                    command == Command::SetNumberValue ? std::optional{action.amount} : std::nullopt);
                if (applied && replace_draft) inline_node_editor_.close(*this, true);
            }
        } else {
            const auto kind = classify_input_kind(field->input->kind);
            if (kind == InputEditorKind::Text || kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
                inline_node_editor_.begin(*this, target, *field, !field->is_note);
            } else InlineNodeEditor::activate(*this, target, *field);
        }
    }
}

PreviewDockButton Win32App::keyboard_focused_viewer_button() const noexcept {
    if (!graph_accessibility_show_focus_ || !graph_accessibility_focus_ || ::GetFocus() != hwnd_)
        return PreviewDockButton::None;
    return viewer_ghost_button(*graph_accessibility_focus_);
}

void Win32App::cancel_viewer_button_space() noexcept {
    if (!viewer_space_button_) return;
    viewer_space_button_.reset();
    force_present_ = true;
}

bool Win32App::on_viewer_button_space(bool down, bool repeated) {
    const auto released = down ? std::nullopt : std::exchange(viewer_space_button_, std::nullopt);
    if (!down && !released) return false;
    force_present_ |= released.has_value();
    if (!maximized_preview_ || (maximized_viewer_motion_ && maximized_viewer_motion_->fade.exiting)
        || ::GetFocus() != hwnd_ || is_any_modal_open() || modal_loop_depth_ > 0
        || drag_mode_ != DragMode::None || frame_seek_press_) return released.has_value();
    const auto& focused = graph_accessibility_focus_;
    if (!focused || viewer_ghost_button(*focused) == PreviewDockButton::None) return released.has_value();
    const auto item = describe_graph_accessibility(*focused);
    if (!item || !item->enabled || !item->focusable || (item->patterns & accessibility::Invoke) == 0u)
        return released.has_value();

    // The HTML buttons hold their active state through Space and click on release.
    if (down) {
        if (!repeated) {
            viewer_space_button_ = *focused;
            graph_accessibility_show_focus_ = true;
            force_present_ = true;
        }
    } else if (released == focused) {
        perform_graph_accessibility(*released, {Command::Invoke});
    }
    return true;
}

bool Win32App::on_graph_checkbox_space(bool down, bool repeated) {
    auto& editor = inline_node_editor_;
    auto& pressed = editor.checkbox_space_press_;
    const auto released = down ? std::nullopt : std::exchange(pressed, std::nullopt);
    if (!down && !released) return false;
    if (::GetFocus() != hwnd_ || maximized_preview_ || is_any_modal_open() || modal_loop_depth_ > 0
        || drag_mode_ != DragMode::None || frame_seek_press_ || editor.edit_) return released.has_value();

    std::optional<InlineNodeEditor::Target> target;
    if (const auto& focused = graph_accessibility_focus_) {
        if (focused->kind == InputField) target = InlineNodeEditor::Target{focused->document, focused->id, focused->part};
    } else if (editor.button_focused_) {
        target = editor.last_field_;
    }
    if (!target) return released.has_value();
    const auto field = editor.locate(*this, *target);
    if (!field || field->icon_toggle || !is_inline_checkbox(*field->input)) return released.has_value();

    // Stock's native HTML checkbox changes on keyup, once for the entire press.
    if (down) {
        if (!repeated) pressed = std::move(target);
    } else if (released == target) {
        editor.choose(*this, *target, *field);
    }
    return true;
}

bool Win32App::on_focused_simple_select_message(const MSG& message) {
    const bool character = message.message == WM_CHAR || message.message == WM_SYSCHAR;
    if (message.hwnd != hwnd_ || (!character && message.message != WM_KEYDOWN && message.message != WM_SYSKEYDOWN))
        return false;
    const auto focused = graph_accessibility_focus_;
    if (!focused || focused->kind != InputField || ::GetFocus() != hwnd_ || inline_node_editor_.edit_
        || startup_splash_active_ || startup_failure_exit_pending_ || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_ || is_any_modal_open() || editor_alert_hwnd_
        || modal_loop_depth_ > 0 || pane_search_.visible() || drag_mode_ != DragMode::None || frame_seek_press_
        || accessibility::native_text_composing(hwnd_)) return false;
    const InlineNodeEditor::Target target{focused->document, focused->id, focused->part};
    const auto field = InlineNodeEditor::locate(*this, target);
    if (!field || !is_simple_select(*field->input)) return false;

    const auto modifiers = query_key_modifiers();
    const bool meta = (::GetKeyState(VK_LWIN) & 0x8000) || (::GetKeyState(VK_RWIN) & 0x8000);
    const WPARAM key = message.wParam;
    if (!character) {
        const bool alt_open = (key == VK_UP || key == VK_DOWN) && modifiers.alt && !modifiers.altgr;
        const bool f4_open = key == VK_F4 && !modifiers.alt && !modifiers.ctrl;
        if (alt_open || f4_open) {
            if (alt_open) suppress_next_alt_menu_ = true;
            perform_graph_accessibility(*focused, {Command::Invoke});
            return true;
        }
        // React Flow suppresses canvas deletion and selection keys when a Select owns focus.
        if (!maximized_preview_ && !modifiers.alt
            && (key == VK_DELETE || key == VK_BACK || (key == VK_ESCAPE && !modifiers.ctrl))) return true;
    }
    // Chromium exposes translated Ctrl+Alt text as AltGraph, separate from command modifiers.
    const bool alt_graph_character = character && modifiers.ctrl && modifiers.alt;
    if (!modifiers.unmodified_or_shift() && !alt_graph_character) return false;

    if (!character && !select_navigation_key(key)) {
        // Stock's maximized image handler receives F even when the focused element is a select.
        if (meta || (maximized_preview_ && key == 'F')) return false;
        if (key != VK_RETURN && key != VK_SPACE && !select_printable_key(key)) return false;
        ::TranslateMessage(&message);
        return true;
    }
    if (!character) {
        // The wide seek bar's window handler takes precedence over the browser's default select action.
        if (maximized_preview_ && frame_seek_key(key, modifiers.shift)) return true;
        if (modifiers.shift || meta) return true;
    }

    // Chromium stamps translated Windows keyboard events when it receives them.
    const auto now = ::GetTickCount64();
    const bool same_session = simple_select_typing_ && simple_select_typing_->owner == *focused
        && simple_select_typing_->view_ticket == maximized_view_ticket_;
    const auto ch = static_cast<wchar_t>(key);
    if (character) {
        if (meta) return false;
        if (ch == L'\r' || (ch == L' ' && (!same_session || !simple_select_typing_->session.active(now)))) {
            perform_graph_accessibility(*focused, {Command::Invoke});
            return true;
        }
        if (!SimpleSelectTypeAhead::accepts_character(ch)) return false;
    }

    const auto state = InlineNodeEditor::choice_state(*this, target);
    if (!state) return true;
    const auto& input = *field->input;
    const auto* option = inline_dropdown_display_option(input, field->effective);
    const auto selected = option ? std::optional{static_cast<size_t>(option - input.options.data())} : std::nullopt;
    std::optional<size_t> next;
    if (!character) {
        next = navigate_simple_select(input, *state, selected, key);
    } else {
        if (!same_session) simple_select_typing_.emplace(SimpleSelectTyping{*focused, maximized_view_ticket_, {}});
        next = simple_select_typing_->session.match(ch, now, selected, input.options.size(), [&](size_t i) {
            return select_option_enabled(*state, i) ? accessible_text(input.options[i].label) : std::wstring{};
        });
    }
    if (next && next != selected) InlineNodeEditor::choose_option(*this, target, input.options[*next].value);
    return true;
}

bool Win32App::on_comparison_split_key(WPARAM vk) {
    if ((vk != VK_LEFT && vk != VK_RIGHT) || !graph_accessibility_focus_
        || graph_accessibility_focus_->kind != CompareSplit || ::GetFocus() != hwnd_
        || modal_loop_depth_ > 0 || drag_mode_ != DragMode::None || frame_seek_press_) return false;
    const auto focus = *graph_accessibility_focus_;
    const auto item = describe_graph_accessibility(focus);
    if (!item || !item->enabled || item->read_only || item->offscreen) return false;
    const auto& store = controller_.store();
    const auto* node = store.find_node(focus.id);
    if (!node) return false;

    // Consecutive key messages can arrive before the next card is rendered.
    const double split = comparison_split_value(*node);
    const double next = std::clamp(split + (vk == VK_LEFT ? -0.01 : 0.01), 0.0, 1.0);
    if (next != split) {
        commit_comparison_split(focus.id, next);
        if (::UiaClientsAreListening()) {
            if (const auto* updated = store.find_node(focus.id)) {
                graph_accessibility_.range_value_changed(focus, item->number,
                    std::round(100.0 * comparison_split_value(*updated)));
            }
        }
    }
    return true;
}

bool Win32App::on_graph_accessibility_key(WPARAM vk, bool shift, bool repeated) {
    if (::GetFocus() != hwnd_ || is_any_modal_open() || modal_loop_depth_ > 0
        || drag_mode_ != DragMode::None || frame_seek_press_) return false;
    auto focused = graph_accessibility_focus_;
    if (!focused && !maximized_preview_ && chrome_.focused_note_link
        && (vk == VK_TAB || vk == VK_RETURN || vk == VK_SPACE || vk == VK_ESCAPE)) {
        const auto& link = *chrome_.focused_note_link;
        focused = Key{NoteLink, link.node_id, static_cast<int>(link.link_index), controller_.store().document_id()};
    }
    if (!maximized_preview_ && focused && focused->kind == NoteLink && vk == VK_ESCAPE)
        return focus_graph_accessibility({}, false);
    if (vk == VK_TAB && !maximized_preview_) {
        auto key = focused ? focused : take_graph_pointer_tab_key();
        auto& editor = inline_node_editor_;
        bool slider_thumb = false;
        if (editor.slider_track_focused_ && editor.last_field_) {
            const auto& target = *editor.last_field_;
            key = Key{InputField, target.node, target.input, target.document};
            slider_thumb = true;
            if (!editor.finish_for_command(*this, false)) return true;
        } else if (!graph_accessibility_show_focus_ && editor.button_focused_ && editor.last_field_) {
            const auto& target = *editor.last_field_;
            if (!key || key->kind != InputChoice) key = Key{InputField, target.node, target.input, target.document};
            editor.close(*this, false);
        }
        if (key && !graph_accessibility_show_focus_ && (key->kind == RenameNode || key->kind == OutputEye)) {
            key->kind = GraphNode;
            key->part = 0;
        }
        const bool leaving_note_link = key && key->kind == NoteLink;
        const bool moved = advance_graph_tab(
            key ? std::optional{GraphTabStop{std::move(*key), slider_thumb}} : std::nullopt, shift);
        if (!moved && leaving_note_link) focus_graph_accessibility({}, false);
        return moved;
    }
    if (focused && is_focused_inline_slider_track(*focused)) {
        auto& editor = inline_node_editor_;
        if (vk == VK_RETURN || vk == VK_SPACE) return true;
        if (editor.on_slider_key(*this, vk)) {
            if (vk == VK_ESCAPE) focus_graph_accessibility({}, false);
            return true;
        }
    }
    if (vk == VK_TAB) {
        auto roots = graph_accessibility_children({}, false);
        for (auto& root : roots) {
            if (root.kind == InputField) {
                if (auto entry = graph_choice_tab_stop(root, focused ? &*focused : nullptr)) root = std::move(*entry);
            }
        }
        // From the dialog surface, FocusLock starts at the first control in either direction.
        if (shift && focused) std::reverse(roots.begin(), roots.end());
        const auto current = focused ? std::find(roots.begin(), roots.end(), *focused) : roots.end();
        const auto focus_control = [&](const Key& entry) {
            return entry.kind == FrameControl ? focus_graph_tab_stop({entry}) : focus_graph_accessibility(entry, false);
        };
        for (auto next = current == roots.end() ? roots.begin() : std::next(current); next != roots.end(); ++next)
            if (focus_control(*next)) return true;
        for (const auto& entry : roots)
            if (focus_control(entry)) break;
        return true;
    }
    const bool context_menu = vk == VK_APPS;
    if (context_menu && !maximized_preview_ && !chrome_.canvas_interaction_locked) {
        const auto& store = controller_.store();
        const auto* node = focused && focused->kind == GraphNode && focused->document == store.document_id()
            ? store.find_node(focused->id) : nullptr;
        if (chrome_.marquee_selection_revision == store.selection_revision() && (!focused || (node && node->selected))) {
            const auto bounds = intersect(project_selected_nodes_bounds(synced_scene_geometry(), store,
                canvas_screen_viewport()), canvas_bounds());
            if (bounds.valid()) {
                const RECT client = native_rect(bounds);
                POINT point{client.left, client.bottom - 1};
                ::ClientToScreen(hwnd_, &point);
                show_selected_nodes_context_menu(point, true);
                return true;
            }
        }
    }
    if (!focused) return false;
    if (vk == VK_SPACE && maximized_preview_ && viewer_ghost_button(*focused) != PreviewDockButton::None)
        return on_viewer_button_space(true, repeated);
    const bool decrease = vk == VK_LEFT || vk == VK_DOWN;
    const bool arrow = decrease || vk == VK_RIGHT || vk == VK_UP;
    if (arrow && (focused->kind == NoteMode || focused->kind == NoteLink)) return false;
    const bool field_menu = context_menu && focused->kind == InputField;
    preview::PaneRect projected{};
    const auto item = describe_graph_accessibility(*focused, field_menu ? &projected : nullptr);
    if (!item || !item->enabled || !item->focusable) return false;
    if (context_menu && focused->kind == FrameControl && !item->offscreen) {
        const auto [x, y] = maximized_viewer_layout_point(
            (static_cast<float>(item->bounds.left) + static_cast<float>(item->bounds.right)) * 0.5f,
            (static_cast<float>(item->bounds.top) + static_cast<float>(item->bounds.bottom)) * 0.5f);
        if (show_frame_seek_context_menu(x, y)) return true;
    }
    if (context_menu && !focused->id.empty() && !item->offscreen) {
        if (!maximized_preview_ && (focused->kind == GraphEdge || focused->kind == EdgeRemove)) {
            if (chrome_.canvas_interaction_locked) return false;
            const auto& store = controller_.store();
            const auto& paths = synced_scene_geometry().edges();
            const auto path = std::ranges::find_if(paths, [&](const EdgeGeometryEntry& entry) {
                return store.edges()[entry.edge_index].id == focused->id;
            });
            if (path == paths.end()) return false;
            const auto viewport = canvas_screen_viewport();
            POINT point{
                std::clamp(static_cast<LONG>(std::lround(viewport.world_to_screen_x(path->center_x))),
                    item->bounds.left, item->bounds.right - 1),
                std::clamp(static_cast<LONG>(std::lround(viewport.world_to_screen_y(path->center_y))),
                    item->bounds.top, item->bounds.bottom - 1),
            };
            ::ClientToScreen(hwnd_, &point);
            show_edge_context_menu(focused->id, path->center_x, path->center_y, point);
            return true;
        }
        if (field_menu) {
            const auto index = controller_.store().find_node_index(focused->id);
            const auto visible = intersect(projected, frame_seek_bounds());
            const float x = visible.center_x();
            const float y = visible.center_y();
            const auto field = index && visible.valid() ? inline_field_at(*index, x, y) : std::nullopt;
            if (field && field->input->id == focused->part) {
                if (auto point = keyboard_field_menu_anchor(*field->input, projected, visible, frame_seek_scale())) {
                    POINT screen = maximized_viewer_presented_point(static_cast<float>(point->x), static_cast<float>(point->y));
                    ::ClientToScreen(hwnd_, &screen);
                    if (show_inline_field_context_menu(*index, x, y, screen)) return true;
                }
            }
        }
        if (maximized_preview_) return false;
        POINT point{item->bounds.left, item->bounds.bottom};
        ::ClientToScreen(hwnd_, &point);
        show_node_context_menu(focused->id, point, true);
        return true;
    }
    if (vk == VK_RETURN || vk == VK_SPACE) {
        // React Flow's pan shortcut consumes plain Space on the inline preview buttons.
        if (vk == VK_SPACE && !shift && !maximized_preview_
            && (focused->kind == MaximizeImage || (focused->kind == CompareButton
                && (focused->part == static_cast<int>(PreviewDockButton::Backdrop)
                    || focused->part == static_cast<int>(PreviewDockButton::Swap))))) return true;
        if (focused->kind == MaximizeImage
            || (maximized_preview_ && viewer_ghost_button(*focused) != PreviewDockButton::None)) {
            graph_accessibility_show_focus_ = true;
            force_present_ = true;
        }
        if (focused->kind == EdgeRemove) {
            const auto& store = controller_.store();
            const auto elevated = [&]() -> std::optional<bool> {
                if (store.document_id() != focused->document) return std::nullopt;
                const auto& paths = synced_scene_geometry().edges();
                const auto path = std::ranges::find_if(paths, [&](const EdgeGeometryEntry& entry) {
                    return store.edges()[entry.edge_index].id == focused->id;
                });
                if (path == paths.end()) return std::nullopt;
                return graph_edge_elevated(*path, store, chrome_);
            };
            const auto before = elevated();
            if (!before.has_value()) return true;
            perform_graph_accessibility(item->parent, {Command::Invoke});
            if (graph_accessibility_focus_ != focused) return true;
            // React Flow replaces the focused SVG child when its parent changes layers.
            if (elevated() != before) {
                focus_graph_accessibility({}, false);
            } else if (vk == VK_RETURN) {
                perform_graph_accessibility(*focused, {Command::Invoke});
            }
            return true;
        }
        if (vk == VK_SPACE && focused->kind == CollapseNode) return true;
        if (item->type == UIA_CheckBoxControlTypeId) return true;
        if (vk == VK_SPACE && !maximized_preview_ && focused->kind == InputField
            && item->type == UIA_ComboBoxControlTypeId) {
            const auto* node = controller_.store().find_node(focused->id);
            const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
            const auto* input = schema ? schema->find_input(focused->part) : nullptr;
            // React Flow's document-wide pan shortcut consumes Space on list dropdown buttons.
            if (input && inline_dropdown_use_list(*input)) return true;
        }
        if (focused->kind == InputChoice && item->type == UIA_TabItemControlTypeId) {
            if (maximized_preview_) return true; // Stock changes these controlled tabs on pointer-down.
            const auto* node = controller_.store().find_node(focused->id);
            if (node && !node->selected) {
                perform_graph_accessibility({GraphNode, focused->id, 0, focused->document}, {Command::Invoke});
            }
            return true;
        }
        if ((item->patterns & accessibility::Invoke) != 0u) {
            perform_graph_accessibility(*focused, {Command::Invoke});
            return true;
        }
        if ((item->patterns & accessibility::Toggle) != 0u) {
            perform_graph_accessibility(*focused, {Command::Toggle});
            return true;
        }
        return focused->kind != GraphNode && focused->kind != GraphEdge;
    }
    if (vk == VK_ESCAPE && !maximized_preview_) {
        // Stock's read-only path input keeps focus and does not unselect the graph on Escape.
        if (focused->kind == InputField && item->type == UIA_EditControlTypeId && item->read_only) {
            const auto* node = controller_.store().find_node(focused->id);
            const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
            const auto* input = schema ? schema->find_input(focused->part) : nullptr;
            if (input && (input->kind == "file" || input->kind == "directory")) return true;
        }
        if (!chrome_.canvas_interaction_locked) {
            AuthoringAction nodes;
            nodes.kind = AuthoringAction::Kind::SelectNodes;
            AuthoringAction edge;
            edge.kind = AuthoringAction::Kind::SelectEdge;
            dispatch_authoring_actions({nodes, edge});
        }
        focus_graph_accessibility({}, false);
        return true;
    }
    if (focused->kind != CompareSplit && (item->patterns & accessibility::RangeValue) != 0u && !item->read_only
        && (arrow || vk == VK_HOME || vk == VK_END)) {
        const double delta = shift ? item->large_step : item->small_step;
        const double value = vk == VK_HOME ? item->minimum : vk == VK_END ? item->maximum
            : std::clamp(item->number + (decrease ? -delta : delta), item->minimum, item->maximum);
        perform_graph_accessibility(*focused, {Command::SetNumberValue, value});
        return true;
    }
    if ((arrow || vk == VK_HOME || vk == VK_END) && focused->kind == InputChoice) {
        const InlineNodeEditor::Target target{focused->document, focused->id, focused->part};
        if (const auto field = InlineNodeEditor::locate(*this, target)) {
            inline_node_editor_.focused_option_ = static_cast<size_t>(focused->detail);
            if (inline_node_editor_.on_choice_key(*this, vk, target, *field)
                && item->type != UIA_TabItemControlTypeId) {
                auto next = *focused;
                next.detail = static_cast<int>(inline_node_editor_.focused_option_);
                if (focus_graph_accessibility(next, true)) graph_accessibility_.selection_changed(next);
            }
        }
        return true;
    }
    // A Collapse button leaves arrow keys available to its React Flow node wrapper.
    return arrow && !maximized_preview_ && focused->kind != GraphNode
        && focused->kind != GraphEdge && focused->kind != CollapseNode;
}

const accessibility::Key* Win32App::comparison_select_focus_key() const noexcept {
    const auto& focus = graph_accessibility_focus_;
    if (!focus || focus->kind != CompareButton || (!maximized_preview_ && !graph_accessibility_show_focus_)
        || !is_comparison_select(static_cast<PreviewDockButton>(focus->part))) return nullptr;
    return &*focus;
}

std::optional<Win32App::ComparisonSelect> Win32App::focused_comparison_select() const {
    if (comparison_select_in_menu_) return comparison_select_in_menu_;
    const auto* key = comparison_select_focus_key();
    const auto& store = controller_.store();
    if (!key || ::GetFocus() != hwnd_ || is_any_modal_open() || key->document != store.document_id()) return std::nullopt;
    const auto button = static_cast<PreviewDockButton>(key->part);
    if (maximized_preview_) {
        if (inline_cards_.empty() || inline_cards_.front().node_id != key->id) return std::nullopt;
        const auto& layout = inline_cards_.front().layout;
        return ComparisonSelect{layout.node_index, layout.layout_output_id, button, true};
    }
    const auto index = store.find_node_index(key->id);
    if (!index) return std::nullopt;
    return ComparisonSelect{*index, key->detail, button, false};
}

void Win32App::focus_inline_comparison_split(const InlineCard& card) {
    const Key key{CompareSplit, card.node_id, 0, controller_.store().document_id(), card.layout.layout_output_id};
    if (graph_accessibility_focus_ != key) focus_graph_accessibility(key, false, false);
}

void Win32App::graph_accessibility_pointer_focus(POINT point) {
    force_present_ |= comparison_select_focus_key() != nullptr;
    const auto keyboard_visible = graph_accessibility_show_focus_ && graph_accessibility_focus_
            && (graph_accessibility_focus_->kind == CollapseNode
                || (maximized_preview_ && viewer_ghost_button(*graph_accessibility_focus_) != PreviewDockButton::None))
        ? std::move(graph_accessibility_focus_) : std::nullopt;
    if (graph_accessibility_show_focus_) force_present_ = true;
    inline_node_editor_.checkbox_space_press_.reset();
    simple_select_typing_.reset();
    graph_accessibility_show_focus_ = false;
    graph_accessibility_focus_.reset();
    graph_pointer_tab_anchor_.reset();
    if (!maximized_preview_ && input_hint_ && input_hint_->from_focus) clear_input_hint();
    const bool listening = ::UiaClientsAreListening() != FALSE;
    const bool resolve_now = listening || maximized_preview_;
    std::optional<std::pair<double, double>> node_offset;
    auto key = graph_accessibility_hit(point, resolve_now ? nullptr : &node_offset);
    if (key && key->kind != 0u) {
        if (resolve_now || keyboard_visible == key) {
            const auto item = describe_graph_accessibility(*key);
            if (!item || !item->focusable || !item->enabled) key.reset();
        }
        if (key) {
            graph_accessibility_show_focus_ = keyboard_visible == key;
            if (resolve_now || graph_accessibility_show_focus_) graph_accessibility_focus_ = std::move(*key);
            else graph_pointer_tab_anchor_ = GraphPointerTabAnchor{
                std::move(*key), node_offset, controller_.store().layout_revision()};
        }
    }
    if (maximized_preview_) update_focused_input_hint();
    force_present_ |= comparison_select_focus_key() != nullptr;
    if (listening) graph_accessibility_.focus_changed(graph_accessibility_focus_.value_or(Key{}));
}

void Win32App::focus_canvas_node_from_pointer(std::string_view node_id) {
    // An ordinary card press focuses its wrapper, including presses on the renameable title.
    graph_accessibility_show_focus_ = false;
    graph_pointer_tab_anchor_.reset();
    graph_accessibility_focus_ = Key{GraphNode, std::string(node_id), 0, controller_.store().document_id()};
    graph_accessibility_.focus_changed(*graph_accessibility_focus_);
}

bool Win32App::can_nudge_canvas_selection() const {
    if (::GetFocus() != hwnd_) return false;
    const auto& store = controller_.store();
    const auto* focus = graph_accessibility_focus_ ? &*graph_accessibility_focus_ : nullptr;
    if (!focus && graph_pointer_tab_anchor_) {
        const auto& key = graph_pointer_tab_anchor_->key;
        if (key.kind != CollapseNode) return false;
        focus = &key;
    }
    if (!focus) {
        // Stock focuses the retained marquee rectangle when it is created.
        return chrome_.marquee_selection_revision == store.selection_revision() && store.has_selection();
    }
    if (focus->document != store.document_id() || (focus->kind != GraphNode && focus->kind != CollapseNode)) {
        return false;
    }
    const auto* node = store.find_node(focus->id);
    return node && node->selected && !node->is_locked;
}

void Win32App::append_graph_accessibility_focus(FrameScene& scene) {
    if (!graph_accessibility_focus_ || !graph_accessibility_show_focus_ || ::GetFocus() != hwnd_
        || drag_mode_ != DragMode::None) return;
    const auto& focus = *graph_accessibility_focus_;
    if (focus.kind == ToastClose) return; // Painted with its foreground overlay.
    if (focus.kind == CompareButton && is_comparison_select(static_cast<PreviewDockButton>(focus.part))) return;
    if (maximized_preview_ && viewer_ghost_button(focus) != PreviewDockButton::None) return;
    if (focus.kind == FooterMode || focus.kind == FooterModeChoice || focus.kind == EdgeRemove || focus.kind == NoteLink
        || is_focused_inline_slider_track(focus)) return;
    if (focus.kind == GraphNode) {
        const auto* node = controller_.store().find_node(focus.id);
        // React Flow suppresses the outline on the custom regular-node wrapper.
        if (node && !is_note_schema(node->schema_id) && !is_breakpoint_node(*node)) return;
    }
    preview::PaneRect projected{};
    float control_border_px = 0.0f;
    const auto state = describe_graph_accessibility(focus, &projected, &control_border_px, true);
    if (!state) return;
    if (focus.kind == CollapseNode) {
        if (state->enabled) {
            append_chakra_focus_shadow(scene, projected, static_cast<float>(canvas_screen_viewport().zoom), 6.0f);
        }
        return;
    }
    if (state->offscreen) return;
    if (state->type == UIA_CheckBoxControlTypeId) {
        if (state->enabled) append_inline_checkbox_focus(scene, projected, static_cast<float>(canvas_screen_viewport().zoom));
        return;
    }
    if (focus.kind == InputField && state->type == UIA_ComboBoxControlTypeId) {
        const auto* node = controller_.store().find_node(focus.id);
        const auto* schema = node ? editor_catalog().find(node->schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(focus.part) : nullptr;
        if (input && is_inline_dropdown_trigger(*input)) {
            if (state->enabled && state->focusable) {
                const bool modal = maximized_preview_.has_value();
                const float zoom = modal ? frame_seek_scale() : static_cast<float>(canvas_screen_viewport().zoom);
                append_inline_dropdown_focus(scene, *input, projected, zoom, control_border_px, resolved_theme_, modal);
            }
            return;
        }
    }
    const auto& r = state->bounds;
    const auto& accent = resolved_theme_.accent;
    const RectInstance outline{
        {static_cast<float>(r.left), static_cast<float>(r.top), static_cast<float>(r.right), static_cast<float>(r.bottom)},
        {0.0f, 0.0f, 0.0f, 0.0f}, {accent.r, accent.g, accent.b, 1.0f},
        {3.0f * shell_scale(), 2.0f * shell_scale(), 1.0f, 0.0f}};
    (maximized_preview_ ? scene.chrome_rects : scene.canvas_rects).push_back(outline);
}

void Win32App::notify_graph_progress_values(const ExecutionSnapshot& previous, const ExecutionSnapshot& next) {
    if (previous.revision == next.revision || next.frame_preview || previous.frame_preview
        || next.exec_status == ExecutionStatus::Ready || previous.exec_status == ExecutionStatus::Ready
        || previous.document_revision != next.document_revision || next.document_revision != preview_host_.document_revision()
        || maximized_preview_ || !::UiaClientsAreListening()) return;
    const auto document = controller_.store().document_id();
    for (const auto& [node, progress] : next.node_progress) {
        if (!progress.has_progress) continue;
        const auto before = previous.node_progress.find(node);
        if (before != previous.node_progress.end() && before->second.has_progress
            && before->second.progress != progress.progress) {
            graph_accessibility_.range_value_changed({NodeProgress, node, 0, document},
                before->second.progress * 100.0, progress.progress * 100.0);
        }
    }
}

void Win32App::update_graph_accessibility_events() {
    const auto& store = controller_.store();
    const auto document = store.document_id();
    if (graph_accessibility_focus_ && graph_accessibility_focus_->document != document)
        graph_accessibility_focus_.reset();
    const bool modal = maximized_preview_.has_value();
    const bool mode_open = node_footer_input_.menu_open_;
    const auto mode_highlight = node_footer_input_.highlighted_;
    const bool menu_changed = std::exchange(graph_accessibility_mode_menu_, mode_open) != mode_open;
    const bool highlight_changed = std::exchange(graph_accessibility_mode_highlight_, mode_highlight) != mode_highlight;
    const bool seek_changed = std::exchange(graph_accessibility_seek_revision_, chrome_.seek_layout_revision())
        != chrome_.seek_layout_revision();
    const uint64_t progress_rev = scene_geometry_.progress_layout_revision();
    const bool progress_changed = std::exchange(graph_accessibility_progress_revision_, progress_rev)
        != progress_rev;
    const bool document_changed = std::exchange(graph_accessibility_document_, document) != document;
    const bool layout_changed = std::exchange(graph_accessibility_layout_revision_, store.layout_revision())
        != store.layout_revision();
    const bool inventory_changed = std::exchange(measured_maximized_preview_inventory_revision_, image_inventory_revision_)
        != image_inventory_revision_;
    if (document_changed) {
        measured_maximized_preview_openers_.clear();
    } else if (layout_changed || inventory_changed) {
        std::erase_if(measured_maximized_preview_openers_, [&](const Key& opener) {
            const auto* node = store.find_node(opener.id);
            if (!node || node->is_collapsed) return true;
            if (!inventory_changed) return false;
            const auto image = std::ranges::find(image_inventory_, opener.id, &preview::NodePreviewInventory::node_id);
            if (image == image_inventory_.end()) return true;
            return node->schema_id != kImageViewerSchemaId
                && std::ranges::find(image->outputs, opener.detail) == image->outputs.end();
        });
    }
    const bool modal_changed = std::exchange(graph_accessibility_modal_, modal) != modal;
    const bool listening = ::UiaClientsAreListening() != FALSE;
    const std::string_view current_backdrop_label = preview_backdrop_label();
    const bool backdrop_label_changed = current_backdrop_label != graph_accessibility_backdrop_label_;
    const std::string_view size_caption = modal ? std::string_view(modal_preview_size_caption_) : std::string_view{};
    const bool size_caption_changed = size_caption != graph_accessibility_viewer_size_caption_;
    if (listening) {
        const auto canvas = modal ? preview::PaneRect{} : canvas_bounds();
        uint64_t preview_signature = 14695981039346656037ull;
        const auto mix_preview = [&](uint64_t value) noexcept {
            preview_signature = (preview_signature ^ value) * 1099511628211ull;
        };
        if (modal) {
            mix_preview(modal_preview_info_.has_image);
            mix_preview(!size_caption.empty());
            if (!inline_cards_.empty()) {
                const auto& card = inline_cards_.front();
                mix_preview(card.layout.node_index);
                mix_preview(card.controls.pick_a.valid());
                mix_preview(card.comparison_split.hit.valid());
            }
        } else {
            // The scene already decided which images and comparison split are drawable.
            for (const auto& visual : chrome_.inline_previews) {
                const std::array bounds{visual.comparison.pick_a, visual.comparison.swap, visual.comparison.pick_b,
                    drawn_preview_backdrop(visual), visual.draws.empty() ? preview::PaneRect{} : visual.maximize_button,
                    visual.comparison_split.hit};
                uint64_t visible = 0u;
                for (const auto& shape : bounds) {
                    visible = (visible << 1u) | static_cast<uint64_t>(intersect(shape, canvas).valid());
                }
                if (visible == 0u) continue;
                mix_preview(visual.node_index);
                mix_preview(static_cast<uint64_t>(visual.layout_output_id));
                mix_preview(visible);
            }
        }
        const bool previews_changed = graph_accessibility_preview_signature_ != preview_signature;
        graph_accessibility_preview_signature_ = preview_signature;
        if (document_changed || layout_changed || modal_changed || previews_changed || menu_changed || seek_changed || progress_changed
            || chrome_.dpi_scale != last_submitted_.dpi_scale
            || (!modal && drag_mode_ == DragMode::None && controller_.viewport() != last_submitted_.viewport)) {
            graph_accessibility_.structure_changed();
        }
        if (backdrop_label_changed && !document_changed && !modal_changed
            && !graph_accessibility_backdrop_label_.empty()) {
            const std::wstring previous = accessible_text(graph_accessibility_backdrop_label_);
            const std::wstring current = accessible_text(current_backdrop_label);
            const int background = static_cast<int>(PreviewDockButton::Backdrop);
            if (modal && preview_modal_.visible) {
                graph_accessibility_.name_changed({ViewerButton, {}, background, document}, previous, current);
            } else if (!modal) {
                for (const auto& visual : chrome_.inline_previews) {
                    if (!intersect(drawn_preview_backdrop(visual), canvas).valid()) continue;
                    graph_accessibility_.name_changed({CompareButton, store.nodes()[visual.node_index].id,
                        background, document, visual.layout_output_id}, previous, current);
                }
            }
        }
        if (size_caption_changed && !document_changed && !modal_changed
            && !size_caption.empty() && !graph_accessibility_viewer_size_caption_.empty()) {
            graph_accessibility_.name_changed({ViewerButton, {}, static_cast<int>(PreviewDockButton::Actual), document},
                accessible_text(graph_accessibility_viewer_size_caption_), accessible_text(size_caption));
        }
    } else {
        // Provider queries use live layout. The first frame with a listener establishes a new event baseline.
        graph_accessibility_preview_signature_.reset();
    }
    if (backdrop_label_changed) graph_accessibility_backdrop_label_.assign(current_backdrop_label);
    if (size_caption_changed) graph_accessibility_viewer_size_caption_.assign(size_caption);
    if ((menu_changed || highlight_changed) && ::GetFocus() == hwnd_ && node_footer_input_.focus_) {
        const auto& mode = *node_footer_input_.focus_;
        if (mode_open && mode_highlight) {
            if (listening) {
                graph_accessibility_.focus_changed({FooterModeChoice, mode.node, static_cast<int>(*mode_highlight), document});
            }
        } else if (!mode_open) {
            const Key anchor{FooterMode, mode.node, 0, document};
            if (graph_accessibility_focus_ && graph_accessibility_focus_->kind == FooterModeChoice)
                graph_accessibility_focus_ = anchor;
            if (listening) graph_accessibility_.focus_changed(anchor);
        }
    }
    const bool changed = std::exchange(graph_accessibility_selection_revision_, store.selection_revision())
        != store.selection_revision();
    const bool edge_changed = chrome_.edge_selection_revision() != last_submitted_.edge_selection_revision;
    if (!listening || modal || (!changed && !edge_changed)) return;
    const auto& nodes = store.selected_node_indices();
    const auto edges = chrome_.selected_edge_ids();
    if (nodes.size() == 1u && edges.empty()) {
        graph_accessibility_.selection_changed({GraphNode, store.nodes()[nodes.back()].id, 0, document});
    } else if (nodes.empty() && edges.size() == 1u) {
        graph_accessibility_.selection_changed({GraphEdge, edges.front(), 0, document});
    } else {
        graph_accessibility_.selection_changed({});
    }
}

} // namespace cn::app
