#include "platform/inline_node_editor.hpp"

#include "platform/edit_cue.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_window_messages.hpp"

#include "core/migrations.hpp"
#include "platform/inline_dropdown_popup.hpp"
#include "platform/native_edit_text.hpp"
#include "platform/win32_app.hpp"
#include "render/node_widget_resize.hpp"
#include "render/note_node.hpp"

#include <commctrl.h>
#include <icu.h>
#include <windowsx.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr UINT_PTR kDraftTimer = 0x73E0;
constexpr UINT_PTR kNumberStepperTimer = 0x73E1;
constexpr UINT_PTR kInvalidCharacterTimer = 0x73E2;
// Stock TextInput.tsx clears its invalid-character tooltip after 5 seconds.
constexpr UINT kInvalidCharacterHintMs = 5000;
constexpr UINT_PTR kEditContextMenuSubclass = 2;
constexpr UINT kDraftCommitDelayMs = 500;
constexpr UINT kNumberRepeatDelayMs = 300;
constexpr UINT kNumberRepeatIntervalMs = 50;
constexpr int kImageNameLimit = 64;
constexpr COLORREF kNoteEditBackground = RGB(255, 255, 170); // #ffffaa sticky-note yellow
constexpr COLORREF kNoteEditForeground = RGB(26, 32, 44);    // gray.800 #1A202C
constexpr COLORREF kNoteEditPlaceholder = RGB(223, 179, 73); // the resting note's #d69e2e at 78 % over #ffffaa
// Bitwise AND mask for R2_MASKPEN over #FFFFAA paper with #1A202C foreground text:
//   #FFFFAA & #9AE6FF = #9AE6AA (crisp green.200 mint ruled line)
//   #1A202C & #9AE6FF = #1A202C (text ink remains bit-for-bit untouched)
constexpr COLORREF kNoteRuleMaskColor = RGB(0x9A, 0xE6, 0xFF);
constexpr wchar_t kNoteEditSubclassProp[] = L"ChaiNNerNoteEditSub";

struct NoteEditSubclassState {
    WNDPROC orig_proc = nullptr;
    float zoom = 1.0f;
};

// Stock's note Textarea scrolls with overflowY auto: the bar shows only while the text overflows.
void fit_note_scrollbar(HWND hwnd) noexcept {
    RECT fmt{};
    ::SendMessageW(hwnd, EM_GETRECT, 0, reinterpret_cast<LPARAM>(&fmt));
    const HDC dc = ::GetDC(hwnd);
    if (!dc) return;
    TEXTMETRICW tm{};
    const HGDIOBJ old_font = ::SelectObject(dc, reinterpret_cast<HFONT>(::SendMessageW(hwnd, WM_GETFONT, 0, 0)));
    const BOOL got_tm = ::GetTextMetricsW(dc, &tm);
    ::SelectObject(dc, old_font);
    ::ReleaseDC(hwnd, dc);
    if (!got_tm || tm.tmHeight <= 0) return;
    const auto lines = static_cast<LONG>(::SendMessageW(hwnd, EM_GETLINECOUNT, 0, 0));
    const bool overflows = lines * tm.tmHeight > fmt.bottom - fmt.top;
    const bool shown = (::GetWindowLongPtrW(hwnd, GWL_STYLE) & WS_VSCROLL) != 0;
    if (overflows != shown) ::ShowScrollBar(hwnd, SB_VERT, overflows);
}

LRESULT CALLBACK note_edit_subclass_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    auto* state = reinterpret_cast<NoteEditSubclassState*>(::GetPropW(hwnd, kNoteEditSubclassProp));
    if (!state || !state->orig_proc) {
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    const WNDPROC orig = state->orig_proc;
    if (msg == WM_NCDESTROY) {
        ::RemovePropW(hwnd, kNoteEditSubclassProp);
        ::SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(orig));
        delete state;
        return ::CallWindowProcW(orig, hwnd, msg, wparam, lparam);
    }

    const LRESULT res = ::CallWindowProcW(orig, hwnd, msg, wparam, lparam);

    if (msg == WM_PAINT) {
        const bool hid_caret = (::HideCaret(hwnd) != FALSE);
        if (HDC dc = ::GetDC(hwnd)) {
            RECT client{};
            RECT fmt{};
            ::GetClientRect(hwnd, &client);
            ::SendMessageW(hwnd, EM_GETRECT, 0, reinterpret_cast<LPARAM>(&fmt));
            HFONT cur_font = reinterpret_cast<HFONT>(::SendMessageW(hwnd, WM_GETFONT, 0, 0));
            HGDIOBJ old_font = cur_font ? ::SelectObject(dc, cur_font) : nullptr;
            TEXTMETRICW tm{};
            const BOOL got_tm = ::GetTextMetricsW(dc, &tm);
            if (old_font) ::SelectObject(dc, old_font);

            const int line_h = (got_tm && tm.tmHeight > 0)
                ? tm.tmHeight
                : std::max(12, static_cast<int>(std::lround(18.0f * state->zoom)));
            const int pen_w = std::max(1, static_cast<int>(std::lround(state->zoom)));
            if (HPEN pen = ::CreatePen(PS_SOLID, pen_w, kNoteRuleMaskColor)) {
                const int old_rop = ::SetROP2(dc, R2_MASKPEN);
                HGDIOBJ old_pen = ::SelectObject(dc, pen);
                const int top_y = (fmt.bottom > fmt.top) ? fmt.top : client.top;
                for (int y = top_y + line_h - (pen_w / 2); y < client.bottom; y += line_h) {
                    if (y >= client.top) {
                        ::MoveToEx(dc, client.left, y, nullptr);
                        ::LineTo(dc, client.right, y);
                    }
                }
                ::SelectObject(dc, old_pen);
                ::SetROP2(dc, old_rop);
                ::DeleteObject(pen);
            }
            ::ReleaseDC(hwnd, dc);
        }
        if (hid_caret) {
            ::ShowCaret(hwnd);
        }
    } else if (msg == WM_VSCROLL || msg == WM_MOUSEWHEEL || msg == EM_SCROLL || msg == EM_LINESCROLL
               || msg == WM_CHAR || msg == WM_KEYDOWN || msg == WM_PASTE || msg == WM_CUT
               || msg == WM_CLEAR || msg == WM_UNDO || msg == WM_SETTEXT
               || msg == WM_IME_COMPOSITION || msg == WM_IME_ENDCOMPOSITION
               || msg == WM_LBUTTONUP
               || (msg == WM_MOUSEMOVE && (wparam & MK_LBUTTON) != 0)) {
        // Trigger a coalesced non-erasing repaint so ruled lines stay continuous during
        // incremental native EDIT typing, IME composition, selection, and scrolling.
        ::InvalidateRect(hwnd, nullptr, FALSE);
    }
    if (msg == WM_CHAR || msg == WM_KEYDOWN || msg == WM_PASTE || msg == WM_CUT || msg == WM_CLEAR || msg == WM_UNDO
        || msg == WM_SETTEXT || msg == WM_IME_ENDCOMPOSITION || msg == WM_SIZE || msg == WM_SETFONT) {
        fit_note_scrollbar(hwnd);
    }
    return res;
}

void attach_note_edit_ruled_lines(HWND edit, float zoom) noexcept {
    if (!edit) return;
    if (auto* existing = reinterpret_cast<NoteEditSubclassState*>(::GetPropW(edit, kNoteEditSubclassProp))) {
        existing->zoom = zoom;
        return;
    }
    auto* state = new (std::nothrow) NoteEditSubclassState{};
    if (!state) return;
    state->zoom = zoom;
    if (!::SetPropW(edit, kNoteEditSubclassProp, state)) {
        delete state;
        return;
    }
    state->orig_proc = reinterpret_cast<WNDPROC>(
        ::SetWindowLongPtrW(edit, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&note_edit_subclass_proc))
    );
    if (!state->orig_proc) {
        ::RemovePropW(edit, kNoteEditSubclassProp);
        delete state;
    }
}

void update_note_edit_ruled_zoom(HWND edit, float zoom) noexcept {
    if (!edit) return;
    if (auto* state = reinterpret_cast<NoteEditSubclassState*>(::GetPropW(edit, kNoteEditSubclassProp))) {
        state->zoom = zoom;
    }
}

bool key_down(int key) noexcept {
    return (::GetKeyState(key) & 0x8000) != 0;
}

bool has_text_draft(InputEditorKind kind) noexcept {
    return kind == InputEditorKind::Text || kind == InputEditorKind::Number || kind == InputEditorKind::Slider;
}

std::wstring to_wide(std::string_view value) {
    if (value.empty() || value.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return {};
    const int size = static_cast<int>(value.size());
    const int length = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), size, nullptr, 0);
    if (length <= 0) return {};
    std::wstring wide(static_cast<size_t>(length), L'\0');
    ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), size, wide.data(), length);
    return wide;
}

std::optional<std::string> to_utf8(std::wstring_view value) {
    if (value.empty()) return std::string{};
    if (value.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return std::nullopt;
    const int size = static_cast<int>(value.size());
    const int length = ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), size, nullptr, 0, nullptr, nullptr);
    if (length <= 0) return std::nullopt;
    std::string utf8(static_cast<size_t>(length), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, WC_ERR_INVALID_CHARS, value.data(), size, utf8.data(), length, nullptr, nullptr);
    return utf8;
}

std::wstring edit_text(HWND hwnd) {
    const int length = ::GetWindowTextLengthW(hwnd);
    if (length <= 0) return {};
    std::wstring text(static_cast<size_t>(length) + 1, L'\0');
    const int copied = ::GetWindowTextW(hwnd, text.data(), length + 1);
    text.resize(static_cast<size_t>(copied));
    return text;
}

bool is_image_name_whitespace(wchar_t ch) noexcept {
    WORD traits = 0;
    ::GetStringTypeW(CT_CTYPE1, &ch, 1, &traits);
    return (traits & C1_SPACE) != 0 || ch == 0xfeff;
}

std::wstring normalize_name(std::wstring_view text, bool image) {
    std::wstring normalized;
    normalized.reserve(text.size());
    bool space = false;
    for (const auto ch : text) {
        const bool whitespace = image ? is_image_name_whitespace(ch) : is_ecmascript_whitespace(ch);
        if (whitespace) {
            space = !normalized.empty();
        } else {
            if (std::exchange(space, false)) normalized += L' ';
            normalized += ch;
        }
    }
    return normalized;
}

struct NodeNameIcu {
    using Uppercase = decltype(&::u_strToUpper);
    std::unique_ptr<std::remove_pointer_t<HMODULE>, decltype(&::FreeLibrary)> module{nullptr, &::FreeLibrary};
    Uppercase uppercase = nullptr;
};

const NodeNameIcu& node_name_icu() {
    static const auto functions = [] {
        for (const wchar_t* name : {L"icu.dll", L"icuuc.dll"}) {
            NodeNameIcu api;
            api.module.reset(::LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
            if (!api.module) continue;
            api.uppercase = reinterpret_cast<NodeNameIcu::Uppercase>(
                reinterpret_cast<uintptr_t>(::GetProcAddress(api.module.get(), "u_strToUpper")));
            if (api.uppercase) return api;
        }
        return NodeNameIcu{};
    }();
    return functions;
}

std::optional<std::u16string> uppercase_node_name(std::wstring_view text, NodeNameIcu::Uppercase uppercase) {
    const std::u16string source(text.begin(), text.end());
    const auto size = static_cast<int32_t>(source.size());
    UErrorCode error = U_ZERO_ERROR;
    // The root locale provides the default Unicode mapping used by String.prototype.toUpperCase().
    const int32_t required = uppercase(nullptr, 0, source.data(), size, "", &error);
    if (required <= 0 || error != U_BUFFER_OVERFLOW_ERROR) return std::nullopt;
    std::u16string result(static_cast<size_t>(required), u'\0');
    error = U_ZERO_ERROR;
    const int32_t written = uppercase(result.data(), required, source.data(), size, "", &error);
    if (U_FAILURE(error) || written != required) return std::nullopt;
    return result;
}

bool matches_default_node_name(const std::wstring& name, const std::wstring& default_name) {
    if (name == default_name) return true;
    if (name.empty() || default_name.empty()) return false;
    if (const auto uppercase = node_name_icu().uppercase) {
        const auto upper_name = uppercase_node_name(name, uppercase);
        const auto upper_default = uppercase_node_name(default_name, uppercase);
        return upper_name && upper_default && *upper_name == *upper_default;
    }
    // Older Windows releases may lack the system ICU export.
    return ::CompareStringOrdinal(name.c_str(), -1, default_name.c_str(), -1, TRUE) == CSTR_EQUAL;
}

std::wstring clean_text(std::wstring text, const InputSchema& input, wchar_t newline = L'\n') {
    return clean_native_edit_text(std::move(text), to_wide(input.invalid_pattern), input.max_length, newline);
}

bool available(const NodeSelectedInputState& input, size_t index) {
    return index >= input.option_active.size() || input.option_active[index];
}

preview::PaneRect intersection(const preview::PaneRect& a, const preview::PaneRect& b) noexcept {
    return {std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)};
}

} // namespace

bool InlineNodeEditor::Field::is_grouped_choice() const noexcept {
    const auto choice = inline_choice_layout(*input);
    return icon_toggle || choice == InlineChoiceLayout::Icons || choice == InlineChoiceLayout::Anchor;
}

std::optional<size_t> InlineNodeEditor::Field::selected_grouped_choice() const noexcept {
    if (icon_toggle) {
        return effective && *effective == input->options.front().value ? std::optional<size_t>{0u} : std::nullopt;
    }
    return selected_choice_index(*input, effective);
}

Viewport InlineNodeEditor::screen_viewport(const Win32App& app) {
    return app.maximized_preview_ ? Viewport{0.0, 0.0, app.shell_scale()} : app.canvas_screen_viewport();
}

preview::PaneRect InlineNodeEditor::canvas_bounds(const Win32App& app) {
    return app.frame_seek_bounds();
}

std::optional<InlineNodeEditor::Field> InlineNodeEditor::locate(
    Win32App& app, const Target& target, const GraphSceneGeometry* synced_geometry
) {
    return locate(app, target.document, target.node, target.input, synced_geometry, FieldScope::ActiveView);
}

std::optional<InlineNodeEditor::Field> InlineNodeEditor::locate(
    Win32App& app, uint64_t document, std::string_view node_id, int input_id,
    const GraphSceneGeometry* synced_geometry, FieldScope scope
) {
    const auto& store = app.controller_.store();
    if (app.closing_for_render_release_ || app.destroy_window_called_ || app.fatal_exit_pending_
        || document != store.document_id() || !store.envelope().can_edit_and_save()) {
        return std::nullopt;
    }
    const auto index = store.find_node_index(node_id);
    if (!index) return std::nullopt;
    const NodeRecord& node = store.nodes()[*index];
    if (node.is_locked || is_breakpoint_node(node)) return std::nullopt;
    const auto* schema = app.editor_catalog().find(node.schema_id);
    const auto* input = schema ? schema->find_input(input_id) : nullptr;
    if (!input || !is_inline_input(*input)) return std::nullopt;
    if (app.maximized_preview_) {
        const auto* row = app.maximized_preview_->node_id == node.id
            ? app.maximized_frame_seek_.find_companion(input->id) : nullptr;
        if (row) {
            if (row->connected || row->inactive || !row->layout.field.valid()) return std::nullopt;
            return Field{
                .input = input,
                .effective = resolve_effective_input_value(*schema, node.input_data, input->id),
                .bounds = row->layout.field,
                .track = {},
            };
        }
        // Taking the canvas off screen does not unmount its input drafts.
        if (scope == FieldScope::ActiveView) return std::nullopt;
    }

    const auto& geometry = synced_geometry ? *synced_geometry : app.synced_scene_geometry();
    if (*index >= geometry.nodes().size()) return std::nullopt;
    const auto& entry = geometry.nodes()[*index];
    const Viewport viewport = app.canvas_screen_viewport();
    if (is_note_schema(node.schema_id)) {
        if (input_id != 0 || resolve_note_mode(node) != NoteEditorMode::Text) {
            return std::nullopt;
        }
        const NoteNodeScreenLayout layout = project_note_layout(entry, viewport);
        if (!layout.body.valid()) return std::nullopt;
        return Field{
            .input = input,
            .effective = resolve_effective_input_value(*schema, node.input_data, input->id),
            .bounds = layout.body,
            .track = {},
            .is_note = true,
            .cutout = layout.resize_handle,
        };
    }
    for (uint32_t row = 0; row < entry.input_count; ++row) {
        const auto& port = geometry.input_ports()[entry.input_begin + row];
        if (port.port_id != input_id || port.is_connected) continue;
        const auto layout = project_node_input_layout(entry, port, viewport);
        if (layout.field.valid()) {
            const auto* value = resolve_effective_input_value(*schema, node.input_data, input->id);
            if (port.field_presentation != InputFieldPresentation::Regular) value = grouped_dropdown_value(*input, value);
            const bool icon_toggle = port.field_presentation == InputFieldPresentation::GroupedIcons
                && is_inline_checkbox(*input);
            return Field{
                .input = input,
                .effective = value,
                .bounds = layout.field,
                .track = input->kind == "slider" ? layout.label : preview::PaneRect{},
                .cutout = input->multiline && input->kind == "text"
                    ? layout_widget_resize_handles(layout, NodeWidgetKind::MultilineInput, node.is_locked,
                        static_cast<float>(viewport.zoom)).corner_content
                    : preview::PaneRect{},
                .icon_toggle = icon_toggle,
                .stroke = layout.control_border_px,
            };
        }
        break;
    }
    return std::nullopt;
}

void InlineNodeEditor::select_input_node(Win32App& app, const NodeRecord& node) {
    if (app.maximized_preview_ || app.chrome_.canvas_interaction_locked || node.selected) return;
    app.chrome_.clear_edge_selection();
    GraphCommand command;
    command.type = GraphCommand::Type::SelectNodes;
    command.old_selection = app.controller_.store().selected_node_ids();
    command.new_selection = {node.id};
    app.controller_.dispatch(command);
    app.on_graph_mutated(true);
}

bool InlineNodeEditor::apply(
    Win32App& app, const Target& target, std::optional<JsonValue> value, uint64_t coalesce
) {
    const auto field = locate(app, target);
    if (!field) return false;
    const auto edit = value_edit(app, target, *field, std::move(value), coalesce);
    if (edit && !app.maximized_preview_ && field->is_grouped_choice()) {
        app.remember_grouped_choice_buttons(target, *field);
    }
    return !edit || apply_edit(app, *edit);
}

std::optional<AuthoringEdit> InlineNodeEditor::value_edit(
    Win32App& app, const Target& target, const Field& field, std::optional<JsonValue> value, uint64_t coalesce,
    bool staged
) {
    const auto* node = app.controller_.store().find_node(target.node);
    const auto* schema = node ? app.editor_catalog().find(node->schema_id) : nullptr;
    if (const auto index = schema ? schema->find_input_index(target.input) : std::nullopt;
        index && *index < schema->input_to_group_control.size()) {
        const auto group_index = schema->input_to_group_control[*index];
        if (group_index >= 0) {
            const auto& group = schema->input_group_controls[static_cast<size_t>(group_index)];
            if (auto* link = app.scene_geometry_.linked_input_state(target.node, group.group_id)) {
                link->last_used_input = target.input;
                if (link->linked && value && value->is_number()) {
                    return linked_value_edit(*node, *schema, group, *value, coalesce, staged);
                }
            }
        }
    }
    if (value && field.effective && *field.effective == *value) return std::nullopt;
    return value
        ? AuthoringEdit::make_set_node_input(target.node, target.input, std::move(*value), coalesce)
        : AuthoringEdit::make_clear_node_input(target.node, target.input, coalesce);
}

void InlineNodeEditor::apply_pasted_text(Win32App& app, const Target& target, std::wstring text) {
    if (text.empty()) return;
    const auto field = locate(app, target);
    if (!field || field->is_note || field->input->kind != "text") return;

    const auto& input = *field->input;
    auto value = to_utf8(clean_text(std::move(text), input, input.multiline ? L'\n' : L' '));
    if (!value) return;
    auto checked = validate_and_canonicalize_input_value(input, JsonValue(std::move(*value)));
    if (checked.ok) apply(app, target, std::move(checked.canonical_value));
}

bool InlineNodeEditor::apply_accessible_value(
    Win32App& app, const Target& target, std::wstring_view text, std::optional<double> number
) {
    const auto field = locate(app, target);
    if (!field) return false;
    const auto& input = *field->input;
    const auto kind = classify_input_kind(input.kind);
    switch (kind) {
        case InputEditorKind::Text: {
            const auto cleaned = to_utf8(clean_text(std::wstring(text), input));
            if (cleaned) {
                const auto value = validate_and_canonicalize_input_value(input, JsonValue(*cleaned));
                if (value.ok) return apply(app, target, value.clear_value
                    ? std::nullopt : std::optional{value.canonical_value});
            }
            break;
        }
        case InputEditorKind::Number:
        case InputEditorKind::Slider: {
            const auto rules = number_draft_rules(input);
            NumberDraftValue value;
            if (number) {
                if (!std::isfinite(*number)) return false;
                if (const auto normalized = normalize_number_draft(rules, *number)) {
                    value = {NumberDraftValue::Kind::Number, *normalized};
                }
            } else if (const auto draft = to_utf8(text)) {
                value = read_number_draft(rules, *draft);
            }
            if (value.kind != NumberDraftValue::Kind::Invalid) {
                const bool applied = apply(app, target, value.kind == NumberDraftValue::Kind::Clear
                    ? std::nullopt : std::optional{JsonValue(value.value)});
                if (applied) clear_invalid_number(app, target);
                return applied;
            }
            break;
        }
        case InputEditorKind::Dropdown: {
            const auto value = to_utf8(text);
            const auto state = choice_state(app, target);
            if (!value || !state) break;
            for (size_t i = 0; i < input.options.size(); ++i) {
                const auto& option = input.options[i];
                if (available(*state, i) && (option.label == *value
                    || (option.value.is_string() && option.value.as_string() == *value))) {
                    return apply(app, target, option.value);
                }
            }
            break;
        }
        default: break;
    }
    app.set_notice("The input does not accept this value.", true);
    return false;
}

bool InlineNodeEditor::apply_pasted_number(
    Win32App& app, uint64_t document, const std::string& node, int input, double value
) {
    const Target target{document, node, input};
    if (!apply(app, target, JsonValue(value))) return false;
    clear_invalid_number(app, target);
    return true;
}

bool InlineNodeEditor::apply_linked_value(
    Win32App& app, const NodeRecord& node, const NodeSchema& schema,
    const InputGroupControlSchema& group, const JsonValue& value, uint64_t coalesce
) {
    const auto edit = linked_value_edit(node, schema, group, value, coalesce);
    return !edit || apply_edit(app, *edit);
}

std::optional<AuthoringEdit> InlineNodeEditor::linked_value_edit(
    const NodeRecord& node, const NodeSchema& schema, const InputGroupControlSchema& group, const JsonValue& value,
    uint64_t coalesce, bool staged
) {
    std::vector<AuthoringEdit> edits;
    edits.reserve(group.input_indices.size());
    for (const auto index : group.input_indices) {
        const auto* saved = node.input_data.find(schema.input_id_keys[index]);
        // Earlier writes in the same batch can change a peer that currently matches.
        if (staged || !saved || *saved != value) {
            edits.push_back(AuthoringEdit::make_set_node_input(node.id, schema.inputs[index].id, value, coalesce));
        }
    }
    if (edits.empty()) return std::nullopt;
    if (edits.size() == 1u) return std::move(edits.front());
    return AuthoringEdit::make_batch(std::move(edits), coalesce);
}

void InlineNodeEditor::toggle_linked_group(
    Win32App& app, const NodeRecord& node, const NodeSchema& schema,
    const NodeGeometryEntry& entry, const InputGroupControlSchema& group
) {
    auto* link = app.scene_geometry_.linked_input_state(node.id, group.group_id);
    if (!link) return;
    app.force_present_ = true;
    if (link->linked) {
        link->linked = false;
        return;
    }

    const auto& ports = app.scene_geometry_.input_ports();
    const auto connected = [&](int id) {
        for (uint32_t k = 0; k < entry.input_count; ++k) {
            const auto& port = ports[entry.input_begin + k];
            if (port.port_id == id && port.is_connected) return true;
        }
        return false;
    };
    std::optional<size_t> source;
    if (link->last_used_input >= 0 && !connected(link->last_used_input)) {
        source = schema.find_input_index(link->last_used_input);
    }
    if (!source) {
        for (const auto index : group.input_indices) {
            if (!connected(schema.inputs[index].id)) { source = index; break; }
        }
    }
    if (!source) return;
    const auto* value = node.input_data.find(schema.input_id_keys[*source]);
    link->linked = true;
    if (value && value->is_number()) {
        const auto id = node.id;
        const int group_id = group.group_id;
        if (!apply_linked_value(app, node, schema, group, *value)) {
            if (auto* current = app.scene_geometry_.linked_input_state(id, group_id)) current->linked = false;
        }
    }
}

bool InlineNodeEditor::apply_edit(Win32App& app, const AuthoringEdit& edit) {
    const auto result = app.controller_.apply_authoring(edit, app.editor_catalog(), true);
    if (!result.ok) {
        app.set_notice(result.error.empty() ? "Could not edit node input." : result.error, true);
    } else if (result.changed) {
        app.on_graph_mutated(false);
    }
    return result.ok;
}

void InlineNodeEditor::set_note_mode(Win32App& app, const NodeRecord& node, NoteEditorMode mode) {
    if (node.is_locked || !app.controller_.store().envelope().can_edit_and_save()
        || resolve_note_mode(node) == mode) return;
    app.remember_note_mode_buttons(node);
    app.chrome_.note_scroll_offsets.erase(node.id);
    if (app.chrome_.hovered_note_link && app.chrome_.hovered_note_link->node_id == node.id)
        app.chrome_.hovered_note_link.reset();
    if (app.chrome_.focused_note_link && app.chrome_.focused_note_link->node_id == node.id)
        app.chrome_.focused_note_link.reset();
    if (apply_edit(app, AuthoringEdit::make_set_node_input(node.id, 1, JsonValue(static_cast<int>(mode)))))
        app.graph_accessibility_.structure_changed();
    app.force_present_ = true;
}

bool InlineNodeEditor::on_header_click(
    Win32App& app, size_t index, float x, float y, bool double_click
) {
    const auto& store = app.controller_.store();
    const auto& geometry = app.synced_scene_geometry();
    if (index >= geometry.nodes().size() || !canvas_bounds(app).contains(x, y)) return false;
    const NodeRecord& node = store.nodes()[index];
    if (is_breakpoint_node(node)) return false;
    const auto& entry = geometry.nodes()[index];
    const Viewport viewport = screen_viewport(app);
    const float zoom = static_cast<float>(viewport.zoom);
    if (is_note_schema(node.schema_id)) {
        const NoteNodeScreenLayout note_layout = project_note_layout(entry, viewport);
        if (const auto mode = hit_test_note_mode_button(note_layout, zoom, x, y)) {
            if (!node.is_locked && store.envelope().can_edit_and_save()) {
                NoteModeButton button{store.document_id(), node.id, *mode};
                app.set_note_mode_button_hover(button);
                capture_control_press(app, std::move(button));
                app.force_present_ = true;
            }
            return true;
        }
        // Stock Note headers are neither collapsible nor inline-renamable.
        return false;
    }
    if (project_node_header_layout(entry, viewport, 0.0f).chevron.contains(x, y)) {
        if (store.envelope().can_edit_and_save()) {
            apply_edit(app, AuthoringEdit::make_set_node_property(
                node.id, NodeAuthoringProperty::Collapsed, JsonValue(!node.is_collapsed)));
        }
        return true;
    }
    if (!double_click || !store.envelope().can_edit_and_save()) return false;
    const auto* schema = app.editor_catalog().find(node.schema_id);
    const auto title = node_header_label(node, schema);
    const float title_width = measure_node_header_text_width(title, kNodeTitleTextSize * zoom, app.font_atlas_);
    const auto& key_info = geometry.card_state(index).key_info;
    const float key_width = measure_node_header_text_width(
        key_info, kNodeKeyInfoTextSize * zoom, app.font_atlas_, TextWeight::Medium);
    const auto header = project_node_header_layout(entry, viewport, title_width, false, key_width);
    if (!header.caption_bounds().contains(x, y)) return false;

    return begin_name(app, {store.document_id(), node.id, -1}, node_header_name(node, schema));
}

bool InlineNodeEditor::begin_name(Win32App& app, Target target, std::string_view name) {
    const bool image = target.input >= 0;
    const auto initial = to_wide(name);
    app.chrome_.renaming_node_id = target.node;
    app.chrome_.renaming_input_id = target.input;
    rename_target_ = std::move(target);
    // Read the header's editor bounds after the title stops contributing to the card width.
    const auto bounds = name_edit_bounds(app, *rename_target_);
    if (!intersection(bounds, canvas_bounds(app)).valid()) {
        close(app, false);
        return false;
    }
    const HWND edit = ::CreateWindowExW(0, L"EDIT", initial.c_str(), WS_CHILD | ES_CENTER | ES_AUTOHSCROLL,
        0, 0, 0, 0, app.hwnd_, nullptr, app.hinstance_, nullptr);
    if (!edit) {
        close(app, false);
        app.set_notice(image ? "Could not open the image name editor." : "Could not open the node name editor.", true);
        return true;
    }
    accessibility::set_native_name(edit, image ? L"Image name" : L"Node name");
    app.force_present_ = true;
    edit_ = edit;
    edit_kind_ = InputEditorKind::Generic;
    multiline_ = false;
    ::SendMessageW(edit, EM_SETLIMITTEXT, image ? kImageNameLimit : 0x7FFFFFFEu, 0);
    const float zoom = static_cast<float>(screen_viewport(app).zoom);
    position(app, bounds, 16.0f * zoom, zoom);
    if (edit_) {
        ::ShowWindow(edit, SW_SHOWNA);
        ::SetFocus(edit);
        // The EDIT's own caret is two pixels taller than its one-line client and would cross the box's border.
        RECT client{};
        UINT caret_width = 1;
        if (::GetClientRect(edit, &client) && ::SystemParametersInfoW(SPI_GETCARETWIDTH, 0, &caret_width, 0)
            && ::CreateCaret(edit, nullptr, static_cast<int>(caret_width), client.bottom)) {
            ::ShowCaret(edit);
        }
        ::SendMessageW(edit, EM_SETSEL, 0, -1);
        if (!image) app.graph_accessibility_.structure_changed();
    }
    return true;
}

bool InlineNodeEditor::begin_frame_seek_number(
    Win32App& app, std::string node, const preview::PaneRect& bounds, int64_t frame, int step_direction
) {
    const float zoom = app.frame_seek_scale();
    const auto inner = small_number_edit_bounds(bounds, zoom);
    if (!intersection(inner, app.frame_seek_bounds()).valid()) return false;
    if (!flush(app)) return false;
    close(app, false);
    const Target target{app.controller_.store().document_id(), std::move(node), -1};
    std::wstring initial = std::to_wstring(frame);
    if (const auto* draft = app.chrome_.find_number_draft({target.document, target.node, target.input})) {
        if (draft->effective == JsonValue(frame)) {
            initial = to_wide(draft->text);
        } else {
            clear_invalid_number(app, target);
        }
    }
    const HWND edit = ::CreateWindowExW(0, L"EDIT", initial.c_str(), WS_CHILD | ES_LEFT | ES_AUTOHSCROLL,
        0, 0, 0, 0, app.hwnd_, nullptr, app.hinstance_, nullptr);
    if (!edit) {
        app.set_notice("Could not open the frame number editor.", true);
        return false;
    }
    accessibility::set_native_name(edit, L"Frame number");
    seek_number_target_ = target;
    last_field_.reset();
    edit_ = edit;
    edit_kind_ = InputEditorKind::VideoSeek;
    multiline_ = false;
    ::SetWindowSubclass(edit, edit_context_menu_proc, kEditContextMenuSubclass, reinterpret_cast<DWORD_PTR>(&app));
    ::SendMessageW(edit, EM_SETLIMITTEXT, 256u, 0);
    position(app, inline_editor_line_bounds(frame_seek_number_text_bounds(bounds, zoom), 12.0f * zoom, app.font_atlas_),
        12.0f * zoom, zoom, {}, true);
    if (edit_ != edit) return false;
    ::ShowWindow(edit, SW_SHOWNA);
    ::SetFocus(edit);
    ::SendMessageW(edit, EM_SETSEL, 0, -1);
    if (step_direction != 0) begin_number_stepper(app, step_direction);
    return true;
}

bool InlineNodeEditor::on_click(Win32App& app, size_t index, float x, float y, bool double_click) {
    const auto& store = app.controller_.store();
    if (index >= store.nodes().size() || !canvas_bounds(app).contains(x, y)) return false;
    const auto& node = store.nodes()[index];
    if (app.maximized_preview_) {
        const auto hit = app.inline_field_at(index, x, y);
        if (!hit) return false;
        const Target target{store.document_id(), node.id, hit->input->id};
        if (const auto field = locate(app, target)) {
            if (inline_choice_layout(*field->input) != InlineChoiceLayout::Tabs) {
                app.focus_graph_accessibility_input(target.document, target.node, target.input, false);
            }
            click_field(app, target, *field, x, y, double_click, false);
        }
        return true;
    }
    const auto& geometry = app.synced_scene_geometry();
    if (index >= geometry.nodes().size()) return false;
    if (is_breakpoint_node(node)) return false;
    const auto& entry = geometry.nodes()[index];
    const Viewport viewport = screen_viewport(app);
    if (is_note_schema(node.schema_id)) {
        const NoteNodeScreenLayout note_layout = project_note_layout(entry, viewport);
        if (!note_layout.body.valid() || !note_layout.body.contains(x, y)) return false;
        if (!node.is_locked && note_layout.resize_handle.contains(x, y)) return false;
        if (!app.chrome_.canvas_interaction_locked && !node.selected) {
            app.chrome_.clear_edge_selection();
            const auto selection = store.selected_node_ids();
            GraphCommand command;
            command.type = GraphCommand::Type::SelectNodes;
            command.old_selection = selection;
            command.new_selection = {node.id};
            app.controller_.dispatch(command);
            app.on_graph_mutated(true);
        }
        if (resolve_note_mode(node) != NoteEditorMode::Text
            || node.is_locked || !store.envelope().can_edit_and_save()) {
            // Match stock className="nodrag nowheel": clicking inside Note body selects it
            // without dragging the card around.
            return true;
        }
        const Target target{store.document_id(), node.id, 0};
        const auto field = locate(app, target);
        if (!field) return true;
        last_field_ = target;
        if (begin(app, target, *field, false) && edit_ && ::GetWindowTextLengthW(edit_) <= 0xFFFF) {
            POINT point{static_cast<LONG>(std::lround(x)), static_cast<LONG>(std::lround(y))};
            ::MapWindowPoints(app.hwnd_, edit_, &point, 1);
            const LRESULT pos = ::SendMessageW(edit_, EM_CHARFROMPOS, 0, MAKELPARAM(point.x, point.y));
            const WPARAM ch = LOWORD(pos);
            ::SendMessageW(edit_, EM_SETSEL, ch, static_cast<LPARAM>(ch));
        }
        return true;
    }
    for (uint32_t i = 0; i < entry.optional_button_count; ++i) {
        const auto& button = geometry.optional_input_buttons()[entry.optional_button_begin + i];
        if (project_optional_input_button(entry, button, viewport).contains(x, y)) {
            if (app.scene_geometry_.reveal_optional_input(node.id, button)) {
                app.graph_accessibility_.structure_changed();
                app.force_present_ = true;
            }
            return true;
        }
    }
    const bool read_only = node.is_locked || !store.envelope().can_edit_and_save();
    const auto* schema = app.editor_catalog().find(node.schema_id);
    if (!schema) return false;
    for (uint32_t i = 0; !read_only && i < entry.input_group_button_count; ++i) {
        const auto& button = geometry.input_group_buttons()[entry.input_group_button_begin + i];
        if (!project_input_group_button(entry, button, viewport).contains(x, y)) continue;
        if (button.all_connected) return true;
        const auto& group = schema->input_group_controls[button.schema_index];
        if (group.kind == InputGroupControlKind::Linked) {
            toggle_linked_group(app, node, *schema, entry, group);
        } else {
            static thread_local std::mt19937 random(std::random_device{}());
            const int seed = std::uniform_int_distribution<int>{0, 999999}(random);
            const int input = schema->inputs[group.input_indices.front()].id;
            apply(app, Target{store.document_id(), node.id, input}, JsonValue(seed));
        }
        return true;
    }
    for (uint32_t row = 0; row < entry.input_count; ++row) {
        const auto& port = geometry.input_ports()[entry.input_begin + row];
        if (port.schema_port_index >= schema->inputs.size()) continue;
        const InputSchema& input = schema->inputs[port.schema_port_index];
        if (!read_only && double_click && input.kind == "generic" && port.label.valid() && is_nameable_image_input(*schema, input.id)) {
            const Target target{store.document_id(), node.id, input.id};
            const auto label = image_name_bounds(app, target, false);
            if (label.valid() && label.contains(x, y)) {
                return begin_name(app, target, generic_input_label(*schema, node, input));
            }
        }
        const auto kind = classify_input_kind(input.kind);
        const bool disabled = read_only || port.is_connected;
        if (disabled && kind != InputEditorKind::Text) continue;
        if (!is_inline_input(input)) continue;
        const auto layout = project_node_input_layout(entry, port, viewport);
        const auto& bounds = layout.field;
        const bool track = kind == InputEditorKind::Slider && layout.label.valid() && (layout.label.contains(x, y)
            || app.inline_slider_thumb_at(*schema, node, input, layout.label, static_cast<float>(viewport.zoom), x, y));
        if (!bounds.valid() || (!bounds.contains(x, y) && !track)) continue;
        if (disabled) return true; // Stock disabled Text controls are still nodrag.
        const Target target{store.document_id(), node.id, input.id};
        if (inline_choice_layout(input) != InlineChoiceLayout::Tabs) select_input_node(app, node);
        if (const auto field = locate(app, target)) click_field(app, target, *field, x, y, double_click, track);
        return true;
    }
    return false;
}

void InlineNodeEditor::click_field(Win32App& app, const Target& target, const Field& field,
                                   float x, float y, bool double_click, bool track) {
    const auto& input = *field.input;
    const auto kind = classify_input_kind(input.kind);
    last_field_ = target;
    if (track) {
        begin_slider(app, target, field, x, double_click);
    } else if (!has_text_draft(kind)) {
        (void)begin(app, target, field, false);
        if (kind == InputEditorKind::Color) {
            capture_control_press(app, PressedField{target, std::nullopt});
        } else if (!is_inline_checkbox(input) && inline_choice_layout(input) == InlineChoiceLayout::None) {
            if (kind == InputEditorKind::Dropdown && (!inline_dropdown_use_list(input)
                || (!app.maximized_preview_ && inline_dropdown_searchable(input)))) {
                app.focus_graph_accessibility_input(target.document, target.node, target.input, false);
            }
            activate(app, target, field);
        } else {
            press_choice(app, target, field, x, y);
        }
    } else if (kind != InputEditorKind::Text
               && x > inline_input_edit_bounds(field.bounds, input, static_cast<float>(screen_viewport(app).zoom)).x1) {
        const bool up = y <= field.bounds.center_y();
        const auto limit = up ? input.max_value : input.min_value;
        const bool at_limit = field.effective && field.effective->is_number() && limit
            && (up ? field.effective->as_number() >= *limit : field.effective->as_number() <= *limit)
            && !matches_invalid_number(app, target);
        if (!at_limit && begin(app, target, field, true)) begin_number_stepper(app, up ? 1 : -1);
    } else if (begin(app, target, field, kind != InputEditorKind::Text)
        && kind == InputEditorKind::Text && edit_ && ::GetWindowTextLengthW(edit_) <= 0xFFFF) {
        POINT point{static_cast<LONG>(std::lround(x)), static_cast<LONG>(std::lround(y))};
        ::MapWindowPoints(app.hwnd_, edit_, &point, 1);
        const LRESULT position = ::SendMessageW(edit_, EM_CHARFROMPOS, 0, MAKELPARAM(point.x, point.y));
        const WPARAM character = LOWORD(position);
        ::SendMessageW(edit_, EM_SETSEL, character, static_cast<LPARAM>(character));
    }
}

preview::PaneRect InlineNodeEditor::name_edit_bounds(Win32App& app, const Target& target) {
    if (target.input >= 0) return image_name_bounds(app, target, true);
    const auto& store = app.controller_.store();
    if (!store.envelope().can_edit_and_save() || target.document != store.document_id()) return {};
    const auto index = store.find_node_index(target.node);
    if (!index) return {};
    const auto& geometry = app.synced_scene_geometry();
    if (*index >= geometry.nodes().size()) return {};
    return project_node_header_layout(geometry.nodes()[*index], screen_viewport(app), 0.0f, true).rename;
}

preview::PaneRect InlineNodeEditor::image_name_bounds(Win32App& app, const Target& target, bool editing) {
    const auto& store = app.controller_.store();
    if (!store.envelope().can_edit_and_save() || target.document != store.document_id()) return {};
    const auto index = store.find_node_index(target.node);
    if (!index) return {};
    const auto& node = store.nodes()[*index];
    if (node.is_locked || node.is_collapsed) return {};
    const auto* schema = app.editor_catalog().find(node.schema_id);
    const auto* input = schema ? schema->find_input(target.input) : nullptr;
    if (!input || !is_nameable_image_input(*schema, target.input)) return {};
    const auto& geometry = app.synced_scene_geometry();
    const auto& entry = geometry.nodes()[*index];
    const auto ports = std::span(geometry.input_ports()).subspan(entry.input_begin, entry.input_count);
    const auto port = std::ranges::find(ports, target.input, &NodeGeometryPort::port_id);
    const auto& facts = geometry.card_state(*index).input_sockets;
    if (port == ports.end() || port->schema_port_index >= facts.size()) return {};
    const auto viewport = screen_viewport(app);
    const auto bounds = project_node_input_layout(entry, *port, viewport).label;
    return project_generic_input_caption(app.font_atlas_, bounds, *input, facts[port->schema_port_index],
        generic_input_label(*schema, node, *input), app.chrome_.optional_input_label, static_cast<float>(viewport.zoom), editing);
}

bool InlineNodeEditor::advance(Win32App& app, bool backwards) {
    const auto& store = app.controller_.store();
    if (!store.envelope().can_edit_and_save()) return false;
    const auto& selection = store.selected_node_indices();
    const auto footer = app.node_footer_input_.focused_index(app);
    auto index = footer;
    if (!index && app.chrome_.canvas_interaction_locked && last_field_ && last_field_->document == store.document_id()) {
        index = store.find_node_index(last_field_->node);
    }
    if (!index && selection.size() == 1) index = selection.front();
    if (!index || (footer && selection.size() != 1)) {
        for (size_t i = 0; i < store.nodes().size(); ++i) {
            const size_t count = store.nodes().size();
            const size_t candidate = footer
                ? (*footer + (backwards ? count - 1u - i : 1u + i)) % count
                : backwards ? count - 1u - i : i;
            if (app.node_footer_input_.focus(app, candidate)) return true;
        }
        return false;
    }
    const auto& node = store.nodes()[*index];
    if (is_breakpoint_node(node)) return false;
    const auto* schema = app.editor_catalog().find(node.schema_id);
    if (!schema) return false;
    const auto& geometry = app.synced_scene_geometry();
    const auto& entry = geometry.nodes()[*index];
    if (is_note_schema(node.schema_id)) {
        if (resolve_note_mode(node) != NoteEditorMode::Text) return false;
        const Target target{store.document_id(), node.id, 0};
        const auto field = locate(app, target);
        return field && begin(app, target, *field, false);
    }
    const Viewport viewport = screen_viewport(app);
    const preview::PaneRect canvas = canvas_bounds(app);
    const auto previous = footer ? std::nullopt : last_field_;
    const bool was_track = std::exchange(slider_track_focused_, false);
    if (previous && previous->node == node.id) {
        if (const auto prior_field = locate(app, *previous); prior_field && prior_field->track.valid()) {
            if (was_track && !backwards) return begin(app, *previous, *prior_field, true);
            if (!was_track && backwards && focus_slider_track(app, *previous, *prior_field)) return true;
        }
    }
    if (!footer && backwards && !previous && app.node_footer_input_.focus(app, *index)) return true;
    std::optional<Target> first;
    std::optional<Target> next;
    bool passed_current = false;
    for (uint32_t i = 0; !node.is_locked && i < entry.input_count; ++i) {
        const uint32_t row = backwards ? entry.input_count - 1u - i : i;
        const auto& port = geometry.input_ports()[entry.input_begin + row];
        if (port.is_connected || port.schema_port_index >= schema->inputs.size()) continue;
        const auto& input = schema->inputs[port.schema_port_index];
        if (!is_inline_input(input)) continue;
        const auto field = project_node_input_layout(entry, port, viewport).field;
        if (!field.valid() || !intersection(field, canvas).valid()) continue;
        Target target{store.document_id(), node.id, input.id};
        if (!first) first = target;
        if (passed_current) {
            next = std::move(target);
            break;
        }
        passed_current = previous && previous->document == target.document
            && previous->node == target.node && previous->input == target.input;
    }
    if (!next && !footer && (passed_current || !first) && app.node_footer_input_.focus(app, *index)) {
        close(app, true);
        return true;
    }
    if (!next) next = std::move(first);
    if (!next) return footer.has_value();
    const auto field = locate(app, *next);
    if (field && (field->input->kind == "file" || field->input->kind == "directory")) {
        // Tab from a native text edit can arrive here without a current graph accessibility key.
        close(app, false);
        return app.focus_graph_accessibility_input(next->document, next->node, next->input);
    }
    if (field) app.node_footer_input_.clear_focus(app);
    if (field && !backwards && focus_slider_track(app, *next, *field)) return true;
    return field && begin(app, *next, *field, true);
}

bool InlineNodeEditor::on_canvas_key(Win32App& app, WPARAM key, bool backwards) {
    if (slider_target_) {
        if (key == VK_ESCAPE) {
            finish_slider(app, false);
            return true;
        }
        if (key == VK_TAB || key == VK_RETURN || key == VK_SPACE) finish_slider(app, true);
    }
    if (key == VK_TAB) return advance(app, backwards);
    if (slider_track_focused_ && on_slider_key(app, key)) return true;
    if (key == VK_ESCAPE && button_focused_) {
        close(app, false);
        return true;
    }
    const bool activate_key = key == VK_RETURN || key == VK_SPACE;
    if (button_focused_ && last_field_) {
        const auto selection = app.controller_.store().selected_node_ids();
        if (app.chrome_.canvas_interaction_locked
            || (selection.size() == 1 && selection.front() == last_field_->node)) {
            const Target target = *last_field_;
            if (const auto field = locate(app, target)) {
                if (inline_choice_layout(*field->input) != InlineChoiceLayout::None) {
                    return on_choice_key(app, key, target, *field);
                }
                if (activate_key) {
                    // The stock path widgets are read-only text fields with pointer-click pickers.
                    const auto kind = classify_input_kind(field->input->kind);
                    if (kind == InputEditorKind::File || kind == InputEditorKind::Directory
                        || (!field->icon_toggle && is_inline_checkbox(*field->input))) return true;
                    if (key == VK_SPACE && is_inline_dropdown_trigger(*field->input)
                        && inline_dropdown_use_list(*field->input)) return true;
                    activate(app, target, *field);
                    return true;
                }
            }
        }
    }
    if (key != VK_RETURN) return false;
    last_field_.reset();
    return advance(app, false);
}

bool InlineNodeEditor::begin(Win32App& app, const Target& target, const Field& field, bool select_text) {
    const auto kind = classify_input_kind(field.input->kind);
    slider_track_focused_ = false;
    checkbox_space_press_.reset();
    last_field_ = target;
    if (!has_text_draft(kind)) {
        button_focused_ = true;
        const auto* option = field.effective ? find_dropdown_option(*field.input, *field.effective) : nullptr;
        focused_option_ = option ? static_cast<size_t>(option - field.input->options.data()) : 0u;
        if (select_text && inline_choice_layout(*field.input) == InlineChoiceLayout::Tabs) {
            app.focus_graph_accessibility_tab(target.document, target.node, target.input, focused_option_, true);
        } else if (select_text && is_inline_dropdown_trigger(*field.input)) {
            app.focus_graph_accessibility_input(target.document, target.node, target.input);
        }
        app.force_present_ = true;
        return true;
    }
    const auto edit_bounds = field.is_note
        ? field.bounds
        : inline_input_edit_bounds(field.bounds, *field.input, static_cast<float>(screen_viewport(app).zoom));
    if (!intersection(edit_bounds, canvas_bounds(app)).valid()) return false;
    if (std::exchange(button_focused_, false)) app.force_present_ = true;
    edit_kind_ = kind;
    multiline_ = kind == InputEditorKind::Text && (field.input->multiline || field.is_note);
    note_edit_ = field.is_note;
    DWORD style = WS_CHILD | ES_LEFT | ES_NOHIDESEL;
    style |= multiline_ ? (ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN) : ES_AUTOHSCROLL;
    const HWND edit = ::CreateWindowExW(
        0, L"EDIT", L"", style, 0, 0, 0, 0, app.hwnd_, nullptr, app.hinstance_, nullptr);
    if (!edit) {
        note_edit_ = false;
        app.set_notice("Could not open the node input editor.", true);
        return false;
    }
    const auto accessible_name = to_wide(field.is_note
        ? app.translate("node.note.placeholder", "Note Text") : field.input->label);
    accessibility::set_native_name(edit, accessible_name.c_str());
    std::wstring initial;
    std::optional<double> restored_slider_value;
    bool restored_normalized_draft = false;
    if (field.effective) {
        if (kind == InputEditorKind::Text) {
            initial = to_wide(field.effective->as_string());
        } else if (field.effective->is_number()) {
            initial = to_wide(format_number_for_input(*field.input, field.effective->as_number()));
        }
    }
    if (const auto* invalid = app.chrome_.find_number_draft({target.document, target.node, target.input});
        kind != InputEditorKind::Text && invalid) {
        if (invalid->matches_effective(field.effective)) {
            initial = to_wide(invalid->text);
            if (kind == InputEditorKind::Slider) {
                restored_slider_value = ecmascript_string_to_number(invalid->text);
                restored_normalized_draft = invalid->normalized_on_blur;
            }
        } else {
            clear_invalid_number(app, target);
        }
    }
    ::SetWindowTextW(edit, multiline_ ? multiline_display_text(initial).c_str() : initial.c_str());
    // Allow the full ordinary text range in the native draft. Schema limits are applied on publish,
    // after normalizing CRLF and removing characters filtered by the schema.
    ::SendMessageW(edit, EM_SETLIMITTEXT, kind == InputEditorKind::Text ? 0x7FFFFFFEu : 256u, 0);
    edit_ = edit;
    dirty_ = restored_normalized_draft;
    if (restored_slider_value) set_slider_number_preview(app, restored_slider_value);
    if (has_stock_edit_context_menu()) {
        ::SetWindowSubclass(edit, edit_context_menu_proc, kEditContextMenuSubclass, reinterpret_cast<DWORD_PTR>(&app));
    }
    if (note_edit_) {
        brush_ = ::CreateSolidBrush(kNoteEditBackground);
        // The cue goes under the ruled lines, which paint over whatever the EDIT painted.
        if (!attach_edit_cue(edit, to_wide(app.translate("node.note.placeholder", "Note Text")), kNoteEditPlaceholder)) {
            app.set_notice("Could not show the input's placeholder.", true);
        }
        attach_note_edit_ruled_lines(edit, static_cast<float>(screen_viewport(app).zoom));
        app.chrome_.editing_note_node_id = target.node;
        app.force_present_ = true;
    } else if (kind == InputEditorKind::Text) {
        // The resting field's placeholder, painted in its ink until text is typed. Stock number inputs have none.
        const auto placeholder = inline_text_placeholder(*field.input);
        if (!attach_edit_cue(edit,
                to_wide(placeholder.substr(0, utf8_snap_to_boundary(placeholder, kInlineTextDisplayBytes))), cue_ink_)) {
            app.set_notice("Could not show the input's placeholder.", true);
        }
    }
    ++edit_session_;
    position(app, field);
    if (edit_ != edit) return false;
    ::ShowWindow(edit, SW_SHOWNA);
    app.force_present_ = true; // The focused field outline.
    ::SetFocus(edit);
    ::SendMessageW(edit, EM_SETSEL, select_text ? 0 : static_cast<WPARAM>(-1), -1);
    return true;
}

void InlineNodeEditor::activate(Win32App& app, const Target& target, const Field& field) {
    const auto kind = classify_input_kind(field.input->kind);
    if (kind == InputEditorKind::Dropdown) {
        choose(app, target, field);
    } else if (kind == InputEditorKind::Color) {
        const auto saved = field.effective ? ColorValue::from_color_json_string(field.effective->as_string())
                                           : std::nullopt;
        const auto initial = saved ? *saved
            : ColorValue::from_color_json_string(field.input->default_value.as_string()).value_or(ColorValue{});
        app.edit_inline_input_color(target.document, target.node, *field.input, initial, field.bounds,
            [&](const ColorValue& next) {
                const auto updated = locate(app, target);
                if (!updated || classify_input_kind(updated->input->kind) != kind) {
                    app.set_notice("The color input is no longer editable.", true);
                    return false;
                }
                return apply(app, target, JsonValue(next.to_color_json_string()));
            });
    } else if (kind == InputEditorKind::File || kind == InputEditorKind::Directory) {
        app.select_node_input_path(target.node, target.input);
    }
}

std::optional<NodeSelectedInputState> InlineNodeEditor::choice_state(Win32App& app, const Target& target) {
    auto projection = project_node_inspector(app.controller_.store(), app.editor_catalog(), target.node,
                                             {.preferred_selected_input_id = target.input});
    if (!projection.selected_input || !projection.selected_input->editable
        || projection.selected_input->input_id != target.input) {
        return std::nullopt;
    }
    return std::move(projection.selected_input);
}

bool InlineNodeEditor::choose_option(Win32App& app, const Target& target, const JsonValue& value, bool require_visible_list) {
    const auto field = locate(app, target);
    if (!field) return false;
    if (require_visible_list && (!is_inline_dropdown_trigger(*field->input) || !inline_dropdown_use_list(*field->input)
        || !intersection(field->bounds, canvas_bounds(app)).valid())) return false;
    const auto* option = find_dropdown_option(*field->input, value);
    if (!option) return false;
    const auto index = static_cast<size_t>(option - field->input->options.data());
    const auto state = choice_state(app, target);
    return state && available(*state, index) && apply(app, target, option->value);
}

bool InlineNodeEditor::on_choice_key(Win32App& app, WPARAM key, const Target& target, const Field& field) {
    const auto& input = *field.input;
    const auto layout = inline_choice_layout(input);
    if (key == VK_SPACE || key == VK_RETURN) {
        if (layout == InlineChoiceLayout::Tabs) return true;
        if (focused_option_ < input.options.size()) choose_option(app, target, input.options[focused_option_].value);
        return true;
    }
    int step = 0;
    if (key == VK_LEFT || key == VK_END) step = -1;
    if (key == VK_RIGHT || key == VK_HOME) step = 1;
    if (layout == InlineChoiceLayout::Anchor) {
        if (key == VK_UP) step = -3;
        if (key == VK_DOWN) step = 3;
    }
    if (step == 0) return false;

    const auto state = choice_state(app, target);
    if (!state) return true;
    const int count = static_cast<int>(input.options.size());
    const int focused = static_cast<int>(std::min(focused_option_, input.options.size() - 1u));
    const bool endpoint = key == VK_HOME || key == VK_END;
    int next = key == VK_HOME ? 0 : key == VK_END ? count - 1 : focused + step;
    for (int tried = 0; tried < count; ++tried, next += step) {
        if (layout == InlineChoiceLayout::Anchor) {
            if (next < 0 || next >= count || (!endpoint && std::abs(step) == 1 && next / 3 != focused / 3)) break;
        } else {
            next = (next + count) % count;
        }
        if (available(*state, static_cast<size_t>(next))) {
            focused_option_ = static_cast<size_t>(next);
            app.force_present_ = true;
            if (layout == InlineChoiceLayout::Tabs) {
                app.focus_graph_accessibility_tab(target.document, target.node, target.input, focused_option_, true);
            }
            break;
        }
    }
    return true;
}

void InlineNodeEditor::press_choice(Win32App& app, const Target& target, const Field& field, float x, float y) {
    const auto hit = is_inline_checkbox(*field.input)
        ? std::optional<size_t>{field.effective && *field.effective == field.input->options.front().value ? 1u : 0u}
        : inline_choice_at(*field.input, field.bounds, x, y);
    if (!hit) return;
    const auto state = choice_state(app, target);
    if (!state || !available(*state, *hit)) return;
    focused_option_ = *hit;
    const auto grouped_choice = !app.maximized_preview_ && field.is_grouped_choice()
        ? std::optional<size_t>{field.icon_toggle ? 0u : *hit} : std::nullopt;
    PressedField press{target, field.input->options[*hit].value, grouped_choice};
    if (inline_choice_layout(*field.input) == InlineChoiceLayout::Tabs) {
        if (!apply(app, target, press.option_value)) return;
        app.focus_graph_accessibility_tab(target.document, target.node, target.input, *hit, false);
    }
    capture_control_press(app, std::move(press));
    if (grouped_choice) {
        app.set_inline_control_hover(UiChromeState::InlineControlHover{.document_id = target.document, .node_id = target.node,
            .input_id = target.input, .grouped_choice = grouped_choice});
        app.force_present_ = true;
    }
}

void InlineNodeEditor::capture_control_press(Win32App& app, PressedControl press) {
    pressed_control_ = std::move(press);
    ::SetCapture(app.hwnd_);
    if (::GetCapture() != app.hwnd_) pressed_control_.reset();
}

bool InlineNodeEditor::on_choice_release(Win32App& app, float x, float y) {
    auto control = std::exchange(pressed_control_, std::nullopt);
    if (!control) return false;
    if (::GetCapture() == app.hwnd_) ::ReleaseCapture();
    if (const auto* note_button = std::get_if<NoteModeButton>(&*control)) {
        const auto& store = app.controller_.store();
        app.force_present_ = true;
        const bool blocked = store.document_id() != note_button->document || app.maximized_preview_ || app.is_any_modal_open()
            || app.minimap_at(x, y)
            || app.canvas_control_at(x, y) != CanvasControlAction::None
            || app.active_preview_layout().contains_outer(x, y) || !store.envelope().can_edit_and_save();
        const auto index = blocked ? std::nullopt : app.canvas_node_at(x, y);
        const auto* node = index ? &store.nodes()[*index] : nullptr;
        std::optional<NoteModeButton> over;
        if (node && !node->is_locked && is_note_schema(node->schema_id)) {
            const auto viewport = screen_viewport(app);
            const auto layout = project_note_layout(app.synced_scene_geometry().nodes()[*index], viewport);
            if (const auto mode = hit_test_note_mode_button(layout, static_cast<float>(viewport.zoom), x, y)) {
                over = NoteModeButton{store.document_id(), node->id, *mode};
            }
        }
        const bool accepted = over && *over == *note_button;
        app.set_note_mode_button_hover(std::move(over));
        if (accepted) set_note_mode(app, *node, note_button->mode);
        return true;
    }
    const auto* press = &std::get<PressedField>(*control);
    if (press->grouped_choice) {
        app.force_present_ = true;
        if (app.maximized_preview_ || app.is_any_modal_open() || app.editor_toast_at(x, y)) return true;
        app.refresh_inline_control_hover(x, y);
        const auto& over = app.chrome_.hovered_inline_control;
        if (!over || over->document_id != press->target.document || over->node_id != press->target.node
            || over->input_id != press->target.input || over->grouped_choice != press->grouped_choice) return true;
    }
    if (const auto field = locate(app, press->target); field && canvas_bounds(app).contains(x, y)) {
        if (!press->option_value) {
            // The color popover trigger uses a button click. Re-hit its current field on release.
            if (classify_input_kind(field->input->kind) != InputEditorKind::Color || !field->bounds.contains(x, y)) {
                return true;
            }
            if (!app.maximized_preview_) {
                const auto index = app.controller_.store().find_node_index(press->target.node);
                if (app.minimap_at(x, y) || app.canvas_control_at(x, y) != CanvasControlAction::None
                    || app.active_preview_layout().contains_outer(x, y) || app.canvas_node_at(x, y) != index) return true;
            }
            activate(app, press->target, *field);
        } else if (is_inline_checkbox(*field->input) && field->bounds.contains(x, y)) {
            if (!field->icon_toggle) {
                const auto square = inline_checkbox_square(field->bounds, static_cast<float>(screen_viewport(app).zoom));
                if (square.contains(x, y)) {
                    app.set_checkbox_hover(PortRef{press->target.node, press->target.input, PortDirection::Input});
                }
            }
            choose_option(app, press->target, *press->option_value);
        } else if (const auto hit = inline_choice_at(*field->input, field->bounds, x, y);
                   hit && field->input->options[*hit].value == *press->option_value) {
            if (inline_choice_layout(*field->input) == InlineChoiceLayout::Tabs) {
                // The tab already applied its mode on mouse-down. A complete click selects the card.
                if (const auto* node = app.controller_.store().find_node(press->target.node)) {
                    select_input_node(app, *node);
                }
            } else {
                choose_option(app, press->target, *press->option_value);
            }
        }
    }
    return true;
}

void InlineNodeEditor::cancel_control_press(Win32App& app) {
    const auto press = std::exchange(pressed_control_, std::nullopt);
    if (!press) return;
    const auto* field = std::get_if<PressedField>(&*press);
    app.force_present_ |= !field || field->grouped_choice.has_value();
    if (::GetCapture() == app.hwnd_) ::ReleaseCapture();
}

void InlineNodeEditor::choose(Win32App& app, const Target& target, const Field& field) {
    const auto& input = *field.input;
    const auto selected = choice_state(app, target);
    if (!selected || input.options.empty()) return;
    if (is_inline_checkbox(input)) {
        const size_t next = field.effective && *field.effective == input.options.front().value ? 1u : 0u;
        if (available(*selected, next)) apply(app, target, input.options[next].value);
        return;
    }
    if (const auto choice = app.choose_inline_input_popup(target.node, input, *selected, field.effective, field.bounds)) {
        choose_option(app, target, *choice);
    }
}

const InlineNodeEditor::Target* InlineNodeEditor::number_target() const noexcept {
    if (!edit_) return nullptr;
    if (seek_number_target_) return &*seek_number_target_;
    if (last_field_ && (edit_kind_ == InputEditorKind::Number || edit_kind_ == InputEditorKind::Slider)) {
        return &*last_field_;
    }
    return nullptr;
}

std::optional<InlineNodeEditor::NumberField> InlineNodeEditor::locate_number(Win32App& app, const Target& target) {
    if (target.input >= 0) {
        const auto field = locate(app, target);
        if (!field || (field->input->kind != "number" && field->input->kind != "slider")) return std::nullopt;
        const auto inner = inline_input_edit_bounds(field->bounds, *field->input, static_cast<float>(screen_viewport(app).zoom));
        return NumberField{number_draft_rules(*field->input), field->effective ? *field->effective : JsonValue{},
                           field->bounds, inner};
    }

    const auto& store = app.controller_.store();
    const auto index = target.document == store.document_id() ? store.find_node_index(target.node) : std::nullopt;
    if (!index || !store.envelope().can_edit_and_save()) return std::nullopt;
    const auto seek = inspect_frame_seek(store, app.editor_catalog(), app.chrome_.seek_videos(), *index);
    if (!seek || !seek->can_seek()) return std::nullopt;
    const auto bounds = app.frame_seek_layout(target.node).number;
    if (!bounds.valid()) return std::nullopt;
    NumberDraftRules rules;
    rules.min = 0.0;
    rules.max = static_cast<double>(std::max(int64_t{0}, seek->video->frame_count - 1));
    rules.default_value = seek->sources.front().input->default_value.as_number();
    return NumberField{rules, JsonValue(seek->frame), bounds, small_number_edit_bounds(bounds, app.frame_seek_scale())};
}

bool InlineNodeEditor::write_number_text(std::string_view text) {
    const auto shown = to_wide(text);
    if (shown == edit_text(edit_)) return false;
    DWORD start = 0;
    DWORD end = 0;
    ::SendMessageW(edit_, EM_GETSEL, reinterpret_cast<WPARAM>(&start), reinterpret_cast<LPARAM>(&end));
    ::SetWindowTextW(edit_, shown.c_str());
    ::SendMessageW(edit_, EM_SETSEL, start, end);
    dirty_ = true;
    return true;
}

bool InlineNodeEditor::step_draft(Win32App& app, double steps) {
    const auto* target = number_target();
    if (!target) return false;
    const auto field = locate_number(app, *target);
    if (!field) return false;
    const auto draft = to_utf8(edit_text(edit_));
    return draft && write_number_text(step_number_draft(field->rules, *draft, steps));
}

void InlineNodeEditor::set_slider_number_preview(Win32App& app, std::optional<double> value) {
    if (edit_kind_ != InputEditorKind::Slider || slider_target_ || !last_field_) return;
    const auto& target = *last_field_;
    auto& preview = app.chrome_.inline_slider_draft;
    if (!value) {
        if (!preview) return;
        preview.reset();
    } else if (preview && preview->matches(target.document, target.node, target.input)) {
        if (preview->value == *value || (std::isnan(preview->value) && std::isnan(*value))) return;
        preview->value = *value;
    } else {
        preview = UiChromeState::InlineSliderDraft{target.document, target.node, target.input, *value};
    }
    app.force_present_ = true;
}

bool InlineNodeEditor::on_active_stepper_click(Win32App& app, float x, float y) {
    const auto* target = number_target();
    if (!target || ::GetFocus() != edit_) return false;
    const auto modifiers = query_key_modifiers();
    if (modifiers.command_ctrl() || modifiers.shift || (modifiers.alt && !modifiers.altgr)
        || key_down(VK_SPACE) || accessibility::native_text_composing(edit_)) return false;
    const auto field = locate_number(app, *target);
    if (!field || !field->bounds.contains(x, y) || x <= field->edit_bounds.x1) return false;
    if (app.maximized_preview_) {
        if (!app.frame_seek_bounds().contains(x, y)) return false;
    } else {
        const auto hit = app.canvas_node_at(x, y);
        if (!hit || app.controller_.store().nodes()[*hit].id != target->node
            || app.minimap_at(x, y) || app.marquee_selection_contains(x, y)) return false;
    }
    begin_number_stepper(app, y <= field->bounds.center_y() ? 1 : -1);
    return true;
}

void InlineNodeEditor::begin_number_stepper(Win32App& app, int direction) {
    cancel_publish(app);
    if (!step_draft(app, direction)) return;
    number_step_direction_ = direction;
    number_step_deadline_ = ::GetTickCount64() + kNumberRepeatDelayMs;
    ::SetCapture(app.hwnd_);
    if (::GetCapture() == app.hwnd_) {
        ::SetTimer(app.hwnd_, kNumberStepperTimer, kNumberRepeatIntervalMs, nullptr);
    } else {
        end_number_stepper(app, true);
    }
}

void InlineNodeEditor::end_number_stepper(Win32App& app, bool auto_publish) {
    if (std::exchange(number_step_direction_, 0) == 0) return;
    number_step_deadline_ = 0;
    ::KillTimer(app.hwnd_, kNumberStepperTimer);
    if (::GetCapture() == app.hwnd_) ::ReleaseCapture();
    if (!auto_publish || !edit_ || !dirty_) return;
    if (seek_number_target_) publish_number(app, NumberCommit::SeekStep);
    else schedule_publish(app);
}

bool InlineNodeEditor::on_number_stepper_motion(Win32App& app, float x, float y, bool release) {
    if (number_step_direction_ == 0) return false;
    const auto* target = number_target();
    const auto field = target ? locate_number(app, *target) : std::nullopt;
    const bool on_stepper = field && field->bounds.contains(x, y) && x > field->edit_bounds.x1
        && (y <= field->bounds.center_y()) == (number_step_direction_ > 0);
    if (release) {
        end_number_stepper(app, on_stepper);
    } else if (number_step_deadline_ != 0 && !on_stepper) {
        number_step_deadline_ = 0;
        ::KillTimer(app.hwnd_, kNumberStepperTimer);
    }
    return true;
}

bool InlineNodeEditor::focus_slider_track(Win32App& app, const Target& target, const Field& field, bool keyboard) {
    if (!field.track.valid() || !intersection(field.track, canvas_bounds(app)).valid()) return false;
    last_field_ = target;
    slider_track_focused_ = true;
    slider_track_focus_visible_ = keyboard;
    button_focused_ = false;
    app.force_present_ = true;
    return true;
}

bool InlineNodeEditor::on_slider_key(Win32App& app, WPARAM key) {
    if (key == VK_ESCAPE) {
        close(app, false);
        return true;
    }
    if (!last_field_) return false;
    const Target target = *last_field_;
    const auto field = locate(app, target);
    if (!field || !field->track.valid()) return false;
    const auto& input = *field->input;
    const double current = field->effective ? field->effective->as_number() : input.default_value.as_number();
    std::optional<double> next;
    if (key == VK_HOME || key == VK_END) next = slider_value_for_fraction(input, key == VK_HOME ? 0.0 : 1.0);
    else if (key == VK_LEFT || key == VK_DOWN) next = slider_step_value(input, current, -1);
    else if (key == VK_RIGHT || key == VK_UP) next = slider_step_value(input, current, 1);
    else if (key == VK_PRIOR || key == VK_NEXT) {
        if (const auto fraction = slider_fraction_for_value(input, current)) {
            next = slider_value_for_fraction(input, *fraction + (key == VK_PRIOR ? 0.1 : -0.1));
        }
    }
    else return false;
    if (next) {
        clear_invalid_number(app, target);
        apply(app, target, JsonValue(*next));
    }
    return true;
}

void InlineNodeEditor::begin_slider(
    Win32App& app, const Target& target, const Field& field, float x, bool reset
) {
    clear_invalid_number(app, target);
    focus_slider_track(app, target, field, /*keyboard=*/false);
    if (reset) {
        if (field.input->has_default) apply(app, target, field.input->default_value);
        return;
    }
    const auto value = slider_value_for_fraction(*field.input, (x - field.track.x0) / field.track.width());
    if (!value) return;
    slider_target_ = target;
    app.chrome_.inline_slider_draft = UiChromeState::InlineSliderDraft{target.document, target.node, target.input, *value, true};
    app.force_present_ = true;
    ::SetCapture(app.hwnd_);
    if (::GetCapture() != app.hwnd_) finish_slider(app, true);
}

bool InlineNodeEditor::on_slider_motion(Win32App& app, float x, bool release) {
    if (!slider_target_) return false;
    const auto& target = *slider_target_;
    const auto field = locate(app, target);
    auto& draft = app.chrome_.inline_slider_draft;
    if (!field || !field->track.valid() || !draft || !draft->matches(target.document, target.node, target.input)) {
        finish_slider(app, false);
        return true;
    }
    const auto next = slider_value_for_fraction(*field->input, (x - field->track.x0) / field->track.width());
    if (next && *next != draft->value) {
        draft->value = *next;
        app.force_present_ = true;
    }
    if (release) finish_slider(app, true);
    return true;
}

void InlineNodeEditor::on_capture_lost(Win32App& app) {
    if (pressed_control_) {
        const auto* field = std::get_if<PressedField>(&*pressed_control_);
        app.force_present_ |= !field || field->grouped_choice.has_value();
    }
    pressed_control_.reset();
    end_number_stepper(app, false);
    finish_slider(app, true);
}

void InlineNodeEditor::on_canvas_focus_lost(Win32App& app) {
    if (!edit_) close(app, false);
}

void InlineNodeEditor::finish_slider(Win32App& app, bool commit) {
    auto target = std::exchange(slider_target_, std::nullopt);
    if (!target) return;
    const auto draft = std::exchange(app.chrome_.inline_slider_draft, std::nullopt);
    if (::GetCapture() == app.hwnd_) ::ReleaseCapture();
    if (commit && draft && draft->matches(target->document, target->node, target->input) && std::isfinite(draft->value)) {
        apply(app, *target, JsonValue(draft->value));
    }
    app.force_present_ = true;
}

void InlineNodeEditor::schedule_publish(Win32App& app) {
    deadline_ = ::GetTickCount64() + kDraftCommitDelayMs;
    ::SetTimer(app.hwnd_, kDraftTimer, kDraftCommitDelayMs, nullptr);
}

void InlineNodeEditor::cancel_publish(Win32App& app) {
    if (std::exchange(deadline_, 0) != 0) ::KillTimer(app.hwnd_, kDraftTimer);
}

bool InlineNodeEditor::matches_invalid_number(const Win32App& app, const Target& target) noexcept {
    return app.chrome_.find_number_draft({target.document, target.node, target.input}) != nullptr;
}

void InlineNodeEditor::clear_invalid_number(Win32App& app, const Target& target) {
    app.force_present_ |= app.chrome_.erase_number_draft({target.document, target.node, target.input});
}

bool InlineNodeEditor::publish(Win32App& app, bool final) {
    if (number_target()) return publish_number(app, final ? NumberCommit::Final : NumberCommit::Delayed);
    if (!edit_ || !dirty_ || !last_field_) return true;
    const Target target = *last_field_;
    const auto field = locate(app, target);
    if (!field || classify_input_kind(field->input->kind) != edit_kind_) {
        if (final) app.set_notice("The edited input is no longer available.", true);
        return false;
    }
    const std::wstring before = edit_text(edit_);
    const std::wstring text = clean_text(before, *field->input);
    const auto value = to_utf8(text);
    if (!value) {
        if (final) app.set_notice("The input contains an incomplete Unicode character.", true);
        return false;
    }
    const InputSchema& input = *field->input;
    std::wstring display = multiline_ ? multiline_display_text(text) : text;
    if (value->empty() && !input.allow_empty_string && input.optional) {
        if (!apply(app, target, std::nullopt, edit_session_)) return false;
    } else {
        const auto checked = validate_and_canonicalize_input_value(input, JsonValue(*value));
        if (checked.ok) {
            if (!apply(app, target, checked.canonical_value, edit_session_)) return false;
        } else {
            const auto fallback = to_wide(input.default_value.as_string());
            display = multiline_ ? multiline_display_text(fallback) : fallback;
            auto reset = AuthoringEdit::make_reset_node_input(target.node, target.input);
            reset.coalesce_id = edit_session_;
            if (!apply_edit(app, reset)) return false;
        }
    }
    if (edit_ && display != before) {
        DWORD start = 0;
        DWORD end = 0;
        ::SendMessageW(edit_, EM_GETSEL, reinterpret_cast<WPARAM>(&start), reinterpret_cast<LPARAM>(&end));
        ::SetWindowTextW(edit_, display.c_str());
        ::SendMessageW(edit_, EM_SETSEL, start, end);
    }
    dirty_ = false;
    cancel_publish(app);
    return true;
}

bool InlineNodeEditor::publish_number(Win32App& app, NumberCommit commit) {
    const auto* current = number_target();
    const bool snapshot = commit == NumberCommit::Snapshot;
    if (!current || (!dirty_ && commit != NumberCommit::Enter)) return !snapshot || commit_number_drafts(app);
    const Target target = *current;
    const auto field = locate_number(app, target);
    if (!field) {
        if (commit != NumberCommit::Delayed) app.set_notice("The edited number is no longer available.", true);
        return false;
    }
    const auto text = to_utf8(edit_text(edit_));
    if (!text) {
        if (commit != NumberCommit::Delayed) app.set_notice("The number contains an incomplete Unicode character.", true);
        return false;
    }

    const auto value = read_number_draft(field->rules, *text);
    if (value.kind == NumberDraftValue::Kind::Invalid) {
        app.chrome_.retain_number_draft({
            target.document, target.node, target.input, field->effective, *text, false,
        });
        app.force_present_ = true;
        if (snapshot && !commit_number_drafts(app)) return false;
    } else {
        const HWND active = edit_;
        if (target.input < 0) {
            const auto frame = round_seek_frame(value.value);
            const bool accepted = commit == NumberCommit::SeekStep ? app.step_frame_seek(target.node, frame)
                                                                   : app.set_frame_seek(target.node, frame);
            if (!accepted) return false;
        } else if (snapshot) {
            if (!commit_number_drafts(app, &target, value)) return false;
        } else if (!apply(app, target, value.kind == NumberDraftValue::Kind::Clear
                       ? std::nullopt : std::optional{JsonValue(value.value)}, edit_session_)) {
            return false;
        }
        clear_invalid_number(app, target);
        if (edit_ != active) return true;
        write_number_text(value.kind == NumberDraftValue::Kind::Clear ? std::string{}
                                                                     : format_number_draft(field->rules, value.value));
        set_slider_number_preview(app, std::nullopt);
        // Focus can outlast a commit. Later edits of this field start a separate undo entry.
        ++edit_session_;
    }
    dirty_ = false;
    cancel_publish(app);
    return true;
}

bool InlineNodeEditor::commit_number_drafts(Win32App& app, const Target* active, NumberDraftValue active_value) {
    const auto& drafts = app.chrome_.inline_number_drafts;
    if (drafts.empty() && !active) return true;
    const auto& geometry = app.synced_scene_geometry();
    std::vector<AuthoringEdit> edits;
    std::vector<Target> committed;
    const auto stage = [&](const Target& target, const Field& field, NumberDraftValue value, uint64_t session) {
        auto edit = value_edit(app, target, field, value.kind == NumberDraftValue::Kind::Clear
            ? std::nullopt : std::optional{JsonValue(value.value)}, session, true);
        if (edit) edits.push_back(std::move(*edit));
    };
    // Stable key order for retained controls. A currently edited value is the final write.
    for (const auto& draft : drafts) {
        if (!draft.normalized_on_blur) continue;
        Target target{draft.document_id, draft.node_id, draft.input_id};
        if (active && target == *active) continue;
        const auto field = locate(app, target.document, target.node, target.input, &geometry, FieldScope::Document);
        if (!field || field->input->kind != "slider" || !draft.matches_effective(field->effective)) continue;
        const auto value = read_number_draft(number_draft_rules(*field->input), draft.text);
        if (value.kind != NumberDraftValue::Kind::Number) continue;
        stage(target, *field, value, 0);
        committed.push_back(std::move(target));
    }
    if (active) {
        const auto field = locate(app, *active, &geometry);
        if (!field) return false;
        stage(*active, *field, active_value, edit_session_);
    }

    if (edits.size() == 1u) {
        if (!apply_edit(app, edits.front())) return false;
    } else if (!edits.empty() && !apply_edit(app, AuthoringEdit::make_batch(std::move(edits)))) {
        return false;
    }
    if (!committed.empty()) {
        app.force_present_ |= std::erase_if(app.chrome_.inline_number_drafts, [&](const auto& draft) {
            return std::ranges::binary_search(committed, draft.key(), {}, [](const Target& target) {
                return UiChromeState::InvalidNumberDraft::Key{target.document, target.node, target.input};
            });
        }) != 0;
    }
    return true;
}

bool InlineNodeEditor::has_stock_edit_context_menu() const noexcept {
    return !note_edit_ && !rename_target_ && (seek_number_target_
        || (last_field_ && (edit_kind_ == InputEditorKind::Text
            || edit_kind_ == InputEditorKind::Number || edit_kind_ == InputEditorKind::Slider)));
}

void InlineNodeEditor::show_edit_context_menu(Win32App& app, POINT screen_point) {
    if (!edit_ || ::GetFocus() != edit_ || !has_stock_edit_context_menu() || app.is_any_modal_open()
        || app.closing_for_render_release_ || app.destroy_window_called_ || app.fatal_exit_pending_
        || accessibility::native_text_composing(edit_)) return;

    if (screen_point.x == -1 && screen_point.y == -1) {
        RECT visible{};
        if (!::GetClientRect(edit_, &visible) || ::IsRectEmpty(&visible)) return;
        if (edit_clip_ && !::IntersectRect(&visible, &visible, &*edit_clip_)) return;

        DWORD selection_start = 0;
        DWORD selection_end = 0;
        ::SendMessageW(edit_, EM_GETSEL,
            reinterpret_cast<WPARAM>(&selection_start), reinterpret_cast<LPARAM>(&selection_end));
        GUITHREADINFO gui{};
        gui.cbSize = sizeof(gui);
        const bool has_caret = ::GetGUIThreadInfo(::GetCurrentThreadId(), &gui) && gui.hwndCaret == edit_
            && gui.rcCaret.bottom > gui.rcCaret.top;
        const LONG half_line = has_caret ? (gui.rcCaret.bottom - gui.rcCaret.top) / 2
            : std::max(1, font_height_ / 2);

        // The native caret covers the empty buffer and the insertion past the last character.
        const LRESULT character_position = selection_start == selection_end && has_caret
            ? -1 : ::SendMessageW(edit_, EM_POSFROMCHAR, selection_start, 0);
        POINT point{};
        if (character_position != -1) {
            point = {GET_X_LPARAM(character_position), GET_Y_LPARAM(character_position) + half_line};
        } else if (has_caret) {
            point = {gui.rcCaret.left, gui.rcCaret.top + half_line};
        } else {
            RECT text{};
            ::SendMessageW(edit_, EM_GETRECT, 0, reinterpret_cast<LPARAM>(&text));
            point = {text.left, text.top + half_line};
        }
        point.x = std::clamp(point.x, visible.left, visible.right - 1);
        point.y = std::clamp(point.y, visible.top, visible.bottom - 1);
        if (!::ClientToScreen(edit_, &point)) return;
        screen_point = point;
    }
    const auto kind = edit_kind_;
    const Target target = seek_number_target_ ? *seek_number_target_ : *last_field_;
    const auto& store = app.controller_.store();
    if (target.document != store.document_id()) return;
    const auto before = store.current_state_token();
    const bool typed_number = dirty_;

    // Stock's menu takes focus from the input. Finish that blur before reading its menu value.
    if (!finish_for_command(app, false) || edit_ || target.document != store.document_id()
        || ::GetFocus() != app.hwnd_) return;
    app.submit_frame_if_changed(false);
    if (kind == InputEditorKind::VideoSeek) {
        if (typed_number && store.current_state_token() != before) app.preview_frame_seek(target.node);
        app.show_frame_seek_context_menu_for_node(target.node, screen_point);
        return;
    }

    const auto index = store.find_node_index(target.node);
    const auto field = locate(app, target);
    if (!index || !field || classify_input_kind(field->input->kind) != kind) return;
    if (kind == InputEditorKind::Text) {
        app.show_inline_text_context_menu(*index, *field->input, screen_point);
    } else {
        app.show_inline_number_context_menu(*index, {field->input, false, {}}, screen_point);
    }
}

LRESULT CALLBACK InlineNodeEditor::edit_context_menu_proc(
    HWND edit, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR context
) {
    if (msg == WM_NCDESTROY) ::RemoveWindowSubclass(edit, edit_context_menu_proc, id);
    if (msg == WM_CONTEXTMENU) {
        auto& app = *reinterpret_cast<Win32App*>(context);
        auto& editor = app.inline_node_editor_;
        if (editor.edit_ == edit) {
            editor.show_edit_context_menu(app, {GET_X_LPARAM(lp), GET_Y_LPARAM(lp)});
            return 0;
        }
    }
    return ::DefSubclassProc(edit, msg, wp, lp);
}

bool InlineNodeEditor::translate_message(Win32App& app, const MSG& msg) {
    if (!edit_ || msg.hwnd != edit_) return false;
    if (app.maximized_preview_ && app.preview_fullscreen_ && msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE
        && !key_down(VK_MENU) && !key_down(VK_CONTROL) && !accessibility::native_text_composing(edit_)) {
        app.on_key_down(VK_ESCAPE);
        return true;
    }
    if (number_target() && (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK
        || msg.message == WM_KEYDOWN || msg.message == WM_SYSKEYDOWN)) cancel_publish(app);
    if ((msg.message == WM_KEYDOWN || msg.message == WM_SYSKEYDOWN) && has_stock_edit_context_menu()
        && !key_down(VK_MENU) && !key_down(VK_CONTROL)
        && (msg.wParam == VK_APPS || (msg.wParam == VK_F10 && key_down(VK_SHIFT)))) {
        if ((msg.lParam & (static_cast<LPARAM>(1) << 30)) == 0) show_edit_context_menu(app, {-1, -1});
        return true;
    }
    if (msg.message == WM_CHAR && msg.wParam >= 0x20u && msg.wParam != 0x7fu
        && (edit_kind_ == InputEditorKind::Number || edit_kind_ == InputEditorKind::Slider || seek_number_target_)
        && !is_number_draft_character(static_cast<char32_t>(msg.wParam))
        && !accessibility::native_text_composing(edit_)) return true;
    if (msg.message != WM_KEYDOWN || key_down(VK_MENU)) return false;
    if (accessibility::native_text_composing(edit_)) return false;
    const WPARAM key = msg.wParam;
    const bool control = key_down(VK_CONTROL);
    if (control && !key_down(VK_SHIFT) && key == 'A') {
        ::SendMessageW(edit_, EM_SETSEL, 0, -1);
        return true;
    }
    if (control && key == VK_TAB) {
        if (app.maximized_preview_) return true;
        if (finish_for_command(app)) app.shell_.focus_from_graph(key_down(VK_SHIFT));
        return true;
    }
    if (rename_target_) {
        if (control) return false;
        if (key == VK_ESCAPE) { close(app, true); return true; }
        if (key == VK_RETURN) {
            (void)finish_for_command(app);
            return true;
        }
        if (key == VK_TAB) {
            const auto target = *rename_target_;
            const bool shift = key_down(VK_SHIFT);
            if (finish_for_command(app)) {
                if (target.input < 0) {
                    if (!app.focus_after_header_rename(target.document, target.node, shift))
                        app.shell_.focus_from_graph(shift);
                } else if (app.graph_accessibility_focus_ && !app.on_graph_accessibility_key(key, shift)) {
                    app.shell_.focus_from_graph(shift);
                }
            }
            return true;
        }
        return false;
    }
    if (const auto* number = number_target()) {
        if (key == VK_UP || key == VK_DOWN) {
            const double factor = key_down(VK_SHIFT) ? 10.0 : control ? 0.1 : 1.0;
            step_draft(app, key == VK_UP ? factor : -factor);
            return true;
        }
        if (key == VK_HOME || key == VK_END) {
            if (const auto field = locate_number(app, *number)) {
                const double limit = key == VK_HOME ? field->rules.min : field->rules.max;
                write_number_text(std::isfinite(limit) ? format_js_number(limit)
                    : limit > 0.0 ? "Infinity" : "-Infinity");
            }
            return true;
        }
        if (key == VK_RETURN && !control) {
            const std::string seek_node = seek_number_target_ ? number->node : std::string{};
            const auto before = app.controller_.store().current_state_token();
            if (publish_number(app, NumberCommit::Enter) && !seek_node.empty()
                && app.controller_.store().current_state_token() != before) app.preview_frame_seek(seek_node, true);
            return true;
        }
    }
    if (control) return false;
    if (key == VK_ESCAPE) {
        const auto& target = seek_number_target_ ? seek_number_target_ : last_field_;
        if (target) clear_invalid_number(app, *target);
        // Cancel the draft before closing the viewer, which may otherwise flush its EDIT.
        close(app, true);
        if (app.maximized_preview_) {
            app.graph_accessibility_show_focus_ = true;
            app.request_close_maximized_preview();
        }
        return true;
    }
    if (seek_number_target_) {
        if (key == VK_TAB) {
            const auto node = seek_number_target_->node;
            const auto before = app.controller_.store().current_state_token();
            const bool typed_number = dirty_;
            if (finish_for_command(app, false)) {
                if (typed_number && app.controller_.store().current_state_token() != before) app.preview_frame_seek(node);
                if (!edit_) {
                    const bool backwards = key_down(VK_SHIFT);
                    if (!app.on_graph_accessibility_key(key, backwards) && !app.maximized_preview_)
                        app.shell_.focus_from_graph(backwards);
                }
            }
            return true;
        }
        return false;
    }
    if (key == VK_TAB) {
        const auto target = app.maximized_preview_ ? std::nullopt : last_field_;
        const bool shift = key_down(VK_SHIFT);
        finish(app, true);
        if (target) {
            if (!app.focus_after_inline_input(target->document, target->node, target->input, shift))
                app.shell_.focus_from_graph(shift);
        } else if (app.graph_accessibility_focus_) {
            if (!app.on_graph_accessibility_key(key, shift)) app.shell_.focus_from_graph(shift);
        } else (void)advance(app, shift);
        return true;
    }
    if (key == VK_RETURN && !multiline_) {
        (void)finish_for_command(app);
        return true;
    }
    return false;
}

bool InlineNodeEditor::on_command(Win32App& app, WPARAM command, HWND sender) {
    if (!edit_ || sender != edit_) return false;
    if (HIWORD(command) == EN_CHANGE) {
        dirty_ = true;
        // The EDIT's caret reaches past its one-line client onto the canvas; a present repaints what it left there.
        if (rename_target_) app.force_present_ = true;
        if (edit_kind_ == InputEditorKind::Text) {
            remove_invalid_characters(app);
            schedule_publish(app);
        } else {
            cancel_publish(app);
            if (edit_kind_ == InputEditorKind::Slider) {
                const auto draft = to_utf8(edit_text(edit_));
                set_slider_number_preview(app, draft ? std::optional{ecmascript_string_to_number(*draft)} : std::nullopt);
            }
        }
    } else if (HIWORD(command) == EN_KILLFOCUS) {
        // Fullscreen relayout can briefly transfer focus while retaining this viewer EDIT.
        if (app.maximized_preview_ && app.changing_window_fullscreen_) return true;
        const auto seek_node = dirty_ && seek_number_target_ ? seek_number_target_->node : std::string{};
        const auto before = app.controller_.store().current_state_token();
        finish(app);
        if (!seek_node.empty() && app.controller_.store().current_state_token() != before) app.preview_frame_seek(seek_node);
    }
    return true;
}

void InlineNodeEditor::remove_invalid_characters(Win32App& app) {
    const auto field = last_field_ ? locate(app, *last_field_) : std::nullopt;
    if (!field || field->is_note || field->input->invalid_pattern.empty()) return;
    const std::wstring text = edit_text(edit_);
    const std::wstring invalid = first_invalid_character(text, to_wide(field->input->invalid_pattern));
    if (invalid.empty()) return;

    // As stock TextInput.tsx: the characters go at once and a hint names the first one.
    DWORD start = 0;
    DWORD end = 0;
    ::SendMessageW(edit_, EM_GETSEL, reinterpret_cast<WPARAM>(&start), reinterpret_cast<LPARAM>(&end));
    const auto display = [&](std::wstring raw) {
        const std::wstring cleaned = clean_text(std::move(raw), *field->input);
        return multiline_ ? multiline_display_text(cleaned) : cleaned;
    };
    const std::wstring next = display(text);
    const auto caret = static_cast<DWORD>(display(text.substr(0, std::min<size_t>(start, text.size()))).size());
    ::SetWindowTextW(edit_, next.c_str());
    ::SendMessageW(edit_, EM_SETSEL, caret, caret);

    RECT anchor{};
    if (!::GetWindowRect(edit_, &anchor)) return;
    invalid_character_hint_ = invalid_character_hint(app.translator(), invalid);
    app.shell_.show_path_field_hint(anchor, invalid_character_hint_);
    ::SetTimer(app.hwnd_, kInvalidCharacterTimer, kInvalidCharacterHintMs, nullptr);
}

void InlineNodeEditor::hide_invalid_character_hint(Win32App& app) {
    if (invalid_character_hint_.empty()) return;
    invalid_character_hint_.clear();
    ::KillTimer(app.hwnd_, kInvalidCharacterTimer);
    app.shell_.hide_input_hint();
}

bool InlineNodeEditor::on_timer(Win32App& app, UINT_PTR timer) {
    if (timer == kInvalidCharacterTimer) {
        hide_invalid_character_hint(app);
        return true;
    }
    if (timer == kNumberStepperTimer) {
        if (number_step_deadline_ && ::GetTickCount64() >= number_step_deadline_
            && !step_draft(app, number_step_direction_)) {
            number_step_deadline_ = 0;
            ::KillTimer(app.hwnd_, kNumberStepperTimer);
        }
        return true;
    }
    if (timer != kDraftTimer) return false;
    ::KillTimer(app.hwnd_, kDraftTimer);
    if (edit_ && dirty_ && deadline_) {
        if (accessibility::native_text_composing(edit_)) {
            schedule_publish(app);
            return true;
        }
        const ULONGLONG now = ::GetTickCount64();
        if (now < deadline_) {
            ::SetTimer(app.hwnd_, kDraftTimer, static_cast<UINT>(deadline_ - now), nullptr);
        } else {
            publish(app, false);
            deadline_ = 0;
        }
    }
    return true;
}

bool InlineNodeEditor::uses_theme_colors() const noexcept {
    return !note_edit_;
}

HBRUSH InlineNodeEditor::edit_brush(HWND sender, HDC dc) const noexcept {
    if (!edit_ || sender != edit_ || !brush_) return nullptr;
    ::SetTextColor(dc, note_edit_ ? kNoteEditForeground : themed_fg_);
    ::SetBkColor(dc, note_edit_ ? kNoteEditBackground : themed_bg_);
    return brush_;
}

RgbaColor InlineNodeEditor::fill_under(Win32App& app, float x) const {
    // A node title's rename box is see-through over the header's gradient; fields sit on bg-700.
    if (rename_target_ && rename_target_->input < 0) {
        const auto& store = app.controller_.store();
        const auto& geometry = app.synced_scene_geometry();
        if (const auto index = store.find_node_index(rename_target_->node); index && *index < geometry.nodes().size()) {
            const auto& entry = geometry.nodes()[*index];
            const auto viewport = screen_viewport(app);
            const float z = static_cast<float>(viewport.zoom);
            const float left = static_cast<float>(viewport.world_to_screen_x(entry.box.x)) + entry.card_border * z;
            const float right = left + (static_cast<float>(entry.box.width) - 2.0f * entry.card_border) * z;
            return node_header_color_at(app.editor_catalog(), store.nodes()[*index],
                geometry.card_state(*index).mode.effectively_disabled(), app.resolved_theme_, left, right, x);
        }
    }
    return app.resolved_theme_.bg_700;
}

void InlineNodeEditor::sync_themed_colors(const ThemePalette& theme, const RgbaColor& bg) {
    const COLORREF background = RGB(bg.r8(), bg.g8(), bg.b8());
    const auto ink_over_background = [&](bool placeholder) {
        const auto ink = inline_text_ink(theme.is_light, placeholder);
        const float base = 1.0f - ink.a;
        const RgbaColor mixed{ink.r * ink.a + bg.r * base, ink.g * ink.a + bg.g * base, ink.b * ink.a + bg.b * base};
        return RGB(mixed.r8(), mixed.g8(), mixed.b8());
    };
    const COLORREF foreground = ink_over_background(false);
    const COLORREF cue = ink_over_background(true);
    if (!brush_ || background != themed_bg_) {
        const HBRUSH brush = ::CreateSolidBrush(background);
        if (!brush) return;
        if (const auto old = std::exchange(brush_, brush)) ::DeleteObject(old);
    } else if (foreground == themed_fg_ && cue == cue_ink_) {
        return;
    }
    themed_bg_ = background;
    themed_fg_ = foreground;
    cue_ink_ = cue;
    set_edit_cue_ink(edit_, cue);
    ::InvalidateRect(edit_, nullptr, TRUE);
}

bool InlineNodeEditor::flush(Win32App& app, bool snapshot) {
    if (!app.finish_widget_resize(true)) return false;
    end_number_stepper(app, false);
    app.cancel_frame_seek(true);
    finish_slider(app, true);
    const bool has_retained = snapshot
        && std::ranges::any_of(app.chrome_.inline_number_drafts, &UiChromeState::InvalidNumberDraft::normalized_on_blur);
    if (rename_target_) {
        if (!publish_name(app)) return false;
        return !has_retained || commit_number_drafts(app);
    }
    if (seek_number_target_ && !dirty_) {
        const std::string node = seek_number_target_->node;
        app.finish_frame_seek_steps_for_edit(node);
        return !has_retained || commit_number_drafts(app);
    }
    if (has_retained) {
        if (const auto* target = number_target(); target && target->input >= 0) {
            return publish_number(app, NumberCommit::Snapshot);
        }
    }
    if (!publish(app, true)) return false;
    return !has_retained || commit_number_drafts(app);
}

bool InlineNodeEditor::publish_name(Win32App& app) {
    if (!edit_) return true;
    const auto target = *rename_target_;
    const bool image = target.input >= 0;
    if (image && !dirty_) return true;
    const auto& store = app.controller_.store();
    const auto* node = target.document == store.document_id() ? store.find_node(target.node) : nullptr;
    if (!node || !store.envelope().can_edit_and_save()) {
        app.set_notice(image ? "The image name is no longer editable." : "The node name is no longer editable.", true);
        return false;
    }
    const auto* schema = app.editor_catalog().find(node->schema_id);
    const auto* input = image && schema ? schema->find_input(target.input) : nullptr;
    if (image && (!input || input->kind != "generic" || node->is_locked || node->is_collapsed
        || !is_nameable_image_input(*schema, target.input))) {
        app.set_notice("The image name is no longer editable.", true);
        return false;
    }
    const auto normal = normalize_name(edit_text(edit_), image);
    auto name = to_utf8(normal);
    if (!name) {
        app.set_notice("The name contains an incomplete Unicode character.", true);
        return false;
    }
    const auto default_name = to_wide(input ? input->label
        : schema ? schema->name : SchemaCatalog::fallback_display_name(node->schema_id));
    const bool default_alias = image
        ? ::CompareStringOrdinal(normal.c_str(), -1, default_name.c_str(), -1, TRUE) == CSTR_EQUAL
        : matches_default_node_name(normal, default_name);
    if (default_alias) name->clear();
    const auto property = image ? NodeAuthoringProperty::ImageCompare : NodeAuthoringProperty::Name;
    JsonValue value;
    if (image) {
        value = node->image_compare.is_object() ? node->image_compare : JsonValue::make_object();
        const auto* old_names = value.find("names");
        auto names = old_names && old_names->is_object() ? *old_names : JsonValue::make_object();
        const auto key = std::to_string(target.input);
        if (name->empty()) names.erase(key);
        else names.set(key, JsonValue(std::move(*name)));
        if (names.as_object().empty()) value.erase("names");
        else value.set("names", std::move(names));
    } else {
        value = JsonValue(std::move(*name));
    }
    if (!apply_edit(app, AuthoringEdit::make_set_node_property(
            node->id, property, std::move(value)))) return false;
    dirty_ = false;
    return true;
}

bool InlineNodeEditor::finish_for_command(Win32App& app, bool keep_invalid_number) {
    return finish_command_edit(app, keep_invalid_number, false);
}

bool InlineNodeEditor::finish_for_snapshot(Win32App& app, bool keep_invalid_number) {
    return finish_command_edit(app, keep_invalid_number, true);
}

bool InlineNodeEditor::finish_command_edit(Win32App& app, bool keep_invalid_number, bool snapshot) {
    if (!flush(app, snapshot)) return false;
    if (seek_number_target_) {
        if (!keep_invalid_number || !matches_invalid_number(app, *seek_number_target_)) close(app, true);
        return true;
    }
    if (!keep_invalid_number || rename_target_ || !edit_ || edit_kind_ == InputEditorKind::Text || !last_field_
        || !matches_invalid_number(app, *last_field_)) close(app, true);
    return true;
}

bool InlineNodeEditor::has_pending_number_edits(Win32App& app) const {
    const auto& drafts = app.chrome_.inline_number_drafts;
    if (drafts.empty()) return false;
    const auto& geometry = app.synced_scene_geometry();
    return std::ranges::any_of(drafts, [&](const auto& draft) {
        if (!draft.normalized_on_blur) return false;
        const auto field = locate(app, draft.document_id, draft.node_id, draft.input_id, &geometry, FieldScope::Document);
        if (!field || field->input->kind != "slider" || !draft.matches_effective(field->effective)) return false;
        const auto value = read_number_draft(number_draft_rules(*field->input), draft.text);
        return value.kind == NumberDraftValue::Kind::Number && draft.effective != JsonValue(value.value);
    });
}

void InlineNodeEditor::finish(Win32App& app, bool restore_focus) {
    (void)flush(app);
    close(app, restore_focus);
}

void InlineNodeEditor::discard(Win32App& app) {
    finish_slider(app, false);
    close(app, false);
    last_field_.reset();
}

void InlineNodeEditor::close(Win32App& app, bool restore_focus) {
    end_number_stepper(app, false);
    hide_invalid_character_hint(app);
    if (std::exchange(slider_track_focused_, false)) app.force_present_ = true;
    cancel_control_press(app);
    checkbox_space_press_.reset();
    if (const auto rename = std::exchange(rename_target_, std::nullopt)) {
        app.chrome_.renaming_node_id.clear();
        app.chrome_.renaming_input_id = -1;
        app.force_present_ = true;
        if (rename->input < 0 && edit_) {
            app.graph_accessibility_.structure_changed();
            if (app.pending_viewport_export_.active && app.pending_viewport_export_.capture_request_id == 0u) {
                ::PostMessageW(app.hwnd_, kWmAppPreviewEvent, 0, 0);
            }
        }
    }
    if (std::exchange(note_edit_, false)) {
        app.chrome_.editing_note_node_id.clear();
        app.force_present_ = true;
    }
    seek_number_target_.reset();
    if (std::exchange(button_focused_, false)) app.force_present_ = true;
    keyboard_focus_bounds_ = {};
    keyboard_checkbox_zoom_ = 0.0f;
    const HWND edit = std::exchange(edit_, nullptr);
    if (!edit) return;
    if (edit_kind_ == InputEditorKind::Slider && !dirty_ && last_field_) {
        const auto& target = *last_field_;
        auto* draft = app.chrome_.find_number_draft({target.document, target.node, target.input});
        const auto field = draft ? locate(app, target) : std::nullopt;
        if (field && field->input->kind == "slider" && draft->matches_effective(field->effective)) {
            auto normalized = cast_invalid_number_on_blur(number_draft_rules(*field->input), draft->text);
            if (normalized && *normalized != draft->text) {
                // Chakra publishes the cast string after AdvancedNumberInput's blur commit attempt.
                draft->text = std::move(*normalized);
                draft->normalized_on_blur = true;
                app.force_present_ = true;
            }
        }
    }
    set_slider_number_preview(app, std::nullopt);
    accessibility::set_native_name(edit, nullptr);
    dirty_ = false;
    cancel_publish(app);
    ::DestroyWindow(edit);
    app.force_present_ = true;
    if (font_) ::DeleteObject(std::exchange(font_, nullptr));
    if (brush_) ::DeleteObject(std::exchange(brush_, nullptr));
    font_height_ = 0;
    font_ascent_ = 0;
    font_line_ = 0;
    edit_rect_ = {};
    maximized_edit_layout_ = {};
    maximized_edit_alpha_.reset();
    edit_clip_.reset();
    edit_cutout_ = {};
    if (restore_focus) ::SetFocus(app.hwnd_);
}

void InlineNodeEditor::position(Win32App& app, const Field& field) {
    const float zoom = static_cast<float>(screen_viewport(app).zoom);
    if (field.is_note) {
        position(app, field.bounds, 14.0f * zoom, zoom, field.cutout);
    } else {
        const float size = edit_kind_ == InputEditorKind::Slider ? 12.0f : 14.0f;
        position(app, inline_field_editor_bounds(field.bounds, *field.input, zoom, field.stroke, app.font_atlas_),
            size * zoom, zoom, field.cutout, true);
    }
}

void InlineNodeEditor::position(
    Win32App& app, const preview::PaneRect& inner, float font_px, float zoom,
    const preview::PaneRect& cutout, bool text_box
) {
    if (!inner.valid()) {
        finish(app, true);
        return;
    }
    if (uses_theme_colors()) sync_themed_colors(app.resolved_theme_, fill_under(app, inner.center_x()));
    // Note body is already inset by kNoteBorderDip inside the border (exact 280x150 at x+0.67,y+40.67).
    // A field's editor rectangle (text_box) is already exact: inside the border, on the resting text's line.
    const float inset = note_edit_ || text_box ? 0.0f : zoom;
    const float top = multiline_ || text_box ? inner.y0 + inset
        : std::max(inner.y0 + inset, inner.center_y() - font_px * 0.6f);
    preview::PaneRect editor{inner.x0 + inset, top, inner.x1 - inset, inner.y1 - inset};
    auto canvas = seek_number_target_ ? app.frame_seek_bounds() : canvas_bounds(app);
    maximized_edit_layout_ = app.maximized_preview_ ? editor : preview::PaneRect{};
    if (app.maximized_viewer_motion_) {
        const auto& motion = *app.maximized_viewer_motion_;
        const BYTE alpha = static_cast<BYTE>(std::max(static_cast<long>(editor_modal_motion::kMinimumAlpha),
            std::lround(motion.presented.opacity * 255.0f)));
        if (maximized_edit_alpha_ != alpha) {
            if (editor_modal_motion::set_layered(edit_, true)
                && ::SetLayeredWindowAttributes(edit_, 0, alpha, LWA_ALPHA)) {
                maximized_edit_alpha_ = alpha;
            } else {
                editor_modal_motion::set_layered(edit_, false);
                maximized_edit_alpha_.reset();
                if (motion.fade.exiting) {
                    app.close_maximized_preview();
                    return;
                }
                app.stop_maximized_viewer_motion();
            }
        }
        if (app.maximized_viewer_motion_) {
            const float scale = editor_modal_motion::card_scale(app.maximized_viewer_motion_->presented.opacity);
            editor = app.maximized_viewer_presented_rect(editor);
            canvas = app.maximized_viewer_presented_rect(canvas);
            font_px *= scale;
            zoom *= scale;
        }
    } else if (maximized_edit_alpha_) {
        if (editor_modal_motion::set_layered(edit_, false)) {
            ::RedrawWindow(edit_, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME);
        } else {
            ::SetLayeredWindowAttributes(edit_, 0, 255u, LWA_ALPHA);
        }
        maximized_edit_alpha_.reset();
    }
    const int px = std::max(1, static_cast<int>(std::lround(font_px)));
    if (px != font_height_) {
        const HFONT font = ::CreateFontW(-px, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                         OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                                         DEFAULT_PITCH, app.shell_.body_font_face());
        if (font) {
            ::SendMessageW(edit_, WM_SETFONT, reinterpret_cast<WPARAM>(font), TRUE);
            if (font_) ::DeleteObject(font_);
            font_ = font;
            font_height_ = px;
            font_ascent_ = 0;
            if (const HDC dc = ::GetDC(edit_)) {
                const HGDIOBJ old = ::SelectObject(dc, font);
                if (TEXTMETRICW metrics{}; ::GetTextMetricsW(dc, &metrics)) {
                    font_ascent_ = metrics.tmAscent;
                    font_line_ = metrics.tmHeight;
                }
                ::SelectObject(dc, old);
                ::ReleaseDC(edit_, dc);
            }
        }
    }
    if (text_box && !multiline_ && font_ascent_ > 0) {
        // The EDIT puts its baseline one GDI ascent below its top; put it on the resting text's baseline. One
        // line tall, so the EDIT's own line repaints cover its whole client and caret.
        const auto& atlas = app.font_atlas_;
        const float ascent = atlas.base_px > 0.0f ? atlas.ascent * font_px / atlas.base_px : font_px;
        editor.y0 += ascent - static_cast<float>(font_ascent_);
        editor.y1 = editor.y0 + static_cast<float>(font_line_);
    } else if (rename_target_ && font_line_ > 0) {
        // One line, for the same reason, centred in the box (not in editor, whose top is font-based) and kept
        // inside its border so the focus ring stays whole.
        const float box_top = inner.y0 + inset;
        const float box_bottom = inner.y1 - inset;
        editor.y0 = std::max(box_top, (box_top + box_bottom - static_cast<float>(font_line_)) * 0.5f);
        editor.y1 = std::min(box_bottom, editor.y0 + static_cast<float>(font_line_));
    }
    RECT bounds{};
    RECT clip{};
    RECT cutout_local{};
    if (intersection(editor, canvas).valid()) {
        bounds = {std::lround(editor.x0), std::lround(editor.y0), std::lround(editor.x1), std::lround(editor.y1)};
        bounds.right = std::max(bounds.left + 1, bounds.right);
        bounds.bottom = std::max(bounds.top + 1, bounds.bottom);
        const RECT canvas_px{static_cast<LONG>(std::ceil(canvas.x0)), static_cast<LONG>(std::ceil(canvas.y0)),
                             static_cast<LONG>(std::floor(canvas.x1)), static_cast<LONG>(std::floor(canvas.y1))};
        if (::IntersectRect(&clip, &bounds, &canvas_px)) {
            ::OffsetRect(&clip, -bounds.left, -bounds.top);
            const auto hole = intersection(cutout, editor);
            if (hole.valid()) {
                cutout_local = {
                    static_cast<LONG>(std::floor(hole.x0)) - bounds.left,
                    static_cast<LONG>(std::floor(hole.y0)) - bounds.top,
                    static_cast<LONG>(std::ceil(hole.x1)) - bounds.left,
                    static_cast<LONG>(std::ceil(hole.y1)) - bounds.top,
                };
            }
        }
    }
    const RECT local{0, 0, bounds.right - bounds.left, bounds.bottom - bounds.top};
    const bool has_cutout = !::IsRectEmpty(&cutout_local);
    const bool visible = !::IsRectEmpty(&clip);
    const bool clipped = !visible || !::EqualRect(&clip, &local) || has_cutout;
    const bool changed = clipped != edit_clip_.has_value()
        || (edit_clip_ && !::EqualRect(&clip, &*edit_clip_))
        || !::EqualRect(&cutout_local, &edit_cutout_);
    // Apply the clip to the full control so panning preserves the text origin and scroll area.
    if (changed) {
        HRGN region = clipped ? ::CreateRectRgnIndirect(&clip) : nullptr;
        if (clipped && !region) {
            finish(app, true);
            return;
        }
        if (region && has_cutout) {
            if (HRGN hole_rgn = ::CreateRectRgnIndirect(&cutout_local)) {
                ::CombineRgn(region, region, hole_rgn, RGN_DIFF);
                ::DeleteObject(hole_rgn);
            }
        }
        if (!::SetWindowRgn(edit_, region, TRUE)) {
            if (region) ::DeleteObject(region);
            finish(app, true);
            return;
        }
        edit_clip_ = clipped ? std::optional{clip} : std::nullopt;
        edit_cutout_ = cutout_local;
    }
    if (!visible) return;
    if (note_edit_) {
        update_note_edit_ruled_zoom(edit_, zoom);
    }
    if (!::EqualRect(&bounds, &edit_rect_)) {
        edit_rect_ = bounds;
        ::SetWindowPos(edit_, HWND_TOP, bounds.left, bounds.top,
                       bounds.right - bounds.left, bounds.bottom - bounds.top, SWP_NOACTIVATE);
        if (note_edit_) {
            RECT rc{};
            ::GetClientRect(edit_, &rc);
            const LONG pad_x = std::lround(8.0f * zoom);
            const LONG pad_y = std::lround(4.0f * zoom);
            rc.left += pad_x;
            rc.top += pad_y;
            rc.right = std::max(rc.left + 1, rc.right - pad_x);
            rc.bottom = std::max(rc.top + 1, rc.bottom - pad_y);
            ::SendMessageW(edit_, EM_SETRECTNP, 0, reinterpret_cast<LPARAM>(&rc));
            ::InvalidateRect(edit_, nullptr, TRUE);
        } else if (text_box) {
            ::SendMessageW(edit_, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, MAKELONG(0, 0));
        } else {
            // RenameInput's px={2} inside its 1px border.
            const WORD margin = static_cast<WORD>(std::lround(std::min(8.0f * zoom, 30.0f)));
            ::SendMessageW(edit_, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, MAKELONG(margin, margin));
        }
    }
}

void InlineNodeEditor::synchronize(Win32App& app) {
    auto& drafts = app.chrome_.inline_number_drafts;
    if (!drafts.empty()) {
        const auto& geometry = app.synced_scene_geometry();
        app.force_present_ |= std::erase_if(drafts, [&](const auto& draft) {
            const auto field = locate(app, draft.document_id, draft.node_id, draft.input_id, &geometry, FieldScope::Document);
            return !field || (field->input->kind != "number" && field->input->kind != "slider")
                || !draft.matches_effective(field->effective);
        }) != 0;
    }
    if (rename_target_) {
        const auto bounds = name_edit_bounds(app, *rename_target_);
        if (bounds.valid()) {
            const float zoom = static_cast<float>(screen_viewport(app).zoom);
            position(app, bounds, 16.0f * zoom, zoom);
        } else {
            if (dirty_) app.set_notice(rename_target_->input >= 0 ? "The image name is no longer editable."
                : "The node name is no longer editable.", true);
            discard(app);
        }
        return;
    }
    if (seek_number_target_) {
        const auto& target = *seek_number_target_;
        const auto layout = app.frame_seek_layout(target.node);
        if (target.document == app.controller_.store().document_id() && layout.number.valid()) {
            const float zoom = app.frame_seek_scale();
            position(app, inline_editor_line_bounds(frame_seek_number_text_bounds(layout.number, zoom), 12.0f * zoom,
                app.font_atlas_), 12.0f * zoom, zoom, {}, true);
        } else {
            close(app, true);
        }
        return;
    }
    if ((!edit_ && !button_focused_ && !slider_track_focused_) || !last_field_) return;
    if (const auto field = locate(app, *last_field_); field
        && (!edit_ || classify_input_kind(field->input->kind) == edit_kind_)) {
        if (edit_) {
            position(app, *field);
        } else {
            const auto layout = inline_choice_layout(*field->input);
            const auto bounds = slider_track_focused_ ? field->track
                : layout == InlineChoiceLayout::None
                    ? field->bounds : inline_choice_bounds(*field->input, field->bounds, focused_option_);
            const bool checkbox = !field->icon_toggle && is_inline_checkbox(*field->input);
            keyboard_checkbox_zoom_ = checkbox ? static_cast<float>(screen_viewport(app).zoom) : 0.0f;
            const bool has_accessibility_outline = layout == InlineChoiceLayout::Tabs || is_inline_dropdown_trigger(*field->input);
            keyboard_focus_bounds_ = has_accessibility_outline ? preview::PaneRect{} : checkbox
                ? (app.graph_accessibility_show_focus_ ? preview::PaneRect{} : bounds)
                : intersection(bounds, canvas_bounds(app));
        }
    } else {
        if (dirty_) app.set_notice("The edited input is no longer available.", true);
        discard(app);
    }
}

void InlineNodeEditor::append_keyboard_focus(Win32App& app, FrameScene& scene) const {
    if (slider_track_focused_) {
        if (!slider_track_focus_visible_ || !last_field_ || ::GetFocus() != app.hwnd_) return;
        const auto& focus = app.graph_accessibility_focus_;
        if (focus && !app.is_focused_inline_slider_track(*focus)) return;
        const auto& target = *last_field_;
        if (const auto field = locate(app, target)) {
            const auto display = resolve_inline_slider_display(
                app.chrome_, target.document, target.node, *field->input, field->effective, true);
            append_inline_slider_focus(scene, *field->input, display.value, field->track,
                static_cast<float>(screen_viewport(app).zoom));
        }
        return;
    }
    if (edit_ && rename_target_) {
        // RenameInput: a md Input (6px radius) whose transparent border takes the focus colour.
        const float zoom = static_cast<float>(screen_viewport(app).zoom);
        const auto& accent = app.resolved_theme_.accent;
        append_input_focus_ring(scene, name_edit_bounds(app, *rename_target_), zoom, zoom, 6.0f * zoom,
            {accent.r, accent.g, accent.b, 1.0f});
        return;
    }
    if (edit_ && last_field_ && !seek_number_target_ && !note_edit_) {
        if (app.maximized_preview_) return;
        if (const auto field = locate(app, *last_field_)) {
            const auto& accent = app.resolved_theme_.accent;
            append_inline_input_focus(scene, field->bounds, *field->input, static_cast<float>(screen_viewport(app).zoom),
                field->stroke, {accent.r, accent.g, accent.b, 1.0f});
        }
        return;
    }
    const auto& bounds = keyboard_focus_bounds_;
    if (!bounds.valid()) return;
    if (keyboard_checkbox_zoom_ > 0.0f) {
        append_inline_checkbox_focus(scene, bounds, keyboard_checkbox_zoom_);
        return;
    }
    scene.canvas_rects.push_back({
        {bounds.x0, bounds.y0, bounds.x1, bounds.y1},
        {0, 0, 0, 0}, {0.40f, 0.71f, 1.0f, 1.0f}, {4, 1.5f, 1, 0},
    });
}

} // namespace cn::app
