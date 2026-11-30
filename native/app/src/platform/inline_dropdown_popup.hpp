#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "authoring/input_values.hpp"
#include "platform/inline_popup.hpp"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {

class EditorShell;
class I18nTranslator;

// A null window ends the popup. A value is a provisional keyboard selection from a plain Select.
using InlineSelectUpdate = std::function<void(HWND, const JsonValue*)>;

struct PlainSelectPopupStyle {
    const wchar_t* font_face;
    COLORREF background;
    COLORREF foreground;
    bool is_light;
    float option_font_css = 16.0f;
    int leading_padding_css = 16;
    COLORREF focus_border = RGB(99, 179, 237);
};

// Within one owner HWND, identifies the same list trigger across opening and closing.
struct ListDropdownIdentity {
    uint64_t view;
    std::string item;
    int input;
    uint64_t viewer_ticket = 0;
    std::string node_schema{};
    bool operator==(const ListDropdownIdentity&) const noexcept = default;
};

// A graph picker reports this direction after dismissing without a choice.
enum class InlineDropdownTabExit { Forward, Backward };

// Dispatched synchronously to the popup's owner with the popup HWND in WPARAM.
inline constexpr UINT kWmOutgoingListChoice = WM_APP + 0x174u;
struct OutgoingListChoice {
    ListDropdownIdentity identity;
    JsonValue value;
};

std::optional<OutgoingListChoice> take_outgoing_list_choice(HWND owner, HWND popup);

// Options are (value, label) pairs, in the order presented by the closed Select.
std::optional<JsonValue> show_plain_select_popup(
    HWND owner, HINSTANCE instance, std::span<const std::pair<std::string, std::string>> options,
    std::string_view field_label, std::string_view selected, const QueryInlinePopupPlacement& placement,
    PlainSelectPopupStyle style, const InlineSelectUpdate& select_update, std::optional<MSG>& owner_input,
    const std::function<bool(HWND)>& extra_owner_target
);

void reposition_inline_dropdown_popup(HWND popup) noexcept;

std::optional<JsonValue> show_schema_dropdown_popup(
    HWND owner, HINSTANCE instance, const InputSchema& input, const std::vector<bool>& option_active,
    const JsonValue* selected, const QueryInlinePopupPlacement& placement, PlainSelectPopupStyle style,
    const InlineSelectUpdate& select_update, std::optional<MSG>& owner_input,
    const std::function<bool(HWND)>& extra_owner_target, std::optional<ListDropdownIdentity> identity = std::nullopt
);

std::optional<JsonValue> show_inline_dropdown_popup(
    HWND owner, HINSTANCE instance, const InputSchema& input, const NodeSelectedInputState& state,
    const JsonValue* selected, const QueryInlinePopupPlacement& placement, EditorShell& shell,
    const SchemaCatalog& catalog, const I18nTranslator& translator, const InlineSelectUpdate& select_update,
    std::optional<MSG>& owner_input, std::optional<ListDropdownIdentity> identity = std::nullopt,
    std::optional<InlineDropdownTabExit>* tab_exit = nullptr
);

} // namespace cn::app
