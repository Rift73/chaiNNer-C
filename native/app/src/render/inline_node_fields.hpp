#pragma once

#include "authoring/input_values.hpp"
#include "core/settings.hpp"
#include "preview/preview_viewport.hpp"

#include <optional>
#include <span>

namespace cn::app {

struct FontAtlas;
struct FrameScene;
struct NodeInputScreenLayout;

bool is_inline_input(const InputSchema& input) noexcept;
bool is_inline_checkbox(const InputSchema& input) noexcept;
bool is_inline_dropdown_trigger(const InputSchema& input) noexcept;
bool has_inline_schema_hint(const InputSchema& input) noexcept;
inline constexpr float kInlineCheckboxSize = 16.0f;
inline constexpr float kInlineCheckboxLabelOffset = kInlineCheckboxSize + 8.0f;
inline constexpr float kInlineCheckboxLabelSize = 14.0f;
inline constexpr float kInlineCheckboxHintWidth = 16.0f; // 4 DIP margin and 12 DIP icon
preview::PaneRect inline_checkbox_square(const preview::PaneRect& field, float zoom) noexcept;
void append_inline_checkbox_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const preview::PaneRect& field, float zoom, bool editable, bool hovered, const ThemePalette& theme, float alpha
);
void append_chakra_focus_shadow(FrameScene& scene, const preview::PaneRect& bounds, float zoom, float radius,
    float amount = 1.0f, bool modal = false);
// Chakra's MenuList shadow (`sm` in light mode, `dark-lg` in dark mode) around a popup window's client bounds.
void append_chakra_menu_shadow(FrameScene& scene, const preview::PaneRect& bounds, float scale, bool light);
void append_inline_checkbox_focus(FrameScene& scene, const preview::PaneRect& field, float zoom);
void append_inline_dropdown_focus(FrameScene& scene, const InputSchema& input, const preview::PaneRect& field,
    float zoom, float border_px, const ThemePalette& theme, bool modal);
const JsonValue* grouped_dropdown_value(const InputSchema& input, const JsonValue* effective) noexcept;
inline constexpr float kIconSetGlyphSize = 16.0f; // Default md Button and IconFactory boxSize=4.
inline constexpr uint8_t kChoiceTopLeft = 1u;
inline constexpr uint8_t kChoiceTopRight = 2u;
inline constexpr uint8_t kChoiceBottomRight = 4u;
inline constexpr uint8_t kChoiceBottomLeft = 8u;
std::string_view icon_set_button_icon(const InputSchema& input) noexcept;
enum class InlineChoiceLayout : uint8_t { None, Tabs, Icons, Anchor };
inline constexpr float kInlineTabButtonHeight = 29.0f;
inline constexpr float kInlineTabBottomPadding = 8.0f;
InlineChoiceLayout inline_choice_layout(const InputSchema& input) noexcept;
preview::PaneRect inline_choice_bounds(
    const InputSchema& input, const preview::PaneRect& field, size_t index
) noexcept;
std::optional<size_t> inline_choice_at(const InputSchema& input, const preview::PaneRect& field, float x, float y) noexcept;
size_t selected_choice_index(const InputSchema& input, const JsonValue* effective) noexcept;
struct GroupedChoiceColors {
    RgbaColor background;
    RgbaColor border;
};
struct GroupedChoicePose {
    size_t node_index;
    int input_id;
    size_t button;
    GroupedChoiceColors colors;
};
GroupedChoiceColors grouped_choice_colors(const ThemePalette& theme, bool selected, bool hovered = false,
    bool pressed = false) noexcept;
preview::PaneRect inline_input_edit_bounds(
    const preview::PaneRect& field, const InputSchema& input, float zoom
) noexcept;
preview::PaneRect small_number_edit_bounds(preview::PaneRect bounds, float zoom) noexcept;
// Where a text or number field's text sits, inside its border and padding; the field's editor covers only this.
preview::PaneRect inline_input_text_bounds(
    const preview::PaneRect& field, const InputSchema& input, float zoom, float stroke
) noexcept;
// Where the frame-seek number box's text sits.
preview::PaneRect frame_seek_number_text_bounds(const preview::PaneRect& number, float zoom) noexcept;
// A native editor's rectangle on whole pixels for one line of `font_px` text in the text box `text`.
preview::PaneRect inline_editor_line_bounds(const preview::PaneRect& text, float font_px, const FontAtlas& font) noexcept;
// The native editor's rectangle on whole pixels: the text box, one line tall and centred like the resting text
// unless multi-line.
preview::PaneRect inline_field_editor_bounds(const preview::PaneRect& field, const InputSchema& input,
    float zoom, float stroke, const FontAtlas& font) noexcept;
// Chakra's focused outline input around `box` (radius in pixels); `square_left` beside a left addon.
void append_input_focus_ring(FrameScene& scene, const preview::PaneRect& box, float zoom, float stroke,
    float radius, const RgbaColor& accent, bool square_left = false);
void append_inline_input_focus(FrameScene& scene, const preview::PaneRect& field, const InputSchema& input,
    float zoom, float stroke, const RgbaColor& accent);
std::string_view inline_text_placeholder(const InputSchema& input) noexcept;
RgbaColor inline_text_ink(bool light, bool placeholder) noexcept;
void append_inline_text_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, std::string_view value,
    const NodeInputScreenLayout& layout, float zoom, bool editable, const ThemePalette& theme, float card_alpha
);
void append_inline_path_field(
    FrameScene& scene, const FontAtlas& font, bool directory, std::string_view display_text,
    std::string_view empty_placeholder, const NodeInputScreenLayout& layout, float zoom, bool editable,
    const ThemePalette& theme, float card_alpha
);
void append_inline_color_swatch(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const preview::PaneRect& field, float zoom, float border_px, const ThemePalette& theme, float card_alpha
);

// Paints an input control using the projected card layout.
void append_inline_input_field(
    FrameScene& scene,
    const FontAtlas& font,
    const InputSchema& input,
    const JsonValue* effective,
    const NodeInputScreenLayout& layout,
    float zoom,
    bool editable,
    const ThemePalette& theme,
    float card_alpha,
    bool grouped_icons,
    std::span<const uint8_t> enabled_options = {},
    std::string_view invalid_number = {},
    bool modal = false,
    bool dropdown_hovered = false,
    std::span<const GroupedChoicePose> grouped_poses = {}
);

void append_inline_slider_track(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, double value,
    const NodeInputScreenLayout& layout, float zoom, bool editable, bool inactive, const ThemePalette& theme, float card_alpha
);

} // namespace cn::app
