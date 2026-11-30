#include "render/inline_node_fields.hpp"

#include "render/frame_builder.hpp"
#include "render/stock_icons.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <string>

namespace cn::app {
namespace {

void push_field_rect(
    FrameScene& scene,
    const preview::PaneRect& rect,
    float radius,
    float zoom,
    bool editable,
    bool modal = false
) {
    const float shade = editable ? 1.0f : 0.8f;
    (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
        {rect.x0, rect.y0, rect.x1, rect.y1},
        {0.176f, 0.216f, 0.282f, 1.0f},
        {0.310f * shade, 0.345f * shade, 0.399f * shade, 1.0f},
        {radius * zoom, zoom, 1.0f, 0.0f},
    });
}

RgbaColor chakra_field_border(const ThemePalette& theme) noexcept {
    return theme.is_light
        ? RgbaColor{226.0f / 255.0f, 232.0f / 255.0f, 240.0f / 255.0f, 1.0f}
        : RgbaColor{1.0f, 1.0f, 1.0f, 0.16f};
}

enum class InputRectShape : uint8_t {
    Rounded = 0,
    LeftAddon = 7,
    RightRounded = 8,
};

void push_input_outline(FrameScene& scene, const preview::PaneRect& field, const ThemePalette& theme,
                        float radius_px, float stroke, float opacity, bool modal = false,
                        InputRectShape shape = InputRectShape::Rounded) {
    const auto border = chakra_field_border(theme);
    (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
        {field.x0, field.y0, field.x1, field.y1},
        {border.r, border.g, border.b, 0.0f},
        {border.r, border.g, border.b, border.a * opacity},
        {radius_px, stroke, 1.0f, static_cast<float>(shape)},
    });
}

void push_field_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    const preview::PaneRect& rect,
    float px,
    const RgbaColor& color,
    bool centered = false,
    TextEllipsisMode ellipsis = TextEllipsisMode::End,
    TextWeight weight = TextWeight::Regular,
    bool modal = false
) {
    if (text.empty() || !rect.valid() || color.a <= 0.0f) return;

    const float line_h = (font.base_px > 0.0f && font.line_height > 0.0f)
        ? (font.line_height * (px / font.base_px))
        : (px * 1.36f);
    const float y = rect.center_y() - line_h * 0.5f;

    UiTextStyle style{};
    style.role = weight == TextWeight::Bold ? TextFontRole::Heading : TextFontRole::Body;
    style.weight = weight;
    style.align = centered ? TextAlign::Center : TextAlign::Left;
    style.ellipsis = ellipsis;
    style.max_width = (ellipsis == TextEllipsisMode::None) ? -1.0f : rect.width();
    if (ellipsis == TextEllipsisMode::None) {
        style.has_clip_rect = true;
        style.clip_rect[0] = rect.x0;
        style.clip_rect[1] = rect.y0;
        style.clip_rect[2] = rect.x1;
        style.clip_rect[3] = rect.y1;
    }

    (modal ? append_chrome_text : append_canvas_text)(
        scene,
        font,
        text,
        centered ? rect.center_x() : rect.x0,
        y,
        px,
        color.r, color.g, color.b, color.a,
        style
    );
}

void push_field_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    const preview::PaneRect& rect,
    float px,
    bool dim,
    bool centered = false,
    bool dark = false,
    TextEllipsisMode ellipsis = TextEllipsisMode::End,
    TextWeight weight = TextWeight::Regular,
    bool modal = false
) {
    const float shade = dark ? 0.04f : 0.93f;
    push_field_text(scene, font, text, rect, px,
        RgbaColor{shade, shade, shade, dim ? 0.57f : 1.0f}, centered, ellipsis, weight, modal);
}

size_t inline_text_line_length(std::string_view text, float width, const FontAtlas& font) {
    if (text.empty()) return 0u;
    const auto fits = [&](size_t size) {
        return measure_node_header_text_width(text.substr(0, size), 14.0f, font, TextWeight::Regular) <= width;
    };
    const size_t window = utf8_snap_to_boundary(text,
        static_cast<size_t>(std::min(static_cast<float>(text.size()), width * 4.0f + 64.0f)));
    if (fits(window)) return window;

    size_t lo = 0;
    size_t hi = window;
    while (hi - lo > 1) {
        const size_t mid = utf8_snap_to_boundary(text, lo + (hi - lo) / 2u);
        if (mid == lo) break;
        if (fits(mid)) lo = mid;
        else hi = mid;
    }
    if (lo == 0) return utf8_next_cluster_boundary(text, 0);
    const size_t previous = utf8_prev_cluster_boundary(text, lo);
    if (utf8_next_cluster_boundary(text, previous) > lo) lo = previous;
    if (lo == 0) return utf8_next_cluster_boundary(text, 0);
    if (const auto space = text.substr(0, lo).find_last_of(" \t"); space != std::string_view::npos) {
        return space + 1u;
    }
    return lo;
}

void push_field_fill(FrameScene& scene, const preview::PaneRect& rect,
                     float r, float g, float b, float alpha, float radius = 0.0f, bool modal = false) {
    if (!rect.valid()) return;
    (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
        {rect.x0, rect.y0, rect.x1, rect.y1}, {r, g, b, alpha},
        {0, 0, 0, 0}, {radius, 0, 1, 0},
    });
}

constexpr unsigned kChoiceLeftBorder = 1u;
constexpr unsigned kChoiceTopBorder = 2u;
constexpr unsigned kChoiceRightBorder = 4u;
constexpr unsigned kChoiceBottomBorder = 8u;
constexpr unsigned kChoiceBorders = 15u;
constexpr float kAttachedChoiceMode = 16.0f; // Corner and side flags, decoded in ui_rect.frag.

void append_group_icon_button(
    FrameScene& scene, const FontAtlas& font, const ThemePalette& theme, std::string_view icon,
    std::string_view fallback, const preview::PaneRect& field, float zoom, bool enabled, bool selected,
    float button_border, unsigned corners, unsigned borders, float card_alpha, bool modal,
    const GroupedChoiceColors* pose, float icon_opacity = 1.0f
) {
    if (!field.valid()) return;
    const float alpha = (enabled ? 1.0f : 0.4f) * card_alpha;
    const auto foreground = theme.is_light ? theme.shade_800 : inline_text_ink(false, false);
    const auto [fill, stroke] = enabled && pose ? *pose : grouped_choice_colors(theme, selected);
    const float mode = kAttachedChoiceMode + static_cast<float>(corners | (borders << 4));
    const float border = button_border > 0.0f ? button_border : zoom;
    auto& rects = modal ? scene.chrome_rects : scene.canvas_rects;
    rects.push_back({{field.x0, field.y0, field.x1, field.y1},
        {fill.r, fill.g, fill.b, fill.a * alpha},
        {stroke.r, stroke.g, stroke.b, stroke.a * alpha}, {6.0f * zoom, border, 1.0f, mode}});

    const float half = kIconSetGlyphSize * zoom * 0.5f;
    const preview::PaneRect content{
        field.x0 + ((borders & kChoiceLeftBorder) ? border : 0.0f),
        field.y0 + ((borders & kChoiceTopBorder) ? border : 0.0f),
        field.x1 - ((borders & kChoiceRightBorder) ? border : 0.0f),
        field.y1 - ((borders & kChoiceBottomBorder) ? border : 0.0f),
    };
    const float x = content.center_x();
    const float y = content.center_y();
    const RgbaColor ink{foreground.r, foreground.g, foreground.b, foreground.a * alpha * icon_opacity};
    if (!icon.empty() && utf8_next_cluster_boundary(icon, 0u) == icon.size()) {
        push_field_text(scene, font, icon, content, kIconSetGlyphSize * zoom, ink, true,
            TextEllipsisMode::End, TextWeight::Bold, modal);
        return;
    }
    const preview::PaneRect icon_bounds{x - half, y - half, x + half, y + half};
    const std::array tint{ink.r, ink.g, ink.b, ink.a};
    auto& glyphs = modal ? scene.chrome_glyphs : scene.canvas_glyphs;
    if (!append_stock_icon(glyphs, font, icon, icon_bounds, tint)
        && !append_stock_icon(glyphs, font, "BsQuestionDiamond", icon_bounds, tint)) {
        push_field_text(scene, font, fallback, field, kIconSetGlyphSize * zoom, ink, true,
            TextEllipsisMode::End, TextWeight::Regular, modal);
    }
}

void append_dropdown_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const NodeInputScreenLayout& layout, float zoom, bool editable, const ThemePalette& theme, float card_alpha,
    bool modal, bool hovered
) {
    const auto& field = layout.field;
    const float stroke = layout.control_border_px;
    const bool list = inline_dropdown_use_list(input);
    const float opacity = (editable ? 1.0f : 0.4f) * card_alpha;
    auto border = theme.is_light ? theme.shade_200 : chakra_field_border(theme);
    if (editable && hovered) {
        if (list) {
            const auto fill = theme.is_light ? theme.shade_100 : RgbaColor{1.0f, 1.0f, 1.0f, 0.08f};
            push_field_fill(scene, field, fill.r, fill.g, fill.b, fill.a * opacity, 8.0f * zoom, modal);
        } else {
            border = theme.is_light ? theme.shade_300 : RgbaColor{1.0f, 1.0f, 1.0f, 0.24f};
        }
    }
    auto& rects = modal ? scene.chrome_rects : scene.canvas_rects;
    rects.push_back({
        {field.x0, field.y0, field.x1, field.y1},
        {0.0f, 0.0f, 0.0f, 0.0f},
        {border.r, border.g, border.b, border.a * opacity},
        {8.0f * zoom, stroke, 1.0f, 0.0f},
    });

    const auto ink = theme.is_light ? theme.shade_800 : inline_text_ink(false, false);
    // The popover button has a 1em glyph, 8px end padding, and an 8px icon gap.
    // Chakra Select instead centers a 20px glyph in a 24px wrapper inset by 8px.
    const float icon_size = (list ? 14.0f : 20.0f) * zoom;
    const float icon_right = field.x1 - (list ? 8.0f * zoom + stroke : 10.0f * zoom);
    const float icon_top = field.center_y() - icon_size * 0.5f;
    const preview::PaneRect icon{icon_right - icon_size, icon_top, icon_right, icon_top + icon_size};
    const float icon_opacity = (editable || list) ? opacity : 0.5f * card_alpha;
    auto& glyphs = modal ? scene.chrome_glyphs : scene.canvas_glyphs;
    if (icon.x0 >= field.x0) {
        append_stock_icon(glyphs, font, "ChevronDownIcon", icon,
            {ink.r, ink.g, ink.b, ink.a * icon_opacity});
    }

    const auto label = inline_dropdown_display_label(input, effective);
    if (label.empty()) return;
    const preview::PaneRect text{field.x0 + 12.0f * zoom + stroke, field.y0,
        list ? icon.x0 - 8.0f * zoom : field.x1 - 28.0f * zoom - stroke,
        field.y1 - (list ? 0.0f : zoom)};
    push_field_text(scene, font, label, text, 14.0f * zoom,
        {ink.r, ink.g, ink.b, ink.a * opacity}, false,
        list ? TextEllipsisMode::End : TextEllipsisMode::HardClip, TextWeight::Regular, modal);
}

void append_tab_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const NodeInputScreenLayout& layout, float zoom, bool editable, std::span<const uint8_t> enabled_options,
    const ThemePalette& theme, float card_alpha, bool modal
) {
    const auto& field = layout.field;
    const float divider_bottom = layout.row.y1 - kInlineTabBottomPadding * zoom;
    const auto divider = chakra_field_border(theme);
    const auto ink = theme.is_light
        ? RgbaColor{26.0f / 255.0f, 32.0f / 255.0f, 44.0f / 255.0f, 1.0f}
        : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f};
    push_field_fill(scene, {field.x0, field.y1, field.x1, divider_bottom},
        divider.r, divider.g, divider.b, divider.a * card_alpha, 0.0f, modal);

    const size_t selected = selected_choice_index(input, effective);
    const auto indicator = inline_choice_bounds(input, field, selected);
    push_field_fill(scene, {indicator.x0, divider_bottom - 2.0f * zoom, indicator.x1, divider_bottom},
        ink.r, ink.g, ink.b, ink.a * 0.8f * card_alpha, 0.0f, modal);

    const float px = 14.0f * zoom;
    const float line_height = font.base_px > 0.0f && font.line_height > 0.0f
        ? font.line_height * px / font.base_px : px * 1.36f;
    UiTextStyle style;
    style.align = TextAlign::Center;
    for (size_t i = 0; i < input.options.size(); ++i) {
        const auto cell = inline_choice_bounds(input, field, i);
        style.max_width = cell.width() - 16.0f * zoom;
        if (style.max_width <= 0.0f) continue;
        const bool enabled = editable && (i >= enabled_options.size() || enabled_options[i]);
        const float opacity = enabled ? (i == selected ? 1.0f : 0.8f) : 0.4f;
        (modal ? append_chrome_text : append_canvas_text)(
            scene, font, input.options[i].label, cell.center_x(), cell.center_y() - line_height * 0.5f,
            px, ink.r, ink.g, ink.b, ink.a * opacity * card_alpha, style);
    }
}

void append_choice_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const NodeInputScreenLayout& layout, float zoom, bool editable, std::span<const uint8_t> enabled_options,
    const ThemePalette& theme, float card_alpha, bool modal, std::span<const GroupedChoicePose> poses
) {
    constexpr std::array<std::string_view, 9> arrows{
        "BsArrowUpLeft", "BsArrowUp", "BsArrowUpRight", "BsArrowLeft", "BsDot", "BsArrowRight",
        "BsArrowDownLeft", "BsArrowDown", "BsArrowDownRight",
    };
    const bool anchor = inline_choice_layout(input) == InlineChoiceLayout::Anchor;
    const size_t selected = selected_choice_index(input, effective);
    for (size_t i = 0; i < input.options.size(); ++i) {
        const auto& option = input.options[i];
        const auto cell = inline_choice_bounds(input, layout.field, i);
        const bool enabled = editable && (i >= enabled_options.size() || enabled_options[i]);
        unsigned corners = 0u;
        unsigned borders;
        std::string_view icon = option.icon;
        if (anchor) {
            const auto x = static_cast<int>(i % 3u), y = static_cast<int>(i / 3u);
            const auto sx = static_cast<int>(selected % 3u), sy = static_cast<int>(selected / 3u);
            if (y == 0) corners = x == 0 ? kChoiceTopLeft : x == 2 ? kChoiceTopRight : 0u;
            if (y == 2) corners = x == 0 ? kChoiceBottomLeft : x == 2 ? kChoiceBottomRight : 0u;
            borders = (x == 0 || x == sx ? kChoiceLeftBorder : 0u)
                | (y == 0 || y == sy ? kChoiceTopBorder : 0u)
                | (x + 1 != sx ? kChoiceRightBorder : 0u)
                | (y + 1 != sy ? kChoiceBottomBorder : 0u);
            const int dx = x - sx, dy = y - sy;
            if (i != selected) {
                icon = std::abs(dx) <= 1 && std::abs(dy) <= 1 ? arrows[static_cast<size_t>((dy + 1) * 3 + dx + 1)] : "BsDot";
            }
        } else {
            if (i == 0) corners |= kChoiceTopLeft | kChoiceBottomLeft;
            if (i + 1u == input.options.size()) corners |= kChoiceTopRight | kChoiceBottomRight;
            borders = kChoiceTopBorder | kChoiceBottomBorder | (i == 0 || i == selected ? kChoiceLeftBorder : 0u)
                | (i + 1u != selected ? kChoiceRightBorder : 0u);
        }
        append_group_icon_button(scene, font, theme, icon, option.label, cell, zoom, enabled, i == selected,
            layout.control_border_px, corners, borders, card_alpha, modal, i < poses.size() ? &poses[i].colors : nullptr,
            anchor && i != selected ? 0.7f : 1.0f);
    }
}

void append_inline_number_field(
    FrameScene& scene,
    const FontAtlas& font,
    const InputSchema& input,
    const JsonValue* effective,
    const NodeInputScreenLayout& layout,
    float zoom,
    bool editable,
    const ThemePalette& theme,
    float card_alpha,
    std::string_view invalid_number,
    bool modal
) {
    const auto& field = layout.field;
    const float stroke = layout.control_border_px;
    const bool slider = classify_input_kind(input.kind) == InputEditorKind::Slider;
    const float radius = slider ? 6.0f : 8.0f;
    const float px = std::min((slider ? 12.0f : 14.0f) * zoom, field.height() * 0.66f);
    const preview::PaneRect field_group{field.x0 - layout.slider_unit_width, field.y0, field.x1, field.y1};
    const preview::PaneRect edit = inline_input_edit_bounds(field, input, zoom);
    const bool slider_unit = layout.slider_unit_width > 0.0f;
    const preview::PaneRect unit{field_group.x0, field.y0, slider_unit ? field.x0 : edit.x0, field.y1};
    const bool has_addon = unit.valid();
    const preview::PaneRect input_box = has_addon
        ? preview::PaneRect{unit.x1, field.y0, field.x1, field.y1}
        : field;
    const preview::PaneRect text = inline_input_text_bounds(field, input, zoom, stroke);

    const float field_opacity = (editable ? 1.0f : 0.4f) * card_alpha;
    const auto border = chakra_field_border(theme);
    const auto ink = inline_text_ink(theme.is_light, false);
    const auto stepper_ink = theme.is_light
        ? ink
        : RgbaColor{1.0f, 1.0f, 1.0f, 0.80f};

    // Stock AdvancedNumberInput uses Chakra InputGroup with optional sibling InputLeftAddon
    // (light gray.100 #edf2f7 with inherited border; dark whiteAlpha.300 fill with whiteAlpha.50
    // border; unaffected by NumberInput isDisabled) and a default outline NumberInputField
    // (transparent over parent --bg-700).
    if (has_addon) {
        const auto addon_fill = theme.is_light
            ? RgbaColor{237.0f / 255.0f, 242.0f / 255.0f, 247.0f / 255.0f, 1.0f}
            : RgbaColor{1.0f, 1.0f, 1.0f, 0.16f};
        // ui_rect.frag replaces fill with border on the stroke; match CSS border-box compositing.
        const auto addon_border = theme.is_light
            ? border
            : RgbaColor{1.0f, 1.0f, 1.0f, 0.04f + addon_fill.a * (1.0f - 0.04f)};
        // Chakra's negative end margin overlaps its transparent border with the field's left stroke.
        const float unit_right = std::min(field.x1, unit.x1 + zoom);
        (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
            {unit.x0, field.y0, unit_right, field.y1},
            {addon_fill.r, addon_fill.g, addon_fill.b, addon_fill.a * card_alpha},
            {addon_border.r, addon_border.g, addon_border.b, addon_border.a * card_alpha},
            {radius * zoom, stroke, 1.0f, static_cast<float>(InputRectShape::LeftAddon)},
        });
        push_field_text(scene, font, input.unit, {unit.x0 + zoom, field.y0, unit.x1, field.y1}, px,
            RgbaColor{ink.r, ink.g, ink.b, ink.a * card_alpha}, true,
            TextEllipsisMode::End, TextWeight::Regular, modal);
    }
    if (input_box.valid()) {
        push_input_outline(scene, input_box, theme, radius * zoom, stroke, field_opacity, modal,
            has_addon ? InputRectShape::RightRounded : InputRectShape::Rounded);
    }

    const bool has_value = effective && !effective->is_null();
    std::string formatted;
    std::string_view value;
    if (has_value) {
        formatted = format_number_for_input(input, effective->as_number());
        value = formatted;
    }
    if (!invalid_number.empty()) value = invalid_number;
    const bool placeholder = value.empty();
    const auto value_ink = inline_text_ink(theme.is_light, placeholder);
    push_field_text(scene, font, placeholder ? std::string_view(input.placeholder) : value, text, px,
        RgbaColor{value_ink.r, value_ink.g, value_ink.b, value_ink.a * field_opacity}, false,
        TextEllipsisMode::End, TextWeight::Regular, modal);

    // The stepper group has a 1 CSS px margin independent of the snapped dividers.
    const float stepper_top = field.y0 + zoom;
    const float stepper_bottom = field.y1 - zoom;
    const float stepper_right = field.x1 - zoom;
    const float mid_y = field.center_y();
    const float divider_right = edit.x1 + stroke;
    const bool draw_stepper_left = edit.x1 > input_box.x0 + stroke
        && divider_right < stepper_right && stepper_bottom > stepper_top;
    const bool draw_stepper_top = divider_right < stepper_right && mid_y + stroke < stepper_bottom;
    const float x = (edit.x1 + field.x1) * 0.5f;
    const float half = std::min((slider ? 3.0f : 4.0f) * zoom, field.height() * 0.14f);
    constexpr float exact_rect_mode = 0.5f; // ui_rect.vert preserves subpixel bounds for this plain rect.
    const auto paint_divider = [&](const preview::PaneRect& line, float opacity) {
        (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
            {line.x0, line.y0, line.x1, line.y1},
            {border.r, border.g, border.b, border.a * opacity}, {}, {0.0f, 0.0f, 1.0f, exact_rect_mode},
        });
    };
    const auto paint_stepper = [&](bool up) {
        const auto limit = up ? input.max_value : input.min_value;
        const bool at_limit = has_value && effective->is_number() && invalid_number.empty() && limit
            && (up ? effective->as_number() >= *limit : effective->as_number() <= *limit);
        const float step_opacity = card_alpha * (editable && !at_limit ? 1.0f : 0.4f);
        if (draw_stepper_left) {
            paint_divider({edit.x1, up ? stepper_top : mid_y, divider_right, up ? mid_y : stepper_bottom}, step_opacity);
        }
        if (!up && draw_stepper_top) {
            paint_divider({divider_right, mid_y, stepper_right, mid_y + stroke}, step_opacity);
        }
        const float y = field.y0 + field.height() * (up ? 0.25f : 0.75f);
        append_stock_icon(modal ? scene.chrome_glyphs : scene.canvas_glyphs,
            font, up ? "TriangleUpIcon" : "TriangleDownIcon",
            {x - half, y - half, x + half, y + half},
            {stepper_ink.r, stepper_ink.g, stepper_ink.b, stepper_ink.a * step_opacity});
    };
    paint_stepper(true);
    paint_stepper(false);
}

} // namespace

bool is_inline_input(const InputSchema& input) noexcept {
    switch (classify_input_kind(input.kind)) {
        case InputEditorKind::Text:
        case InputEditorKind::Number:
        case InputEditorKind::Slider:
        case InputEditorKind::File:
        case InputEditorKind::Directory:
        case InputEditorKind::Color:
            return true;
        case InputEditorKind::Dropdown:
            return input.preferred_style == "dropdown" || input.preferred_style == "checkbox"
                || inline_choice_layout(input) != InlineChoiceLayout::None;
        default:
            return false;
    }
}

bool is_inline_checkbox(const InputSchema& input) noexcept {
    return input.kind == "dropdown" && input.preferred_style == "checkbox" && input.options.size() == 2u;
}

bool is_inline_dropdown_trigger(const InputSchema& input) noexcept {
    return input.kind == "dropdown" && !is_inline_checkbox(input) && inline_choice_layout(input) == InlineChoiceLayout::None;
}

bool has_inline_schema_hint(const InputSchema& input) noexcept {
    if (!input.hint || input.description.empty()) return false;
    switch (classify_input_kind(input.kind)) {
        case InputEditorKind::Color:
        case InputEditorKind::Slider:
        case InputEditorKind::StaticValue:
        case InputEditorKind::VideoSeek: return false;
        case InputEditorKind::Dropdown: return inline_choice_layout(input) != InlineChoiceLayout::Tabs;
        default: return true;
    }
}

preview::PaneRect inline_checkbox_square(const preview::PaneRect& field, float zoom) noexcept {
    const float side = kInlineCheckboxSize * zoom;
    const float top = field.center_y() - side * 0.5f;
    return {field.x0, top, field.x0 + side, top + side};
}

void append_inline_checkbox_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const preview::PaneRect& field, float zoom, bool editable, bool hovered, const ThemePalette& theme, float alpha
) {
    const bool checked = effective && *effective == input.options.front().value;
    const auto square = inline_checkbox_square(field, zoom);
    RgbaColor fill = theme.bg_700;
    RgbaColor border = theme.is_light ? RgbaColor{226.0f / 255.0f, 232.0f / 255.0f, 240.0f / 255.0f}
                                     : RgbaColor{1.0f, 1.0f, 1.0f, 0.16f};
    if (checked || hovered) border = {1.0f, 1.0f, 1.0f, checked ? 0.5f : 0.24f};
    if (!editable) {
        fill = theme.is_light
            ? (checked ? RgbaColor{226.0f / 255.0f, 232.0f / 255.0f, 240.0f / 255.0f}
                       : RgbaColor{237.0f / 255.0f, 242.0f / 255.0f, 247.0f / 255.0f})
            : RgbaColor{1.0f, 1.0f, 1.0f, checked ? 0.16f : 0.06f};
    }
    scene.canvas_rects.push_back({
        {square.x0, square.y0, square.x1, square.y1},
        {fill.r, fill.g, fill.b, fill.a * alpha},
        {border.r, border.g, border.b, editable ? border.a * alpha : 0.0f},
        {2.0f * zoom, 2.0f * zoom, 1.0f, 0.0f},
    });

    const auto ink = inline_text_ink(theme.is_light, false);
    if (checked) {
        // The 10 DIP-wide stock SVG has a 12-unit view box; the tile includes its overflow.
        const float half = (10.0f * 14.0f / 24.0f) * zoom;
        append_stock_icon(scene.canvas_glyphs, font, "CheckboxCheck",
            {square.center_x() - half, square.center_y() - half, square.center_x() + half, square.center_y() + half},
            {ink.r, ink.g, ink.b, ink.a * alpha});
    }

    const bool has_hint = has_inline_schema_hint(input);
    const float label_alpha = ink.a * alpha * (editable ? 1.0f : 0.4f);
    const auto right = field.x1 - (has_hint ? kInlineCheckboxHintWidth * zoom : 0.0f);
    const preview::PaneRect label{field.x0 + kInlineCheckboxLabelOffset * zoom, field.y0, right, field.y1};
    if (label.valid()) {
        const float px = kInlineCheckboxLabelSize * zoom;
        const float line_height = font.base_px > 0.0f && font.line_height > 0.0f
            ? font.line_height * px / font.base_px : px * 1.36f;
        UiTextStyle style;
        style.ellipsis = TextEllipsisMode::HardClip;
        style.max_width = label.width();
        append_canvas_text(scene, font, input.label, label.x0, label.center_y() - line_height * 0.5f - zoom,
            px, ink.r, ink.g, ink.b, label_alpha, style);
    }
    if (has_hint && right >= label.x0) {
        append_stock_icon(scene.canvas_glyphs, font, "QuestionIcon",
            {right + 4.0f * zoom, field.center_y() - 6.0f * zoom, field.x1, field.center_y() + 6.0f * zoom},
            {ink.r, ink.g, ink.b, label_alpha});
    }
}

void append_chakra_focus_shadow(FrameScene& scene, const preview::PaneRect& bounds, float zoom, float radius,
    float amount, bool modal) {
    if (!bounds.valid() || amount <= 0.0f) return;
    const float ring = 3.0f * zoom * amount;
    constexpr RgbaColor outline{66.0f / 255.0f, 153.0f / 255.0f, 225.0f / 255.0f, 0.6f};
    (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
        {bounds.x0 - ring, bounds.y0 - ring, bounds.x1 + ring, bounds.y1 + ring},
        {outline.r, outline.g, outline.b, 0.0f}, {outline.r, outline.g, outline.b, outline.a * amount},
        {radius * zoom + ring, ring, 1.0f, 0.0f},
    });
}

void append_chakra_menu_shadow(FrameScene& scene, const preview::PaneRect& bounds, float scale, bool light) {
    if (!bounds.valid() || scale <= 0.0f) return;
    struct Layer { float offset_y, blur, spread, alpha; };
    // Chakra shadows.sm: 0 1px 2px 0 rgba(0,0,0,0.05). shadows.dark-lg: rgba(0,0,0,0.1) 0 0 0 1px,
    // rgba(0,0,0,0.2) 0 5px 10px, rgba(0,0,0,0.4) 0 15px 40px.
    constexpr Layer kLight[] = {{1.0f, 2.0f, 0.0f, 0.05f}};
    constexpr Layer kDark[] = {{0.0f, 0.0f, 1.0f, 0.1f}, {5.0f, 10.0f, 0.0f, 0.2f}, {15.0f, 40.0f, 0.0f, 0.4f}};
    constexpr float kRadius = 6.0f; // MenuList borderRadius="md".
    scene.chrome_z_layers.push_back({scene.chrome_rects.size(), scene.chrome_glyphs.size(),
        scene.chrome_text_runs.size()});
    for (const Layer& layer : light ? std::span<const Layer>(kLight) : std::span<const Layer>(kDark)) {
        const float spread = layer.spread * scale;
        const float dy = layer.offset_y * scale;
        // The rect shader fades over +-softness around the edge, close to a CSS blur's Gaussian (sigma = blur / 2).
        scene.chrome_rects.push_back({
            {bounds.x0 - spread, bounds.y0 - spread + dy, bounds.x1 + spread, bounds.y1 + spread + dy},
            {0.0f, 0.0f, 0.0f, layer.alpha}, {},
            {kRadius * scale + spread, 0.0f, std::max(layer.blur * scale, 0.5f), 0.0f},
        });
    }
}

void append_inline_checkbox_focus(FrameScene& scene, const preview::PaneRect& field, float zoom) {
    append_chakra_focus_shadow(scene, inline_checkbox_square(field, zoom), zoom, 2.0f);
}

void append_inline_dropdown_focus(FrameScene& scene, const InputSchema& input, const preview::PaneRect& field,
    float zoom, float border_px, const ThemePalette& theme, bool modal) {
    const bool list = inline_dropdown_use_list(input);
    // The outline button uses Chakra's 3px focus shadow. Select replaces its 1px border and adds a 1px shadow.
    const float spread = (list ? 3.0f : 1.0f) * zoom;
    const float stroke = list ? spread : spread + border_px;
    const auto ink = list ? RgbaColor{66.0f / 255.0f, 153.0f / 255.0f, 225.0f / 255.0f, 0.6f} : theme.accent;
    (modal ? scene.chrome_rects : scene.canvas_rects).push_back({
        {field.x0 - spread, field.y0 - spread, field.x1 + spread, field.y1 + spread},
        {0.0f, 0.0f, 0.0f, 0.0f}, {ink.r, ink.g, ink.b, ink.a},
        {8.0f * zoom + spread, stroke, 1.0f, 0.0f},
    });
}

const JsonValue* grouped_dropdown_value(const InputSchema& input, const JsonValue* effective) noexcept {
    return effective && find_dropdown_option(input, *effective) ? effective : &input.default_value;
}

std::string_view icon_set_button_icon(const InputSchema& input) noexcept {
    const auto& icon = input.options.front().icon;
    if (!icon.empty()) return icon;
    const std::string_view label = input.label;
    return label.substr(0u, utf8_next_cluster_boundary(label, 0u));
}

InlineChoiceLayout inline_choice_layout(const InputSchema& input) noexcept {
    if (input.kind != "dropdown" || input.options.empty()) return InlineChoiceLayout::None;
    if (input.preferred_style == "tabs") return InlineChoiceLayout::Tabs;
    if (input.preferred_style == "icons") return InlineChoiceLayout::Icons;
    if (input.preferred_style == "anchor" && input.options.size() == 9u) return InlineChoiceLayout::Anchor;
    return InlineChoiceLayout::None;
}

preview::PaneRect inline_choice_bounds(
    const InputSchema& input, const preview::PaneRect& field, size_t index
) noexcept {
    if (index >= input.options.size()) return {};
    const bool grid = inline_choice_layout(input) == InlineChoiceLayout::Anchor;
    const size_t columns = grid ? 3u : input.options.size();
    const float w = field.width() / static_cast<float>(columns);
    const float h = field.height() / (grid ? 3.0f : 1.0f);
    const float x = field.x0 + w * static_cast<float>(index % columns);
    const float y = field.y0 + h * static_cast<float>(index / columns);
    return {x, y, x + w, y + h};
}

std::optional<size_t> inline_choice_at(const InputSchema& input, const preview::PaneRect& field, float x, float y) noexcept {
    const bool tabs = inline_choice_layout(input) == InlineChoiceLayout::Tabs;
    for (size_t i = 0; i < input.options.size(); ++i) {
        const auto bounds = inline_choice_bounds(input, field, i);
        if (bounds.contains(x, y) && (!tabs || (x < bounds.x1 && y < bounds.y1))) return i;
    }
    return std::nullopt;
}

size_t selected_choice_index(const InputSchema& input, const JsonValue* effective) noexcept {
    const auto* option = effective ? find_dropdown_option(input, *effective) : nullptr;
    return option ? static_cast<size_t>(option - input.options.data()) : 0u;
}

GroupedChoiceColors grouped_choice_colors(const ThemePalette& theme, bool selected, bool hovered, bool pressed) noexcept {
    // Chakra gray outline inherits ghost states, while solid starts at the first hover shade.
    const unsigned shade = (selected ? 1u : 0u) + (pressed ? 2u : hovered ? 1u : 0u);
    const RgbaColor fill = theme.is_light
        ? std::array{RgbaColor{0, 0, 0, 0}, theme.shade_100, theme.shade_200, theme.shade_300}[shade]
        : RgbaColor{1.0f, 1.0f, 1.0f, 0.08f * static_cast<float>(shade)};
    const RgbaColor foreground = theme.is_light ? theme.shade_800 : inline_text_ink(false, false);
    const RgbaColor outline = theme.is_light ? theme.shade_200 : chakra_field_border(theme);
    return {fill, selected ? foreground : outline};
}

preview::PaneRect small_number_edit_bounds(preview::PaneRect bounds, float zoom) noexcept {
    // Stock small AdvancedNumberInput reserves w={4} (16 CSS px) for the stepper.
    bounds.x1 -= std::min(bounds.width() * 0.5f, 16.0f * zoom);
    return bounds;
}

preview::PaneRect inline_input_edit_bounds(
    const preview::PaneRect& field, const InputSchema& input, float zoom
) noexcept {
    preview::PaneRect edit = field;
    const auto kind = classify_input_kind(input.kind);
    if (kind == InputEditorKind::Slider) return small_number_edit_bounds(edit, zoom);
    if (kind == InputEditorKind::Number || kind == InputEditorKind::Dropdown) {
        edit.x1 -= std::min(field.width() * 0.28f, 19.0f * zoom);
    }
    if (kind == InputEditorKind::Number && !input.unit.empty()) {
        edit.x0 += std::min(field.width() * 0.32f, 32.0f * zoom);
    }
    if (kind == InputEditorKind::Text && input.multiline) {
        edit.x1 -= 7.0f * zoom;
        edit.y1 -= 7.0f * zoom;
    }
    return edit;
}

preview::PaneRect inline_input_text_bounds(
    const preview::PaneRect& field, const InputSchema& input, float zoom, float stroke
) noexcept {
    const auto kind = classify_input_kind(input.kind);
    if (kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
        // Stock AdvancedNumberInput: pl 12px (8px beside a unit addon, 4px when small), pr past the stepper.
        const bool slider = kind == InputEditorKind::Slider;
        const float box_x0 = slider ? field.x0 : inline_input_edit_bounds(field, input, zoom).x0;
        const float padding_start = (slider ? 4.0f : (box_x0 > field.x0 ? 8.0f : 12.0f)) * zoom;
        const float padding_end = (slider ? 16.0f : 24.0f) * zoom;
        return {box_x0 + padding_start + stroke, field.y0 + stroke, field.x1 - padding_end - stroke, field.y1 - stroke};
    }
    if (kind == InputEditorKind::File || kind == InputEditorKind::Directory) {
        // The path field's text starts past its 32px icon slot (append_inline_path_field).
        return {field.x0 + 32.0f * zoom + stroke, field.y0 + stroke, field.x1 - 12.0f * zoom - stroke, field.y1 - stroke};
    }
    // Chakra sm Input (px 12px) and the node Textarea (px 12px, py 4px), inside the 1px border.
    const float padx = 12.0f * zoom + stroke;
    const float pady = (input.multiline ? 4.0f * zoom : 0.0f) + stroke;
    return {field.x0 + padx, field.y0 + pady, field.x1 - padx, field.y1 - pady};
}

preview::PaneRect frame_seek_number_text_bounds(const preview::PaneRect& number, float zoom) noexcept {
    // 5px past the small number box's 1px border, clear of the stepper column.
    const auto inner = small_number_edit_bounds(number, zoom);
    return {inner.x0 + 5.0f * zoom, number.y0 + zoom, inner.x1 - zoom, number.y1 - zoom};
}

preview::PaneRect inline_editor_line_bounds(const preview::PaneRect& text, float font_px, const FontAtlas& font) noexcept {
    // One line centred like the resting text, so typed text and placeholder keep its origin.
    const float line = font.base_px > 0.0f && font.line_height > 0.0f
        ? font.line_height * font_px / font.base_px : font_px * 1.375f;
    const float top = std::max(text.y0, text.center_y() - line * 0.5f);
    const float bottom = std::min(text.y1, top + line);
    return {std::round(text.x0), std::round(top), std::round(text.x1), std::round(bottom)};
}

preview::PaneRect inline_field_editor_bounds(const preview::PaneRect& field, const InputSchema& input,
    float zoom, float stroke, const FontAtlas& font) noexcept {
    const auto text = inline_input_text_bounds(field, input, zoom, stroke);
    if (classify_input_kind(input.kind) == InputEditorKind::Text && input.multiline) {
        return {std::round(text.x0), std::round(text.y0), std::round(text.x1), std::round(text.y1)};
    }
    const float px = (classify_input_kind(input.kind) == InputEditorKind::Slider ? 12.0f : 14.0f) * zoom;
    return inline_editor_line_bounds(text, px, font);
}

void append_input_focus_ring(FrameScene& scene, const preview::PaneRect& box, float zoom, float stroke,
    float radius, const RgbaColor& accent, bool square_left) {
    // Chakra's focused outline field: focusBorderColor on the border plus a 1px box shadow outside it.
    const auto shape = square_left ? InputRectShape::RightRounded : InputRectShape::Rounded;
    scene.canvas_rects.push_back({
        {box.x0 - zoom, box.y0 - zoom, box.x1 + zoom, box.y1 + zoom},
        {accent.r, accent.g, accent.b, 0.0f},
        {accent.r, accent.g, accent.b, accent.a},
        {radius + zoom, stroke + zoom, 1.0f, static_cast<float>(shape)},
    });
}

void append_inline_input_focus(FrameScene& scene, const preview::PaneRect& field, const InputSchema& input,
    float zoom, float stroke, const RgbaColor& accent) {
    const auto kind = classify_input_kind(input.kind);
    const bool small_radius = kind == InputEditorKind::Slider || (kind == InputEditorKind::Text && input.multiline);
    const float radius = (small_radius ? 6.0f : 8.0f) * zoom;
    preview::PaneRect box = field;
    if (kind == InputEditorKind::Number) box.x0 = inline_input_edit_bounds(field, input, zoom).x0;
    append_input_focus_ring(scene, box, zoom, stroke, radius, accent, box.x0 > field.x0);
}

std::string_view inline_text_placeholder(const InputSchema& input) noexcept {
    return input.has_placeholder || !input.placeholder.empty() ? input.placeholder : input.label;
}

RgbaColor inline_text_ink(bool light, bool placeholder) noexcept {
    if (!light) return {1.0f, 1.0f, 1.0f, placeholder ? 0.24f : 0.92f};
    return placeholder ? RgbaColor{113.0f / 255.0f, 128.0f / 255.0f, 150.0f / 255.0f, 1.0f}
                       : RgbaColor{26.0f / 255.0f, 32.0f / 255.0f, 44.0f / 255.0f, 1.0f};
}

void append_inline_text_field(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, std::string_view value,
    const NodeInputScreenLayout& layout, float zoom, bool editable, const ThemePalette& theme, float card_alpha
) {
    const auto& field = layout.field;
    if (!field.valid()) return;
    if (const auto& canvas = scene.canvas_bounds; canvas && (field.x0 >= canvas->x1 || field.x1 <= canvas->x0
            || field.y0 >= canvas->y1 || field.y1 <= canvas->y0)) return;
    const float opacity = (editable ? 1.0f : 0.4f) * card_alpha;
    // Chakra Input / Textarea outline uses the color-mode border over a transparent field.
    const float stroke = layout.control_border_px;
    push_input_outline(scene, field, theme, (input.multiline ? 6.0f : 8.0f) * zoom, stroke, opacity);

    const bool placeholder = value.empty();
    if (placeholder) value = inline_text_placeholder(input);
    if (value.empty()) return;
    // Only enqueue the bounded display prefix. The menu and input data retain the entire value.
    value = value.substr(0, utf8_snap_to_boundary(value, kInlineTextDisplayBytes));
    const auto fg = inline_text_ink(theme.is_light, placeholder);
    const preview::PaneRect clip = inline_input_text_bounds(field, input, zoom, stroke);
    if (!clip.valid()) return;

    const float font_px = 14.0f * zoom;
    const float line_height = (font.base_px > 0.0f && font.line_height > 0.0f)
        ? font.line_height * font_px / font.base_px : font_px * 1.375f;
    UiTextStyle style;
    style.ellipsis = TextEllipsisMode::HardClip;
    style.max_width = clip.width();
    style.has_clip_rect = true;
    style.clip_rect[0] = clip.x0;
    style.clip_rect[1] = clip.y0;
    style.clip_rect[2] = clip.x1;
    style.clip_rect[3] = clip.y1;
    const auto paint_line = [&](std::string_view line, float y) {
        append_canvas_text(scene, font, line, clip.x0, y, font_px, fg.r, fg.g, fg.b, fg.a * opacity, style);
    };

    if (!input.multiline) {
        std::string single_line;
        if (value.find_first_of("\r\n") != std::string_view::npos) {
            single_line = value;
            std::erase_if(single_line, [](char ch) { return ch == '\r' || ch == '\n'; });
            value = single_line;
        }
        paint_line(value, field.center_y() - line_height * 0.5f);
        return;
    }

    const float advance = font_px * 1.375f;
    const float bottom = scene.canvas_bounds ? std::min(clip.y1, scene.canvas_bounds->y1) : clip.y1;
    const float top = scene.canvas_bounds ? std::max(clip.y0, scene.canvas_bounds->y0) : clip.y0;
    float y = clip.y0 + (advance - line_height) * 0.5f;
    while (!value.empty() && y < bottom) {
        const size_t newline = value.find_first_of("\r\n");
        auto line = value.substr(0, newline);
        do {
            const size_t bytes = inline_text_line_length(line, clip.width() / zoom, font);
            if (y + line_height > top) paint_line(line.substr(0, bytes), y);
            line.remove_prefix(bytes);
            y += advance;
        } while (!line.empty() && y < bottom);
        if (newline == std::string_view::npos) break;
        const bool crlf = value[newline] == '\r' && newline + 1u < value.size() && value[newline + 1u] == '\n';
        value.remove_prefix(newline + (crlf ? 2u : 1u));
    }
}

void append_inline_path_field(
    FrameScene& scene, const FontAtlas& font, bool directory, std::string_view display_text,
    std::string_view empty_placeholder, const NodeInputScreenLayout& layout, float zoom, bool editable,
    const ThemePalette& theme, float card_alpha
) {
    const auto& field = layout.field;
    if (!field.valid()) return;
    const float opacity = (editable ? 1.0f : 0.4f) * card_alpha;
    const float stroke = layout.control_border_px;
    push_input_outline(scene, field, theme, 8.0f * zoom, stroke, opacity);
    const auto icon_ink = inline_text_ink(theme.is_light, false);
    const float left = field.x0 + 9.0f * zoom;
    const float mid = field.center_y();
    append_stock_icon(scene.canvas_glyphs, font, directory ? "BsFolderPlus" : "BsFileEarmarkPlus",
        {left, mid - 7.0f * zoom, left + 14.0f * zoom, mid + 7.0f * zoom},
        {icon_ink.r, icon_ink.g, icon_ink.b, icon_ink.a * card_alpha});

    const bool placeholder = display_text.empty();
    const auto ink = inline_text_ink(theme.is_light, placeholder);
    const float font_px = 14.0f * zoom;
    const float line_height = font.base_px > 0.0f && font.line_height > 0.0f
        ? font.line_height * font_px / font.base_px : font_px * 1.375f;
    const float text_left = field.x0 + 32.0f * zoom + stroke;
    UiTextStyle style;
    style.ellipsis = TextEllipsisMode::CssEnd;
    style.max_width = field.x1 - 12.0f * zoom - stroke - text_left;
    if (style.max_width <= 0.0f) return;
    append_canvas_text(scene, font, placeholder ? empty_placeholder : display_text,
        text_left, mid - line_height * 0.5f, font_px, ink.r, ink.g, ink.b, ink.a * opacity, style);
}

void append_inline_color_swatch(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const JsonValue* effective,
    const preview::PaneRect& field, float zoom, float border_px, const ThemePalette& theme, float card_alpha
) {
    const auto saved = effective ? ColorValue::from_color_json_string(effective->as_string()) : std::nullopt;
    const auto color = saved ? saved : ColorValue::from_color_json_string(input.default_value.as_string());
    if (!color) return;

    const auto rgba = color->converted_to(ColorKind::Rgba);
    const auto border = chakra_field_border(theme);
    constexpr float color_swatch_mode = 9.0f;
    scene.canvas_rects.push_back({
        {field.x0, field.y0, field.x1, field.y1},
        {static_cast<float>(rgba.values[0]), static_cast<float>(rgba.values[1]),
            static_cast<float>(rgba.values[2]), static_cast<float>(rgba.values[3])},
        {border.r, border.g, border.b, border.a},
        {zoom, border_px, card_alpha, color_swatch_mode},
    });

    const auto byte = [&](size_t index) {
        return std::to_string(static_cast<int>(std::lround(rgba.values[index] * 255.0)));
    };
    std::string text = byte(0);
    if (color->kind != ColorKind::Grayscale) text += " " + byte(1) + " " + byte(2);
    if (color->kind == ColorKind::Rgba) {
        text += " " + std::to_string(static_cast<int>(std::lround(rgba.values[3] * 100.0))) + "%";
    }
    // Stock getTextColor compares WCAG contrast against the color over 90% gray.
    const auto linear = [&](size_t channel) {
        const double s = rgba.values[channel] * rgba.values[3] + 0.9 * (1.0 - rgba.values[3]);
        return s <= 0.03928 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4);
    };
    const double luma = 0.2126 * linear(0) + 0.7152 * linear(1) + 0.0722 * linear(2);
    const float ink = (luma + 0.05) / 0.05 > 1.05 / (luma + 0.05) ? 0.0f : 1.0f;
    push_field_text(scene, font, text, field, 14.0f * zoom, {ink, ink, ink, card_alpha},
        true, TextEllipsisMode::End, TextWeight::Medium);
}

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
    std::span<const uint8_t> enabled_options,
    std::string_view invalid_number,
    bool modal,
    bool dropdown_hovered,
    std::span<const GroupedChoicePose> grouped_poses
) {
    const InputEditorKind kind = classify_input_kind(input.kind);
    const auto& field = layout.field;
    if (!field.valid() || !is_inline_input(input)) return;
    const auto choice = inline_choice_layout(input);
    if (choice == InlineChoiceLayout::Tabs) {
        append_tab_field(scene, font, input, effective, layout, zoom, editable, enabled_options, theme, card_alpha, modal);
        return;
    }
    if (choice != InlineChoiceLayout::None) {
        append_choice_field(scene, font, input, effective, layout, zoom, editable, enabled_options, theme, card_alpha,
            modal, grouped_poses);
        return;
    }
    if (grouped_icons && is_inline_checkbox(input)) {
        const auto& yes = input.options.front();
        const unsigned borders = layout.icon_set_left_border ? kChoiceBorders : kChoiceBorders & ~kChoiceLeftBorder;
        append_group_icon_button(scene, font, theme, icon_set_button_icon(input), {}, field,
            zoom, editable, effective && *effective == yes.value,
            layout.icon_set_border_px, layout.icon_set_corners, borders, card_alpha, modal,
            grouped_poses.empty() ? nullptr : &grouped_poses.front().colors);
        return;
    }
    if (kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
        append_inline_number_field(scene, font, input, effective, layout, zoom, editable, theme,
            card_alpha, invalid_number, modal);
        return;
    }
    if (kind == InputEditorKind::Dropdown) {
        append_dropdown_field(scene, font, input, effective, layout, zoom, editable, theme, card_alpha, modal, dropdown_hovered);
        return;
    }
    const float px = std::min(14.0f * zoom, field.height() * 0.66f);
    push_field_rect(scene, field, 8.0f, zoom, editable, modal);
    const preview::PaneRect edit = inline_input_edit_bounds(field, input, zoom);
    const preview::PaneRect text{edit.x0 + 8.0f * zoom, edit.y0, edit.x1 - 3.0f * zoom, edit.y1};
    const bool has_value = effective && !effective->is_null();
    std::string formatted;
    std::string_view value;
    if (has_value) {
        formatted = format_input_value_display(input, *effective);
        value = formatted;
    }
    push_field_text(scene, font, value.empty() ? std::string_view(input.placeholder) : value,
        text, px, !editable || value.empty(), false, false, TextEllipsisMode::End, TextWeight::Regular, modal);
}

void append_inline_slider_track(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, double value,
    const NodeInputScreenLayout& layout, float zoom, bool editable, bool inactive, const ThemePalette& theme, float card_alpha
) {
    const auto& track = layout.label;
    if (!track.valid()) return;
    const float opacity = editable ? 1.0f : 0.6f;
    const float fraction = static_cast<float>(slider_fraction_for_value(input, value).value_or(0.0));
    // The slider rect modes use exact RGB24 values in the existing vertex attributes.
    // Gradient segments share the complete rail bounds and partition its rasterization by X.
    constexpr float solid_rail_mode = 5.0f;
    constexpr float gradient_rail_mode = 6.0f;
    RectInstance rail{
        {track.x0, track.y0, track.x1, track.y1},
        {pack_rect_rgb(theme.bg_700), pack_rect_rgb(theme.node_bg_color), layout.control_border_px, card_alpha},
        {},
        {zoom, fraction, theme.is_light ? -opacity : opacity, solid_rail_mode},
    };
    const auto& stops = input.slider_gradient;
    if (stops.size() < 2u) {
        scene.canvas_rects.push_back(rail);
    } else {
        const auto stop_rgb = [&](size_t i) {
            const auto& stop = stops[i];
            return pack_rect_rgb({stop[0], stop[1], stop[2], 1.0f});
        };
        rail.params[3] = gradient_rail_mode;
        rail.border[1] = stop_rgb(0u);
        const float intervals = static_cast<float>(stops.size() - 1u);
        for (size_t i = 1u; i < stops.size(); ++i) {
            rail.border[0] = rail.border[1];
            rail.border[1] = stop_rgb(i);
            rail.border[2] = rail.border[3];
            rail.border[3] = static_cast<float>(i) / intervals;
            scene.canvas_rects.push_back(rail);
        }
    }

    std::string label = input.label;
    if (!input.unit.empty()) label += " (" + input.unit + ")";
    const float x = track.x0 + 9.0f * zoom;
    const float text_width = track.x1 - zoom - x;
    if (text_width <= 0.0f || label.empty()) return;
    const float text_px = 14.0f * zoom;
    const float text_center = track.center_y() - (input.has_gradient ? zoom : 0.0f);
    const float line_height = (font.base_px > 0.0f && font.line_height > 0.0f)
        ? font.line_height * (text_px / font.base_px) : text_px * 1.36f;
    // Blend both the divider and the label toward the row body before drawing.
    // They share the same ink, so their coverage composes identically in either order.
    const float ink = theme.is_light ? 0.0f : 1.0f;
    const float r = std::lerp(theme.bg_700.r, ink, opacity);
    const float g = std::lerp(theme.bg_700.g, ink, opacity);
    const float b = std::lerp(theme.bg_700.b, ink, opacity);
    const float text_alpha = card_alpha * (inactive ? 0.7f : 1.0f);
    UiTextStyle style{};
    style.max_width = text_width;
    append_canvas_text(scene, font, label, x, text_center - line_height * 0.5f,
        text_px, r, g, b, text_alpha, style);
    if (inactive) {
        const float visible_width = std::min(text_width,
            measure_node_header_text_width(label, 14.0f, font, TextWeight::Regular) * zoom);
        const float y = text_center + 0.02f * line_height;
        if (visible_width > 0.0f) {
            scene.canvas_rects.push_back({
                {x, y, x + visible_width, y + zoom}, {r, g, b, text_alpha}, {}, {0.0f, 0.0f, 1.0f, 0.0f},
            });
        }
    }
}

} // namespace cn::app
