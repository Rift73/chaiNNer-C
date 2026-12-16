#include "render/frame_builder.hpp"
#include "render/edge_geometry.hpp"
#include "render/inline_node_fields.hpp"
#include "render/note_node.hpp"
#include "render/stock_icons.hpp"

#include "authoring/input_values.hpp"
#include "core/backend_json.hpp"
#include "core/i18n.hpp"
#include "core/migrations.hpp"
#include "core/path_field_display.hpp"
#include "core/relative_time.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <span>
#include <utility>

namespace cn::app {

bool ConnectionDraftVisual::socket_is_valid(size_t node_index, std::string_view node_id,
    int port_id, PortDirection direction) const noexcept {
    if (!active) return true;
    if (direction == anchor.direction) return node_id == anchor.node_id && port_id == anchor.port_id;
    return compatible_ports && std::ranges::binary_search(*compatible_ports, std::pair{node_index, port_id});
}

namespace {

constexpr float kChakraRem = 16.0f;
constexpr float chakra_space(float token) noexcept { return token * kChakraRem / 4.0f; }

enum class StackAxis { Row, Column };

class ControlStack {
public:
    ControlStack(const preview::PaneRect& bounds, StackAxis axis, float gap, float padding = 0.0f) noexcept
        : bounds_(bounds), axis_(axis), gap_(gap), padding_(padding),
          next_((axis == StackAxis::Row ? bounds.x0 : bounds.y0) + padding) {}

    preview::PaneRect append(float size, float cross_size = 0.0f) noexcept {
        const float begin = next_;
        const float end = begin + size;
        next_ = end + gap_;
        if (axis_ == StackAxis::Row) {
            const float inset = cross_size > 0.0f ? std::max(0.0f, (bounds_.height() - cross_size) * 0.5f) : 0.0f;
            return {begin, bounds_.y0 + inset, end, bounds_.y1 - inset};
        }
        const float inset = cross_size > 0.0f ? std::max(0.0f, (bounds_.width() - cross_size) * 0.5f) : 0.0f;
        return {bounds_.x0 + inset, begin, bounds_.x1 - inset, end};
    }

    float remaining() const noexcept {
        return std::max(0.0f, (axis_ == StackAxis::Row ? bounds_.x1 : bounds_.y1) - padding_ - next_);
    }

    void add_space(float size) noexcept { next_ += size; }

private:
    preview::PaneRect bounds_;
    StackAxis axis_;
    float gap_;
    float padding_;
    float next_;
};

constexpr float kNodeHeaderPadding = 4.0f;
constexpr float kNodeHeaderButtonSize = 24.0f;
constexpr float kNodeHeaderIconSize = 16.0f;
constexpr float kNodeHeaderGap = 8.0f;
constexpr float kNodeHeaderRuleHeight = 2.0f;
constexpr float kNodeHeaderH = 2.0f * kNodeHeaderPadding + kNodeHeaderButtonSize + kNodeHeaderRuleHeight;
constexpr float kNodeProgressRowHeight = chakra_space(6); // Stock NodeHeader.tsx IteratorProcess h={6} (1.5rem = 24 CSS px)
constexpr float kNodeBodyGap = 8.0f;
constexpr float kNodeRowHeight = 32.0f;
constexpr float kNodeLabelHeight = 20.0f;
constexpr float kNodeRowPadding = 8.0f;
constexpr float kNodeBorderWidth = 0.5f;
constexpr float kOutputEyeSize = 28.0f;
constexpr float kTaggedBodyMinHeight = 32.0f;
constexpr float kTaggedFooterPadding = 4.0f;
constexpr float kModelTagSize = 14.0f;
constexpr TextWeight kModelTagWeight = TextWeight::Medium;
constexpr float kModelTagHeight = 24.0f;
constexpr float kModelTagLineHeight = kModelTagSize * 1.2f;
constexpr float kModelTagWrapWidth = 200.0f;
constexpr float kModelTagSpacing = 8.0f;
constexpr float kModelTagMarginTop = 4.0f;
constexpr float kSmallFieldHeight = 24.0f;
constexpr float kSliderTextSize = 12.0f;
constexpr float kSliderNoteLineHeight = 18.0f;
constexpr float kSliderStackGap = chakra_space(2);
constexpr float kInlineCompareRowHeight = 24.0f + 11.0f / 6.0f; // Stock xs Select wrapper around a 24 DIP control.
constexpr float kInlineCompareBottomMargin = 4.0f;
constexpr float kGroupedButtonContentHeight = 2.0f * kChakraRem - 2.0f;
constexpr float kGroupedButtonPadding = chakra_space(2);
constexpr float kAttachedOutlineMargin = -1.0f;
constexpr float kConversionInset = 26.0f / 3.0f;
constexpr float kConversionSeparator = 32.0f; // 16 DIP icon plus two Chakra spacing-2 gaps
constexpr float kConversionSelectWidth = 110.14f; // stock color-model Select's longest option
constexpr float kSeekStepButtonSize = chakra_space(6); // xs Button and SeekButton's 1.5rem
constexpr float kSeekTransportGap = chakra_space(0.5f);
constexpr float kSeekRowGap = chakra_space(1);
constexpr float kSeekPadding = chakra_space(1); // WithoutLabel py={1}
constexpr float kSeekSliderHeight = 28.0f; // StyledSlider label variant
// The inline-block Slider sits on its wrapper's 16px Open Sans text baseline.
constexpr float kCompactSeekSliderLineBoxTail = 6.0f;
constexpr float kSeekSliderLabelSize = 14.0f;
constexpr float kSeekCaptionHeight = 18.0f; // Text size xs under the application's 1.5 line height
constexpr float kSeekCaptionSize = 12.0f;
constexpr TextFontRole kSeekTimecodeFont = TextFontRole::SystemMonospace;
constexpr float kCompactSeekRowsHeight = kSeekPadding + kSeekSliderHeight + kCompactSeekSliderLineBoxTail
    + 2.0f * (kSeekRowGap + kSeekStepButtonSize);
constexpr float kCollapsedHandleSpacing = 6.0f;
constexpr double kHandleInset = 2.0;
constexpr double kHandleHalfSize = 8.0;
constexpr double kHoveredHandleHalfSize = 11.0;
constexpr double kCollapsedHandleHalfSize = 3.0;
constexpr double kWireHandleInset = 1.0;
constexpr double kHandleHitHalfWidth = 22.5;
constexpr double kHandleHitHalfHeight = 16.0;

using Rgb = std::array<float, 3>;

constexpr Rgb rgb(uint32_t hex) noexcept {
    return {
        static_cast<float>((hex >> 16u) & 255u) / 255.0f,
        static_cast<float>((hex >> 8u) & 255u) / 255.0f,
        static_cast<float>(hex & 255u) / 255.0f,
    };
}

constexpr Rgb to_rgb(RgbaColor c) noexcept {
    return {c.r, c.g, c.b};
}

struct ModelTagChip {
    preview::PaneRect bounds;
    std::vector<std::string_view> lines;
};

TextShaper& ui_text_measurer();

float layout_model_tags(const RuntimePortFact* output, float width, std::vector<ModelTagChip>* chips = nullptr) {
    if (!output || !output->tags || output->tags->empty()) return kTaggedBodyMinHeight;
    static const FontAtlas fallback_metrics{};
    const float wrap_width = std::min(kModelTagWrapWidth, width);
    if (wrap_width <= 0.0f) return kTaggedBodyMinHeight;
    const float text_wrap_width = std::max(1.0f, wrap_width - 2.0f * kModelTagSpacing);
    float row_width = 0.0f;
    float row_height = 0.0f;
    float y = 0.0f;
    size_t row_begin = 0;
    const auto center_row = [&] {
        if (!chips) return;
        const float inset = (width - row_width) * 0.5f;
        for (size_t i = row_begin; i < chips->size(); ++i) {
            (*chips)[i].bounds.x0 += inset;
            (*chips)[i].bounds.x1 += inset;
        }
        row_begin = chips->size();
    };
    for (const auto& value : *output->tags) {
        float text_width = measure_node_header_text_width(value, kModelTagSize, fallback_metrics, kModelTagWeight);
        if (text_width <= 0.0f && !value.empty()) text_width = 7.0f * static_cast<float>(value.size());
        TextParagraphLayout wrapped{};
        if (text_width > text_wrap_width) {
            wrapped = ui_text_measurer().layout_paragraph(
                value, kModelTagSize, text_wrap_width, value.size(), kModelTagWeight);
        }
        const bool multiline = wrapped.lines.size() > 1u;
        const float chip_width = std::max(kModelTagHeight,
            (multiline ? wrapped.width : text_width) + 2.0f * kModelTagSpacing);
        const float chip_height = multiline ? kModelTagLineHeight * static_cast<float>(wrapped.lines.size())
                                            : kModelTagHeight;
        if (row_width > 0.0f && row_width + kModelTagSpacing + chip_width > wrap_width) {
            center_row();
            y += row_height + kModelTagSpacing;
            row_width = 0.0f;
            row_height = 0.0f;
        }
        const float x = row_width > 0.0f ? row_width + kModelTagSpacing : 0.0f;
        row_width = x + chip_width;
        row_height = std::max(row_height, chip_height);
        if (chips) {
            if (!multiline) wrapped.lines.clear();
            chips->push_back({{x, y, row_width, y + chip_height}, std::move(wrapped.lines)});
        }
    }
    center_row();
    const float occupied_height = y + row_height + kModelTagMarginTop;
    const float height = std::max(kTaggedBodyMinHeight, occupied_height);
    if (chips) {
        const float inset = (height - occupied_height) * 0.5f + kModelTagMarginTop;
        for (auto& chip : *chips) {
            chip.bounds.y0 += inset;
            chip.bounds.y1 += inset;
        }
    }
    return height;
}

const RuntimePortFact* tagged_port_fact(const GraphStore& store, const NodeRecord& node, int output_id) noexcept {
    const auto* facts = store.runtime_output_types(node.id);
    return facts ? facts->find_port(output_id) : nullptr;
}

Rgb theme_card_body(const ThemePalette& theme) noexcept {
    return to_rgb(theme.bg_700);
}

Rgb theme_card_header(const ThemePalette& theme, bool disabled) noexcept {
    return to_rgb(disabled ? theme.node_disable_bg : theme.node_bg_color);
}

Rgb theme_card_border(const ThemePalette& theme) noexcept {
    return to_rgb(theme.node_border_color);
}

RgbaColor node_selection_color(RgbaColor rest, const Rgb& accent, float amount) noexcept {
    if (amount == 0.0f) return rest;
    if (amount == 1.0f) return {accent[0], accent[1], accent[2], 1.0f};
    const float alpha = std::lerp(rest.a, 1.0f, amount);
    const float weight = amount / alpha; // CSS interpolates legacy sRGB colors with premultiplied alpha.
    return {std::lerp(rest.r, accent[0], weight), std::lerp(rest.g, accent[1], weight),
            std::lerp(rest.b, accent[2], weight), alpha};
}

Rgb theme_card_text(const ThemePalette& theme) noexcept {
    return to_rgb(theme.is_light ? theme.fg_000 : theme.shade_200);
}

RgbaColor stock_card_label_ink(const ThemePalette& theme) noexcept {
    // Chakra's inherited body text is gray.800 in light mode and whiteAlpha.900 in dark mode.
    return theme.is_light ? theme.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f};
}

RgbaColor blend_preview_control_colors(const RgbaColor& rest, const RgbaColor& hover, const RgbaColor& emphasis,
    float hover_weight, float emphasis_weight) noexcept {
    if (hover_weight == 0.0f && emphasis_weight == 0.0f) return rest;
    // CSS interpolates legacy sRGB colors with premultiplied alpha.
    const float rest_alpha = rest.a * std::max(0.0f, 1.0f - hover_weight - emphasis_weight);
    const float hover_alpha = hover.a * hover_weight;
    const float emphasis_alpha = emphasis.a * emphasis_weight;
    const float opacity = rest_alpha + hover_alpha + emphasis_alpha;
    if (opacity <= 0.0f) return {0.0f, 0.0f, 0.0f, 0.0f};
    return {(rest.r * rest_alpha + hover.r * hover_alpha + emphasis.r * emphasis_alpha) / opacity,
        (rest.g * rest_alpha + hover.g * hover_alpha + emphasis.g * emphasis_alpha) / opacity,
        (rest.b * rest_alpha + hover.b * hover_alpha + emphasis.b * emphasis_alpha) / opacity, opacity};
}

Rgb theme_card_muted(const ThemePalette& theme) noexcept {
    return to_rgb(theme.is_light ? theme.fg_300 : theme.shade_400);
}

struct SocketAccent {
    uint32_t type;
    uint32_t regular;
    uint32_t comfort;
};

constexpr SocketAccent kSocketAccents[] = {
#define SOCKET_ACCENT(type, regular, comfort) {type, regular, comfort},
#include "../../shaders/socket_colors.inc"
#undef SOCKET_ACCENT
};

uint32_t socket_accents(uint32_t domains) noexcept {
    if ((domains & kTypeAny) != 0u) return 0u;
    uint32_t mask = 0u;
    for (size_t i = 0; i < std::size(kSocketAccents); ++i) {
        if ((domains & kSocketAccents[i].type) != 0u) mask |= 1u << i;
    }
    const uint32_t all = (1u << std::size(kSocketAccents)) - 1u;
    return mask == all ? 0u : mask;
}

Rgb type_color(uint32_t domains, const ThemePalette& theme) noexcept {
    const uint32_t mask = socket_accents(domains);
    if (mask == 0u) return rgb(0x718096);
    const auto& accent = kSocketAccents[std::countr_zero(mask)];
    if (theme.is_light && accent.type == kTypeColor) return rgb(0x000000);
    return rgb(theme.effective_theme_id == "comfort-dark" ? accent.comfort : accent.regular);
}

const NodeCardState::Socket& socket_fact(
    const NodeCardState& state, const NodeGeometryPort& port, PortDirection direction
) noexcept {
    static constexpr NodeCardState::Socket missing;
    if (direction == PortDirection::Input) {
        return port.schema_port_index < state.input_sockets.size() ? state.input_sockets[port.schema_port_index] : missing;
    }
    if (port.schema_port_index >= state.output_sockets.size()) return missing;
    return state.output_sockets[port.schema_port_index];
}

constexpr std::array kCanvasActions = {
    CanvasControlAction::ZoomIn,
    CanvasControlAction::ZoomOut,
    CanvasControlAction::Fit,
    CanvasControlAction::ToggleInteraction,
    CanvasControlAction::Export,
};

preview::PaneRect canvas_control_panel(const preview::PaneRect& canvas, float scale) noexcept {
    const float side = 26.0f * scale;
    const float left = canvas.x0 + 15.0f * scale;
    const float bottom = canvas.y1 - 10.0f * scale;
    const preview::PaneRect panel{left, bottom - side * static_cast<float>(kCanvasActions.size()), left + side, bottom};
    if (panel.y0 < canvas.y0 || panel.x1 > canvas.x1) return {};
    return panel;
}

bool contains_port_id(const std::vector<int>& ids, int port_id) noexcept {
    for (int id : ids) {
        if (id == port_id) return true;
    }
    return false;
}

void collect_connected_inputs(const GraphStore& store, const GraphTopologyIndex& topology, size_t node,
    std::vector<int>& connected) {
    connected.clear();
    for (uint32_t k = topology.in_offset[node]; k < topology.in_offset[node + 1u]; ++k) {
        const int id = store.edges()[topology.in_edges[k]].target_input_id;
        if (!contains_port_id(connected, id)) connected.push_back(id);
    }
}

float input_row_content_left(bool has_handle, float border) noexcept {
    return (has_handle ? 2.0f : 1.0f) * kNodeRowPadding + border;
}

float snapped_css_border(float width, float scale) noexcept {
    // Chromium snaps CSS borders before React Flow applies graph zoom.
    return std::max(1.0f, std::floor(width * scale)) / scale;
}

double node_width_for_header(const NodeRecord& node, const NodeSchema* schema, std::string_view key_info,
    float card_border, float css_scale, bool renaming) {
    // Saved React Flow measurements remain a floor while the schema is unavailable.
    const double minimum = !schema && node.has_width ? std::clamp(node.width, kNodeMinWidth, 8192.0) : kNodeMinWidth;
    // Stock's rename field is size-contained and contributes no intrinsic width.
    if (renaming) return minimum;

    static const FontAtlas fallback_metrics{};
    // Chromium rounds each untransformed text extent up to a layout unit.
    const double units_per_css_px = 64.0 * css_scale;
    const auto text_width = [&](std::string_view text, float size, TextWeight weight) {
        const double width = measure_node_header_text_width(text, size, fallback_metrics, weight);
        return std::ceil(width * units_per_css_px) / units_per_css_px;
    };
    const double title_width = text_width(node_header_label(node, schema), kNodeTitleTextSize, TextWeight::Bold);
    const double key_width = key_info.empty() ? 0.0
        : kNodeHeaderGap + text_width(key_info, kNodeKeyInfoTextSize, TextWeight::Medium);
    const double chrome_width = 2.0 * (card_border + kNodeHeaderPadding + kNodeHeaderButtonSize)
        + kNodeHeaderIconSize + kNodeHeaderGap;
    return std::max(minimum, chrome_width + title_width + key_width);
}

float measure_slider_text_width(std::string_view text) {
    static const FontAtlas metrics{};
    const float measured = measure_node_header_text_width(text, kSliderTextSize, metrics, TextWeight::Regular);
    return measured > 0.0f ? measured : static_cast<float>(text.size()) * 6.0f;
}

preview::PaneRect reserve_slider_endpoints(const InputSchema& input, preview::PaneRect track) {
    if (!input.end_min_label.empty()) {
        track.x0 += measure_slider_text_width(input.end_min_label) + kSliderStackGap;
    }
    if (!input.end_max_label.empty()) {
        track.x1 -= measure_slider_text_width(input.end_max_label) + kSliderStackGap;
    }
    return track;
}

void layout_input_row(NodeGeometryPort& port, const InputSchema* input, float width, float& top,
    float css_card_border, float css_control_border, float slider_field_width,
    const std::optional<NodeWidgetSize>& text_size = std::nullopt, bool standalone = false
) {
    const InputEditorKind kind = input ? classify_input_kind(input->kind) : InputEditorKind::Generic;
    const bool path_field = kind == InputEditorKind::File || kind == InputEditorKind::Directory;
    const bool connected_widget = path_field || kind == InputEditorKind::Number || kind == InputEditorKind::Slider
        || kind == InputEditorKind::Text;
    const bool has_widget = input && (!port.is_connected || connected_widget) && is_value_editable_kind(kind);
    const bool dropdown_trigger = has_widget && is_inline_dropdown_trigger(*input);
    const float border = standalone ? 0.0f
        : (path_field || text_size.has_value() || dropdown_trigger) ? css_card_border : kNodeBorderWidth;
    const float left = input_row_content_left(port.has_handle, border);
    const float fused_margin = (kind == InputEditorKind::Text || path_field) && input->fused_output_id ? kNodeRowPadding : 0.0f;
    const float right = width - kNodeRowPadding - border - fused_margin;
    if (has_widget && inline_choice_layout(*input) == InlineChoiceLayout::Tabs) {
        const float tab_top = top + 4.0f;
        port.field = {css_card_border, tab_top, width - css_card_border, tab_top + kInlineTabButtonHeight};
        port.row = {0.0f, top, width, port.field.y1 + css_control_border + kInlineTabBottomPadding};
        port.anchor_y = port.field.center_y();
    } else if (text_size) {
        const bool has_label = input && input->label_style != "hidden";
        const float field_top = top + (has_label ? kNodeLabelHeight : 4.0f);
        const float field_right = std::min(right, left + static_cast<float>(text_size->width));
        if (has_label) port.label = {left, top, right, field_top};
        port.field = {left, field_top, field_right, field_top + static_cast<float>(text_size->height)};
        port.row = {0.0f, top, width, port.field.y1 + 4.0f};
        port.anchor_y = port.field.center_y();
    } else if (has_widget && kind == InputEditorKind::Slider && !input->slider_note.empty()) {
        const bool unfilled = !input->has_gradient;
        const float field_top = top + (unfilled ? kNodeLabelHeight : 4.0f);
        const float field_height = unfilled ? kSmallFieldHeight : 32.0f;
        const float max_field_width = std::max(0.0f, right - left - kSliderStackGap);
        const float field_left = right - std::clamp(slider_field_width, 0.0f, max_field_width);
        port.field = {field_left, field_top, right, field_top + field_height};
        if (unfilled && !input->unit.empty()) {
            // InputLeftAddon has 4px padding and overlaps the numeric field's border by 1px.
            port.slider_unit_width = std::clamp(measure_slider_text_width(input->unit) + 8.0f + css_card_border,
                0.0f, std::max(0.0f, field_left - left));
        }
        const float track_half_height = (unfilled ? kChakraRem : field_height) * 0.5f;
        const float mid = port.field.center_y();
        port.label = reserve_slider_endpoints(*input, {left, mid - track_half_height,
            field_left - port.slider_unit_width - kSliderStackGap, mid + track_half_height});
        port.row = {0.0f, top, width, port.field.y1 + kSliderStackGap + kSliderNoteLineHeight + 4.0f};
        // When WithLabel is present, Chakra centers the socket with a 1rem top margin.
        port.anchor_y = port.row.center_y() + (unfilled ? kChakraRem * 0.5f : 0.0f);
    } else if (has_widget) {
        // Stock InputContainer and the specialized slider, color, and checkbox layouts.
        const float field_height = input->multiline ? 80.0f : kNodeRowHeight;
        if (kind == InputEditorKind::Color) {
            const float field_left = right - 128.0f;
            port.label = {left, top + 4.0f, field_left, top + 4.0f + kSmallFieldHeight};
            port.field = {field_left, top + 4.0f, right, top + 4.0f + kSmallFieldHeight};
        } else if (is_inline_checkbox(*input)) {
            static const FontAtlas fallback_metrics{};
            const float checkbox_left = left + css_card_border - kNodeBorderWidth;
            const float checkbox_right = right - css_card_border + kNodeBorderWidth;
            const float label_left = checkbox_left + kInlineCheckboxLabelOffset;
            float label_width = measure_node_header_text_width(input->label, kInlineCheckboxLabelSize,
                fallback_metrics, TextWeight::Regular);
            if (label_width <= 0.0f && !input->label.empty()) {
                label_width = 7.0f * static_cast<float>(input->label.size());
            }
            const float hint = has_inline_schema_hint(*input) ? kInlineCheckboxHintWidth : 0.0f;
            // The hint wrapper spans the row. Only the intrinsic label and control toggle.
            port.label = {label_left, top + 4.0f, checkbox_right, top + 4.0f + kSmallFieldHeight};
            port.field = {checkbox_left, port.label.y0, std::min(checkbox_right, label_left + label_width + hint), port.label.y1};
        } else if (kind == InputEditorKind::Slider) {
            const float available = std::max(0.0f, right - left);
            const float max_field_width = available > 24.0f ? (available - 24.0f) : available;
            const float field_width = std::clamp(slider_field_width, 0.0f, max_field_width);
            const float field_left = right - field_width;
            const float slider_height = input->has_gradient ? 32.0f : 28.0f;
            port.field = {field_left, top + 4.0f, right, top + 4.0f + slider_height};
            port.label = reserve_slider_endpoints(*input,
                {left, port.field.y0, field_left - kSliderStackGap, port.field.y1});
        } else if (input->label_style == "inline" || (kind == InputEditorKind::Dropdown
                && (input->preferred_style == "icons" || input->preferred_style == "anchor"))) {
            const float label_left = kNodeRowPadding * 2.0f + (standalone ? 0.0f : kNodeBorderWidth);
            const float field_left = label_left + 5.4f * 16.0f;
            const bool anchor = kind == InputEditorKind::Dropdown && input->preferred_style == "anchor"
                && input->options.size() == 9u;
            const float field_bottom = top + 4.0f + (anchor ? 87.0f : field_height);
            port.label = {label_left, top + 4.0f, field_left, field_bottom};
            port.field = {field_left, top + 4.0f, anchor ? std::min(right, field_left + 99.0f) : right, field_bottom};
        } else if (input->label_style == "hidden") {
            port.field = {left, top + 4.0f, right, top + 4.0f + field_height};
        } else {
            port.label = {left, top, right, top + kNodeLabelHeight};
            port.field = {left, top + kNodeLabelHeight, right, top + kNodeLabelHeight + field_height};
        }
        port.row = {0.0f, top, width, port.field.y1 + 4.0f};
        port.anchor_y = port.field.center_y();
    } else {
        port.row = {0.0f, top, width, top + kNodeRowHeight};
        port.label = {left, top, right, port.row.y1};
        port.anchor_y = port.row.center_y();
    }
    top = port.row.y1;
}

float icon_set_button_width(const InputSchema& input, float border, bool left_border) {
    const auto icon = icon_set_button_icon(input);
    float content_width = kIconSetGlyphSize;
    if (!icon.empty() && utf8_next_cluster_boundary(icon, 0u) == icon.size()) {
        static const FontAtlas fallback_metrics{};
        content_width = measure_node_header_text_width(icon, kIconSetGlyphSize, fallback_metrics, TextWeight::Bold);
    }
    return content_width + 2.0f * kGroupedButtonPadding + (left_border ? 2.0f * border : border);
}

bool layout_grouped_input_row(const NodeSchema& schema, const NodeRecord& node, const GroupedInputRowSchema& group,
                              std::span<NodeGeometryPort> ports, float width, float& top,
                              float card_border, float button_border) {
    if (ports.size() < group.members.size()) return false;
    for (size_t i = 0; i < group.members.size(); ++i) {
        if (ports[i].schema_port_index != group.members[i].input_index || ports[i].is_connected) return false;
    }
    const bool conversion = group.kind == GroupedInputRowKind::FromTo;
    const float padding = conversion ? chakra_space(2) : chakra_space(1);
    const float field_height = conversion ? kNodeRowHeight : kGroupedButtonContentHeight + 2.0f * button_border;
    const float field_y = top + padding;
    const float bottom = field_y + field_height + padding;
    const float label_left = 2.0f * kNodeRowPadding + card_border;
    const float label_width = group.kind == GroupedInputRowKind::IconSet ? 5.4f * kChakraRem : 0.0f;
    const float start = conversion ? kConversionInset : label_left + label_width;
    ControlStack buttons({start, field_y, width, field_y + field_height}, StackAxis::Row, 0.0f);
    bool previous_selected = false;
    for (size_t i = 0; i < group.members.size(); ++i) {
        const auto& member = group.members[i];
        const auto& input = schema.inputs[member.input_index];
        auto& port = ports[i];
        const bool icon_set = !conversion && is_inline_checkbox(input);
        const bool attached = i > 0u && !member.starts_segment;
        if (i > 0u) {
            const float gap = conversion ? kConversionSeparator : !attached ? chakra_space(2)
                : previous_selected ? 0.0f : kAttachedOutlineMargin;
            buttons.add_space(gap);
        }
        float field_width;
        if (conversion) {
            field_width = (width - 2.0f * kConversionInset - kConversionSeparator) * 0.5f;
        } else if (icon_set) {
            port.icon_set_border = button_border;
            port.icon_set_left_border = !attached || !previous_selected;
            const bool last = i + 1u == group.members.size() || group.members[i + 1u].starts_segment;
            port.icon_set_corners = static_cast<uint8_t>(
                (attached ? 0u : kChoiceTopLeft | kChoiceBottomLeft)
                | (last ? kChoiceTopRight | kChoiceBottomRight : 0u));
            field_width = icon_set_button_width(input, button_border, port.icon_set_left_border);
            const auto* effective = resolve_effective_input_value(schema, node.input_data, input.id);
            previous_selected = *grouped_dropdown_value(input, effective) == input.options.front().value;
        } else {
            const auto count = static_cast<float>(input.options.size());
            field_width = count * (kIconSetGlyphSize + 2.0f * kGroupedButtonPadding + 2.0f * button_border)
                + (count - 1.0f) * kAttachedOutlineMargin;
        }
        port.row = {0.0f, top, width, bottom};
        port.field = buttons.append(field_width);
        port.anchor_y = port.field.center_y();
        port.field_presentation = conversion ? InputFieldPresentation::ConversionPair : InputFieldPresentation::GroupedIcons;
        port.grouped_row_follower = i != 0u;
        if (i == 0u && conversion) {
            const float arrow = port.field.x1 + 8.0f;
            port.label = {arrow, field_y + 8.0f, arrow + 16.0f, field_y + 24.0f};
        } else if (i == 0u && group.kind == GroupedInputRowKind::IconSet && !group.label.empty()) {
            port.label = {label_left, field_y, start, field_y + field_height};
        }
    }
    top = bottom;
    return true;
}

bool is_port_exposed(const NodeGeometryEntry& node, const NodeGeometryPort& port) noexcept {
    return node.is_collapsed ? port.is_connected : port.has_handle && port.row.valid();
}

double port_world_x(const NodeWorldBox& box, PortDirection direction) noexcept {
    return direction == PortDirection::Input ? box.x + kHandleInset : box.x + box.width - kHandleInset;
}

double port_wire_x(const NodeGeometryEntry& entry, const NodeGeometryPort* port, PortDirection direction) noexcept {
    if (!port || !is_port_exposed(entry, *port)) return port_world_x(entry.box, direction);
    // Stock CustomEdge.tsx insets ordinary wire endpoints 1 CSS px inside outer handle edges.
    const double offset = (entry.is_collapsed ? kCollapsedHandleHalfSize : kHandleHalfSize) - kWireHandleInset;
    return port_world_x(entry.box, direction) + (direction == PortDirection::Input ? -offset : offset);
}

double port_world_y(const NodeGeometryEntry& entry, const NodeGeometryPort* port) noexcept {
    return entry.box.y + (port ? port->anchor_y : entry.box.height * 0.5);
}

preview::PaneRect project_port_rect(
    const NodeWorldBox& box,
    const preview::PaneRect& local,
    const Viewport& viewport
) noexcept {
    if (!local.valid()) return {};
    return {
        static_cast<float>(viewport.world_to_screen_x(box.x + local.x0)),
        static_cast<float>(viewport.world_to_screen_y(box.y + local.y0)),
        static_cast<float>(viewport.world_to_screen_x(box.x + local.x1)),
        static_cast<float>(viewport.world_to_screen_y(box.y + local.y1)),
    };
}

preview::PaneRect inline_preview_maximize_rect(const preview::PaneRect& pane, float zoom) noexcept {
    if (!pane.valid()) return {};
    const float r = pane.x1 - 4.0f * zoom;
    const float t = pane.y0 + 4.0f * zoom;
    return {r - 24.0f * zoom, t, r, t + 24.0f * zoom};
}

preview::PaneRect inline_preview_backdrop_rect(const preview::PaneRect& pane, float zoom) noexcept {
    if (!pane.valid()) return {};
    const float r = pane.x1 - 32.0f * zoom;
    const float t = pane.y0 + 4.0f * zoom;
    return {r - 24.0f * zoom, t, r, t + 24.0f * zoom};
}

void push_rect(
    std::vector<RectInstance>& out,
    float x0, float y0, float x1, float y1,
    float fr, float fg, float fb, float fa,
    float br = 0.0f, float bg = 0.0f, float bb = 0.0f, float ba = 0.0f,
    float radius = 0.0f, float border_w = 0.0f, float softness = 1.0f
) {
    if (x1 <= x0 || y1 <= y0) return;
    RectInstance r{};
    r.bounds[0] = x0; r.bounds[1] = y0; r.bounds[2] = x1; r.bounds[3] = y1;
    r.fill[0] = fr; r.fill[1] = fg; r.fill[2] = fb; r.fill[3] = fa;
    r.border[0] = br; r.border[1] = bg; r.border[2] = bb; r.border[3] = ba;
    r.params[0] = radius; r.params[1] = border_w; r.params[2] = softness; r.params[3] = 0.0f;
    out.push_back(r);
}

void push_selection_rect(std::vector<RectInstance>& out, const preview::PaneRect& bounds, float border_px) {
    if (!bounds.valid()) return;
    // React Flow uses one dotted CSS pixel for both the live marquee and the selected bounds.
    constexpr float green = 89.0f / 255.0f;
    constexpr float blue = 220.0f / 255.0f;
    out.push_back({{bounds.x0, bounds.y0, bounds.x1, bounds.y1},
        {0.0f, green, blue, 0.08f}, {0.0f, green, blue, 0.8f}, {0.0f, border_px, 0.75f, 4.0f}});
}

float scaled_line_height(const FontAtlas& font, float size) noexcept {
    return (font.base_px > 0.0f && font.line_height > 0.0f)
        ? (font.line_height * (size / font.base_px))
        : (size * 1.36f);
}

void push_box(
    std::vector<RectInstance>& out,
    const preview::PaneRect& bounds,
    const Rgb& color,
    float alpha = 1.0f,
    float radius = 0.0f,
    const Rgb& border = {},
    float border_width = 0.0f
) {
    push_rect(out, bounds.x0, bounds.y0, bounds.x1, bounds.y1,
        color[0], color[1], color[2], alpha,
        border[0], border[1], border[2], alpha, radius, border_width);
}

void push_socket(
    std::vector<RectInstance>& rects, float x, float y, float zoom, PortDirection direction,
    const NodeCardState::Socket& fact, const ThemePalette& theme, float alpha,
    bool connected, bool collapsed, float hover_amount, float invalid_amount
) {
    if (invalid_amount > 0.0f) {
        alpha *= std::lerp(1.0f, 0.3f * (1.0f - hover_amount), invalid_amount);
        if (alpha <= 0.0f) return;
    }
    const float r = static_cast<float>(collapsed ? kCollapsedHandleHalfSize
        : std::lerp(kHandleHalfSize, kHoveredHandleHalfSize, static_cast<double>(hover_amount))) * zoom;
    const float outer_corner = fact.iterated ? r * (collapsed ? 0.2f : 0.3f) : r;
    const float inset = connected ? (collapsed ? zoom : 0.25f * r) : 0.0f;
    const float inner_corner = fact.iterated ? (collapsed ? 0.0f : 0.125f * r) : r - inset;
    const Rgb center = collapsed ? rgb(0x1a192b) : to_rgb(theme.connection_color);
    uint32_t accents = socket_accents(fact.type);
    if (collapsed) accents &= 0u - accents; // Collapsed sockets use the first stock accent only.
    if (!collapsed) {
        const float shadow_x = x + (direction == PortDirection::Input ? +2.0f : -2.0f) * zoom;
        const float shadow_y = y + 2.0f * zoom;
        push_rect(rects, shadow_x - r, shadow_y - r, shadow_x + r, shadow_y + r,
            0.0f, 0.0f, 0.0f, alpha * (20.0f / 255.0f), 0.0f, 0.0f, 0.0f, 0.0f,
            outer_corner, 0.0f, 2.0f * zoom);
    }
    const float palette = theme.is_light ? 1.0f : theme.effective_theme_id == "comfort-dark" ? 2.0f : 0.0f;
    push_rect(rects, x - r, y - r, x + r, y + r,
        center[0], center[1], center[2], alpha,
        static_cast<float>(accents), palette, invalid_amount, inset,
        outer_corner, inner_corner);
    rects.back().params[3] = 3.0f;
}

preview::PaneRect icon_box(const preview::PaneRect& center, float size) {
    const float half = size * 0.5f;
    return {center.center_x() - half, center.center_y() - half, center.center_x() + half, center.center_y() + half};
}

void append_preview_icon_button(
    std::vector<RectInstance>& rects,
    std::vector<GlyphInstance>& glyphs,
    const FontAtlas& font,
    const preview::PaneRect& button,
    float scale,
    float alpha,
    const ThemePalette& theme,
    std::string_view icon,
    bool over_picture,
    PreviewButtonTint tint,
    float icon_size_dip = 12.0f
) {
    if (!button.valid()) return;
    const auto bg = preview_ghost_background(theme, over_picture, tint);
    const auto ink = stock_card_label_ink(theme);
    const float radius = 6.0f * scale;
    if (over_picture) {
        const float opacity = 0.75f * alpha;
        if (const auto uv = stock_icon_uv(font, icon)) {
            constexpr float preview_icon_button_mode = 11.0f;
            rects.push_back({
                {button.x0, button.y0, button.x1, button.y1},
                {pack_rect_rgb(bg), pack_rect_rgb(ink), bg.a, ink.a},
                {(*uv)[0], (*uv)[1], (*uv)[2], (*uv)[3]},
                {radius, opacity, 1.0f, preview_icon_button_mode},
            });
        } else if (bg.a > 0.0f) {
            push_box(rects, button, to_rgb(bg), opacity * bg.a, radius);
        }
        return;
    }
    if (bg.a > 0.0f) push_box(rects, button, to_rgb(bg), alpha * bg.a, radius);
    append_stock_icon(glyphs, font, icon, icon_box(button, icon_size_dip * scale),
        {ink.r, ink.g, ink.b, alpha * ink.a});
}

void push_label_in(
    std::vector<GlyphInstance>& out_ascii_glyphs,
    std::vector<TextRun>& out_text_runs,
    const FontAtlas& font,
    std::string_view label,
    const preview::PaneRect& bounds,
    float size,
    const Rgb& color,
    float alpha,
    bool centered,
    TextFontRole role = TextFontRole::Body,
    TextWeight weight = TextWeight::Regular,
    TextEllipsisMode ellipsis = TextEllipsisMode::End,
    TextStyle text_style = TextStyle::Normal
) {
    if (!bounds.valid() || label.empty()) return;
    UiTextStyle style{};
    style.role = role;
    style.weight = weight;
    style.style = text_style;
    style.align = centered ? TextAlign::Center : TextAlign::Left;
    style.ellipsis = ellipsis;
    style.max_width = (ellipsis == TextEllipsisMode::None) ? -1.0f : bounds.width();
    if (ellipsis == TextEllipsisMode::None) {
        style.has_clip_rect = true;
        style.clip_rect[0] = bounds.x0;
        style.clip_rect[1] = bounds.y0;
        style.clip_rect[2] = bounds.x1;
        style.clip_rect[3] = bounds.y1;
    }
    const float line_h = scaled_line_height(font, size);
    append_ui_text(
        out_ascii_glyphs,
        out_text_runs,
        font,
        label,
        centered ? bounds.center_x() : bounds.x0,
        bounds.center_y() - line_h * 0.5f,
        size,
        color[0], color[1], color[2], alpha,
        style
    );
}

void push_label(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view label,
    const preview::PaneRect& bounds,
    float size,
    const Rgb& color,
    float alpha,
    bool centered,
    TextFontRole role = TextFontRole::Body,
    TextWeight weight = TextWeight::Regular,
    TextEllipsisMode ellipsis = TextEllipsisMode::End,
    TextStyle style = TextStyle::Normal
) {
    push_label_in(
        scene.canvas_glyphs,
        scene.canvas_text_runs,
        font,
        label,
        bounds,
        size,
        color,
        alpha,
        centered,
        role,
        weight,
        ellipsis,
        style
    );
}

void append_slider_endpoints(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const NodeInputScreenLayout& layout,
    float zoom, const ThemePalette& theme, float alpha
) {
    const auto& track = layout.label;
    if (!track.valid() || (input.end_min_label.empty() && input.end_max_label.empty())) return;

    const auto& field = layout.field;
    const float left = layout.row.x0 + input_row_content_left(input.has_handle, kNodeBorderWidth) * zoom;
    const float gap = kSliderStackGap * zoom;
    const float size = kSliderTextSize * zoom;
    // The captions inherit body text color even when the slider and number controls are disabled.
    const auto ink = theme.is_light ? theme.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f};
    const auto caption = [&](std::string_view text, float x0, float x1) {
        push_label(scene, font, text, {x0, field.y0, x1, field.y1}, size, to_rgb(ink), alpha * ink.a,
            false, TextFontRole::Body, TextWeight::Regular, TextEllipsisMode::None);
    };
    caption(input.end_min_label, left, track.x0 - gap);
    caption(input.end_max_label, track.x1 + gap, field.x0 - layout.slider_unit_width - gap);
}

void append_slider_with_note(
    FrameScene& scene, const FontAtlas& font, const InputSchema& input, const NodeInputScreenLayout& layout,
    double value, float zoom, bool editable, bool inactive, const ThemePalette& theme, float alpha
) {
    const auto& field = layout.field;
    const auto& track = layout.label;
    const float left = layout.row.x0 + input_row_content_left(input.has_handle, kNodeBorderWidth) * zoom;
    const float gap = kSliderStackGap * zoom;
    const float text_size = kSliderTextSize * zoom;
    const Rgb ink = theme_card_text(theme);
    if (input.has_gradient) {
        append_inline_slider_track(scene, font, input, value, layout, zoom, editable, inactive, theme, alpha);
    } else {
        push_label(scene, font, input.label, {left, layout.row.y0, field.x1, field.y0},
            text_size, ink, alpha, true);
        if (track.valid()) {
            const float opacity = alpha * (editable ? 1.0f : 0.6f);
            const auto shade = editable ? theme.shade_200 : theme.shade_300;
            const auto background = theme.is_light ? shade : RgbaColor{1.0f, 1.0f, 1.0f, editable ? 0.08f : 0.16f};
            push_box(scene.canvas_rects, track, to_rgb(background), background.a * opacity, 6.0f * zoom);
            if (const auto fraction = slider_fraction_for_value(input, value); fraction && std::isfinite(*fraction)) {
                const float x = track.x0 + static_cast<float>(*fraction) * track.width();
                const Rgb thumb = editable ? Rgb{1.0f, 1.0f, 1.0f} : to_rgb(theme.shade_300);
                push_box(scene.canvas_rects, {x - 4.0f * zoom, track.y0, x + 4.0f * zoom, track.y1},
                    thumb, opacity, 2.0f * zoom);
            }
        }
    }
    const float note_top = field.y1 + gap;
    push_label(scene, font, format_slider_note(input, value),
        {left, note_top, field.x1, note_top + kSliderNoteLineHeight * zoom}, text_size, ink, alpha, true);
}

const SeekVideos& empty_seek_videos() {
    static const SeekVideos empty{};
    return empty;
}

const SeekBarLabels& default_seek_bar_labels() {
    static const SeekBarLabels labels{};
    return labels;
}

std::string_view compact_seek_bar_reason(
    const FrameSeekTarget& target,
    const SeekBarLabels& labels,
    bool with_range
) noexcept {
    // Mirrors stock SeekBar (VideoSeekInput.tsx:576-584,821-838; ViewSeekBar.tsx:129-154):
    //   reason = video === undefined ? waitingText : cannotRunText
    if (!target.video.has_value()) {
        return with_range
            ? std::string_view(labels.waiting_for_video)
            : std::string_view(labels.waiting_for_videos);
    }
    if (!with_range && target.blocked_by_full_loop) {
        return labels.loop_runs_all_items;
    }
    return {};
}

struct SeekBarStatus {
    std::string_view text;
    bool failure = false;
};

SeekBarStatus seek_bar_status(const FrameSeekTarget& target, const SeekBarLabels& labels,
                             const PreviewFailures* failures, const std::string& node_id) {
    if (failures) {
        const auto failure = failures->find(node_id);
        if (failure != failures->end()) return {failure->second, true};
    }
    return {compact_seek_bar_reason(target, labels, target.part == BackendRunPartKind::Downstream)};
}

int64_t displayed_seek_frame(const FrameSeekTarget& target, const UiChromeState& chrome, std::string_view node_id) {
    return chrome.seek_draft && chrome.seek_draft->node == node_id ? chrome.seek_draft->frame : target.frame;
}

std::string seek_timecode_label(const FrameSeekTarget& target, int64_t frame) {
    return target.video ? format_seek_timecode(frame, *target.video) : "-:--:--.---";
}

TextShaper& ui_text_measurer();

float seek_timecode_width(std::string_view timecode, float scale) {
    if (timecode.empty()) return 0.0f;
    struct Metrics {
        float scale = 0.0f;
        float advance = 0.0f;
    };
    thread_local Metrics metrics;
    if (metrics.scale != scale) {
        const TextStyleSpec style{.role = kSeekTimecodeFont, .ellipsis = TextEllipsisMode::None};
        TextMeasureResult digit;
        std::string error;
        auto& shaper = ui_text_measurer();
        metrics = {scale, kSeekCaptionSize * 0.6f};
        // Measure at the rendered size so layout follows DirectWrite's size quantization.
        if (shaper.is_initialized()
            && shaper.measure_and_clip("0", style, kSeekCaptionSize * scale, -1.0f, digit, error)
            && digit.width > 0.0f) {
            metrics.advance = digit.width / scale;
        }
    }
    return static_cast<float>(timecode.size()) * metrics.advance;
}

struct CompactSeekBarMetrics {
    double content_width = 0.0;
    float range_start_width = 0.0f;
    float range_end_width = 0.0f;
    float number_width = 0.0f;
    float run_width = 0.0f;
};

CompactSeekBarMetrics measure_compact_seek_bar(
    const FrameSeekTarget& target,
    const SeekBarLabels& labels,
    bool with_range,
    float css_scale
) {
    // Mirrors stock compact SeekBar (VideoSeekInput.tsx:632-665, ViewSeekBar.tsx:129-154):
    //   - Transport HStack (spacing=0.5 -> 2 DIP): 6 SeekButtons (1.5rem = 24 DIP each),
    //     Spacer, and optional Set start / Set end Button(size="xs", variant="outline").
    //   - Run this frame Button(size="xs", variant="outline", leftIcon=MdPlayArrow).
    //   - Absent-video waiting or full-loop explanation Text(fontSize="xs", weight=400).
    static const FontAtlas fallback_metrics{};
    const auto measure_text = [&](std::string_view text, TextWeight weight, float size = kSeekCaptionSize) -> double {
        if (text.empty()) return 0.0;
        float w = measure_node_header_text_width(text, size, fallback_metrics, weight);
        if (w <= 0.0f) w = fallback_metrics.measure_width(text, size);
        return static_cast<double>(w);
    };
    const float safe_scale = (std::isfinite(css_scale) && css_scale > 0.0f) ? css_scale : 1.0f;
    const double outline_border = static_cast<double>(std::max(1.0f, std::floor(1.0f * safe_scale)) / safe_scale);
    const auto xs_outline_button = [&](std::string_view text, double extra_icon = 0.0) -> double {
        // Chakra Button size="xs" variant="outline": minW=6 (24px), px=2 (16px), border=1px, fontWeight=semibold.
        return std::max(static_cast<double>(kSeekStepButtonSize),
            measure_text(text, TextWeight::SemiBold) + extra_icon + 2.0 * chakra_space(2) + 2.0 * outline_border);
    };

    CompactSeekBarMetrics metrics{};
    const int64_t last_frame = target.video && target.video->frame_count > 0 ? target.video->frame_count - 1 : 0;
    const auto digits = static_cast<float>(std::to_string(last_frame).size());
    metrics.number_width = (1.85f + 0.4f * digits) * kChakraRem;
    double transport_w = 6.0 * kSeekStepButtonSize + 6.0 * kSeekTransportGap;
    if (with_range) {
        const double start_w = xs_outline_button(labels.set_start);
        const double end_w = xs_outline_button(labels.set_end);
        metrics.range_start_width = static_cast<float>(start_w);
        metrics.range_end_width = static_cast<float>(end_w);
        transport_w += 2.0 * kSeekTransportGap + start_w + end_w;
    }
    // leftIcon (1em = 12px) + Chakra button__icon margin-inline-end (0.5rem = 8px) = 20px.
    const double run_w = xs_outline_button(labels.run_this_frame, kSeekCaptionSize + chakra_space(2));
    metrics.run_width = static_cast<float>(run_w);
    const double reason_w = measure_text(compact_seek_bar_reason(target, labels, with_range), TextWeight::Regular);

    double slider_label_w = 0.0;
    if (!target.sources.empty() && target.sources.front().input != nullptr) {
        const auto& label = target.sources.front().input->label;
        if (!label.empty()) slider_label_w = measure_text(label, TextWeight::Regular, kSeekSliderLabelSize) + 2.0 * chakra_space(2);
    }

    metrics.content_width = std::max(std::max(transport_w, run_w), std::max(reason_w, slider_label_w));
    return metrics;
}

struct SliderValueTooltip {
    preview::PaneRect thumb;
    std::string label;
};

void append_slider_value_tooltip(FrameScene& scene, const FontAtlas& font, const ThemePalette& theme,
    const preview::PaneRect& bounds, float scale, const SliderValueTooltip& tooltip);

std::optional<SliderValueTooltip> append_frame_seek_controls(
    FrameScene& scene, const FontAtlas& font, const FrameSeekControlLayout& layout,
    const FrameSeekTarget& target, const UiChromeState& chrome, const ExecutionSnapshot& exec,
    const NodeRecord& node, uint64_t document_id, bool readable, float zoom, float alpha, bool modal = false
) {
    const auto& theme = chrome.theme;
    const auto& labels = chrome.seek_labels();
    const Rgb text = theme_card_text(theme);
    const Rgb body = theme_card_body(theme);
    const Rgb stroke = theme.is_light ? rgb(0xa0aec0) : rgb(0x4a5568);
    auto& rects = modal ? scene.chrome_rects : scene.canvas_rects;
    auto& glyphs = modal ? scene.chrome_glyphs : scene.canvas_glyphs;
    auto& text_runs = modal ? scene.chrome_text_runs : scene.canvas_text_runs;
    const auto label = [&](std::string_view value, const preview::PaneRect& rect, float size,
                           float opacity, bool centered = true, TextWeight weight = TextWeight::Regular) {
        push_label_in(glyphs, text_runs, font, value, rect, size * zoom, text, alpha * opacity, centered,
            TextFontRole::Body, weight);
    };
    const auto button = [&](std::string_view value, const preview::PaneRect& rect, bool enabled, bool outline,
                            TextWeight weight = TextWeight::Regular, float corner_radius = 5.0f,
                            std::string_view leading_icon = {}) {
        if (!rect.valid()) return;
        const float opacity = enabled ? 1.0f : 0.45f;
        if (outline) push_box(rects, rect, body, alpha * opacity, corner_radius * zoom, stroke, zoom);
        const float pad = outline ? std::min(2.0f * zoom, rect.width() * 0.1f) : 0.0f;
        preview::PaneRect content{rect.x0 + pad, rect.y0, rect.x1 - pad, rect.y1};
        bool centered = true;
        const float icon_size = kSeekCaptionSize * zoom;
        const float icon_gap = chakra_space(2) * zoom;
        if (!leading_icon.empty() && content.width() > icon_size + icon_gap) {
            const float text_width = std::min(content.width() - icon_size - icon_gap,
                measure_node_header_text_width(value, kSeekCaptionSize * zoom, font, weight));
            const float left = content.center_x() - (icon_size + icon_gap + text_width) * 0.5f;
            const preview::PaneRect icon_column{left, rect.y0, left + icon_size, rect.y1};
            if (append_stock_icon(glyphs, font, leading_icon, icon_box(icon_column, icon_size),
                    {text[0], text[1], text[2], alpha * opacity})) {
                content.x0 = icon_column.x1 + icon_gap;
                centered = false;
            }
        }
        label(value, content, kSeekCaptionSize, opacity, centered, weight);
    };
    const bool seek = target.can_seek();
    const bool slide = seek && target.video->frame_count > 1;
    const bool ready = exec.lifecycle == BackendLifecycle::Ready
        && (exec.exec_status == ExecutionStatus::Ready || (exec.exec_status == ExecutionStatus::Running && exec.frame_preview));
    const bool read = readable && should_read_video_source(target, exec.lifecycle);
    const int64_t frame = displayed_seek_frame(target, chrome, node.id);
    const auto timecode = seek_timecode_label(target, frame);
    const float fraction = slide ? static_cast<float>(static_cast<double>(frame)
        / static_cast<double>(target.video->frame_count - 1)) : 0.0f;
    std::optional<SliderValueTooltip> tooltip;
    if (layout.slider.valid()) {
        const auto& rect = layout.slider;
        const float opacity = slide ? 1.0f : 0.45f;
        const float thumb = rect.x0 + std::clamp(fraction, 0.0f, 1.0f) * rect.width();
        push_box(rects, rect, body, alpha * opacity, 4.0f * zoom, stroke, zoom);
        if (thumb > rect.x0) {
            push_box(rects, {rect.x0, rect.y0, thumb, rect.y1},
                theme.is_light ? rgb(0xbee3f8) : rgb(0x315b7e), alpha, 4.0f * zoom);
        }
        if (chrome.focused_seek_node == node.id) {
            push_rect(rects, rect.x0, rect.y0, rect.x1, rect.y1,
                0, 0, 0, 0, 0.4f, 0.71f, 1.0f, alpha, 4.0f * zoom, 1.5f * zoom, 1.0f);
        }
        label(target.sources.front().input->label, {rect.x0 + chakra_space(2) * zoom, rect.y0, rect.x1, rect.y1},
            kSeekSliderLabelSize, opacity, false);
        const auto& hover = chrome.hovered_inline_control;
        if (slide && hover && !hover->input_id && hover->document_id == document_id
            && hover->node_id == node.id && hover->maximized == modal) {
            std::string value = std::to_string(frame);
            if (!timecode.empty()) value += " (" + timecode + ")";
            tooltip = SliderValueTooltip{slider_thumb_bounds(rect, fraction, zoom, hover->pointer_drag), std::move(value)};
        }
    }
    constexpr std::array<std::string_view, 6> kStepIcons = {
        "MdFirstPage", "MdFastRewind", "MdNavigateBefore",
        "MdNavigateNext", "MdFastForward", "MdLastPage",
    };
    const auto step_ink = theme.fg_000;
    const float step_alpha = alpha * step_ink.a * (seek ? 1.0f : 0.4f);
    for (size_t i = 0; i < layout.steps.size(); ++i) {
        if (!layout.steps[i].valid()) continue;
        append_stock_icon(glyphs, font, kStepIcons[i], icon_box(layout.steps[i], kSeekCaptionSize * zoom),
            {step_ink.r, step_ink.g, step_ink.b, step_alpha});
    }
    button(labels.set_start, layout.range_start, seek, true, TextWeight::SemiBold, 6.0f);
    button(labels.set_end, layout.range_end, seek, true, TextWeight::SemiBold, 6.0f);
    if (layout.number.valid()) {
        const auto inner = small_number_edit_bounds(layout.number, zoom);
        const float opacity = seek ? 1.0f : 0.45f;
        push_box(rects, layout.number, body, alpha * opacity, 5.0f * zoom, stroke, zoom);
        const auto& invalid = chrome.inline_invalid_number;
        label(invalid && invalid->input_id < 0 && invalid->node_id == node.id
            && invalid->effective.as_number() == static_cast<double>(frame)
            ? invalid->text : std::to_string(frame),
            frame_seek_number_text_bounds(layout.number, zoom), kSeekCaptionSize, opacity, false);
        const float x = (inner.x1 + layout.number.x1) * 0.5f;
        const float half = std::min(3.0f * zoom, layout.number.height() * 0.14f);
        for (const bool up : {true, false}) {
            const float y = layout.number.y0 + layout.number.height() * (up ? 0.25f : 0.75f);
            const bool enabled = seek && (up ? frame < target.video->frame_count - 1 : frame > 0);
            append_stock_icon(glyphs, font, up ? "TriangleUpIcon" : "TriangleDownIcon",
                {x - half, y - half, x + half, y + half},
                {step_ink.r, step_ink.g, step_ink.b, alpha * step_ink.a * (enabled ? 1.0f : 0.4f)});
        }
    }
    push_label_in(glyphs, text_runs, font, timecode, layout.timecode, kSeekCaptionSize * zoom, text,
        alpha * (target.video ? 1.0f : 0.5f), false, kSeekTimecodeFont,
        TextWeight::Regular, modal ? TextEllipsisMode::None : TextEllipsisMode::End);
    button(read ? std::string_view("Read video") : std::string_view(labels.run_this_frame), layout.run,
        read ? ready || exec.exec_status == ExecutionStatus::Ready : ready && target.can_run(), true,
        TextWeight::SemiBold, 6.0f, read ? std::string_view{} : "MdPlayArrow");
    if (!layout.status.valid()) return tooltip;
    const auto status = seek_bar_status(target, labels, &chrome.preview_failures(), node.id);
    const Rgb status_color = status.failure ? (theme.is_light ? rgb(0xc53030) : rgb(0xfc8181)) : text;
    const float status_alpha = status.failure ? alpha : alpha * 0.7f;
    const bool status_centered = !modal && !status.failure;
    const TextEllipsisMode status_ellipsis = (modal || status.failure)
        ? TextEllipsisMode::End : TextEllipsisMode::None;
    push_label_in(glyphs, text_runs, font, status.text, layout.status, kSeekCaptionSize * zoom, status_color, status_alpha,
        status_centered, TextFontRole::Body, TextWeight::Regular, status_ellipsis);
    return tooltip;
}

constexpr float kTypeTagHeight = 17.0f;
constexpr float kTypeTagPadding = 4.0f;
constexpr float kTypeTagGap = 4.0f;
constexpr float kTypeTagTextSize = 12.0f;
constexpr std::string_view kTypeTagEllipsis = "…";

struct TypeTagView {
    enum class Punctuation : uint8_t { None, Before, After };
    std::string_view text;
    TextStyle style = TextStyle::Normal;
    TextAlign align = TextAlign::Center;
    TextEllipsisMode ellipsis = TextEllipsisMode::None;
    Punctuation punctuation = Punctuation::None;
};

TypeTagView output_tag_view(const NodeCardState::Output::Tag& tag, bool long_text) {
    using Tag = NodeCardState::Output::Tag;
    using Punctuation = TypeTagView::Punctuation;
    if (tag.presentation == Tag::Presentation::PathSuffix) {
        return {.text = tag.text, .align = TextAlign::Right, .ellipsis = TextEllipsisMode::Start};
    }
    if (tag.presentation == Tag::Presentation::Compact) {
        return {.text = tag.text, .align = TextAlign::Left, .ellipsis = TextEllipsisMode::None,
            .punctuation = tag.kind == Tag::Kind::Path ? Punctuation::Before : Punctuation::After};
    }
    // A tag the row cannot hold whole ends in an ellipsis, never cut inside its text (1280x72 for 1280x720).
    return {.text = tag.text, .align = TextAlign::Left,
        .ellipsis = long_text ? TextEllipsisMode::CssEnd : TextEllipsisMode::None};
}

size_t collect_input_tags(std::array<TypeTagView, 3>& tags, const InputSchema& input,
                          const NodeCardState::Input* facts, std::string_view optional_text, bool stacked) {
    size_t count = 0;
    const bool shows_type_tags = input.kind == "generic" || input.kind == "color";
    if (shows_type_tags && facts) {
        if (!facts->declared_tag.empty()) tags[count++] = {facts->declared_tag};
        if (facts->unbounded_sequence) tags[count++] = {"[?]"};
    }
    if ((shows_type_tags || stacked) && input.optional && (!facts || !facts->conditionally_required) && !optional_text.empty()) {
        tags[count++] = {optional_text, TextStyle::Italic};
    }
    return count;
}

float type_tag_width(const FontAtlas& font, TypeTagView tag, float zoom) {
    const float size = kTypeTagTextSize * zoom;
    float width = measure_node_header_text_width(tag.text, size, font, TextWeight::Medium, tag.style);
    if (tag.punctuation != TypeTagView::Punctuation::None) {
        width += measure_node_header_text_width(kTypeTagEllipsis, size, font, TextWeight::Medium, tag.style);
    }
    return width + 2.0f * kTypeTagPadding * zoom;
}

void append_type_tag(FrameScene& scene, const FontAtlas& font, TypeTagView tag, preview::PaneRect chip,
                     const ThemePalette& theme, float zoom, float alpha) {
    const float pad = kTypeTagPadding * zoom;
    if (!chip.valid() || chip.width() < 2.0f * pad) return;
    const auto background = theme.is_light ? theme.shade_200 : theme.shade_750;
    const auto foreground = theme.is_light ? theme.shade_700 : theme.shade_300;
    push_box(scene.canvas_rects, chip, to_rgb(background), alpha * background.a, 6.0f * zoom);
    preview::PaneRect bounds{chip.x0 + pad, chip.y0, chip.x1 - pad + 0.5f * zoom, chip.y1};
    const float size = kTypeTagTextSize * zoom;
    if (tag.punctuation != TypeTagView::Punctuation::None) {
        const float mark_width = measure_node_header_text_width(
            kTypeTagEllipsis, size, font, TextWeight::Medium, tag.style);
        const bool before = tag.punctuation == TypeTagView::Punctuation::Before;
        const float mark_x = before ? bounds.x0 : bounds.x0 + measure_node_header_text_width(
            tag.text, size, font, TextWeight::Medium, tag.style);
        const preview::PaneRect mark{mark_x, bounds.y0, std::min(bounds.x1, mark_x + mark_width + 0.5f * zoom), bounds.y1};
        push_label(scene, font, kTypeTagEllipsis, mark, size, to_rgb(foreground), alpha * foreground.a * 0.5f,
            false, TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::None, tag.style);
        if (before) bounds.x0 += mark_width;
    }
    if (tag.align != TextAlign::Right) {
        push_label(scene, font, tag.text, bounds, size, to_rgb(foreground), alpha * foreground.a,
            tag.align == TextAlign::Center, TextFontRole::Body, TextWeight::Medium, tag.ellipsis, tag.style);
        return;
    }
    UiTextStyle style{};
    style.weight = TextWeight::Medium;
    style.style = tag.style;
    style.align = tag.align;
    style.ellipsis = tag.ellipsis;
    style.max_width = bounds.width();
    append_ui_text(scene.canvas_glyphs, scene.canvas_text_runs, font, tag.text,
        bounds.x1, bounds.center_y() - scaled_line_height(font, size) * 0.5f, size,
        foreground.r, foreground.g, foreground.b, alpha * foreground.a, style);
}

struct InputLabelLayout {
    preview::PaneRect text;
    preview::PaneRect hint;
    std::array<preview::PaneRect, 3> tags{};
};

InputLabelLayout layout_input_label(const FontAtlas& font, preview::PaneRect bounds, std::string_view text,
                                   std::span<const TypeTagView> tags, bool hint, bool stacked, float zoom,
                                   bool editing = false) {
    InputLabelLayout layout;
    const float gap = kTypeTagGap * zoom;
    float free = bounds.width();
    std::array<float, 3> tag_widths{};
    for (size_t i = tags.size(); i > 0u; --i) {
        if (free <= (2.0f * kTypeTagPadding + kTypeTagGap) * zoom) break;
        const float width = std::min(type_tag_width(font, tags[i - 1u], zoom), free - gap);
        tag_widths[i - 1u] = width;
        free -= width + gap;
    }
    const float hint_width = hint && free >= 16.0f * zoom ? 16.0f * zoom : 0.0f;
    const float label_size = (stacked ? 12.0f : 16.0f) * zoom;
    const float text_room = std::max(0.0f, free - hint_width);
    const float text_width = editing ? text_room : std::min(text_room,
        measure_node_header_text_width(text, label_size, font, TextWeight::Regular));
    const float cluster_width = bounds.width() - free + hint_width + text_width;
    float x = stacked ? bounds.center_x() - cluster_width * 0.5f : bounds.x0;
    const float y = bounds.center_y();
    layout.text = {x, bounds.y0, x + text_width, bounds.y1};
    x += text_width;
    if (hint_width > 0.0f) {
        layout.hint = {x + 4.0f * zoom, y - 6.0f * zoom, x + hint_width, y + 6.0f * zoom};
        x += hint_width;
    }
    const float half_tag = kTypeTagHeight * 0.5f * zoom;
    for (size_t i = 0; i < tags.size(); ++i) {
        if (!(tag_widths[i] > 0.0f)) continue;
        x += gap;
        layout.tags[i] = {x, y - half_tag, x + tag_widths[i], y + half_tag};
        x += tag_widths[i];
    }
    return layout;
}

void append_input_label(FrameScene& scene, const FontAtlas& font, preview::PaneRect bounds, std::string_view text,
                        std::span<const TypeTagView> tags, bool hint, bool stacked, bool inactive,
                        const ThemePalette& theme, float zoom, float alpha, TextEllipsisMode overflow,
                        bool editing, bool modal = false) {
    const auto ink = modal ? theme.fg_000 : stock_card_label_ink(theme);
    const float size = (stacked ? 12.0f : 16.0f) * zoom;
    auto& rects = modal ? scene.chrome_rects : scene.canvas_rects;
    auto& glyphs = modal ? scene.chrome_glyphs : scene.canvas_glyphs;
    auto& runs = modal ? scene.chrome_text_runs : scene.canvas_text_runs;
    if (tags.empty() && !hint && !inactive && !editing) {
        push_label_in(glyphs, runs, font, text, bounds, size, to_rgb(ink), alpha * ink.a, stacked,
            TextFontRole::Body, TextWeight::Regular, overflow);
        return;
    }
    const auto layout = layout_input_label(font, bounds, text, tags, hint, stacked, zoom, editing);
    const float opacity = alpha * ink.a * (inactive ? 0.7f : 1.0f);
    auto text_bounds = layout.text;
    if (text_bounds.valid()) text_bounds.x1 = std::min(bounds.x1, text_bounds.x1 + 0.5f * zoom);
    if (!editing) push_label_in(glyphs, runs, font, text, text_bounds, size, to_rgb(ink), opacity, false,
        TextFontRole::Body, TextWeight::Regular, overflow);
    if (!editing && inactive && layout.text.valid()) {
        const float y = layout.text.center_y() + 0.02f * scaled_line_height(font, size);
        push_box(rects, {layout.text.x0, y, layout.text.x1, y + zoom}, to_rgb(ink), opacity);
    }
    if (layout.hint.valid()) {
        push_box(rects, layout.hint, to_rgb(theme.fg_000), alpha * theme.fg_000.a, 6.0f * zoom);
        push_label_in(glyphs, runs, font, "?", layout.hint, 9.0f * zoom, theme_card_body(theme), alpha, true,
            TextFontRole::Body, TextWeight::Bold);
    }
    for (size_t i = 0; i < tags.size(); ++i) append_type_tag(scene, font, tags[i], layout.tags[i], theme, zoom, alpha);
}

constexpr float kGenericOutputLabelSize = 16.0f;
constexpr float kOutputHeadingLabelSize = 12.0f;

template <typename Visit>
preview::PaneRect project_generic_output_tags(const FontAtlas& font, const preview::PaneRect& row,
    const preview::PaneRect& eye, std::string_view label, const NodeCardState::Output& data, float border,
    float zoom, Visit visit) {
    const float left = eye.valid() ? eye.x1 : row.x0 + (border + kNodeRowPadding) * zoom;
    const float right = row.x1 - (border + 2.0f * kNodeRowPadding) * zoom;
    const float label_width = measure_node_header_text_width(label, kGenericOutputLabelSize * zoom, font, TextWeight::Regular);
    const float label_left = std::max(left, right - label_width);
    const float gap = kTypeTagGap * zoom;
    // Each TypeTag keeps its leading margin even when the row has to truncate its text.
    const float tag_left = left + gap;
    float tag_right = label_left - gap;
    const float top = row.center_y() - 0.5f * kTypeTagHeight * zoom;
    for (size_t index = data.tags.size(); index > 0 && tag_right - tag_left > 2.0f * gap; --index) {
        const auto& tag = data.tags[index - 1];
        const float width = type_tag_width(font, output_tag_view(tag, true), zoom);
        const preview::PaneRect chip{std::max(tag_left, tag_right - width), top, tag_right, top + kTypeTagHeight * zoom};
        if (visit(index - 1, tag, chip)) break;
        tag_right = chip.x0 - gap;
    }
    return {label_left, row.y0, right + 0.5f * zoom, row.y1};
}

void append_generic_output(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& row,
                           const preview::PaneRect& eye, std::string_view label, const NodeCardState::Output& data,
                           const ThemePalette& theme, float border, float z, float alpha, bool enabled, bool hovered) {
    if (eye.valid()) {
        const auto fill = theme.is_light ? (hovered ? theme.shade_400 : theme.shade_300)
            : (hovered ? theme.shade_600 : theme.shade_750);
        const auto ink = theme.is_light ? theme.shade_700 : theme.shade_400;
        const float opacity = alpha * (enabled ? 1.0f : 0.55f);
        push_box(scene.canvas_rects, eye, to_rgb(fill), opacity * fill.a, 6.0f * z);
        append_stock_icon(scene.canvas_glyphs, font, "BsEyeFill", icon_box(eye, 16.0f * z),
            {ink.r, ink.g, ink.b, opacity * ink.a});
    }

    const auto label_bounds = project_generic_output_tags(font, row, eye, label, data, border, z,
        [&](size_t, const NodeCardState::Output::Tag& tag, const preview::PaneRect& chip) {
            append_type_tag(scene, font, output_tag_view(tag, true), chip, theme, z, alpha);
            return false;
        });
    const auto text = stock_card_label_ink(theme);
    push_label(scene, font, label, label_bounds, kGenericOutputLabelSize * z, to_rgb(text), alpha * text.a, false,
        TextFontRole::Body, TextWeight::Regular, TextEllipsisMode::None);
}

template <typename Visit>
preview::PaneRect project_output_heading_tags(const FontAtlas& font, const preview::PaneRect& bounds,
    std::string_view label, const NodeCardState::Output& data, float zoom, Visit visit) {
    const float gap = kTypeTagGap * zoom;
    const float label_width = std::min(bounds.width(),
        measure_node_header_text_width(label, kOutputHeadingLabelSize * zoom, font, TextWeight::Regular));
    // OutputContainer adds a trailing margin to the centered tag group.
    const float label_gap = std::min(gap, bounds.width() - label_width);
    float total_width = label_width + label_gap;
    size_t count = 0;
    for (const auto& tag : data.tags) {
        const float available = bounds.width() - total_width - gap;
        if (available <= 2.0f * kTypeTagPadding * zoom) break;
        total_width += gap + std::min(type_tag_width(font, output_tag_view(tag, false), zoom), available);
        ++count;
    }

    float x = bounds.center_x() - total_width * 0.5f;
    const float label_left = x + total_width - label_width;
    const float tag_right = label_left - label_gap;
    const float y = bounds.center_y() - kTypeTagHeight * 0.5f * zoom;
    for (size_t i = 0; i < count; ++i) {
        const auto& tag = data.tags[i];
        x += gap;
        const float width = std::min(type_tag_width(font, output_tag_view(tag, false), zoom), tag_right - x);
        const preview::PaneRect chip{x, y, x + width, y + kTypeTagHeight * zoom};
        if (visit(i, tag, chip)) break;
        x = chip.x1;
    }
    return {label_left, bounds.y0, std::min(bounds.x1, label_left + label_width + 0.5f * zoom), bounds.y1};
}

void append_output_heading(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& bounds,
                           std::string_view label, const NodeCardState::Output& data,
                           const ThemePalette& theme, float zoom, float alpha) {
    const auto label_bounds = project_output_heading_tags(font, bounds, label, data, zoom,
        [&](size_t, const NodeCardState::Output::Tag& tag, const preview::PaneRect& chip) {
            append_type_tag(scene, font, output_tag_view(tag, false), chip, theme, zoom, alpha);
            return false;
        });
    const auto foreground = stock_card_label_ink(theme);
    push_label(scene, font, label, label_bounds, kOutputHeadingLabelSize * zoom,
        to_rgb(foreground), alpha * foreground.a, false, TextFontRole::Body, TextWeight::Regular, TextEllipsisMode::None);
}

void append_stock_spinner(FrameScene& scene, const preview::PaneRect& area, const ThemePalette& theme,
                         float diameter, float border, float alpha, unsigned step) {
    if (!area.valid()) return;
    constexpr float kPi = 3.14159265f;
    constexpr float spinner_mode = 12.0f;
    const float angle = static_cast<float>(step % 12u) * (kPi / 6.0f) - kPi * 0.25f;
    const float radius = diameter * 0.5f;
    const float x = area.center_x();
    const float y = area.center_y();
    const auto ink = stock_card_label_ink(theme);
    scene.canvas_rects.push_back({
        {x - radius, y - radius, x + radius, y + radius},
        {ink.r, ink.g, ink.b, alpha * ink.a},
        {std::cos(angle), std::sin(angle), 0.0f, 0.0f},
        {radius, border, 1.0f, spinner_mode}});
}

void append_view_off_label(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& body,
                           std::string_view text, const ThemePalette& theme, float z, float alpha) {
    if (!body.valid()) return;
    constexpr float font_size = 14.0f;
    const float icon_size = 16.0f * z;
    const float gap = 8.0f * z;
    const float text_width = std::min(body.width() - icon_size - gap,
        measure_node_header_text_width(text, font_size, font, TextWeight::Regular) * z);
    if (text_width <= 0.0f) return;
    const auto foreground = theme.fg_000;
    const float opacity = alpha * foreground.a;
    const float x = body.center_x() - (icon_size + gap + text_width) * 0.5f;
    const float y = body.center_y() - icon_size * 0.5f;
    append_stock_icon(scene.canvas_glyphs, font, "ViewOffIcon",
        {x, y, x + icon_size, y + icon_size}, {foreground.r, foreground.g, foreground.b, opacity});
    push_label(scene, font, text, {x + icon_size + gap, body.y0, body.x1, body.y1}, font_size * z,
        to_rgb(foreground), opacity, false, TextFontRole::Body, TextWeight::Regular, TextEllipsisMode::End);
}

void append_outdated_preview_badge(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& pane,
                                   std::string_view caption, const ThemePalette& theme, float z, float alpha) {
    if (!pane.valid()) return;
    const auto fg = theme.is_light ? theme.shade_700 : theme.shade_400;
    const float x = pane.x0 + 8.0f * z;
    const float y = pane.y0 + 8.0f * z;
    const float text_start = x + 24.0f * z;
    const float available = pane.x1 - text_start - 16.0f * z;
    if (available <= 0.0f) return;
    constexpr float font_size = 14.0f;
    const float width = std::min(available,
        measure_node_header_text_width(caption, font_size, font, TextWeight::Medium) * z);
    const preview::PaneRect chip{x, y, text_start + width + 8.0f * z, y + 29.0f * z};
    const float opacity = alpha * 0.75f;
    const auto bg = theme.node_bg_color;
    push_box(scene.canvas_rects, chip, to_rgb(bg), opacity * bg.a, 6.0f * z);
    const float icon_top = chip.center_y() - 6.0f * z;
    append_stock_icon(scene.canvas_glyphs, font, "WarningIcon",
        {x + 8.0f * z, icon_top, x + 20.0f * z, icon_top + 12.0f * z},
        {fg.r, fg.g, fg.b, opacity * fg.a});
    push_label(scene, font, caption, {text_start, chip.y0, chip.x1 - 7.0f * z, chip.y1},
        font_size * z, to_rgb(fg), opacity * fg.a, false,
        TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::End);
}

void append_tagged_output(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& body,
                          const RuntimePortFact* fact, bool loading, std::string_view unavailable,
                          const ThemePalette& theme, float z, float alpha, float spinner_border, unsigned step) {
    if (!body.valid()) return;
    if (loading) {
        append_stock_spinner(scene, body, theme, 24.0f * z, spinner_border, alpha, step);
    } else if (fact && fact->tags) {
        // Stock ModelDataTags inherits Chakra body ink and uses the gray subtle Tag fill.
        const auto foreground = stock_card_label_ink(theme);
        const auto background = theme.is_light ? theme.shade_100 : RgbaColor{0.0f, 0.0f, 0.0f, 0.16f};
        std::vector<ModelTagChip> chips;
        chips.reserve(fact->tags->size());
        layout_model_tags(fact, body.width() / z, &chips);
        const float size = kModelTagSize * z;
        const float line_height = kModelTagLineHeight * z;
        for (size_t i = 0; i < chips.size(); ++i) {
            const auto& layout = chips[i];
            const auto& rect = layout.bounds;
            const preview::PaneRect chip{body.x0 + rect.x0 * z, body.y0 + rect.y0 * z,
                body.x0 + rect.x1 * z, body.y0 + rect.y1 * z};
            const preview::PaneRect clip{std::max(body.x0, chip.x0), std::max(body.y0, chip.y0),
                std::min(body.x1, chip.x1), std::min(body.y1, chip.y1)};
            if (!clip.valid()) continue;
            const float hidden_end = std::max(clip.x0 - chip.x0, chip.x1 - clip.x1);
            push_box(scene.canvas_rects, clip, to_rgb(background), alpha * background.a,
                std::max(0.0f, 6.0f * z - hidden_end));
            const std::string_view value = (*fact->tags)[i];
            const bool cropped = hidden_end > 0.0f;
            if (layout.lines.empty() && !cropped) {
                push_label(scene, font, value, clip, size, to_rgb(foreground), alpha * foreground.a,
                    true, TextFontRole::Body, kModelTagWeight, TextEllipsisMode::None);
                continue;
            }
            UiTextStyle style{};
            style.weight = kModelTagWeight;
            // Rasterize the visible middle of an overlong token using its real, unclipped origin.
            style.ellipsis = cropped ? TextEllipsisMode::HardClip : TextEllipsisMode::None;
            style.has_clip_rect = true;
            style.clip_rect[0] = clip.x0;
            style.clip_rect[1] = clip.y0;
            style.clip_rect[2] = clip.x1;
            style.clip_rect[3] = clip.y1;
            const auto lines = layout.lines.empty() ? std::span<const std::string_view>{&value, 1u}
                                                     : std::span<const std::string_view>{layout.lines};
            const float x = chip.x0 + kModelTagSpacing * z;
            float y = chip.center_y() - scaled_line_height(font, size) * 0.5f
                - (static_cast<float>(lines.size()) - 1.0f) * line_height * 0.5f;
            for (const auto line : lines) {
                append_ui_text(scene.canvas_glyphs, scene.canvas_text_runs, font, line, x, y, size,
                    foreground.r, foreground.g, foreground.b, alpha * foreground.a, style);
                y += line_height;
            }
        }
    } else {
        append_view_off_label(scene, font, body, unavailable, theme, z, alpha);
    }
}

void append_card_footer(FrameScene& scene, const FontAtlas& font, const ThemePalette& theme,
                        const NodeFooterLayout& layout, NodeModeState mode, NodeFooterBadge badge,
                        const NodeFooterTime* time, float z, float alpha, float spinner_border, unsigned step,
                        bool focused, bool pressed) {
    auto& rects = scene.canvas_rects;
    auto& glyphs = scene.canvas_glyphs;
    const auto icon = [&](std::string_view name, const preview::PaneRect& bounds, Rgb color) {
        append_stock_icon(glyphs, font, name, bounds, {color[0], color[1], color[2], alpha});
    };
    if (layout.mode.valid()) {
        const auto& p = layout.mode;
        if (mode.mode != NodeMode::Enabled || pressed) {
            push_box(rects, {p.x0, p.center_y() - 8.0f * z, p.x1, p.center_y() + 8.0f * z},
                to_rgb(pressed ? theme.controls_bg_hover : theme.node_disable_bg), alpha, 8.0f * z);
        }
        const auto& ink = mode.mode == NodeMode::Enabled ? theme.node_disable_fg : theme.fg_000;
        append_stock_icon(glyphs, font, node_mode_icon(mode.mode), icon_box(p, 14.4f * z),
            {ink.r, ink.g, ink.b, alpha * ink.a});
        if (focused) {
            const auto& c = theme.accent;
            push_rect(rects, p.x0, p.y0 + z, p.x1, p.y1 - z, 0, 0, 0, 0,
                c.r, c.g, c.b, c.a, 8.0f * z, 1.5f * z);
        }
    }
    if (layout.validity.valid()) {
        const auto& p = layout.validity;
        if (badge == NodeFooterBadge::Running) {
            append_stock_spinner(scene, p, theme, p.width(), spinner_border, alpha, step);
        } else {
            const bool invalid = badge == NodeFooterBadge::Invalid;
            push_box(rects, p, to_rgb(invalid ? theme.node_invalid_bg : theme.node_valid_bg), alpha, p.width() * 0.5f);
            const auto name = invalid ? "BsExclamation" : badge == NodeFooterBadge::Paused ? "IoIosPause" : "BsCheck";
            icon(name, p, to_rgb(invalid ? theme.node_invalid_fg : theme.node_valid_fg));
        }
    }
    if (time && layout.timer.valid()) {
        const auto& p = layout.timer;
        push_box(rects, p, to_rgb(theme.node_timer_bg), alpha, 8.0f * z);
        const auto fg = to_rgb(theme.node_timer_fg);
        const preview::PaneRect stopwatch{p.x0 + 4.0f * z, p.y0, p.x0 + 16.0f * z, p.y1};
        icon("BiStopwatch", icon_box(stopwatch, 12.0f * z), fg);
        push_label(scene, font, time->label, {p.x0 + 18.0f * z, p.y0, p.x1 - 4.0f * z, p.y1},
            kNodeFooterTimerFontSize * z, fg, alpha, false,
            TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::None);
    }
}

bool execution_shows_node_progress(const ExecutionSnapshot* run) noexcept {
    return run != nullptr && !run->frame_preview && run->exec_status != ExecutionStatus::Ready;
}

const NodeProgressInfo* active_node_progress(const ExecutionSnapshot* run, const std::string& node_id) noexcept {
    if (!execution_shows_node_progress(run)) return nullptr;
    const auto it = run->node_progress.find(node_id);
    if (it == run->node_progress.end() || !it->second.has_progress) return nullptr;
    return &it->second;
}

std::string format_node_progress_label(const NodeProgressInfo& progress) {
    // Stock src/renderer/helpers/chainProgress.ts nodeProgressLabel():
    //   const percent = `${(values.progress * 100).toFixed(0)}%`;
    //   return isOwnProgress(values) ? percent : `${values.index}/${values.total} (${percent})`;
    const std::string percent = std::to_string(std::lround(progress.progress * 100.0)) + "%";
    if (progress.total <= 0) {
        return percent;
    }
    return std::to_string(progress.index) + "/" + std::to_string(progress.total) + " (" + percent + ")";
}

void append_node_progress_row(
    FrameScene& scene,
    const FontAtlas& font,
    const preview::PaneRect& bounds,
    const NodeProgressInfo& progress,
    const ExecutionSnapshot& run,
    const UiChromeState& chrome,
    const Rgb& accent,
    const Rgb& card_body,
    const ThemePalette& theme,
    float zoom,
    float alpha,
    float bottom_radius
) {
    if (!bounds.valid()) return;
    const double raw_progress = std::isfinite(progress.progress) ? progress.progress : 0.0;
    const float fraction = static_cast<float>(std::clamp(raw_progress, 0.0, 1.0));
    const Rgb track = to_rgb(theme.node_bg_color);
    const Rgb fill = interpolate_linear_rgb(accent, card_body, 0.5f);

    // Stock NodeHeader.tsx IteratorProcess: track var(--node-bg-color), fill interpolateColor(accent, bg-700, 0.5),
    // no width transition, clipped to collapsed card's bottom radius when collapsed.
    push_rect(
        scene.canvas_rects,
        bounds.x0, bounds.y0, bounds.x1, bounds.y1,
        track[0], track[1], track[2], alpha,
        fill[0], fill[1], fill[2], 1.0f,
        bottom_radius, fraction, 1.0f
    );
    scene.canvas_rects.back().params[3] = 10.0f;

    const auto text = node_progress_text(progress, run, chrome, chrome.progress_sample_time);
    const auto& left_label = text.value;
    const auto& right_label = text.status;
    scene.next_progress_change = std::min(scene.next_progress_change, text.next_change);

    const float pad_x = 4.0f * zoom;
    const preview::PaneRect text_bounds{bounds.x0 + pad_x, bounds.y0, bounds.x1 - pad_x, bounds.y1};
    if (!text_bounds.valid()) return;
    const float text_px = 14.0f * zoom; // Chakra fontSize="sm" (0.875rem)
    const RgbaColor ink = stock_card_label_ink(theme);
    const Rgb ink_rgb = to_rgb(ink);
    const float ink_alpha = ink.a * alpha;

    if (right_label.empty()) {
        push_label(scene, font, left_label, text_bounds, text_px, ink_rgb, ink_alpha, true,
            TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::End);
        return;
    }

    // Stock NodeHeader.tsx: <Center w="full"><HStack> (Chakra default spacing = 0.5rem = 8 CSS px).
    const float gap = chakra_space(2) * zoom;
    const float left_w = measure_node_header_text_width(left_label, text_px, font, TextWeight::Medium);
    const float right_w = measure_node_header_text_width(right_label, text_px, font, TextWeight::Medium);
    const float avail_w = text_bounds.width();
    const float total_w = left_w + gap + right_w;
    if (total_w <= avail_w) {
        const float left_x0 = text_bounds.center_x() - total_w * 0.5f;
        const float right_x0 = left_x0 + left_w + gap;
        push_label(scene, font, left_label,
            {left_x0, text_bounds.y0, std::min(text_bounds.x1, right_x0), text_bounds.y1},
            text_px, ink_rgb, ink_alpha, false, TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::None);
        push_label(scene, font, right_label,
            {right_x0, text_bounds.y0, text_bounds.x1, text_bounds.y1},
            text_px, ink_rgb, ink_alpha, false, TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::None);
    } else {
        const float left_alloc = std::min(left_w, avail_w);
        const float right_x0 = text_bounds.x0 + left_alloc + gap;
        if (right_x0 < text_bounds.x1) {
            const float left_clip_x1 = std::min(text_bounds.x1, right_x0 - gap * 0.25f);
            push_label(scene, font, left_label,
                {text_bounds.x0, text_bounds.y0, left_clip_x1, text_bounds.y1},
                text_px, ink_rgb, ink_alpha, false, TextFontRole::Body, TextWeight::Medium,
                left_w <= avail_w ? TextEllipsisMode::None : TextEllipsisMode::End);
            push_label(scene, font, right_label,
                {right_x0, text_bounds.y0, text_bounds.x1, text_bounds.y1},
                text_px, ink_rgb, ink_alpha, false, TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::End);
        } else {
            push_label(scene, font, left_label, text_bounds, text_px, ink_rgb, ink_alpha, true,
                TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::End);
        }
    }
}

void push_card_header(
    std::vector<RectInstance>& out,
    const preview::PaneRect& bounds,
    const Rgb& accent,
    const Rgb& card_body,
    float alpha,
    float radius
) {
    if (!bounds.valid()) return;
    // NodeHeader interpolates 90% of the way from the category accent to bg-700 in linear RGB.
    const Rgb left = interpolate_linear_rgb(accent, card_body, 0.9f);
    push_box(out, bounds, left, alpha, radius, card_body);
    out.back().params[3] = 1.0f;
}

void append_fallback_inline_field(
    FrameScene& scene,
    const FontAtlas& font,
    const InputSchema& input,
    const JsonValue* effective,
    const preview::PaneRect& field,
    float zoom,
    float alpha,
    const ThemePalette& theme
) {
    if (!field.valid()) return;
    const InputEditorKind kind = classify_input_kind(input.kind);
    const Rgb card_body = theme_card_body(theme);
    const Rgb card_text = theme_card_text(theme);
    const Rgb card_muted = theme_card_muted(theme);
    const Rgb border = to_rgb(theme.input_border);
    Rgb background = card_body;
    Rgb foreground = effective ? card_text : card_muted;
    std::string text = effective ? format_input_value_display(input, *effective) : input.placeholder;
    if (kind == InputEditorKind::Color && effective && effective->is_string()) {
        if (const auto color = ColorValue::from_color_json_string(effective->as_string())) {
            const ColorValue rgba = color->converted_to(ColorKind::Rgba);
            const float opacity = static_cast<float>(rgba.values[3]);
            for (size_t i = 0; i < background.size(); ++i) {
                background[i] = std::lerp(0.65f, static_cast<float>(rgba.values[i]), opacity);
            }
            foreground = background[0] + background[1] + background[2] > 1.55f ? rgb(0x171923) : rgb(0xe2e8f0);
            text = std::to_string(static_cast<int>(std::round(rgba.values[0] * 255.0))) + " "
                + std::to_string(static_cast<int>(std::round(rgba.values[1] * 255.0))) + " "
                + std::to_string(static_cast<int>(std::round(rgba.values[2] * 255.0)));
            if (rgba.values[3] < 1.0) text += " " + std::to_string(static_cast<int>(std::round(rgba.values[3] * 100.0))) + "%";
        }
    }
    if (text.empty() && (kind == InputEditorKind::File || kind == InputEditorKind::Directory)) text = "Click to select...";
    push_box(scene.canvas_rects, field, background, alpha, 8.0f * zoom, border, zoom);
    preview::PaneRect label{field.x0 + 10.0f * zoom, field.y0, field.x1 - 10.0f * zoom, field.y1};
    if (kind == InputEditorKind::Dropdown) {
        const preview::PaneRect arrow{label.x1 - 14.0f * zoom, label.y0, label.x1, label.y1};
        push_label(scene, font, "v", arrow, 12.0f * zoom, foreground, alpha, true,
            TextFontRole::Body, TextWeight::Regular, TextEllipsisMode::None);
        label.x1 = arrow.x0;
    } else if (kind == InputEditorKind::Number && !input.unit.empty()) {
        const preview::PaneRect unit{label.x0, label.y0, label.x0 + 22.0f * zoom, label.y1};
        push_label(scene, font, input.unit, unit, 13.0f * zoom, card_muted, alpha, false);
        label.x0 = unit.x1;
    }
    push_label(scene, font, text, label, 14.0f * zoom, foreground, alpha, kind == InputEditorKind::Color);
}

void append_canvas_controls(
    FrameScene& scene,
    const FontAtlas& font,
    const UiChromeState& chrome,
    const preview::PaneRect& canvas,
    float scale,
    double logical_zoom,
    bool can_fit
) {
    const auto panel = canvas_control_panel(canvas, scale);
    if (!panel.valid()) return;
    const ThemePalette& theme = chrome.theme;
    const bool hot = chrome.hovered_canvas_control != CanvasControlAction::None;
    const RgbaColor panel_bg = hot ? theme.controls_bg_hover : theme.controls_bg;
    push_box(scene.chrome_rects, panel, to_rgb(panel_bg), panel_bg.a, 8.0f * scale);

    const float side = panel.width();
    const Rgb icon_active = to_rgb(theme.fg_000);
    const Rgb icon_disabled = theme_card_muted(theme);
    const Rgb hover_fill = to_rgb(theme.shade_500);
    for (size_t i = 0; i < kCanvasActions.size(); ++i) {
        const CanvasControlAction action = kCanvasActions[i];
        const float x = panel.center_x();
        const float y = panel.y0 + (static_cast<float>(i) + 0.5f) * side;
        const bool enabled = canvas_control_enabled(action, logical_zoom, can_fit);
        if (enabled && (chrome.hovered_canvas_control == action || chrome.pressed_canvas_control == action)) {
            const float inset = 2.0f * scale;
            push_box(scene.chrome_rects, {panel.x0 + inset, y - side * 0.5f + inset,
                panel.x1 - inset, y + side * 0.5f - inset}, hover_fill, 0.4f, 6.0f * scale);
        }
        const Rgb icon = enabled ? icon_active : icon_disabled;
        const float alpha = enabled ? 1.0f : 0.45f;
        constexpr std::string_view names[] = {
            "FlowPlusIcon", "FlowMinusIcon", "FlowFitViewIcon", "FlowUnlockIcon", "FaFileExport",
        };
        const auto name = action == CanvasControlAction::ToggleInteraction && chrome.canvas_interaction_locked
            ? std::string_view{"FlowLockIcon"} : names[i];
        const float half = 6.0f * scale;
        if (append_stock_icon(scene.chrome_glyphs, font, name, {x - half, y - half, x + half, y + half},
                              {icon[0], icon[1], icon[2], alpha})) continue;
        auto shape = [&](float x0, float y0, float x1, float y1, float radius = 0.0f) {
            push_box(scene.chrome_rects, {x + x0 * scale, y + y0 * scale, x + x1 * scale, y + y1 * scale},
                icon, alpha, radius * scale);
        };
        if (action == CanvasControlAction::ZoomIn || action == CanvasControlAction::ZoomOut) {
            shape(-6.0f, -0.75f, 6.0f, 0.75f);
            if (action == CanvasControlAction::ZoomIn) shape(-0.75f, -6.0f, 0.75f, 6.0f);
        } else if (action == CanvasControlAction::Fit) {
            shape(-6.0f, -6.0f, -2.0f, -4.6f);
            shape(-6.0f, -4.6f, -4.6f, -2.0f);
            shape(2.0f, -6.0f, 6.0f, -4.6f);
            shape(4.6f, -4.6f, 6.0f, -2.0f);
            shape(-6.0f, 4.6f, -2.0f, 6.0f);
            shape(-6.0f, 2.0f, -4.6f, 4.6f);
            shape(2.0f, 4.6f, 6.0f, 6.0f);
            shape(4.6f, 2.0f, 6.0f, 4.6f);
        } else if (action == CanvasControlAction::Export) {
            shape(-6.0f, -6.0f, -0.5f, 6.0f, 0.8f);
            shape(-1.5f, -0.8f, 5.0f, 0.8f);
            shape(3.5f, -3.0f, 5.0f, 3.0f);
            shape(5.0f, -1.7f, 6.3f, 1.7f);
        } else {
            const float shackle_shift = chrome.canvas_interaction_locked ? 0.0f : 2.0f;
            push_rect(scene.chrome_rects,
                x + (-3.2f + shackle_shift) * scale, y - 6.0f * scale,
                x + (3.2f + shackle_shift) * scale, y + 2.0f * scale,
                0, 0, 0, 0, icon[0], icon[1], icon[2], alpha, 3.0f * scale, 1.2f * scale);
            shape(-4.8f, -1.0f, 4.8f, 6.0f, 1.0f);
        }
    }
}
constexpr int kMaxEdgeBezierSegments = 64;
constexpr float kStockEdgeDashLengthGraph = 10.0f;

struct EdgeDashSpec {
    float underlay_half_width_px = 0.0f;
    float px_per_graph = 0.0f;
    float dash_offset_graph = 0.0f;
    float dash_length_graph = kStockEdgeDashLengthGraph;
};

enum class EdgeExecPaintKind : uint8_t {
    Solid,
    YetToRun,
    Running,
};

struct EdgeExecPaint {
    EdgeExecPaintKind kind = EdgeExecPaintKind::Solid;
    bool show_underlay = false;
};

NodeExecStatus resolve_edge_node_status(
    const std::unordered_map<std::string, NodeProgressInfo>& progress,
    const std::string& node_id
) noexcept {
    const auto it = progress.find(node_id);
    if (it == progress.end()) return NodeExecStatus::NotExecuting;
    return it->second.status;
}

EdgeExecPaint resolve_edge_exec_paint(
    NodeExecStatus source_status,
    NodeExecStatus target_status,
    bool paused,
    bool animate_chain
) noexcept {
    // Stock CustomEdge.tsx semantics:
    //   animated = (source === RUNNING || source === YET_TO_RUN) && target !== NOT_EXECUTING
    //   showRunning (bg-700 underlay) = animated && !paused
    //   running animation = animated && !paused && animateChain && source === RUNNING
    //   otherwise while animated: static 'yet-to-run' 10/10 dash (offset 0)
    const bool animated =
        (source_status == NodeExecStatus::Running || source_status == NodeExecStatus::YetToRun)
        && target_status != NodeExecStatus::NotExecuting;
    if (!animated) {
        return {EdgeExecPaintKind::Solid, false};
    }
    const bool show_underlay = !paused;
    if (!paused && animate_chain && source_status == NodeExecStatus::Running) {
        return {EdgeExecPaintKind::Running, show_underlay};
    }
    return {EdgeExecPaintKind::YetToRun, show_underlay};
}

void push_cubic_bezier_edge(
    std::vector<EdgeVertex>& out,
    float sx, float sy,
    float c1x, float c1y,
    float c2x, float c2y,
    float tx, float ty,
    bool is_straight,
    float half_width_px,
    float r, float g, float b, float a,
    const EdgeDashSpec& dash = {}
) {
    const bool dashed = (dash.px_per_graph > 0.0f && dash.dash_length_graph > 0.0f);
    const float max_half_w = std::max(half_width_px, dashed ? dash.underlay_half_width_px : 0.0f);
    const float expand = std::max(max_half_w, 0.5f) + 1.5f;
    const float underlay_hw = dashed ? dash.underlay_half_width_px : 0.0f;
    const float px_per_graph = dashed ? dash.px_per_graph : 0.0f;
    const float dash_offset = dashed ? dash.dash_offset_graph : 0.0f;
    const float dash_len = dashed ? dash.dash_length_graph : 0.0f;

    auto make_v = [&](float px, float py, float dist, float arc_g, float total_len_g) {
        EdgeVertex v{};
        v.pos[0] = px; v.pos[1] = py;
        v.color[0] = r; v.color[1] = g; v.color[2] = b; v.color[3] = a;
        v.metrics[0] = dist;
        v.metrics[1] = half_width_px;
        v.metrics[2] = underlay_hw;
        v.metrics[3] = px_per_graph;
        v.dash[0] = arc_g;
        v.dash[1] = total_len_g;
        v.dash[2] = dash_offset;
        v.dash[3] = dash_len;
        return v;
    };

    if (is_straight) {
        const float dx = tx - sx;
        const float dy = ty - sy;
        const float len = std::hypot(dx, dy);
        if (len <= 1e-4f) return;
        const float nx = -dy / len;
        const float ny = dx / len;
        const float total_len_g = dashed ? (len / px_per_graph) : 0.0f;
        const EdgeVertex a0 = make_v(sx - nx * expand, sy - ny * expand, -expand, 0.0f, total_len_g);
        const EdgeVertex a1 = make_v(sx + nx * expand, sy + ny * expand, +expand, 0.0f, total_len_g);
        const EdgeVertex b0 = make_v(tx - nx * expand, ty - ny * expand, -expand, total_len_g, total_len_g);
        const EdgeVertex b1 = make_v(tx + nx * expand, ty + ny * expand, +expand, total_len_g, total_len_g);
        out.push_back(a0); out.push_back(a1); out.push_back(b1);
        out.push_back(a0); out.push_back(b1); out.push_back(b0);
        return;
    }

    int segments = kEdgeBezierSegments;
    if (dashed) {
        const float ctrl_len_px = std::hypot(c1x - sx, c1y - sy)
            + std::hypot(c2x - c1x, c2y - c1y)
            + std::hypot(tx - c2x, ty - c2y);
        const float ctrl_len_g = ctrl_len_px / px_per_graph;
        segments = std::clamp(
            static_cast<int>(std::ceil(std::max(ctrl_len_px, ctrl_len_g) / 24.0f)),
            kEdgeBezierSegments,
            kMaxEdgeBezierSegments
        );
    }

    std::array<float, kMaxEdgeBezierSegments + 1> pts_x{};
    std::array<float, kMaxEdgeBezierSegments + 1> pts_y{};
    const float inv_segs = 1.0f / static_cast<float>(segments);
    for (int i = 0; i <= segments; ++i) {
        const float t = (i == segments) ? 1.0f : static_cast<float>(i) * inv_segs;
        const float u = 1.0f - t;
        const float b0 = u * u * u;
        const float b1 = 3.0f * u * u * t;
        const float b2 = 3.0f * u * t * t;
        const float b3 = t * t * t;
        const size_t idx = static_cast<size_t>(i);
        pts_x[idx] = b0 * sx + b1 * c1x + b2 * c2x + b3 * tx;
        pts_y[idx] = b0 * sy + b1 * c1y + b2 * c2y + b3 * ty;
    }

    std::array<float, kMaxEdgeBezierSegments + 1> arc_g{};
    float total_len_g = 0.0f;
    if (dashed) {
        const float inv_scale = 1.0f / px_per_graph;
        arc_g[0] = 0.0f;
        for (int i = 1; i <= segments; ++i) {
            const size_t idx = static_cast<size_t>(i);
            total_len_g += std::hypot(pts_x[idx] - pts_x[idx - 1u], pts_y[idx] - pts_y[idx - 1u]) * inv_scale;
            arc_g[idx] = total_len_g;
        }
        if (total_len_g <= 1e-4f) return;
    }

    const float chord_dx = tx - sx;
    const float chord_dy = ty - sy;
    const float chord_len = std::hypot(chord_dx, chord_dy);
    float fallback_nx = (chord_len > 1e-4f) ? (-chord_dy / chord_len) : 0.0f;
    float fallback_ny = (chord_len > 1e-4f) ? (chord_dx / chord_len) : 1.0f;

    std::array<float, kMaxEdgeBezierSegments + 1> nrm_x{};
    std::array<float, kMaxEdgeBezierSegments + 1> nrm_y{};
    for (int i = 0; i <= segments; ++i) {
        const size_t idx = static_cast<size_t>(i);
        float tx_v = 0.0f;
        float ty_v = 0.0f;
        if (i == 0) {
            tx_v = pts_x[1] - pts_x[0];
            ty_v = pts_y[1] - pts_y[0];
        } else if (i == segments) {
            tx_v = pts_x[idx] - pts_x[idx - 1u];
            ty_v = pts_y[idx] - pts_y[idx - 1u];
        } else {
            tx_v = pts_x[idx + 1u] - pts_x[idx - 1u];
            ty_v = pts_y[idx + 1u] - pts_y[idx - 1u];
        }
        const float len = std::hypot(tx_v, ty_v);
        if (len > 1e-4f) {
            nrm_x[idx] = -ty_v / len;
            nrm_y[idx] = tx_v / len;
            fallback_nx = nrm_x[idx];
            fallback_ny = nrm_y[idx];
        } else {
            nrm_x[idx] = fallback_nx;
            nrm_y[idx] = fallback_ny;
        }
    }

    for (size_t i = 0; i < static_cast<size_t>(segments); ++i) {
        const EdgeVertex a0 = make_v(pts_x[i] - nrm_x[i] * expand, pts_y[i] - nrm_y[i] * expand, -expand, arc_g[i], total_len_g);
        const EdgeVertex a1 = make_v(pts_x[i] + nrm_x[i] * expand, pts_y[i] + nrm_y[i] * expand, +expand, arc_g[i], total_len_g);
        const EdgeVertex b0 = make_v(pts_x[i + 1u] - nrm_x[i + 1u] * expand, pts_y[i + 1u] - nrm_y[i + 1u] * expand, -expand, arc_g[i + 1u], total_len_g);
        const EdgeVertex b1 = make_v(pts_x[i + 1u] + nrm_x[i + 1u] * expand, pts_y[i + 1u] + nrm_y[i + 1u] * expand, +expand, arc_g[i + 1u], total_len_g);
        out.push_back(a0); out.push_back(a1); out.push_back(b1);
        out.push_back(a0); out.push_back(b1); out.push_back(b0);
    }
}

void push_bezier_edge(
    std::vector<EdgeVertex>& out,
    float sx, float sy,
    float tx, float ty,
    float cp_offset,
    float half_width_px,
    float r, float g, float b, float a
) {
    push_cubic_bezier_edge(
        out, sx, sy, sx + cp_offset, sy, tx - cp_offset, ty, tx, ty, false,
        half_width_px, r, g, b, a
    );
}

bool port_ref_matches(const PortRef& p, std::string_view node_id, int port_id, PortDirection dir) noexcept {
    return p.direction == dir && p.port_id == port_id && p.node_id == node_id;
}

bool edge_is_elevated(const EdgeGeometryEntry& path, const GraphStore& store, std::span<const std::string> selected_edges) {
    return store.nodes()[path.src_node_index].selected || store.nodes()[path.dst_node_index].selected
        || std::binary_search(selected_edges.begin(), selected_edges.end(), store.edges()[path.edge_index].id);
}

bool shows_edge_unlink_button(const GraphStore& store, const UiChromeState& chrome) {
    return !chrome.alt_held && !chrome.canvas_interaction_locked && !chrome.connection_draft.active
        && chrome.colliding_edge_id.empty() && store.envelope().can_edit_and_save();
}

std::optional<EdgeHitResult> hit_test_front_edge(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges,
    float edge_hit_radius_dip,
    bool elevated_only,
    bool include_unlink_buttons
) {
    const bool has_elevation = store.has_selection() || !selected_edges.empty();
    const auto& edges = geometry.edges();
    if (edges.empty() || (elevated_only && !has_elevation)
        || mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }

    const double z_d = std::max(viewport.zoom, 1e-6);
    const double wx = viewport.screen_to_world_x(mouse_x);
    const double wy = viewport.screen_to_world_y(mouse_y);
    const double pad_world = include_unlink_buttons
        ? std::max<double>(edge_hit_radius_dip, kEdgeUnlinkButtonRadiusDip) : edge_hit_radius_dip;
    const float hit_radius_px = static_cast<float>(edge_hit_radius_dip * z_d);
    const float max_dist_sq = static_cast<float>(edge_hit_radius_dip * edge_hit_radius_dip * z_d * z_d);
    // The broad SVG interaction stroke ends flat. Only the visible two-unit
    // wire has round caps near regular sockets. Keep the breakpoint tolerance.
    const float socket_cap_radius_px = static_cast<float>(z_d);
    const auto& nodes = geometry.nodes();
    const EdgeGeometryEntry* base_hit = nullptr;
    float base_dist_sq = 0.0f;
    bool base_unlink_button = false;

    // React Flow groups by elevation and paints each group's paths in display ID order.
    for (auto it = edges.rbegin(); it != edges.rend(); ++it) {
        const EdgeGeometryEntry& eg = *it;
        if (wy < eg.min_y - pad_world || wy > eg.max_y + pad_world) {
            continue;
        }
        if (wx < eg.min_x - pad_world || wx > eg.max_x + pad_world) {
            continue;
        }
        const bool elevated = has_elevation && edge_is_elevated(eg, store, selected_edges);
        if (!elevated && (elevated_only || base_hit)) continue;

        const double dx = wx - eg.center_x;
        const double dy = wy - eg.center_y;
        const double center_dist_sq = dx * dx + dy * dy;
        const bool unlink_button = include_unlink_buttons
            && center_dist_sq <= kEdgeUnlinkButtonRadiusDip * kEdgeUnlinkButtonRadiusDip;
        float dist_sq;
        if (unlink_button) {
            dist_sq = static_cast<float>(center_dist_sq * z_d * z_d);
        } else {
            const float sx = static_cast<float>(viewport.world_to_screen_x(eg.sx));
            const float sy = static_cast<float>(viewport.world_to_screen_y(eg.sy));
            const float c1x = static_cast<float>(viewport.world_to_screen_x(eg.c1x));
            const float c1y = static_cast<float>(viewport.world_to_screen_y(eg.c1y));
            const float c2x = static_cast<float>(viewport.world_to_screen_x(eg.c2x));
            const float c2y = static_cast<float>(viewport.world_to_screen_y(eg.c2y));
            const float tx = static_cast<float>(viewport.world_to_screen_x(eg.tx));
            const float ty = static_cast<float>(viewport.world_to_screen_y(eg.ty));
            dist_sq = point_to_edge_stroke_distance_sq_screen(
                mouse_x, mouse_y, sx, sy, c1x, c1y, c2x, c2y, tx, ty, eg.is_straight,
                nodes[eg.src_node_index].is_breakpoint ? hit_radius_px : socket_cap_radius_px,
                nodes[eg.dst_node_index].is_breakpoint ? hit_radius_px : socket_cap_radius_px
            );
            if (!(dist_sq <= max_dist_sq)) continue;
        }
        if (elevated || !has_elevation) {
            return EdgeHitResult{eg.edge_index, store.edges()[eg.edge_index].id, std::sqrt(dist_sq), elevated, unlink_button};
        }
        base_hit = &eg;
        base_dist_sq = dist_sq;
        base_unlink_button = unlink_button;
    }

    if (!base_hit) return std::nullopt;
    return EdgeHitResult{base_hit->edge_index, store.edges()[base_hit->edge_index].id,
        std::sqrt(base_dist_sq), false, base_unlink_button};
}

std::array<float, 3> node_header_accent(const SchemaCatalog& catalog, const NodeRecord& n, const NodeSchema* schema,
    bool disabled) {
    float ar = 0.35f, ag = 0.42f, ab = 0.55f;
    if (const CategoryInfo* cat = schema ? catalog.find_category(schema->category) : nullptr) {
        ar = cat->r;
        ag = cat->g;
        ab = cat->b;
    } else {
        catalog.resolve_accent_color(n.schema_id, ar, ag, ab);
    }
    if (disabled) {
        ar *= 0.45f; ag *= 0.45f; ab *= 0.45f;
    }
    return {ar, ag, ab};
}

} // namespace

RgbaColor node_header_color_at(const SchemaCatalog& catalog, const NodeRecord& node, bool disabled,
    const ThemePalette& theme, float left, float right, float x) {
    // push_card_header: ui_rect.frag's header gradient from the tinted accent to bg-700, left to right.
    const Rgb card_body = theme_card_body(theme);
    const Rgb tint = interpolate_linear_rgb(node_header_accent(catalog, node, catalog.find(node.schema_id), disabled),
        card_body, 0.9f);
    const float t = right > left ? std::clamp((x - left) / (right - left), 0.0f, 1.0f) : 0.0f;
    return {std::lerp(tint[0], card_body[0], t), std::lerp(tint[1], card_body[1], t),
        std::lerp(tint[2], card_body[2], t), 1.0f};
}

void append_ui_text(
    std::vector<GlyphInstance>& out_ascii_glyphs,
    std::vector<TextRun>& out_shaped_runs,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style
) {
    (void)out_ascii_glyphs;
    (void)font;
    if (text.empty() || !std::isfinite(font_px) || font_px < kMinTextFontPx || a <= 0.004f) return;
    if (style.max_width == 0.0f) return;

    TextRun run{};
    run.text.assign(text);
    run.anchor_x = anchor_x;
    run.y = y;
    run.font_px = font_px;
    run.max_width = style.max_width;
    run.align = style.align;
    run.font_role = style.role;
    run.weight = style.weight;
    run.style = style.style;
    run.ellipsis = style.ellipsis;
    run.color[0] = r;
    run.color[1] = g;
    run.color[2] = b;
    run.color[3] = a;
    run.scroll_x = (std::isfinite(style.scroll_x) && style.scroll_x > 0.0f) ? style.scroll_x : 0.0f;
    run.force_clip_rect = style.has_clip_rect;
    if (style.has_clip_rect) {
        run.clip_rect[0] = style.clip_rect[0];
        run.clip_rect[1] = style.clip_rect[1];
        run.clip_rect[2] = style.clip_rect[2];
        run.clip_rect[3] = style.clip_rect[3];
    }
    out_shaped_runs.push_back(std::move(run));
}

void append_ui_text(
    std::vector<GlyphInstance>& out_ascii_glyphs,
    std::vector<TextRun>& out_shaped_runs,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    float max_width,
    TextAlign align
) {
    UiTextStyle style{};
    style.max_width = max_width;
    style.align = align;
    style.ellipsis = (max_width > 0.0f) ? TextEllipsisMode::End : TextEllipsisMode::None;
    append_ui_text(
        out_ascii_glyphs, out_shaped_runs, font, text, anchor_x, y, font_px, r, g, b, a, style
    );
}

void append_canvas_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style
) {
    append_ui_text(
        scene.canvas_glyphs, scene.canvas_text_runs, font, text, anchor_x, y, font_px, r, g, b, a, style
    );
}

void append_chrome_text(
    FrameScene& scene,
    const FontAtlas& font,
    std::string_view text,
    float anchor_x,
    float y,
    float font_px,
    float r, float g, float b, float a,
    const UiTextStyle& style
) {
    append_ui_text(
        scene.chrome_glyphs, scene.chrome_text_runs, font, text, anchor_x, y, font_px, r, g, b, a, style
    );
}

bool canvas_control_enabled(CanvasControlAction action, double logical_zoom, bool has_nodes) noexcept {
    return (action != CanvasControlAction::ZoomIn || logical_zoom < Viewport::kMaxZoom)
        && (action != CanvasControlAction::ZoomOut || logical_zoom > Viewport::kMinZoom)
        && ((action != CanvasControlAction::Fit && action != CanvasControlAction::Export) || has_nodes);
}

CanvasControlAction hit_test_canvas_controls(
    const preview::PaneRect& canvas,
    float dpi_scale,
    float x,
    float y
) noexcept {
    const auto panel = canvas_control_panel(canvas, dpi_scale);
    if (!panel.valid() || !panel.contains(x, y)) return CanvasControlAction::None;
    const size_t index = static_cast<size_t>((y - panel.y0) / panel.width());
    return kCanvasActions[std::min(index, kCanvasActions.size() - 1u)];
}

preview::PaneRect project_canvas_control(
    const preview::PaneRect& canvas, float dpi_scale, CanvasControlAction action
) noexcept {
    const auto panel = canvas_control_panel(canvas, dpi_scale);
    const auto at = std::find(kCanvasActions.begin(), kCanvasActions.end(), action);
    if (!panel.valid() || at == kCanvasActions.end()) return {};
    const float top = panel.y0 + panel.width() * static_cast<float>(at - kCanvasActions.begin());
    return {panel.x0, top, panel.x1, top + panel.width()};
}

preview::PaneRect project_canvas_minimap_bounds(const preview::PaneRect& canvas, float dpi_scale) noexcept {
    if (dpi_scale <= 0.0f) return {};
    const float scale = dpi_scale;
    const float margin = 15.0f * scale;
    const float right = canvas.x1 - margin;
    const float bottom = canvas.y1 - margin;
    const preview::PaneRect bounds{right - 200.0f * scale, bottom - 150.0f * scale, right, bottom};
    return canvas.valid() && bounds.x0 >= canvas.x0 && bounds.y0 >= canvas.y0 ? bounds : preview::PaneRect{};
}

CanvasMinimapLayout project_canvas_minimap(
    const GraphSceneGeometry& geometry, const Viewport& screen_viewport,
    const preview::PaneRect& canvas, float dpi_scale
) noexcept {
    const auto bounds = project_canvas_minimap_bounds(canvas, dpi_scale);
    if (!bounds.valid() || screen_viewport.zoom <= 0.0) return {};
    const double left = screen_viewport.screen_to_world_x(canvas.x0);
    const double right = screen_viewport.screen_to_world_x(canvas.x1);
    const double top = screen_viewport.screen_to_world_y(canvas.y0);
    const double bottom = screen_viewport.screen_to_world_y(canvas.y1);
    const double min_x = geometry.empty() ? left : std::min(left, geometry.bounds_min_x());
    const double max_x = geometry.empty() ? right : std::max(right, geometry.bounds_max_x());
    const double min_y = geometry.empty() ? top : std::min(top, geometry.bounds_min_y());
    const double max_y = geometry.empty() ? bottom : std::max(bottom, geometry.bounds_max_y());
    const double units = std::max((max_x - min_x) / 200.0, (max_y - min_y) / 150.0);
    if (!std::isfinite(units) || units <= 0.0) return {};

    // The SVG viewBox adds five units of padding on each edge. Its default
    // preserveAspectRatio centers the result and fits it in the 200 x 150 canvas.
    const double scale = std::min(bounds.width() / (210.0 * units), bounds.height() / (160.0 * units));
    const Viewport projection{
        bounds.center_x() - (min_x + max_x) * 0.5 * scale,
        bounds.center_y() - (min_y + max_y) * 0.5 * scale,
        scale
    };
    return {bounds,
        {static_cast<float>(projection.world_to_screen_x(left)), static_cast<float>(projection.world_to_screen_y(top)),
            static_cast<float>(projection.world_to_screen_x(right)), static_cast<float>(projection.world_to_screen_y(bottom))},
        projection, units};
}

// ===========================================================================
// GraphSceneGeometry
// ===========================================================================

bool OutputActivity::individually_running(const std::string& node) const noexcept {
    return std::ranges::find(individual_nodes, node) != individual_nodes.end();
}

bool OutputActivity::loading(const std::string& node) const noexcept {
    if (individually_running(node)) return true;
    if (!run || run->exec_status == ExecutionStatus::Ready) return false;
    const auto progress = run->node_progress.find(node);
    if (progress == run->node_progress.end()) return false;
    return progress->second.status == NodeExecStatus::Running || progress->second.status == NodeExecStatus::YetToRun;
}

bool has_tagged_output(const NodeSchema& schema) noexcept {
    return std::ranges::any_of(schema.outputs, [](const OutputSchema& output) { return output.kind == "tagged"; });
}

bool GraphSceneGeometry::has_loading_outputs(const GraphStore& store, const OutputActivity& activity) const noexcept {
    return std::ranges::any_of(tagged_ports_, &TaggedPort::loading)
        || std::ranges::any_of(image_preview_nodes_, [&](size_t index) {
            return activity.loading(store.nodes()[index].id);
        });
}

void GraphSceneGeometry::clear() noexcept {
    card_states_.clear();
    has_synced_ = false;
    synced_store_instance_id_ = 0;
    synced_doc_id_ = 0;
    synced_geometry_rev_ = 0;
    synced_layout_rev_ = 0;
    synced_catalog_gen_ = 0;
    synced_tagged_output_rev_ = synced_tagged_exec_rev_ = 0;
    synced_tagged_individuals_.clear();
    synced_progress_active_ = false;
    synced_progress_membership_rev_ = 0;
    synced_progress_doc_rev_ = 0;
    if (std::exchange(has_progress_rows_, false)) ++progress_layout_revision_;
    display_grid_ = 0;
    synced_renaming_node_.clear();
    nodes_.clear();
    node_paint_order_.clear();
    input_ports_.clear();
    output_ports_.clear();
    tagged_ports_.clear();
    synced_topology_rev_ = 0;
    synced_seek_videos_ptr_ = nullptr;
    synced_seek_layout_rev_ = 0;
    synced_seek_labels_ptr_ = nullptr;
    synced_seek_labels_rev_ = 0;
    has_seek_candidates_ = false;
    image_preview_nodes_.clear();
    vsview_nodes_.clear();
    image_comparison_nodes_.clear();
    edges_.clear();
    optional_inputs_.clear();
    optional_revealed_.clear();
    input_group_buttons_.clear();
    linked_input_states_.clear();
    widget_resize_draft_.reset();
    transient_layout_dirty_ = false;
    bounds_min_x_ = 0.0;
    bounds_min_y_ = 0.0;
    bounds_max_x_ = 0.0;
    bounds_max_y_ = 0.0;
}

void GraphSceneGeometry::sync(const GraphStore& store, const SchemaCatalog& catalog, int display_grid,
                              const OutputActivity& activity, float css_scale, std::string_view renaming_node) {
    const auto card_candidates = card_states_.sync(store, catalog);
    const uint64_t inst_id = store.instance_id();
    const uint64_t doc_id = store.document_id();
    const uint64_t geom_rev = store.geometry_revision();
    const uint64_t layout_rev = store.layout_revision();
    const uint64_t topo_rev = store.topology_revision();
    const uint64_t cat_gen = catalog.generation();

    if (synced_store_instance_id_ != inst_id || synced_doc_id_ != doc_id) {
        optional_revealed_.clear();
        linked_input_states_.clear();
        if (widget_resize_draft_ && widget_resize_draft_->document_id != doc_id) widget_resize_draft_.reset();
    }
    if (!has_synced_ || synced_store_instance_id_ != inst_id || synced_doc_id_ != doc_id
        || synced_selection_rev_ != store.selection_revision() || synced_layout_rev_ != layout_rev
        || node_paint_order_.size() != store.nodes().size()) {
        synced_selection_rev_ = store.selection_revision();
        const auto& nodes = store.nodes();
        node_paint_order_.resize(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            node_paint_order_[i] = i;
        }
        // ReactFlowBox sorts display UUIDs before React Flow elevates selected nodes.
        std::sort(node_paint_order_.begin(), node_paint_order_.end(), [&](size_t a, size_t b) {
            const NodeRecord& lhs = nodes[a];
            const NodeRecord& rhs = nodes[b];
            return lhs.selected != rhs.selected ? !lhs.selected : lhs.id < rhs.id;
        });
    }
    const bool same_layout = !transient_layout_dirty_ && has_synced_
        && synced_store_instance_id_ == inst_id
        && synced_doc_id_ == doc_id
        && synced_layout_rev_ == layout_rev
        && synced_catalog_gen_ == cat_gen
        && css_scale_ == css_scale
        && synced_renaming_node_ == renaming_node
        && nodes_.size() == store.nodes().size();
    const uint64_t output_rev = store.runtime_output_revision();
    const uint64_t exec_rev = activity.run ? activity.run->revision : 0;
    const bool outputs_changed = synced_tagged_output_rev_ != output_rev;
    const bool individuals_changed = !std::ranges::equal(synced_tagged_individuals_, activity.individual_nodes);
    const bool activity_changed = synced_tagged_exec_rev_ != exec_rev || individuals_changed;
    const bool topology_changed = synced_topology_rev_ != topo_rev;
    bool tagged_height_changed = false;
    if (same_layout && (outputs_changed || activity_changed)) {
        // Type/progress events only need to examine presented tagged rows. Rebuild
        // the card and its attached wires only when a row's height actually changes.
        for (auto& tagged : tagged_ports_) {
            const auto& node = store.nodes()[tagged.node_index];
            const bool loading = activity.loading(node.id);
            if (!outputs_changed && tagged.loading == loading) continue;
            tagged.loading = loading;
            const auto& port = output_ports_[tagged.output_index];
            const float previous = port.row.height() - kNodeLabelHeight - kTaggedFooterPadding;
            const float next = layout_model_tags(loading ? nullptr : tagged_port_fact(store, node, port.port_id),
                port.row.width() - 2.0f * (kNodeRowPadding + kNodeBorderWidth));
            if (std::abs(previous - next) > 0.125f) {
                tagged_height_changed = true;
                break;
            }
        }
    }
    synced_tagged_output_rev_ = output_rev;
    synced_tagged_exec_rev_ = exec_rev;
    if (individuals_changed)
        synced_tagged_individuals_.assign(activity.individual_nodes.begin(), activity.individual_nodes.end());

    // Node progress rows only affect geometry when rows appear or disappear (never on percent/ETA/animation ticks).
    const bool progress_active = execution_shows_node_progress(activity.run);
    const uint64_t progress_membership_rev = progress_active ? activity.run->node_progress_membership_revision : 0u;
    const uint64_t progress_doc_rev = progress_active ? activity.run->document_revision : 0u;
    const bool progress_meta_changed = synced_progress_active_ != progress_active
        || synced_progress_membership_rev_ != progress_membership_rev
        || synced_progress_doc_rev_ != progress_doc_rev;
    bool progress_rows_changed = false;
    if (same_layout && progress_meta_changed) {
        if (!progress_active) {
            progress_rows_changed = has_progress_rows_;
        } else {
            const auto& store_nodes = store.nodes();
            for (size_t i = 0; i < nodes_.size(); ++i) {
                const NodeRecord& node = store_nodes[i];
                const bool want = !nodes_[i].is_breakpoint && !is_note_schema(node.schema_id)
                    && active_node_progress(activity.run, node.id) != nullptr;
                if (want != nodes_[i].has_progress_row) {
                    progress_rows_changed = true;
                    break;
                }
            }
        }
    }
    synced_progress_active_ = progress_active;
    synced_progress_membership_rev_ = progress_membership_rev;
    synced_progress_doc_rev_ = progress_doc_rev;
    if (progress_rows_changed) {
        ++progress_layout_revision_;
    }

    // Seek-bar layout also depends on topology, live video metadata, visible failures and localized labels.
    const bool seek_layout_changed = same_layout && has_seek_candidates_ && (
        topology_changed
        || synced_seek_videos_ptr_ != activity.seek_videos
        || synced_seek_layout_rev_ != activity.seek_layout_revision
        || synced_seek_labels_ptr_ != activity.seek_labels
        || synced_seek_labels_rev_ != activity.seek_labels_revision
    );
    const bool cards_changed = same_layout && !tagged_height_changed && !seek_layout_changed
        && !progress_rows_changed && card_layout_changed(store, catalog, card_candidates);

    if (same_layout && !tagged_height_changed && !cards_changed && !seek_layout_changed
        && !progress_rows_changed && synced_geometry_rev_ == geom_rev && display_grid_ == display_grid) {
        synced_topology_rev_ = topo_rev;
        return;
    }
    display_grid_ = display_grid;
    if (same_layout && !tagged_height_changed && !cards_changed && !seek_layout_changed
        && !progress_rows_changed) {
        refresh_positions_only(store);
        synced_geometry_rev_ = geom_rev;
        synced_topology_rev_ = topo_rev;
        return;
    }

    css_scale_ = css_scale;
    synced_renaming_node_.assign(renaming_node);
    const bool had_progress_rows = has_progress_rows_;
    rebuild_full(store, catalog, activity);
    if (!progress_rows_changed && (had_progress_rows != has_progress_rows_ || (has_progress_rows_ && progress_meta_changed))) {
        ++progress_layout_revision_;
    }
    transient_layout_dirty_ = false;
    has_synced_ = true;
    synced_store_instance_id_ = inst_id;
    synced_doc_id_ = doc_id;
    synced_geometry_rev_ = geom_rev;
    synced_layout_rev_ = layout_rev;
    synced_topology_rev_ = topo_rev;
    synced_catalog_gen_ = cat_gen;
}

void GraphSceneGeometry::set_image_comparison_nodes(std::vector<std::string> node_ids) {
    std::ranges::sort(node_ids);
    if (node_ids == image_comparison_nodes_) return;
    image_comparison_nodes_ = std::move(node_ids);
    transient_layout_dirty_ = true;
}

bool GraphSceneGeometry::reveal_optional_input(std::string_view node_id, const NodeOptionalInputButton& button) {
    auto& count = optional_revealed_[std::string(node_id)][button.group_id];
    if (count > button.revealed) return false;
    count = button.revealed + 1u;
    transient_layout_dirty_ = true;
    return true;
}

void GraphSceneGeometry::set_widget_resize(std::optional<NodeWidgetResizeDraft> draft) {
    if (widget_resize_draft_ != draft) {
        widget_resize_draft_ = std::move(draft);
        transient_layout_dirty_ = true;
    }
}

LinkedInputState initial_linked_input_state(
    const NodeSchema& schema, const InputGroupControlSchema& group, const JsonValue& input_data
) {
    const auto* first = input_data.find(schema.input_id_keys[group.input_indices.front()]);
    const bool equal = std::ranges::all_of(group.input_indices, [&](size_t index) {
        const auto* value = input_data.find(schema.input_id_keys[index]);
        return first && value ? *first == *value : first == value;
    });
    return {equal, -1};
}

const LinkedInputState* GraphSceneGeometry::linked_input_state(const std::string& node_id, int group_id) const {
    const auto node = linked_input_states_.find(node_id);
    if (node == linked_input_states_.end()) return nullptr;
    const auto state = node->second.find(group_id);
    return state == node->second.end() ? nullptr : &state->second;
}

LinkedInputState* GraphSceneGeometry::linked_input_state(const std::string& node_id, int group_id) {
    return const_cast<LinkedInputState*>(std::as_const(*this).linked_input_state(node_id, group_id));
}

void GraphSceneGeometry::update_edge_world_coords() noexcept {
    for (EdgeGeometryEntry& eg : edges_) {
        const NodeGeometryEntry& sn = nodes_[eg.src_node_index];
        const NodeGeometryEntry& tn = nodes_[eg.dst_node_index];
        const NodeGeometryPort* source = eg.src_row >= 0 ? &output_ports_[sn.output_begin + eg.src_row] : nullptr;
        const NodeGeometryPort* target = eg.dst_row >= 0 ? &input_ports_[tn.input_begin + eg.dst_row] : nullptr;
        const double src_x = sn.is_breakpoint ? (sn.box.x + kBreakpointRadiusDip) : port_wire_x(sn, source, PortDirection::Output);
        const double src_y = sn.is_breakpoint ? (sn.box.y + kBreakpointRadiusDip) : port_world_y(sn, source);
        const double dst_x = tn.is_breakpoint ? (tn.box.x + kBreakpointRadiusDip) : port_wire_x(tn, target, PortDirection::Input);
        const double dst_y = tn.is_breakpoint ? (tn.box.y + kBreakpointRadiusDip) : port_world_y(tn, target);
        const EdgeCurveGeometry curve = compute_edge_curve(
            src_x, src_y, sn.is_breakpoint,
            dst_x, dst_y, tn.is_breakpoint
        );
        eg.sx = curve.sx;
        eg.sy = curve.sy;
        eg.c1x = curve.c1x;
        eg.c1y = curve.c1y;
        eg.c2x = curve.c2x;
        eg.c2y = curve.c2y;
        eg.tx = curve.tx;
        eg.ty = curve.ty;
        eg.center_x = curve.center_x;
        eg.center_y = curve.center_y;
        eg.is_straight = curve.is_straight;
        eg.control_offset = std::max(std::abs(curve.c1x - curve.sx), std::abs(curve.tx - curve.c2x));
        eg.min_x = curve.min_x;
        eg.max_x = curve.max_x;
        eg.min_y = curve.min_y;
        eg.max_y = curve.max_y;
    }
}

void GraphSceneGeometry::update_world_bounds() noexcept {
    if (nodes_.empty()) {
        bounds_min_x_ = bounds_min_y_ = bounds_max_x_ = bounds_max_y_ = 0.0;
        return;
    }
    const NodeWorldBox& b0 = nodes_[0].box;
    double min_x = b0.x;
    double min_y = b0.y;
    double max_x = b0.x + b0.width;
    double max_y = b0.y + b0.height;
    for (size_t i = 1; i < nodes_.size(); ++i) {
        const NodeWorldBox& b = nodes_[i].box;
        min_x = std::min(min_x, b.x);
        min_y = std::min(min_y, b.y);
        max_x = std::max(max_x, b.x + b.width);
        max_y = std::max(max_y, b.y + b.height);
    }
    bounds_min_x_ = min_x;
    bounds_min_y_ = min_y;
    bounds_max_x_ = max_x;
    bounds_max_y_ = max_y;
}

void GraphSceneGeometry::refresh_positions_only(const GraphStore& store) {
    for (size_t i = 0; i < nodes_.size(); ++i) {
        double wx = 0.0;
        double wy = 0.0;
        store.resolve_world_position(i, wx, wy, display_grid_);
        if (nodes_[i].is_breakpoint) {
            nodes_[i].box.x = wx - kBreakpointRadiusDip;
            nodes_[i].box.y = wy - kBreakpointRadiusDip;
        } else {
            nodes_[i].box.x = wx;
            nodes_[i].box.y = wy;
        }
    }
    update_edge_world_coords();
    update_world_bounds();
}

void GraphSceneGeometry::append_schema_input_rows(const NodeRecord& node, const NodeSchema& schema,
    const NodeCardState& state, const std::vector<int>& connected_ids, std::vector<uint8_t>& grouped_inputs,
    std::vector<NodeGeometryPort>& ports, std::vector<NodeOptionalInputButton>& buttons) {
    const auto connected = [&](int id) { return contains_port_id(connected_ids, id); };
    const auto add_port = [&](size_t index, bool wired) {
        const auto& input = schema.inputs[index];
        ports.push_back({input.id, static_cast<uint32_t>(index), input.has_handle, wired});
    };
    if (node.is_collapsed) {
        for (size_t index = 0; index < schema.inputs.size(); ++index) {
            if (connected(schema.inputs[index].id)) add_port(index, true);
        }
        return;
    }
    if (!schema.uses_recursive_input_layout()) {
        if (schema.precomputed_ready) {
            for (const auto& row : schema.cached_input_layout) {
                const bool wired = connected(row.input_id);
                if (wired || row.input_index >= state.input_sockets.size()
                    || !state.input_sockets[row.input_index].conditionally_inactive) {
                    ports.push_back({row.input_id, static_cast<uint32_t>(row.input_index), row.has_handle, wired});
                }
            }
        } else {
            for (size_t index = 0; index < schema.inputs.size(); ++index) {
                add_port(index, connected(schema.inputs[index].id));
            }
        }
        return;
    }

    grouped_inputs.assign(schema.inputs.size(), uint8_t{0});
    const auto mark_groups = [&](auto&& self, const GroupLayoutItem& item) -> void {
        if (item.is_group) {
            for (const auto& child : item.items) self(self, child);
        } else if (const auto index = schema.find_input_index(item.id)) {
            grouped_inputs[*index] = 1u;
        }
    };
    for (const auto& item : schema.group_layout) mark_groups(mark_groups, item);

    const auto has_input = [&](auto&& self, const GroupLayoutItem& item, bool include_saved) -> bool {
        if (item.is_group) {
            for (const auto& child : item.items) if (self(self, child, include_saved)) return true;
            return false;
        }
        if (connected(item.id)) return true;
        if (!include_saved) return false;
        const auto index = schema.find_input_index(item.id);
        if (!index) return false;
        const auto* saved = *index < schema.input_id_keys.size()
            ? node.input_data.find(schema.input_id_keys[*index]) : node.input_data.find(std::to_string(item.id));
        return saved && !saved->is_null();
    };
    const auto add_input = [&](size_t index) {
        if (grouped_inputs[index] == 2u) return;
        grouped_inputs[index] = 2u;
        add_port(index, connected(schema.inputs[index].id));
    };
    const size_t begin = ports.size();
    const auto append_group = [&](auto&& self, const GroupLayoutItem& item) -> void {
        if (!item.is_group) {
            if (const auto index = schema.find_input_index(item.id)) add_input(*index);
            return;
        }
        if (item.kind == "optional-list") {
            uint32_t revealed = 0;
            if (const auto node_reveal = optional_revealed_.find(node.id); node_reveal != optional_revealed_.end()) {
                const auto group_reveal = node_reveal->second.find(item.id);
                if (group_reveal != node_reveal->second.end()) revealed = group_reveal->second;
            }
            const auto length = static_cast<uint32_t>(item.items.size());
            revealed = std::min(revealed, length);
            for (uint32_t k = length; k > revealed; --k) {
                if (has_input(has_input, item.items[k - 1u], true)) {
                    revealed = k;
                    optional_revealed_[node.id][item.id] = revealed;
                    break;
                }
            }
            for (uint32_t k = 0; k < revealed; ++k) self(self, item.items[k]);
            if (revealed < length) {
                buttons.push_back({item.id, revealed, static_cast<uint32_t>(ports.size() - begin)});
            }
            return;
        }
        const bool active = item.kind != "conditional" || state.conditional_group_active(item.id);
        for (const auto& child : item.items) {
            // Stock keeps an entire direct child group mounted when any descendant is wired.
            if (active || has_input(has_input, child, false)) self(self, child);
        }
    };
    for (const auto& item : schema.group_layout) append_group(append_group, item);
    for (size_t i = 0; i < grouped_inputs.size(); ++i) if (grouped_inputs[i] == 0u) add_input(i);
}

bool GraphSceneGeometry::card_layout_changed(const GraphStore& store, const SchemaCatalog& catalog,
    std::span<const size_t> candidates) {
    if (candidates.empty()) return false;
    const auto& topology = store.topology_index();
    std::vector<int> connected;
    std::vector<uint8_t> grouped;
    std::vector<NodeGeometryPort> ports;
    std::vector<NodeOptionalInputButton> buttons;
    for (const size_t index : candidates) {
        const auto& entry = nodes_[index];
        if (entry.is_breakpoint) continue;
        const auto& node = store.nodes()[index];
        const auto* schema = catalog.find(node.schema_id);
        if (!schema) continue;
        const auto& state = card_states_.at(index);
        if (entry.is_collapsed) {
            const double width = node_width_for_header(node, schema, state.key_info, entry.card_border,
                css_scale_, node.id == synced_renaming_node_);
            if (width != entry.box.width) return true;
            continue;
        }

        collect_connected_inputs(store, topology, index, connected);
        ports.clear();
        buttons.clear();
        // Use the same ordering and optional reveal frontier as a full layout.
        append_schema_input_rows(node, *schema, state, connected, grouped, ports, buttons);

        const auto old_ports = std::span(input_ports_).subspan(entry.input_begin, entry.input_count);
        if (!std::ranges::equal(ports, old_ports, [](const auto& a, const auto& b) {
            return a.port_id == b.port_id && a.schema_port_index == b.schema_port_index
                && a.has_handle == b.has_handle && a.is_connected == b.is_connected;
        })) return true;
        const auto old_buttons = std::span(optional_inputs_).subspan(entry.optional_button_begin, entry.optional_button_count);
        if (!std::ranges::equal(buttons, old_buttons, [](const auto& a, const auto& b) {
            return a.group_id == b.group_id && a.revealed == b.revealed && a.before_input_row == b.before_input_row;
        })) return true;
    }
    return false;
}

void GraphSceneGeometry::rebuild_full(const GraphStore& store, const SchemaCatalog& catalog,
                                      const OutputActivity& activity) {
    const float css_card_border = snapped_css_border(kNodeBorderWidth, css_scale_);
    const float css_control_border = snapped_css_border(1.0f, css_scale_);
    const SeekVideos& seek_videos = activity.seek_videos ? *activity.seek_videos : empty_seek_videos();
    const SeekBarLabels& seek_labels = activity.seek_labels ? *activity.seek_labels : default_seek_bar_labels();
    synced_seek_videos_ptr_ = activity.seek_videos;
    synced_seek_layout_rev_ = activity.seek_layout_revision;
    synced_seek_labels_ptr_ = activity.seek_labels;
    synced_seek_labels_rev_ = activity.seek_labels_revision;
    has_seek_candidates_ = false;
    has_progress_rows_ = false;
    const auto& store_nodes = store.nodes();
    const auto& store_edges = store.edges();
    const GraphTopologyIndex& topo = store.topology_index();

    nodes_.clear();
    nodes_.reserve(store_nodes.size());
    input_ports_.clear();
    input_ports_.reserve(store_nodes.size() * 4u);
    output_ports_.clear();
    tagged_ports_.clear();
    image_preview_nodes_.clear();
    vsview_nodes_.clear();
    output_ports_.reserve(store_nodes.size() * 2u);
    edges_.clear();
    edges_.reserve(store_edges.size());
    optional_inputs_.clear();
    input_group_buttons_.clear();
    const auto disappeared = [&](const auto& item) {
        const auto* node = store.find_node(item.first);
        return !node || node->is_collapsed;
    };
    std::erase_if(optional_revealed_, disappeared);
    std::erase_if(linked_input_states_, disappeared);

    // Reusable per-node scratch buffers (zero per-node heap allocations in steady state).
    std::vector<int> connected_in_ids;
    std::vector<int> fallback_in_ids;
    std::vector<int> connected_out_ids;
    std::vector<uint8_t> grouped_inputs;
    std::vector<int> mounted_link_groups;

    bool has_last_schema = false;
    std::string_view last_schema_id;
    const NodeSchema* last_schema = nullptr;

    for (size_t i = 0; i < store_nodes.size(); ++i) {
        const NodeRecord& n = store_nodes[i];
        const bool vsview = n.schema_id == kClipPreviewSchemaId;
        if (vsview) vsview_nodes_.push_back(i);

        collect_connected_inputs(store, topo, i, connected_in_ids);
        connected_out_ids.clear();
        const uint32_t out_begin = topo.out_offset[i];
        const uint32_t out_end = topo.out_offset[i + 1u];
        for (uint32_t k = out_begin; k < out_end; ++k) {
            const int pid = store_edges[topo.out_edges[k]].source_output_id;
            if (!contains_port_id(connected_out_ids, pid)) {
                connected_out_ids.push_back(pid);
            }
        }

        const NodeSchema* schema = nullptr;
        if (has_last_schema && n.schema_id == last_schema_id) {
            schema = last_schema;
        } else {
            schema = catalog.find(n.schema_id);
            has_last_schema = true;
            last_schema_id = n.schema_id;
            last_schema = schema;
        }

        NodeGeometryEntry entry{};
        entry.box.node_index = i;
        store.resolve_world_position(i, entry.box.x, entry.box.y, display_grid_);
        entry.input_begin = static_cast<uint32_t>(input_ports_.size());
        entry.output_begin = static_cast<uint32_t>(output_ports_.size());
        entry.optional_button_begin = static_cast<uint32_t>(optional_inputs_.size());
        entry.input_group_button_begin = static_cast<uint32_t>(input_group_buttons_.size());

        if (is_breakpoint_node(n)) {
            entry.is_breakpoint = true;
            entry.box.x -= kBreakpointRadiusDip;
            entry.box.y -= kBreakpointRadiusDip;
            entry.box.width = kBreakpointRadiusDip * 2.0;
            entry.box.height = kBreakpointRadiusDip * 2.0;
            entry.box.header_h = 0.0;
            nodes_.push_back(entry);
            continue;
        }

        if (is_note_schema(n.schema_id)) {
            const NoteSize note_size = resolve_note_size(n);
            entry.box.header_h = kNoteHeaderHeight;
            entry.box.width = note_size.width + 2.0 * kNoteBorderDip;
            entry.box.height = kNoteHeaderHeight + note_size.body_height + 2.0 * kNoteBorderDip;
            entry.is_collapsed = false;
            nodes_.push_back(entry);
            continue;
        }
        entry.box.header_h = kNodeHeaderH;
        entry.has_progress_row = active_node_progress(activity.run, n.id) != nullptr;
        has_progress_rows_ |= entry.has_progress_row;
        entry.card_border = css_card_border;
        entry.control_border = css_control_border;
        const auto& card_state = card_states_.at(i);
        entry.box.width = node_width_for_header(n, schema, card_state.key_info, css_card_border,
            css_scale_, n.id == synced_renaming_node_);
        entry.is_collapsed = n.is_collapsed;
        entry.has_image_comparison = !entry.is_collapsed && schema && schema->schema_id == "chainner:image:view"
            && std::ranges::binary_search(image_comparison_nodes_, n.id);
        if (entry.has_image_comparison) entry.box.width = std::max(entry.box.width, 312.0);

        if (schema) {
            append_schema_input_rows(n, *schema, card_state, connected_in_ids,
                grouped_inputs, input_ports_, optional_inputs_);
        } else {
            // Offline fallback before backend /nodes catalog arrives: infer ports from edges + inputData.
            fallback_in_ids = connected_in_ids;
            if (n.input_data.is_object()) {
                for (const auto& [k, v] : n.input_data.as_object()) {
                    (void)v;
                    int pid = 0;
                    const auto res = std::from_chars(k.data(), k.data() + k.size(), pid);
                    if (res.ec == std::errc{} && res.ptr == k.data() + k.size()
                        && !contains_port_id(fallback_in_ids, pid)) {
                        fallback_in_ids.push_back(pid);
                    }
                }
            }
            std::sort(fallback_in_ids.begin(), fallback_in_ids.end());
            for (int pid : fallback_in_ids) {
                const bool conn = contains_port_id(connected_in_ids, pid);
                input_ports_.push_back(NodeGeometryPort{pid, ~0u, true, conn});
            }
        }

        entry.input_count = static_cast<uint32_t>(input_ports_.size()) - entry.input_begin;
        entry.optional_button_count = static_cast<uint32_t>(optional_inputs_.size()) - entry.optional_button_begin;
        entry.output_begin = static_cast<uint32_t>(output_ports_.size());
        if (schema) {
            for (size_t out_idx = 0; out_idx < schema->outputs.size(); ++out_idx) {
                const OutputSchema& out = schema->outputs[out_idx];
                const bool connected = contains_port_id(connected_out_ids, out.id);
                if (entry.is_collapsed && !connected) continue;
                output_ports_.push_back(NodeGeometryPort{
                    out.id, static_cast<uint32_t>(out_idx), out.has_handle, connected
                });
            }
        } else {
            std::sort(connected_out_ids.begin(), connected_out_ids.end());
            for (int pid : connected_out_ids) {
                output_ports_.push_back(NodeGeometryPort{pid, ~0u, true, true});
            }
        }
        entry.output_count = static_cast<uint32_t>(output_ports_.size()) - entry.output_begin;
        if (entry.is_collapsed) {
            const auto connected_rows = [](const auto& ports, uint32_t begin, uint32_t count) {
                return std::ranges::count_if(ports.begin() + begin, ports.begin() + begin + count,
                    &NodeGeometryPort::is_connected);
            };
            const float in_height = static_cast<float>(connected_rows(input_ports_, entry.input_begin, entry.input_count))
                * kCollapsedHandleSpacing;
            const float out_height = static_cast<float>(connected_rows(output_ports_, entry.output_begin, entry.output_count))
                * kCollapsedHandleSpacing;
            const float header_height = std::max({kNodeHeaderH, in_height, out_height});
            const float progress_height = entry.has_progress_row ? kNodeProgressRowHeight : 0.0f;
            const float height = header_height + progress_height + 2.0f * entry.card_border;
            entry.box.header_h = header_height;
            entry.box.height = height;
            auto layout_handles = [height](auto& ports, uint32_t begin, uint32_t count, float used_height) {
                float y = (height - used_height + kCollapsedHandleSpacing) * 0.5f;
                for (uint32_t k = 0; k < count; ++k) {
                    NodeGeometryPort& port = ports[begin + k];
                    if (port.is_connected) {
                        port.anchor_y = y;
                        y += kCollapsedHandleSpacing;
                    }
                }
            };
            layout_handles(input_ports_, entry.input_begin, entry.input_count, in_height);
            layout_handles(output_ports_, entry.output_begin, entry.output_count, out_height);
        } else {
            const NodeWidgetResizeDraft* resize = widget_resize_draft_ && widget_resize_draft_->node_id == n.id
                ? &*widget_resize_draft_ : nullptr;
            const auto node_width = resize ? std::optional<double>{resize->size.width} : n.node_width;
            auto authored_size_of = [&](NodeWidgetKind kind, const NodeGeometryPort& port) -> std::optional<NodeWidgetSize> {
                if (resize && resize->kind == kind && resize->port_id == port.port_id) return resize->size;
                const auto& heights = kind == NodeWidgetKind::MultilineInput ? n.input_height : n.output_height;
                return saved_node_widget_size(kind, port.has_handle, node_width, heights, port.port_id);
            };
            auto size_of = [&](NodeWidgetKind kind, const NodeGeometryPort& port) {
                return authored_size_of(kind, port).value_or(default_node_widget_size(kind, port.has_handle));
            };
            const auto is_multiline_text = [&](const InputSchema* input) {
                return input && input->kind == "text" && input->multiline && !is_note_schema(n.schema_id);
            };
            const auto text_size = [&](const NodeGeometryPort& port, const InputSchema* input) -> std::optional<NodeWidgetSize> {
                if (is_multiline_text(input)) {
                    return size_of(NodeWidgetKind::MultilineInput, port);
                }
                return std::nullopt;
            };
            const auto group_gutter = [&](const NodeGeometryPort& port) {
                if (schema && port.schema_port_index < schema->input_to_group_control.size()) {
                    const int32_t group = schema->input_to_group_control[port.schema_port_index];
                    if (group >= 0) {
                        return schema->input_group_controls[static_cast<size_t>(group)].kind == InputGroupControlKind::Seed
                            ? 46.0f : kLinkedInputGutter;
                    }
                }
                return 0.0f;
            };
            if (schema && (node_width || resize)) {
                for (uint32_t k = 0; k < entry.input_count; ++k) {
                    const auto& port = input_ports_[entry.input_begin + k];
                    const InputSchema* input = port.schema_port_index < schema->inputs.size()
                        ? &schema->inputs[port.schema_port_index] : nullptr;
                    if (is_multiline_text(input)) {
                        if (const auto size = authored_size_of(NodeWidgetKind::MultilineInput, port)) {
                            const double extra = (port.has_handle ? 24.0 : 16.0)
                                + 2.0 * static_cast<double>(css_card_border)
                                + (input->fused_output_id ? static_cast<double>(kNodeRowPadding) : 0.0)
                                + static_cast<double>(group_gutter(port));
                            entry.box.width = std::max(entry.box.width, size->width + extra);
                        }
                    }
                }
                bool large_preview_measured = false;
                for (uint32_t k = 0; k < entry.output_count; ++k) {
                    const auto& port = output_ports_[entry.output_begin + k];
                    if (schema->outputs[port.schema_port_index].kind != "large-image") continue;
                    if (large_preview_measured && !port.is_connected) continue;
                    if (std::any_of(schema->inputs.begin(), schema->inputs.end(),
                            [&port](const InputSchema& input) { return input.fused_output_id == port.port_id; })) {
                        continue;
                    }
                    if (const auto size = authored_size_of(NodeWidgetKind::LargeImageOutput, port)) {
                        const float inset = kNodeRowPadding + css_card_border;
                        entry.box.width = std::max(entry.box.width, size->width + 2.0 * inset);
                    }
                    large_preview_measured = true;
                }
            }
            if (schema && std::ranges::any_of(schema->grouped_input_rows,
                [](const auto& group) { return group.kind == GroupedInputRowKind::FromTo; })) {
                const double minimum = 2.0 * kConversionInset + kConversionSeparator + 2.0 * kConversionSelectWidth;
                entry.box.width = std::max(entry.box.width, minimum);
            }
            if (vsview) {
                const float inset = kNodeRowPadding + css_card_border;
                entry.box.width = std::max(entry.box.width, 480.0 + 2.0 * inset);
            }
            const auto* seek = schema ? find_video_seek_input(*schema) : nullptr;
            const bool seek_under_preview = seek && std::ranges::any_of(schema->outputs,
                [](const OutputSchema& output) { return output.kind == "large-image"; });
            const bool has_unfused_large_preview = schema && [&] {
                for (uint32_t k = 0; k < entry.output_count; ++k) {
                    const auto& port = output_ports_[entry.output_begin + k];
                    if (schema->outputs[port.schema_port_index].kind != "large-image") continue;
                    const bool fused = std::ranges::any_of(schema->inputs,
                        [&port](const InputSchema& input) { return input.fused_output_id == port.port_id; });
                    if (!fused || port.is_connected) return true;
                }
                return false;
            }();
            const bool seek_input_visible = seek && [&] {
                for (uint32_t k = 0; k < entry.input_count; ++k) {
                    if (input_ports_[entry.input_begin + k].port_id == seek->id) return true;
                }
                return false;
            }();
            const bool seek_candidate = schema && (seek || is_seek_viewer(*schema));
            const std::optional<FrameSeekTarget> seek_target = seek_candidate
                ? inspect_frame_seek(store, catalog, seek_videos, i)
                : std::nullopt;
            const bool viewer_seek = schema && !seek && is_seek_viewer(*schema) && seek_target.has_value();
            const bool mounts_compact_seek = seek_target.has_value()
                && ((seek_under_preview && has_unfused_large_preview)
                    || (seek && !seek_under_preview && seek_input_visible)
                    || (viewer_seek && has_unfused_large_preview));
            if (seek_candidate) has_seek_candidates_ = true;
            CompactSeekBarMetrics seek_metrics{};
            if (mounts_compact_seek) {
                seek_metrics = measure_compact_seek_bar(*seek_target, seek_labels, seek != nullptr, css_scale_);
                const double seek_chrome = 2.0 * static_cast<double>(kNodeRowPadding)
                    + 2.0 * static_cast<double>(css_card_border)
                    + ((seek && seek->has_handle) ? static_cast<double>(kNodeRowPadding) : 0.0)
                    + ((seek && seek->fused_output_id) ? static_cast<double>(kNodeRowPadding) : 0.0);
                entry.box.width = std::max(entry.box.width, seek_metrics.content_width + seek_chrome);
            }
            const float width = static_cast<float>(entry.box.width);
            const float slider_field_width = schema ? schema->slider_input_width : 0.0f;
            const float progress_height = entry.has_progress_row ? kNodeProgressRowHeight : 0.0f;
            float top = static_cast<float>(entry.box.header_h) + progress_height + entry.card_border;
            const auto is_range_input = [&](int id) {
                return seek_under_preview
                    && (id == *seek->seek_frames_input_id || id == *seek->seek_in_input_id || id == *seek->seek_out_input_id);
            };
            const auto mount_seek = [&] {
                const float left = kNodeRowPadding + css_card_border
                    + ((seek && seek->has_handle) ? kNodeRowPadding : 0.0f);
                const float right = width - kNodeRowPadding - css_card_border
                    - ((seek && seek->fused_output_id) ? kNodeRowPadding : 0.0f);
                entry.seek_rows = {left, top, right, top + kCompactSeekRowsHeight};
                entry.seek_with_range = seek != nullptr;
                entry.seek_range_start_width = seek_metrics.range_start_width;
                entry.seek_range_end_width = seek_metrics.range_end_width;
                entry.seek_number_width = seek_metrics.number_width;
                for (uint32_t k = 0; k < entry.input_count; ++k) {
                    auto& row = input_ports_[entry.input_begin + k];
                    if (seek && row.port_id == seek->id) {
                        row.row = {0.0f, top, width, entry.seek_rows.y1};
                        row.anchor_y = top + kSeekPadding + kSeekSliderHeight * 0.5f;
                    }
                }
                top = entry.seek_rows.y1;
                bool has_companions = false;
                for (uint32_t k = 0; k < entry.input_count; ++k) {
                    auto& row = input_ports_[entry.input_begin + k];
                    if (is_range_input(row.port_id)) {
                        if (!has_companions) top += kSeekRowGap;
                        has_companions = true;
                        layout_input_row(row, &schema->inputs[row.schema_port_index], width, top,
                            css_card_border, css_control_border, slider_field_width);
                    }
                }
                entry.seek_run = {left, top + kSeekRowGap, right, top + kSeekRowGap + kSeekStepButtonSize};
                entry.seek_has_status = seek_target && !seek_bar_status(
                    *seek_target, seek_labels, activity.preview_failures, n.id).text.empty();
                top = entry.seek_run.y1 + kSeekPadding;
                if (entry.seek_has_status) top += kSeekRowGap + kSeekCaptionHeight;
            };
            const bool auto_input = schema && schema->inputs.size() == 1u
                && schema->inputs[0].kind == "generic" && schema->inputs[0].optional && !schema->inputs[0].has_handle;
            if ((entry.input_count > 0u || entry.optional_button_count > 0u) && !auto_input) {
                top += kNodeBodyGap;
                uint32_t optional = 0;
                for (uint32_t k = 0; k <= entry.input_count; ++k) {
                    while (optional < entry.optional_button_count) {
                        auto& button = optional_inputs_[entry.optional_button_begin + optional];
                        if (button.before_input_row != k) break;
                        const float left = (width - (width - 2.0f * kNodeBorderWidth) * 0.66f) * 0.5f;
                        button.row = {0.0f, top, width, top + 24.0f};
                        button.button = {left, top + 4.0f, width - left, top + 28.0f};
                        top += 24.0f;
                        ++optional;
                    }
                    if (k == entry.input_count) break;
                    NodeGeometryPort& port = input_ports_[entry.input_begin + k];
                    const InputSchema* input = schema ? schema->find_input(port.port_id) : nullptr;
                    if (is_range_input(port.port_id)) continue;
                    if (seek && port.port_id == seek->id) {
                        if (!seek_under_preview) mount_seek();
                        continue;
                    }
                    if (schema && port.schema_port_index < schema->grouped_input_row_starts.size()) {
                        const int32_t row = schema->grouped_input_row_starts[port.schema_port_index];
                        if (row >= 0) {
                            const auto& group = schema->grouped_input_rows[static_cast<size_t>(row)];
                            const std::span<NodeGeometryPort> remaining(&port, entry.input_count - k);
                            if (layout_grouped_input_row(*schema, n, group, remaining, width, top,
                                    css_card_border, css_control_border)) {
                                k += static_cast<uint32_t>(group.members.size() - 1u);
                                continue;
                            }
                        }
                    }
                    const float gutter = group_gutter(port);
                    layout_input_row(port, input, width - gutter, top, css_card_border, css_control_border,
                        slider_field_width, text_size(port, input));
                    if (gutter > 0.0f) port.row.x1 = width;
                }
            }

            mounted_link_groups.clear();
            if (schema) for (size_t gi = 0; gi < schema->input_group_controls.size(); ++gi) {
                const auto& group = schema->input_group_controls[gi];
                preview::PaneRect row;
                for (uint32_t k = 0; k < entry.input_count; ++k) {
                    const auto& port = input_ports_[entry.input_begin + k];
                    if (port.schema_port_index >= schema->input_to_group_control.size()
                        || schema->input_to_group_control[port.schema_port_index] != static_cast<int32_t>(gi)
                        || !port.row.valid()) continue;
                    if (!row.valid()) row = port.row;
                    else row.y1 = port.row.y1;
                }
                if (!row.valid()) continue;
                bool connected = true;
                for (const auto index : group.input_indices) {
                    connected &= contains_port_id(connected_in_ids, schema->inputs[index].id);
                }
                const bool seed = group.kind == InputGroupControlKind::Seed;
                if (!seed) {
                    mounted_link_groups.push_back(group.group_id);
                    if (!linked_input_state(n.id, group.group_id)) {
                        linked_input_states_[n.id][group.group_id] = initial_linked_input_state(*schema, group, n.input_data);
                    }
                }
                const float y = seed ? row.y1 - 20.0f : row.center_y();
                const float right = width - 5.0f;
                const float w = seed ? 38.4f : 22.4f;
                const float h = seed ? 16.0f : 12.8f;
                input_group_buttons_.push_back(NodeInputGroupButton{static_cast<uint32_t>(gi), connected, row,
                    {right - w, y - h, right, y + h}});
            }
            if (auto saved = linked_input_states_.find(n.id); saved != linked_input_states_.end()) {
                std::erase_if(saved->second, [&](const auto& state) {
                    return !contains_port_id(mounted_link_groups, state.first);
                });
            }
            entry.input_group_button_count = static_cast<uint32_t>(input_group_buttons_.size())
                - entry.input_group_button_begin;

            bool output_stack_started = false;
            bool large_preview_started = false;
            size_t hidden_viewer_names_remaining = 0;
            if (schema) {
                const auto large_count = std::count_if(schema->outputs.begin(), schema->outputs.end(),
                    [](const OutputSchema& output) { return output.kind == "large-image"; });
                if (large_count > 1) hidden_viewer_names_remaining = static_cast<size_t>(large_count);
            }
            for (uint32_t k = 0; k < entry.output_count; ++k) {
                NodeGeometryPort& port = output_ports_[entry.output_begin + k];
                const OutputSchema* output = schema ? &schema->outputs[port.schema_port_index] : nullptr;
                const bool is_large_preview = output && output->kind == "large-image";
                if (is_large_preview && large_preview_started && !port.is_connected) continue;
                if (hidden_viewer_names_remaining > 0 && output && output->kind == "generic" && !port.has_handle) {
                    --hidden_viewer_names_remaining;
                    continue;
                }
                const NodeGeometryPort* fused_input = nullptr;
                if (schema) {
                    for (uint32_t j = 0; j < entry.input_count; ++j) {
                        const NodeGeometryPort& candidate = input_ports_[entry.input_begin + j];
                        const InputSchema& input = schema->inputs[candidate.schema_port_index];
                        if (input.fused_output_id == port.port_id && candidate.row.valid()) {
                            fused_input = &candidate;
                            break;
                        }
                    }
                }
                if (fused_input) {
                    port.row = fused_input->row;
                    port.anchor_y = fused_input->anchor_y;
                    continue;
                }
                if (schema && !port.is_connected && std::any_of(
                        schema->inputs.begin(), schema->inputs.end(),
                        [&port](const InputSchema& input) { return input.fused_output_id == port.port_id; }
                    )) {
                    continue;
                }
                if (!output_stack_started) {
                    top += kNodeBodyGap;
                    output_stack_started = true;
                }
                if (is_large_preview) {
                    const auto size = size_of(NodeWidgetKind::LargeImageOutput, port);
                    layout_large_image_output_row(port, width, top, css_card_border, size, entry.has_image_comparison);
                    if (!large_preview_started) image_preview_nodes_.push_back(entry.box.node_index);
                    large_preview_started = true;
                } else if (output && output->kind == "tagged") {
                    const bool loading = activity.loading(n.id);
                    const float body_width = width - 2.0f * (kNodeRowPadding + kNodeBorderWidth);
                    const float body_height = layout_model_tags(
                        loading ? nullptr : tagged_port_fact(store, n, port.port_id), body_width);
                    const float label_end = top + kNodeLabelHeight;
                    port.row = {0.0f, top, width, label_end + body_height + kTaggedFooterPadding};
                    port.label = {kNodeRowPadding, top, width - kNodeRowPadding, label_end};
                    port.anchor_y = label_end + body_height * 0.5f;
                    tagged_ports_.push_back({entry.box.node_index, entry.output_begin + k, loading});
                } else {
                    port.row = {0.0f, top, width, top + kNodeRowHeight};
                    port.label = {kNodeRowPadding, top, width - kNodeRowPadding, port.row.y1};
                    port.anchor_y = port.row.center_y();
                }
                top = port.row.y1;
                if (is_large_preview && !entry.seek_rows.valid() && (seek_under_preview || viewer_seek)) mount_seek();
            }
            if (vsview) {
                const float inset = kNodeRowPadding + css_card_border;
                top += kNodeBodyGap;
                const float height = (width - 2.0f * inset) * (9.0f / 16.0f);
                entry.vsview_pane = {inset, top, width - inset, top + height};
                top = entry.vsview_pane.y1 + 32.0f;
            }
            entry.box.height = top + kNodeFooterHeight + entry.card_border;
            if (!schema && n.has_height) entry.box.height = std::max(entry.box.height, std::min(n.height, 8192.0));
        }
        nodes_.push_back(entry);
    }

    for (size_t ei = 0; ei < store_edges.size(); ++ei) {
        const uint32_t src_idx = topo.edge_source_node[ei];
        const uint32_t dst_idx = topo.edge_target_node[ei];
        if (src_idx == GraphTopologyIndex::kInvalidNodeIndex
            || dst_idx == GraphTopologyIndex::kInvalidNodeIndex
            || src_idx >= nodes_.size()
            || dst_idx >= nodes_.size()) {
            continue;
        }

        const EdgeRecord& e = store_edges[ei];
        const NodeGeometryEntry& sn = nodes_[src_idx];
        const NodeGeometryEntry& tn = nodes_[dst_idx];

        int32_t src_row = -1;
        for (uint32_t k = 0; k < sn.output_count; ++k) {
            if (output_ports_[sn.output_begin + k].port_id == e.source_output_id) {
                src_row = static_cast<int32_t>(k);
                break;
            }
        }
        int32_t dst_row = -1;
        for (uint32_t k = 0; k < tn.input_count; ++k) {
            if (input_ports_[tn.input_begin + k].port_id == e.target_input_id) {
                dst_row = static_cast<int32_t>(k);
                break;
            }
        }

        EdgeGeometryEntry eg{};
        eg.edge_index = static_cast<uint32_t>(ei);
        eg.src_node_index = src_idx;
        eg.dst_node_index = dst_idx;
        eg.src_row = src_row;
        eg.dst_row = dst_row;
        edges_.push_back(eg);
    }

    std::ranges::sort(edges_, [&](const EdgeGeometryEntry& a, const EdgeGeometryEntry& b) {
        return store_edges[a.edge_index].id < store_edges[b.edge_index].id;
    });
    update_edge_world_coords();
    update_world_bounds();
}

std::vector<NodeWorldBox> compute_node_world_boxes(
    const GraphStore& store,
    const SchemaCatalog& catalog
) {
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    std::vector<NodeWorldBox> boxes;
    boxes.reserve(geom.nodes().size());
    for (const auto& entry : geom.nodes()) {
        boxes.push_back(entry.box);
    }
    return boxes;
}

std::vector<ToolbarButton> compute_toolbar_buttons(
    float viewport_w,
    float viewport_h,
    const GraphStore& store,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome
) {
    std::vector<ToolbarButton> btns;
    float x = 10.0f;
    const float y0 = 7.0f;
    const float y1 = kTopBarHeight - 7.0f;

    auto add = [&](ToolbarAction act, std::string label, float w, bool enabled, bool primary = false, bool danger = false) {
        btns.push_back({act, x, y0, x + w, y1, std::move(label), enabled, primary, danger});
        x += w + 6.0f;
    };

    if (!chrome.canvas_bounds) {
        const bool editable = store.envelope().can_edit_and_save();
        add(ToolbarAction::New, "New", 48.0f, true);
        add(ToolbarAction::Open, "Open", 54.0f, true);
        add(ToolbarAction::Example, "Example", 68.0f, true);
        add(ToolbarAction::Save, "Save", 50.0f, editable);
        add(ToolbarAction::SaveAs, "Save As", 64.0f, editable);

        x += 8.0f;
        const bool ready = (exec.lifecycle == BackendLifecycle::Ready);
        const bool running = (exec.exec_status == ExecutionStatus::Running);
        const bool paused = (exec.exec_status == ExecutionStatus::Paused);
        const bool killing = (exec.exec_status == ExecutionStatus::Killing);
        const bool active_full_run = ready && !exec.frame_preview && (running || paused);

        const bool can_run = (ready || exec.lifecycle == BackendLifecycle::Offline || exec.lifecycle == BackendLifecycle::Error)
            && (!running || exec.frame_preview) && !killing && !store.nodes().empty();
        add(ToolbarAction::Run, (paused && !exec.frame_preview) ? "Resume" : "Run", 58.0f, can_run, true, false);
        add(ToolbarAction::PauseResume, "Pause", 58.0f, active_full_run && running);
        add(ToolbarAction::Stop, "Stop", 50.0f, active_full_run, false, true);

        x += 8.0f;
        add(ToolbarAction::Fit, "Fit", 42.0f, !store.nodes().empty());
    }

    const bool show_err = exec.has_global_error() || chrome.has_local_error;
    const auto bounds = chrome.canvas_bounds.value_or(preview::PaneRect{0.0f, kTopBarHeight, viewport_w, viewport_h});
    const float scale = chrome.dpi_scale;
    if (show_err && bounds.width() > 200.0f * scale) {
        const float bx1 = bounds.x1 - 14.0f * scale;
        const float bx0 = bx1 - 68.0f * scale;
        btns.push_back({
            ToolbarAction::DismissError,
            bx0, bounds.y0 + 10.0f * scale, bx1, bounds.y0 + 34.0f * scale,
            "Dismiss", true, false, false
        });
    }

    return btns;
}

ToolbarAction hit_test_toolbar(
    const std::vector<ToolbarButton>& buttons,
    float mouse_x,
    float mouse_y
) noexcept {
    for (const auto& b : buttons) {
        if (!b.enabled) continue;
        if (mouse_x >= b.x0 && mouse_x <= b.x1 && mouse_y >= b.y0 && mouse_y <= b.y1) {
            return b.action;
        }
    }
    return ToolbarAction::None;
}

std::optional<size_t> hit_test_node(
    const GraphSceneGeometry& geometry,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
) noexcept {
    if (geometry.empty() || mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }
    const double z_d = std::max(viewport.zoom, 1e-6);
    const double bp_hit_r = std::max(kBreakpointHitRadiusDip, 10.0 / z_d);
    const double bp_pad = std::max(0.0, bp_hit_r - kBreakpointRadiusDip);
    const double wx = viewport.screen_to_world_x(mouse_x);
    const double wy = viewport.screen_to_world_y(mouse_y);
    if (wx < geometry.bounds_min_x() - bp_pad || wx > geometry.bounds_max_x() + bp_pad
        || wy < geometry.bounds_min_y() - bp_pad || wy > geometry.bounds_max_y() + bp_pad) {
        return std::nullopt;
    }

    const double bp_hit_r_sq = bp_hit_r * bp_hit_r;
    const auto& nodes = geometry.nodes();
    // Reverse order: topmost drawn node wins hit test.
    const auto& order = geometry.node_paint_order();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const NodeGeometryEntry& entry = nodes[*it];
        const NodeWorldBox& b = entry.box;
        if (entry.is_breakpoint) {
            const double cx = b.x + kBreakpointRadiusDip;
            const double cy = b.y + kBreakpointRadiusDip;
            const double dx = wx - cx;
            const double dy = wy - cy;
            if (dx * dx + dy * dy <= bp_hit_r_sq) {
                return b.node_index;
            }
            continue;
        }
        if (wx >= b.x && wx <= b.x + b.width && wy >= b.y && wy <= b.y + b.height) {
            return b.node_index;
        }
    }
    return std::nullopt;
}

namespace {

bool inside_node(const NodeWorldBox& box, double x, double y) noexcept {
    return x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height;
}

bool pointer_over_node_field(
    const GraphSceneGeometry& geometry, const NodeGeometryEntry& entry, double x, double y, PortHitUse use
) noexcept {
    const float local_x = static_cast<float>(x - entry.box.x);
    const float local_y = static_cast<float>(y - entry.box.y);
    auto contains = [&](const preview::PaneRect& field) {
        return field.valid() && field.contains(local_x, local_y);
    };
    for (uint32_t i = 0; i < entry.input_count; ++i) {
        const auto& port = geometry.input_ports()[entry.input_begin + i];
        if ((!port.is_connected || use == PortHitUse::Pointer) && contains(port.field)) return true;
    }
    for (uint32_t i = 0; i < entry.output_count; ++i) {
        if (contains(geometry.output_ports()[entry.output_begin + i].field)) return true;
    }
    for (uint32_t i = 0; i < entry.optional_button_count; ++i) {
        if (contains(geometry.optional_input_buttons()[entry.optional_button_begin + i].button)) return true;
    }
    for (uint32_t i = 0; i < entry.input_group_button_count; ++i) {
        if (contains(geometry.input_group_buttons()[entry.input_group_button_begin + i].button)) return true;
    }
    return contains(entry.seek_rows) || contains(entry.seek_run);
}

bool inside_socket_hit_area(double dx, double dy) noexcept {
    constexpr double corner = 12.0;
    dx = std::abs(dx);
    dy = std::abs(dy);
    if (dx > kHandleHitHalfWidth || dy > kHandleHitHalfHeight) return false;
    const double cx = std::max(dx - (kHandleHitHalfWidth - corner), 0.0);
    const double cy = std::max(dy - (kHandleHitHalfHeight - corner), 0.0);
    return cx * cx + cy * cy <= corner * corner;
}

} // namespace

std::optional<PortHitResult> hit_test_port(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    PortHitUse use
) {
    if (geometry.empty() || viewport.zoom <= 0.0
        || mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }

    const double wx = viewport.screen_to_world_x(mouse_x);
    const double wy = viewport.screen_to_world_y(mouse_y);
    if (wx < geometry.bounds_min_x() - kHandleHitHalfWidth || wx > geometry.bounds_max_x() + kHandleHitHalfWidth
        || wy < geometry.bounds_min_y() - kHandleHitHalfHeight || wy > geometry.bounds_max_y() + kHandleHitHalfHeight) {
        return std::nullopt;
    }

    const auto& nodes = geometry.nodes();
    struct Candidate {
        size_t node;
        int port;
        PortDirection direction;
        double x;
        double y;
    };
    std::optional<Candidate> direct;
    // Walk the reverse draw order. An exposed handle on a higher card takes
    // precedence over a lower card, even when the lower center is closer.
    const auto& order = geometry.node_paint_order();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const NodeGeometryEntry& entry = nodes[*it];
        if (entry.is_breakpoint) {
            const double dx = wx - (entry.box.x + kBreakpointRadiusDip);
            const double dy = wy - (entry.box.y + kBreakpointRadiusDip);
            if (dx * dx + dy * dy <= kBreakpointHitRadiusDip * kBreakpointHitRadiusDip) break;
            continue;
        }
        const NodeWorldBox& b = entry.box;
        if (b.node_index >= store.nodes().size() || wx < b.x - kHandleHitHalfWidth
            || wx > b.x + b.width + kHandleHitHalfWidth || wy < b.y - kHandleHitHalfHeight
            || wy > b.y + b.height + kHandleHitHalfHeight) {
            continue;
        }

        const bool inside = inside_node(b, wx, wy);
        const bool near_side = wx <= b.x + kHandleInset + kHandleHitHalfWidth
            || wx >= b.x + b.width - kHandleInset - kHandleHitHalfWidth;
        if (inside && !entry.is_collapsed && (near_side || direct)
            && pointer_over_node_field(geometry, entry, wx, wy, use)) return std::nullopt;
        auto consider_ports = [&](const auto& ports, uint32_t begin, uint32_t count, PortDirection direction) {
            const double x = port_world_x(b, direction);
            const double dx = wx - x;
            if (std::abs(dx) > kHandleHitHalfWidth) return;
            for (uint32_t k = count; k > 0; --k) {
                const NodeGeometryPort& port = ports[begin + k - 1u];
                if (!is_port_exposed(entry, port)) continue;
                const double y = port_world_y(entry, &port);
                const double dy = wy - y;
                if (std::abs(dy) > kHandleHitHalfHeight) continue;
                if (inside_socket_hit_area(dx, dy)) {
                    direct = Candidate{b.node_index, port.port_id, direction, x, y};
                    return;
                }
            }
        };
        if (!entry.is_collapsed && !direct && near_side) {
            consider_ports(geometry.output_ports(), entry.output_begin, entry.output_count, PortDirection::Output);
            if (!direct) consider_ports(geometry.input_ports(), entry.input_begin, entry.input_count, PortDirection::Input);
        }
        if (inside) break;
    }

    if (!direct) return std::nullopt;
    return PortHitResult{
        direct->node, store.nodes()[direct->node].id, direct->port, direct->direction,
        direct->x, direct->y
    };
}

std::optional<PortHitResult> find_nearby_connection_port(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    const PortRef& anchor,
    const ConnectionCandidatePorts* compatible_ports
) {
    if (geometry.empty() || viewport.zoom <= 0.0
        || mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }

    constexpr double radius = 15.0;
    const double wx = viewport.screen_to_world_x(mouse_x);
    const double wy = viewport.screen_to_world_y(mouse_y);
    if (wx < geometry.bounds_min_x() - radius || wx > geometry.bounds_max_x() + radius
        || wy < geometry.bounds_min_y() - radius || wy > geometry.bounds_max_y() + radius) {
        return std::nullopt;
    }
    const auto anchor_index = store.find_node_index(anchor.node_id);
    if (!anchor_index) return std::nullopt;

    struct Candidate {
        size_t node_index;
        int port_id;
        PortDirection direction;
        double x;
        double y;
        double distance_squared;
        int tie_priority;
    };
    std::optional<Candidate> closest;
    for (const auto& entry : geometry.nodes()) {
        const auto& box = entry.box;
        if (entry.is_breakpoint || box.node_index >= store.nodes().size()
            || wx < box.x - radius || wx > box.x + box.width + radius
            || wy < box.y - radius || wy > box.y + box.height + radius) continue;

        auto consider_ports = [&](const auto& ports, uint32_t begin, uint32_t count, PortDirection direction) {
            const double x = port_world_x(box, direction);
            const double dx = wx - x;
            if (std::abs(dx) > radius) return;
            for (uint32_t i = 0; i < count; ++i) {
                const auto& port = ports[begin + i];
                if (!is_port_exposed(entry, port)) continue;
                if (box.node_index == *anchor_index && direction == anchor.direction
                    && port.port_id == anchor.port_id) continue;
                const double y = port_world_y(entry, &port);
                const double dy = wy - y;
                const double distance_squared = dx * dx + dy * dy;
                if (distance_squared > radius * radius
                    || (closest && distance_squared > closest->distance_squared)) continue;

                // React Flow breaks equal distances by first input, then first valid output.
                int tie_priority = 0;
                if (direction == PortDirection::Input) {
                    tie_priority = 2;
                } else if (anchor.direction == PortDirection::Input && compatible_ports
                    && std::ranges::binary_search(*compatible_ports, std::pair{box.node_index, port.port_id})) {
                    tie_priority = 1;
                }
                if (closest && distance_squared == closest->distance_squared
                    && tie_priority <= closest->tie_priority) continue;
                closest = Candidate{box.node_index, port.port_id, direction, x, y, distance_squared, tie_priority};
            }
        };
        consider_ports(geometry.output_ports(), entry.output_begin, entry.output_count, PortDirection::Output);
        consider_ports(geometry.input_ports(), entry.input_begin, entry.input_count, PortDirection::Input);
    }

    if (!closest) return std::nullopt;
    return PortHitResult{
        closest->node_index, store.nodes()[closest->node_index].id, closest->port_id, closest->direction,
        closest->x, closest->y
    };
}

std::optional<EdgeHitResult> hit_test_edge(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    float edge_hit_radius_dip
) {
    auto hit = hit_test_canvas(geometry, store, viewport, mouse_x, mouse_y, viewport_h, {}, edge_hit_radius_dip);
    if (hit.kind == CanvasHitResult::Kind::Edge) return std::move(hit.edge);
    return std::nullopt;
}

std::optional<size_t> hit_test_visible_node(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    const UiChromeState& chrome
) {
    const auto node = hit_test_node(geometry, viewport, mouse_x, mouse_y, viewport_h);
    if (node && !store.nodes()[*node].selected
        && hit_test_front_edge(geometry, store, viewport, mouse_x, mouse_y, viewport_h,
            chrome.selected_edge_ids(), kEdgeHitRadiusDip, true, shows_edge_unlink_button(store, chrome))) return std::nullopt;
    return node;
}

std::optional<EdgeHitResult> hit_test_edge_unlink_button(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const UiChromeState& chrome,
    float mouse_x,
    float mouse_y,
    float viewport_h
) {
    if (!shows_edge_unlink_button(store, chrome)) return std::nullopt;
    auto hit = hit_test_canvas(geometry, store, viewport, chrome, mouse_x, mouse_y, viewport_h);
    if (hit.kind != CanvasHitResult::Kind::Edge || !hit.edge.unlink_button) return std::nullopt;
    return std::move(hit.edge);
}

static CanvasHitResult hit_test_canvas_impl(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges,
    float edge_hit_radius_dip,
    bool include_unlink_buttons
) {
    CanvasHitResult res;
    if (mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return res;
    }
    auto port = hit_test_port(geometry, store, viewport, mouse_x, mouse_y, viewport_h);
    const auto node = port ? std::optional{port->node_index}
        : hit_test_node(geometry, viewport, mouse_x, mouse_y, viewport_h);
    if (!node || !store.nodes()[*node].selected) {
        if (auto edge = hit_test_front_edge(geometry, store, viewport, mouse_x, mouse_y, viewport_h,
                selected_edges, edge_hit_radius_dip, node.has_value(), include_unlink_buttons)) {
            res.kind = CanvasHitResult::Kind::Edge;
            res.edge = std::move(*edge);
            return res;
        }
    }
    if (port) {
        res.kind = CanvasHitResult::Kind::Port;
        res.port = std::move(*port);
    } else if (node) {
        res.kind = CanvasHitResult::Kind::Node;
        res.node_index = *node;
    }
    return res;
}

CanvasHitResult hit_test_canvas(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges,
    float edge_hit_radius_dip
) {
    return hit_test_canvas_impl(geometry, store, viewport, mouse_x, mouse_y, viewport_h,
        selected_edges, edge_hit_radius_dip, false);
}

CanvasHitResult hit_test_canvas(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const UiChromeState& chrome,
    float mouse_x,
    float mouse_y,
    float viewport_h
) {
    return hit_test_canvas_impl(geometry, store, viewport, mouse_x, mouse_y, viewport_h,
        chrome.selected_edge_ids(), kEdgeHitRadiusDip, shows_edge_unlink_button(store, chrome));
}

CanvasHitResult hit_test_canvas(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    std::span<const std::string> selected_edges,
    float edge_hit_radius_dip
) {
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return hit_test_canvas(
        geom, store, viewport, mouse_x, mouse_y, viewport_h, selected_edges, edge_hit_radius_dip
    );
}

std::optional<std::pair<float, float>> resolve_port_screen_position(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const PortRef& port
) noexcept {
    const auto nidx = store.find_node_index(port.node_id);
    if (!nidx.has_value() || *nidx >= geometry.nodes().size()) return std::nullopt;

    const NodeGeometryEntry& entry = geometry.nodes()[*nidx];
    const bool input = port.direction == PortDirection::Input;
    const auto& ports = input ? geometry.input_ports() : geometry.output_ports();
    const uint32_t begin = input ? entry.input_begin : entry.output_begin;
    const uint32_t count = input ? entry.input_count : entry.output_count;
    for (uint32_t k = 0; k < count; ++k) {
        const NodeGeometryPort& candidate = ports[begin + k];
        if (candidate.port_id == port.port_id && is_port_exposed(entry, candidate)) {
            return std::pair<float, float>{
                static_cast<float>(viewport.world_to_screen_x(port_world_x(entry.box, port.direction))),
                static_cast<float>(viewport.world_to_screen_y(port_world_y(entry, &candidate))),
            };
        }
    }
    return std::nullopt;
}

void layout_large_image_output_row(NodeGeometryPort& port, float width, float top, float card_border,
    NodeWidgetSize size, bool has_image_comparison) noexcept {
    const float label_end = top + kNodeLabelHeight;
    const float inset = kNodeRowPadding + card_border;
    const float preview_width = std::min(width - 2.0f * inset, static_cast<float>(size.width));
    const float preview_left = (width - preview_width) * 0.5f;
    const float preview_top = label_end
        + (has_image_comparison ? kInlineCompareRowHeight + kInlineCompareBottomMargin : 0.0f);
    port.field = {preview_left, preview_top, preview_left + preview_width,
        preview_top + static_cast<float>(size.height)};
    port.row = {0.0f, top, width, port.field.y1 + 4.0f};
    port.label = {inset, top, width - inset, label_end};
    port.anchor_y = port.field.center_y();
}

NodeGeometryPort layout_node_slider_row(const InputSchema& input, float width, float number_width, float css_scale) {
    NodeGeometryPort port{};
    port.port_id = input.id;
    port.has_handle = input.has_handle;
    float top = 0.0f;
    layout_input_row(port, &input, width, top, snapped_css_border(kNodeBorderWidth, css_scale),
        snapped_css_border(1.0f, css_scale), number_width);
    return port;
}

preview::PaneRect slider_thumb_bounds(const preview::PaneRect& track, double fraction, float zoom,
    bool pointer_drag) noexcept {
    if (!track.valid() || !std::isfinite(fraction)) return {};
    const float scale = pointer_drag ? 1.15f : 1.0f;
    const float half_width = 4.0f * zoom * scale;
    const float half_height = 0.5f * track.height() * scale;
    const float center_x = std::lerp(track.x0, track.x1, static_cast<float>(std::clamp(fraction, 0.0, 1.0)));
    const float center_y = track.center_y();
    return {center_x - half_width, center_y - half_height, center_x + half_width, center_y + half_height};
}

NodeInputCaption node_input_caption(const NodeSchema& schema, const NodeRecord& node, const NodeGeometryPort& port,
    const NodeInputScreenLayout& layout) {
    const auto& input = schema.inputs.at(port.schema_port_index);
    if (port.field_presentation == InputFieldPresentation::Regular && layout.field.valid() && is_inline_checkbox(input))
        return {input.label, has_inline_schema_hint(input)};
    if (!layout.label.valid()) return {};
    if (port.field_presentation == InputFieldPresentation::ConversionPair) return {"→", false};
    if (port.field_presentation == InputFieldPresentation::GroupedIcons) {
        const auto group = schema.grouped_input_row_starts.at(port.schema_port_index);
        return {schema.grouped_input_rows.at(group).label, false};
    }
    if (input.kind == "slider" && layout.field.valid()) return {input.label, false};
    const bool generic = input.kind == "generic";
    const bool stacked = layout.field.valid() && layout.label.y1 <= layout.field.y0;
    return {generic ? generic_input_label(schema, node, input) : std::string_view(input.label),
        (generic || stacked) ? input.hint : has_inline_schema_hint(input)};
}

NodeInputScreenLayout project_node_input_layout(
    const NodeGeometryEntry& node,
    const NodeGeometryPort& port,
    const Viewport& screen_viewport
) noexcept {
    return {
        project_port_rect(node.box, port.row, screen_viewport),
        project_port_rect(node.box, port.label, screen_viewport),
        project_port_rect(node.box, port.field, screen_viewport),
        port.icon_set_border * static_cast<float>(screen_viewport.zoom),
        port.icon_set_left_border,
        port.slider_unit_width * static_cast<float>(screen_viewport.zoom),
        node.control_border * static_cast<float>(screen_viewport.zoom),
        port.icon_set_corners,
    };
}

preview::PaneRect project_generic_input_caption(
    const FontAtlas& font, preview::PaneRect bounds, const InputSchema& input, const NodeCardState::Input& facts,
    std::string_view label, std::string_view optional_text, float zoom, bool editing
) {
    if (!bounds.valid() || input.kind != "generic") return {};
    std::array<TypeTagView, 3> tags{};
    const size_t count = collect_input_tags(tags, input, &facts, optional_text, false);
    return layout_input_label(font, bounds, label, std::span(tags).first(count), input.hint, false, zoom, editing).text;
}

preview::PaneRect project_output_eye(const NodeGeometryEntry& node, const NodeGeometryPort& port,
                                    const Viewport& viewport) noexcept {
    if (node.is_collapsed || !port.row.valid() || port.field.valid()) return {};
    const auto row = project_port_rect(node.box, port.row, viewport);
    const float size = kOutputEyeSize * static_cast<float>(viewport.zoom);
    const float left = row.x0 + (kNodeBorderWidth + kNodeRowPadding) * static_cast<float>(viewport.zoom);
    const float top = row.center_y() - size * 0.5f;
    return {left, top, left + size, top + size};
}

std::vector<OutputTagHit> project_documentation_tag_hints(const NodeGeometryEntry& entry, const NodeGeometryPort& port,
    const OutputSchema& output, const NodeCardState::Output& data, const Viewport& viewport, const FontAtlas& font) {
    std::vector<OutputTagHit> hits;
    if (std::ranges::none_of(data.tags, [](const auto& tag) { return !tag.tooltip().empty(); })) return hits;
    const bool generic = output.kind == "generic";
    const auto bounds = project_port_rect(entry.box, generic ? port.row : port.label, viewport);
    const auto collect = [&](size_t index, const NodeCardState::Output::Tag& tag, const preview::PaneRect& chip) {
        if (chip.valid() && !tag.tooltip().empty()) hits.push_back({port.port_id, index, chip, tag.tooltip()});
        return false;
    };
    const float z = static_cast<float>(viewport.zoom);
    if (generic) project_generic_output_tags(font, bounds, {}, output.label, data, entry.card_border, z, collect);
    else if (output.kind == "tagged" || output.kind == "large-image")
        project_output_heading_tags(font, bounds, output.label, data, z, collect);
    return hits;
}

std::optional<OutputTagHit> hit_test_output_tag(const GraphSceneGeometry& geometry, const NodeSchema& schema,
    size_t node_index, const Viewport& viewport, const FontAtlas& font, float x, float y) {
    const auto& entry = geometry.nodes()[node_index];
    const auto& outputs = geometry.card_state(node_index).output_sockets;
    for (uint32_t i = 0; i < entry.output_count; ++i) {
        const auto& port = geometry.output_ports()[entry.output_begin + i];
        if (!port.label.valid() || port.schema_port_index >= outputs.size()
            || port.schema_port_index >= schema.outputs.size()) continue;
        const auto& output = schema.outputs[port.schema_port_index];
        const bool generic = output.kind == "generic";
        if (!generic && output.kind != "large-image" && output.kind != "tagged") continue;
        const auto bounds = project_port_rect(entry.box, generic ? port.row : port.label, viewport);
        if (!bounds.valid() || !bounds.contains(x, y)) continue;
        const auto& data = outputs[port.schema_port_index];
        if (std::ranges::none_of(data.tags, [](const auto& tag) { return !tag.tooltip().empty(); })) return std::nullopt;
        const float zoom = static_cast<float>(viewport.zoom);
        std::optional<OutputTagHit> hit;
        const auto visit = [&](size_t index, const NodeCardState::Output::Tag& tag, const preview::PaneRect& chip) {
            if (!chip.valid() || !chip.contains(x, y)) return false;
            if (!tag.tooltip().empty()) hit = OutputTagHit{port.port_id, index, chip, tag.tooltip()};
            return true;
        };
        if (generic) {
            const auto eye = data.image_eye ? project_output_eye(entry, port, viewport) : preview::PaneRect{};
            project_generic_output_tags(font, bounds, eye, output.label, data, entry.card_border, zoom, visit);
        } else {
            project_output_heading_tags(font, bounds, output.label, data, zoom, visit);
        }
        return hit;
    }
    return std::nullopt;
}

InlineSliderDisplay resolve_inline_slider_display(const UiChromeState& chrome, uint64_t document_id,
    std::string_view node_id, const InputSchema& input, const JsonValue* effective, bool editable) {
    InlineSliderDisplay display{effective ? effective->as_number() : input.default_value.as_number(), {}};
    if (!editable) return display;

    if (const auto* invalid = chrome.find_number_draft({document_id, node_id, input.id});
        invalid && invalid->matches_effective(effective)) display.invalid_number = invalid->text;
    if (const auto& draft = chrome.inline_slider_draft; draft && draft->matches(document_id, node_id, input.id)) {
        display.value = draft->value;
        display.has_draft = true;
        display.pointer_drag = draft->pointer_drag;
    } else if (!display.invalid_number.empty()) {
        display.value = ecmascript_string_to_number(display.invalid_number);
        display.has_draft = true;
    }
    return display;
}

void append_inline_slider_focus(FrameScene& scene, const InputSchema& input, double display_value,
    const preview::PaneRect& track, float zoom) {
    // Stock's label-style thumb and its focus shadow are fully transparent.
    if (input.slider_note.empty() || input.has_gradient) return;
    if (const auto fraction = slider_fraction_for_value(input, display_value)) {
        append_chakra_focus_shadow(scene, slider_thumb_bounds(track, *fraction, zoom, false), zoom, 2.0f);
    }
}

bool slider_thumb_may_hit(const preview::PaneRect& track, float zoom, float x, float y) noexcept {
    if (!track.valid()) return false;
    const auto left = slider_thumb_bounds(track, 0.0, zoom, true);
    const auto right = slider_thumb_bounds(track, 1.0, zoom, true);
    return preview::PaneRect{left.x0, left.y0, right.x1, right.y1}.contains(x, y);
}

bool hit_slider_thumb(const preview::PaneRect& track, double fraction, float zoom, bool pointer_drag,
    float x, float y) noexcept {
    const auto thumb = slider_thumb_bounds(track, fraction, zoom, pointer_drag);
    if (!thumb.valid() || !thumb.contains(x, y)) return false;
    // The stock SliderThumb has Chakra's sm radius, and grows by 1.15 while dragging.
    const float radius = std::min((pointer_drag ? 2.3f : 2.0f) * zoom,
        std::min(thumb.width(), thumb.height()) * 0.5f);
    const float dx = std::max(0.0f, radius - std::min(x - thumb.x0, thumb.x1 - x));
    const float dy = std::max(0.0f, radius - std::min(y - thumb.y0, thumb.y1 - y));
    return dx * dx + dy * dy <= radius * radius;
}

FrameSeekControl FrameSeekControlLayout::hit(float x, float y, bool read) const noexcept {
    if (!slider.valid()) return FrameSeekControl::None;
    if (slider.contains(x, y)) return FrameSeekControl::Slider;
    constexpr std::array order{FrameSeekControl::First, FrameSeekControl::BackSecond, FrameSeekControl::Prev,
        FrameSeekControl::Next, FrameSeekControl::ForwardSecond, FrameSeekControl::Last};
    for (size_t i = 0; i < steps.size(); ++i) if (steps[i].contains(x, y)) return order[i];
    if (number.contains(x, y)) return FrameSeekControl::Number;
    if (range_start.valid() && range_start.contains(x, y)) return FrameSeekControl::SetStart;
    if (range_end.valid() && range_end.contains(x, y)) return FrameSeekControl::SetEnd;
    if (run.valid() && run.contains(x, y)) return read ? FrameSeekControl::Read : FrameSeekControl::Run;
    return FrameSeekControl::None;
}

FrameSeekControlLayout project_frame_seek_controls(const NodeGeometryEntry& node, const Viewport& viewport) noexcept {
    FrameSeekControlLayout result{};
    if (!node.seek_rows.valid() || node.is_collapsed) return result;
    const auto project = [&](const preview::PaneRect& local) { return project_port_rect(node.box, local, viewport); };
    ControlStack rows(node.seek_rows, StackAxis::Column, kSeekRowGap, kSeekPadding);
    result.slider = project(rows.append(kSeekSliderHeight));
    rows.add_space(kCompactSeekSliderLineBoxTail);
    ControlStack transport(rows.append(kSeekStepButtonSize), StackAxis::Row, kSeekTransportGap);
    for (auto& step : result.steps) step = project(transport.append(kSeekStepButtonSize));
    if (node.seek_with_range) {
        const float range_width = node.seek_range_start_width + node.seek_range_end_width;
        transport.append(std::max(0.0f, transport.remaining() - range_width - 2.0f * kSeekTransportGap));
        result.range_start = project(transport.append(node.seek_range_start_width));
        result.range_end = project(transport.append(node.seek_range_end_width));
    }
    ControlStack frame(rows.append(kSeekStepButtonSize), StackAxis::Row, chakra_space(2));
    result.number = project(frame.append(node.seek_number_width));
    result.timecode = project(frame.append(frame.remaining(), kSeekCaptionHeight));
    result.run = project(node.seek_run);
    if (node.seek_has_status) {
        const float status_top = node.seek_run.y1 + kSeekRowGap;
        result.status = project({node.seek_run.x0, status_top, node.seek_run.x1, status_top + kSeekCaptionHeight});
    }
    return result;
}

const MaximizedSeekCompanion* MaximizedFrameSeekLayout::find_companion(int input_id) const noexcept {
    const auto found = std::ranges::find(companions, input_id, &MaximizedSeekCompanion::input_id);
    return found != companions.end() && found->layout.row.valid() ? &*found : nullptr;
}

MaximizedFrameSeekLayout layout_maximized_frame_seek_controls(
    const preview::PaneRect& bounds, float scale, const GraphStore& store, size_t index,
    const NodeSchema& schema, const NodeCardState& state, const FrameSeekTarget& target, const UiChromeState& chrome
) {
    if (scale <= 0 || !bounds.valid()) return {};
    constexpr float gap = chakra_space(1), wrap_gap = chakra_space(2);
    constexpr float outer_x = chakra_space(4), container_x = kNodeRowPadding, padding_y = chakra_space(2);
    constexpr float companion_width = 13.0f * kChakraRem;
    const float control_border = snapped_css_border(1.0f, scale);
    const float width = bounds.width() / scale - 2.0f * (outer_x + container_x);
    if (width < 260.0f) return {};
    MaximizedFrameSeekLayout result{};
    const bool source = target.part == BackendRunPartKind::Downstream;
    const auto& node = store.nodes()[index];
    const auto& labels = chrome.seek_labels();
    const auto metrics = measure_compact_seek_bar(target, labels, source, scale);
    const auto status = seek_bar_status(target, labels, &chrome.preview_failures(), node.id);

    std::array<NodeGeometryPort, 3> rows{};
    size_t row_count = 0;
    float companions_height = 0.0f;
    if (source) {
        const auto& seek = *target.sources.front().input;
        const auto& adjacency = store.topology_index();
        const auto incoming = std::span(adjacency.in_edges).subspan(adjacency.in_offset[index],
            adjacency.in_offset[index + 1] - adjacency.in_offset[index]);
        for (const auto id : {seek.seek_frames_input_id, seek.seek_in_input_id, seek.seek_out_input_id}) {
            const auto schema_index = id ? schema.find_input_index(*id) : std::nullopt;
            if (!schema_index) continue;
            const auto& input = schema.inputs[*schema_index];
            if (input.kind != "dropdown" && input.kind != "number") continue;
            const bool connected = std::ranges::any_of(incoming, [&](uint32_t edge) {
                return store.edges()[edge].target_input_id == *id;
            });
            const bool inactive = *schema_index < state.input_sockets.size()
                && state.input_sockets[*schema_index].conditionally_inactive;
            if (inactive && !connected) continue;
            NodeGeometryPort port{*id, static_cast<uint32_t>(*schema_index), input.has_handle, connected};
            float height = 0.0f;
            layout_input_row(port, &input, companion_width, height, 0.0f, control_border, schema.slider_input_width,
                std::nullopt, /*standalone=*/true);
            rows[row_count] = port;
            result.companions[row_count++] = {*id, connected, inactive, {}};
            companions_height = std::max(companions_height, height);
        }
    }

    using Rect = preview::PaneRect;
    constexpr float button_height = kSeekStepButtonSize;
    const std::array right_widths{companion_width * static_cast<float>(row_count), metrics.range_start_width,
        metrics.range_end_width, metrics.run_width};
    float right_preferred = 0.0f;
    for (const float item : right_widths) if (item > 0.0f) right_preferred += item + gap;
    right_preferred -= gap;
    const float right_width = std::min(right_preferred, width);
    const auto timecode = seek_timecode_label(target, displayed_seek_frame(target, chrome, node.id));
    const float timecode_width = seek_timecode_width(timecode, scale);
    const float transport_width = 6.0f * (button_height + gap) + metrics.number_width
        + (timecode_width > 0.0f ? gap + timecode_width : 0.0f);
    static const FontAtlas fallback_metrics{};
    const float status_width = std::min(width, measure_node_header_text_width(status.text, kSeekCaptionSize,
        fallback_metrics, TextWeight::Regular));
    const bool wrap = transport_width + 2.0f * gap + status_width + right_preferred > width;
    const bool wrap_status = status_width > 0.0f && transport_width + 2.0f * gap + status_width > width;
    const float right_left = wrap ? 0.0f : width - right_width;
    const float right_top = wrap
        ? button_height + wrap_gap + (wrap_status ? kSeekCaptionHeight + wrap_gap : 0.0f) : 0.0f;

    // The companions form a single flex item. The sibling buttons can wrap
    // within that group when it has already moved below the transport row.
    std::array<Rect, 4> boxes{};
    size_t line_start = 0;
    float x = 0.0f, y = right_top, line_height = 0.0f;
    const auto align_line = [&](size_t stop) {
        for (size_t i = line_start; i < stop; ++i) {
            auto& item = boxes[i];
            const float offset = (line_height - item.height()) * 0.5f;
            item.y0 += offset; item.y1 += offset;
        }
    };
    for (size_t i = 0; i < boxes.size(); ++i) {
        const float item_width = right_widths[i];
        if (item_width <= 0.0f) continue;
        if (x > 0.0f && x + item_width > right_width) {
            align_line(i);
            y += line_height + wrap_gap;
            line_start = i;
            x = line_height = 0.0f;
        }
        const float item_height = i == 0 ? companions_height : button_height;
        boxes[i] = {right_left + x, y, right_left + x + item_width, y + item_height};
        x += item_width + gap;
        line_height = std::max(line_height, item_height);
    }
    align_line(boxes.size());
    const float controls_height = std::max(button_height, y + line_height);
    const float height = (2.0f * padding_y + kSeekSliderHeight + gap + controls_height) * scale;
    if (bounds.height() < height + 40.0f * scale) return {};
    const float top = bounds.y1 - height;
    const float left = bounds.x0 + (outer_x + container_x) * scale;
    const float slider_top = top + padding_y * scale;
    const float controls_top = slider_top + (kSeekSliderHeight + gap) * scale;
    const float transport_y = wrap ? 0.0f : (controls_height - button_height) * 0.5f;
    const auto project = [&](Rect local) -> Rect {
        return local.valid() ? Rect{left + local.x0 * scale, controls_top + local.y0 * scale,
            left + local.x1 * scale, controls_top + local.y1 * scale} : Rect{};
    };
    result.footer = {bounds.x0, top, bounds.x1, bounds.y1};
    auto& controls = result.controls;
    controls.slider = {left, slider_top, left + width * scale, slider_top + kSeekSliderHeight * scale};
    ControlStack transport({0.0f, transport_y, width, transport_y + button_height}, StackAxis::Row, gap);
    for (auto& step : controls.steps) step = project(transport.append(button_height));
    controls.number = project(transport.append(metrics.number_width));
    if (timecode_width > 0.0f) controls.timecode = project(transport.append(timecode_width, kSeekCaptionHeight));
    controls.range_start = project(boxes[1]);
    controls.range_end = project(boxes[2]);
    controls.run = project(boxes[3]);
    if (status_width > 0.0f) {
        const float status_x = wrap ? (wrap_status ? 0.0f : transport_width + 2.0f * gap)
            : right_left - gap - status_width;
        const float status_y = wrap_status ? button_height + wrap_gap
            : transport_y + (button_height - kSeekCaptionHeight) * 0.5f;
        controls.status = project({status_x, status_y, status_x + status_width, status_y + kSeekCaptionHeight});
    }
    for (size_t i = 0; i < row_count; ++i) {
        NodeGeometryEntry origin{};
        origin.control_border = control_border;
        origin.box.x = boxes[0].x0 + companion_width * static_cast<float>(i);
        origin.box.y = boxes[0].center_y() - rows[i].row.height() * 0.5f;
        result.companions[i].layout = project_node_input_layout(origin, rows[i], {left, controls_top, scale});
    }
    return result;
}

void append_maximized_frame_seek_controls(
    FrameScene& scene, const FontAtlas& font, const MaximizedFrameSeekLayout& layout, const FrameSeekTarget& target,
    const UiChromeState& chrome, const ExecutionSnapshot& exec, const GraphStore& store,
    const SchemaCatalog& catalog, size_t index, bool readable, float scale
) {
    const auto& node = store.nodes()[index];
    const auto* schema = catalog.find(node.schema_id);
    if (!schema) return;
    const auto& theme = chrome.theme;
    push_box(scene.chrome_rects, layout.footer, to_rgb(theme.window_bg), 1.0f);
    const float inset_x = chakra_space(4) * scale, inset_y = chakra_space(2) * scale;
    push_box(scene.chrome_rects, {layout.footer.x0 + inset_x, layout.footer.y0 + inset_y,
        layout.footer.x1 - inset_x, layout.footer.y1 - inset_y}, to_rgb(theme.bg_700), 1.0f);
    const auto tooltip = append_frame_seek_controls(scene, font, layout.controls, target, chrome, exec, node,
        store.document_id(), readable, scale, 1.0f, /*modal=*/true);
    std::optional<ConnectionTypes> types;
    for (const auto& row : layout.companions) {
        if (!row.layout.row.valid()) continue;
        const auto* input_ptr = schema->find_input(row.input_id);
        if (!input_ptr) continue;
        const auto& input = *input_ptr;
        const auto* value = resolve_effective_input_value(*schema, node.input_data, input.id);
        JsonValue connected;
        if (row.connected) {
            value = nullptr;
            if (row.layout.field.valid() && input.kind == "number") {
                if (!types) types.emplace(store, catalog);
                const auto assigned = types->assigned_input(index, input.id);
                if (const auto* number = std::get_if<double>(&assigned.literal)) {
                    connected = JsonValue(*number);
                    value = &connected;
                }
            }
        }
        const bool editable = !node.is_locked && !row.connected && !row.inactive && store.envelope().can_edit_and_save();
        if (editable && input.kind == "dropdown") {
            if (const auto* preview = chrome.provisional_select_value(store.document_id(), node.id, input.id)) value = preview;
        }
        append_input_label(scene, font, row.layout.label, input.label, {}, has_inline_schema_hint(input),
            false, row.inactive, theme, scale, 1.0f, TextEllipsisMode::None, false, /*modal=*/true);
        std::string_view invalid_number;
        if (editable && input.kind == "number") {
            if (const auto* draft = chrome.find_number_draft({store.document_id(), node.id, input.id});
                draft && draft->matches_effective(value)) invalid_number = draft->text;
        }
        append_inline_input_field(scene, font, input, value, row.layout, scale, editable, theme, 1.0f,
            false, {}, invalid_number, /*modal=*/true);
    }
    if (tooltip) {
        const preview::PaneRect window{0.0f, 0.0f, static_cast<float>(scene.viewport_width),
            static_cast<float>(scene.viewport_height)};
        append_slider_value_tooltip(scene, font, theme, window, scale, *tooltip);
    }
}

bool should_read_video_source(const FrameSeekTarget& target, BackendLifecycle lifecycle) noexcept {
    return target.part == BackendRunPartKind::Downstream && (!target.video
        || lifecycle == BackendLifecycle::Offline || lifecycle == BackendLifecycle::Error);
}

preview::PaneRect project_optional_input_button(
    const NodeGeometryEntry& node, const NodeOptionalInputButton& button, const Viewport& viewport
) noexcept {
    return project_port_rect(node.box, button.button, viewport);
}

preview::PaneRect project_input_group_button(
    const NodeGeometryEntry& node, const NodeInputGroupButton& button, const Viewport& viewport
) noexcept {
    return project_port_rect(node.box, button.button, viewport);
}

std::string input_group_button_tip(
    const NodeSchema& schema, const InputGroupControlSchema& group, bool linked, const I18nTranslator& translator
) {
    if (group.kind == InputGroupControlKind::Seed) return translator.translate("groups.seed.randomSeed", "Random seed");
    std::string names;
    for (size_t i = 0; i < group.input_indices.size(); ++i) {
        if (i > 0) {
            if (i + 1 == group.input_indices.size()) names += i == 1 ? " and " : ", and ";
            else names += ", ";
        }
        names += schema.inputs[group.input_indices[i]].label;
    }
    return linked
        ? translator.translate_format("linkedInputs.currentlyLinked",
            "The values of {{inputs}} are currently linked to the same value. Click here to undo this link.",
            {{"inputs", names}})
        : translator.translate_format("linkedInputs.clickToLink", "Click here to link {{inputs}} to the same value.",
            {{"inputs", names}});
}

std::string node_header_name(const NodeRecord& node, const NodeSchema* schema) {
    if (!node.node_name.empty()) return node.node_name;
    if (schema && !schema->name.empty()) return schema->name;
    return SchemaCatalog::fallback_display_name(node.schema_id);
}

std::string node_header_label(const NodeRecord& node, const NodeSchema* schema) {
    const std::string raw = node_header_name(node, schema);
    if (raw.empty()) return {};
#ifdef _WIN32
    const Utf8ToUtf16Result decoded = decode_utf8_to_utf16_checked(raw, /*single_line=*/true, 2048u);
    if (decoded.utf16.empty()) return {};
    const int src_len = static_cast<int>(decoded.utf16.size());
    constexpr DWORD kUpperFlags = LCMAP_UPPERCASE | LCMAP_LINGUISTIC_CASING;
    const int dst_len = ::LCMapStringEx(
        LOCALE_NAME_USER_DEFAULT, kUpperFlags, decoded.utf16.data(), src_len,
        nullptr, 0, nullptr, nullptr, 0);
    if (dst_len > 0) {
        std::wstring upper(static_cast<size_t>(dst_len), L'\0');
        const int written = ::LCMapStringEx(
            LOCALE_NAME_USER_DEFAULT, kUpperFlags, decoded.utf16.data(), src_len,
            upper.data(), dst_len, nullptr, nullptr, 0);
        if (written > 0) {
            upper.resize(static_cast<size_t>(written));
            return encode_utf16_to_utf8(upper);
        }
    }
#endif
    std::string title = raw;
    for (char& ch : title) {
        if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
    }
    return title;
}

namespace {

TextShaper& ui_text_measurer() {
    thread_local auto shaper = [] {
        TextShaper text_shaper;
        std::string error;
        text_shaper.initialize(resolve_default_fonts_dir(), error);
        return text_shaper;
    }();
    return shaper;
}

} // namespace

TextParagraphLayout layout_ui_text_paragraph(
    std::string_view text, float font_px, float available_width, size_t max_paragraph_bytes
) {
    if (text.empty()) return {};
    return ui_text_measurer().layout_paragraph(text, font_px, available_width, max_paragraph_bytes);
}

float measure_node_header_text_width(
    std::string_view label, float font_px, const FontAtlas& font, TextWeight weight, TextStyle style
) {
    if (label.empty() || !std::isfinite(font_px) || font_px <= 0.0f) return 0.0f;
#ifdef _WIN32
    struct HeaderTitleMeasurer {
        struct CacheKey {
            std::string text;
            int32_t px_eighths = 0;
            TextWeight weight = TextWeight::Bold;
            TextStyle style = TextStyle::Normal;
            bool operator==(const CacheKey& rhs) const noexcept {
                return px_eighths == rhs.px_eighths && weight == rhs.weight && style == rhs.style && text == rhs.text;
            }
        };
        struct CacheKeyHash {
            size_t operator()(const CacheKey& k) const noexcept {
                size_t h = std::hash<std::string>{}(k.text);
                h ^= static_cast<size_t>(k.px_eighths) + 0x9e3779b9u + (h << 6u) + (h >> 2u);
                return h ^ (static_cast<size_t>(k.weight) << 1) ^ static_cast<size_t>(k.style);
            }
        };
        std::unordered_map<CacheKey, float, CacheKeyHash> cache;

        float measure(std::string_view text, float px, const FontAtlas& fallback_font, TextWeight weight, TextStyle style) {
            const int32_t px_eighths = quantized_text_font_eighths(px);
            const float quant_px = static_cast<float>(px_eighths) * 0.125f;

            TextShaper& shaper = ui_text_measurer();
            if (!shaper.is_initialized()) {
                return fallback_font.measure_width(text, px);
            }

            CacheKey key{std::string(text), px_eighths, weight, style};
            if (const auto it = cache.find(key); it != cache.end()) {
                return it->second;
            }

            TextStyleSpec spec{};
            spec.role = weight == TextWeight::Bold ? TextFontRole::Heading : TextFontRole::Body;
            spec.weight = weight;
            spec.style = style;
            spec.ellipsis = TextEllipsisMode::None;

            TextMeasureResult result{};
            std::string err;
            float width = 0.0f;
            if (shaper.measure_and_clip(text, spec, quant_px, -1.0f, result, err, &fallback_font)) {
                width = std::max(0.0f, result.width);
            } else {
                width = fallback_font.measure_width(text, px);
            }

            constexpr size_t max_entries = 512u;
            if (cache.size() >= max_entries) {
                cache.clear();
            }
            cache.emplace(std::move(key), width);
            return width;
        }
    };
    thread_local HeaderTitleMeasurer measurer;
    return measurer.measure(label, font_px, font, weight, style);
#else
    (void)weight;
    (void)style;
    return font.measure_width(label, font_px);
#endif
}

NodeProgressText node_progress_text(const NodeProgressInfo& progress, const ExecutionSnapshot& run,
    const UiChromeState& chrome, std::chrono::steady_clock::time_point sample) {
    using namespace std::chrono;
    NodeProgressText text;
    text.value = format_node_progress_label(progress);
    if (run.exec_status == ExecutionStatus::Paused) {
        text.status = chrome.node_progress_paused;
    } else if (progress.progress >= 1.0) {
        text.status = chrome.node_progress_finished;
    } else if (progress.total > 0 && std::isfinite(progress.eta)) {
        // NodeHeader's Date.setSeconds keeps the milliseconds and takes integral seconds.
        // ReactTimeAgo counts down between reports. Remounting it after Pause starts a fresh ETA.
        const auto anchor = std::max(progress.reported_at, run.resumed_at);
        const double eta = std::max(0.0, std::floor(progress.eta));
        const bool timed = anchor != steady_clock::time_point{} && sample >= anchor;
        const double elapsed = timed ? duration<double>(sample - anchor).count() : 0.0;
        const auto step = select_round_future_relative_time(eta - elapsed);
        text.status = chrome.node_progress_eta;
        if (!text.status.empty()) text.status.push_back(' ');
        text.status += format_round_future_relative_time(step, chrome.ui_language);
        if (timed && step.unit != RelativeTimeUnit::Now) {
            // A tie still shows the higher count or unit. Wake just after its lower boundary.
            const duration<double> until_change(eta - step.lower_bound_seconds);
            if (until_change < steady_clock::time_point::max() - anchor - milliseconds(1)) {
                text.next_change = anchor + floor<milliseconds>(until_change) + milliseconds(1);
            }
        }
    }
    return text;
}

preview::PaneRect project_node_progress_row(const NodeGeometryEntry& node, const Viewport& viewport) noexcept {
    if (!node.has_progress_row) return {};
    const float zoom = static_cast<float>(viewport.zoom);
    const float left = static_cast<float>(viewport.world_to_screen_x(node.box.x));
    const float top = static_cast<float>(viewport.world_to_screen_y(node.box.y))
        + (node.card_border + static_cast<float>(node.box.header_h)) * zoom;
    return {left + node.card_border * zoom, top,
        left + (static_cast<float>(node.box.width) - node.card_border) * zoom, top + kNodeProgressRowHeight * zoom};
}

NodeHeaderScreenLayout project_node_header_layout(
    const NodeGeometryEntry& node, const Viewport& viewport, float title_width, bool renaming, float key_info_width
) noexcept {
    const float z = static_cast<float>(viewport.zoom);
    const float left = static_cast<float>(viewport.world_to_screen_x(node.box.x));
    const float right = left + static_cast<float>(node.box.width) * z;
    const float top = static_cast<float>(viewport.world_to_screen_y(node.box.y));
    const float middle = top + (node.card_border
        + (static_cast<float>(node.box.header_h) - kNodeHeaderRuleHeight) * 0.5f) * z;
    const float button_inset = (node.card_border + kNodeHeaderPadding) * z;
    const float button_half = kNodeHeaderButtonSize * z * 0.5f;
    const float content_left = left + button_inset + 2.0f * button_half;
    const float content_right = right - button_inset - 2.0f * button_half;
    const float icon_width = kNodeHeaderIconSize * z;
    const float gap = kNodeHeaderGap * z;
    const float available = std::max(0.0f, content_right - content_left - icon_width - gap);
    const float key_gap = !renaming && key_info_width > 0.0f ? gap : 0.0f;
    const float key = key_gap > 0.0f ? std::min(key_info_width, std::max(0.0f, available - key_gap)) : 0.0f;
    const float title = renaming ? 0.0f
        : std::clamp(title_width, 0.0f, std::max(0.0f, available - key_gap - key));
    const float start = content_left + (renaming ? 0.0f : (available - title - key_gap - key) * 0.5f);
    const float key_left = start + icon_width + gap + title + key_gap;
    return {
        {left + button_inset, middle - button_half, content_left, middle + button_half},
        {start, middle - icon_width * 0.5f, start + icon_width, middle + icon_width * 0.5f},
        {start + icon_width + gap, middle - 12.0f * z,
            start + icon_width + gap + title, middle + 12.0f * z},
        {content_left + icon_width + gap, middle - 12.0f * z, content_right, middle + 12.0f * z},
        key > 0.0f ? preview::PaneRect{key_left, middle - 12.0f * z, key_left + key, middle + 12.0f * z}
            : preview::PaneRect{},
    };
}

std::optional<InlinePreviewLayout> resolve_inline_preview_layout(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& screen_viewport,
    std::string_view node_id,
    std::optional<int> output_id
) noexcept {
    const auto node_index = store.find_node_index(node_id);
    if (!node_index || *node_index >= geometry.nodes().size()) return std::nullopt;
    const NodeSchema* schema = catalog.find(store.nodes()[*node_index].schema_id);
    if (!schema) return std::nullopt;
    const auto first = std::find_if(schema->outputs.begin(), schema->outputs.end(),
        [](const OutputSchema& out) { return out.kind == "large-image"; });
    if (first == schema->outputs.end()) return std::nullopt;
    if (output_id) {
        const OutputSchema* output = schema->find_output(*output_id);
        if (!output || output->kind != "large-image") return std::nullopt;
    }

    const auto& node = geometry.nodes()[*node_index];
    for (uint32_t i = 0; i < node.output_count; ++i) {
        const auto& port = geometry.output_ports()[node.output_begin + i];
        if (port.port_id == first->id) {
            return project_inline_preview_layout(node, port, screen_viewport);
        }
    }
    return InlinePreviewLayout{*node_index, first->id, {}, {}, {}, {}};
}

VsviewCardLayout project_vsview_card(const NodeGeometryEntry& node, const Viewport& viewport) noexcept {
    const auto& pane = node.vsview_pane;
    if (!pane.valid()) return {};
    return {
        project_port_rect(node.box, pane, viewport),
        project_port_rect(node.box, {pane.x0 + 4.0f, pane.y1 + 4.0f, pane.x1 - 32.0f, pane.y1 + 28.0f}, viewport),
        project_port_rect(node.box, {pane.x1 - 28.0f, pane.y1 + 4.0f, pane.x1 - 4.0f, pane.y1 + 28.0f}, viewport),
    };
}

InlinePreviewLayout project_inline_preview_layout(
    const NodeGeometryEntry& node, const NodeGeometryPort& port, const Viewport& viewport
) noexcept {
    InlinePreviewLayout layout{node.box.node_index, port.port_id, {}, {}, {}, {}};
    layout.pane = project_port_rect(node.box, port.field, viewport);
    const float zoom = static_cast<float>(viewport.zoom);
    layout.maximize_button = inline_preview_maximize_rect(layout.pane, zoom);
    layout.backdrop_button = inline_preview_backdrop_rect(layout.pane, zoom);
    if (node.has_image_comparison && port.field.valid()) {
        layout.compare_toolbar = project_port_rect(node.box,
            {port.label.x0, port.label.y1, port.label.x1, port.field.y0 - kInlineCompareBottomMargin},
            viewport);
    }
    return layout;
}

PreviewComparisonControls layout_preview_comparison_controls(
    const preview::PaneRect& toolbar, float scale, bool inline_card
) noexcept {
    const float size = inline_card ? kSmallFieldHeight * scale : toolbar.height();
    const float gap = 4.0f * scale;
    const float reserve = inline_card ? 2.0f * (size + gap) : 0.0f;
    const float picker_w = (toolbar.width() - reserve - size - 2.0f * gap) * 0.5f;
    if (picker_w <= 12.0f * scale) return {};
    const float x = toolbar.x0;
    const float icon_top = toolbar.center_y() - size * 0.5f;
    const float icon_bottom = icon_top + size;
    PreviewComparisonControls controls{};
    controls.pick_a = {x, toolbar.y1 - size, x + picker_w, toolbar.y1};
    const float swap_x = controls.pick_a.x1 + gap;
    controls.swap = {swap_x, icon_top, swap_x + size, icon_bottom};
    controls.pick_b = {controls.swap.x1 + gap, toolbar.y1 - size, toolbar.x1 - reserve, toolbar.y1};
    if (inline_card) {
        const float right = toolbar.x1 - size - gap;
        controls.backdrop = {right - size, icon_top, right, icon_bottom};
        controls.maximize = {toolbar.x1 - size, icon_top, toolbar.x1, icon_bottom};
    }
    return controls;
}

PreviewComparisonSplit layout_preview_comparison_split(
    const preview::PaneRect& picture, const preview::PaneRect& clip, float divider_x, float scale
) noexcept {
    const auto clipped = [&clip](float x0, float y0, float x1, float y1) {
        return preview::PaneRect{
            std::max(x0, clip.x0), std::max(y0, clip.y0), std::min(x1, clip.x1), std::min(y1, clip.y1)
        };
    };
    const float radius = 8.0f * scale;
    const float center_y = picture.center_y();
    return {
        clipped(divider_x - radius, picture.y0, divider_x + radius, picture.y1),
        clipped(divider_x - scale, picture.y0, divider_x + scale, picture.y1),
        clipped(divider_x - radius, center_y - radius, divider_x + radius, center_y + radius),
        divider_x
    };
}

constexpr float kComparisonBlackAlpha600 = 0.48f;

void append_preview_comparison_split(
    FrameScene& scene, const PreviewComparisonSplit& split, float scale, bool inline_card, float opacity
) {
    auto& rects = inline_card ? scene.canvas_rects : scene.chrome_rects;
    if (split.hit.valid()) {
        // Approximate the 2px CSS blur with scale-relative bands outside the white line.
        // The clipped handle bounds contain the entire fringe and share the divider's clip.
        constexpr std::array shadow_alpha{0.355f, 0.139f, 0.037f, 0.010f};
        const float band_width = (2.0f / 3.0f) * scale;
        constexpr float exact_rect_mode = 0.5f;
        const auto append_band = [&](float x0, float x1, float alpha) {
            const float left = std::max(x0, split.hit.x0);
            const float right = std::min(x1, split.hit.x1);
            if (right <= left) return;
            rects.push_back({{left, split.hit.y0, right, split.hit.y1},
                {0.0f, 0.0f, 0.0f, opacity * alpha}, {}, {0.0f, 0.0f, 1.0f, exact_rect_mode}});
        };
        for (size_t i = 0; i < shadow_alpha.size(); ++i) {
            const float inner = scale + static_cast<float>(i) * band_width;
            const float outer = inner + band_width;
            append_band(split.divider_x - outer, split.divider_x - inner, shadow_alpha[i]);
            append_band(split.divider_x + inner, split.divider_x + outer, shadow_alpha[i]);
        }
    }
    push_box(rects, split.line, rgb(0xffffff), opacity);
    const auto& thumb = split.thumb;
    // CSS paints the white background under the translucent black border.
    constexpr float thumb_border = 1.0f - kComparisonBlackAlpha600;
    push_rect(rects, thumb.x0, thumb.y0, thumb.x1, thumb.y1, 1.0f, 1.0f, 1.0f, opacity,
        thumb_border, thumb_border, thumb_border, opacity, 8.0f * scale, 2.0f * scale);
}

bool append_preview_comparison_captions(
    FrameScene& scene, const FontAtlas& font, const preview::PreviewDrawParams& primary,
    std::string_view label_a, std::string_view label_b, float scale, bool inline_card, float opacity
) {
    const auto intersect = [](const preview::PaneRect& a, const preview::PaneRect& b) {
        return preview::PaneRect{
            std::max(a.x0, b.x0), std::max(a.y0, b.y0), std::min(a.x1, b.x1), std::min(a.y1, b.y1)
        };
    };
    const auto& picture = primary.image_rect;
    const auto clip = intersect(primary.pane_rect, primary.scissor_rect.value_or(primary.pane_rect));
    if (!picture.valid() || !clip.valid()) return false;

    auto& rects = inline_card ? scene.canvas_rects : scene.chrome_rects;
    auto& glyphs = inline_card ? scene.canvas_glyphs : scene.chrome_glyphs;
    auto& text_runs = inline_card ? scene.canvas_text_runs : scene.chrome_text_runs;
    constexpr float font_size = 12.0f;
    const float margin = 4.0f * scale;
    const float padding = 6.0f * scale;
    const float top = picture.y0 + margin;
    const float bottom = top + (font_size * 1.375f) * scale;
    const float max_width = 0.45f * picture.width();
    const auto append_caption = [&](std::string_view label, bool align_right) {
        if (label.empty()) return false;
        const float text_width = measure_node_header_text_width(label, font_size, font, TextWeight::Regular) * scale;
        const float natural_width = 2.0f * padding + text_width;
        const float width = std::min(natural_width, max_width);
        const float x = align_right ? picture.x1 - margin - width : picture.x0 + margin;
        const auto bounds = intersect({x, top, x + width, bottom}, clip);
        if (!bounds.valid()) return false;
        push_box(rects, bounds, rgb(0x000000), kComparisonBlackAlpha600 * opacity, 2.0f * scale);

        // Ellipsis uses the full caption width even when part of the picture is offscreen.
        const preview::PaneRect text{x + padding, top, x + width - padding, bottom};
        const auto text_clip = intersect(text, clip);
        if (text_clip.valid()) {
            UiTextStyle style{};
            style.ellipsis = natural_width > max_width ? TextEllipsisMode::End : TextEllipsisMode::None;
            style.max_width = text.width();
            style.has_clip_rect = true;
            style.clip_rect[0] = text_clip.x0;
            style.clip_rect[1] = text_clip.y0;
            style.clip_rect[2] = text_clip.x1;
            style.clip_rect[3] = text_clip.y1;
            const float size = font_size * scale;
            append_ui_text(glyphs, text_runs, font, label, text.x0,
                text.center_y() - scaled_line_height(font, size) * 0.5f,
                size, 1.0f, 1.0f, 1.0f, opacity, style);
        }
        return true;
    };
    const bool drew_a = append_caption(label_a, false);
    const bool drew_b = append_caption(label_b, true);
    return drew_a || drew_b;
}

RgbaColor preview_ghost_background(const ThemePalette& theme, bool over_picture, PreviewButtonTint tint) {
    const RgbaColor rest = over_picture ? theme.node_bg_color : RgbaColor{0.0f, 0.0f, 0.0f, 0.0f};
    const RgbaColor hover = theme.is_light ? theme.shade_100 : RgbaColor{1.0f, 1.0f, 1.0f, 0.08f};
    const RgbaColor active = theme.is_light ? theme.shade_200 : RgbaColor{1.0f, 1.0f, 1.0f, 0.16f};
    return blend_preview_control_colors(rest, hover, active, tint.hover, tint.active);
}

void append_preview_comparison_controls(
    FrameScene& scene, const FontAtlas& font, const PreviewComparisonControls& controls,
    std::string_view label_a, std::string_view label_b, float scale, float css_scale, bool inline_card,
    const ThemePalette& theme, float alpha, PreviewButtonTint backdrop_tint, PreviewButtonTint swap_tint,
    const PreviewComparisonSelectTints& select_tints
) {
    if (!controls.pick_a.valid()) return;
    auto& rects = inline_card ? scene.canvas_rects : scene.chrome_rects;
    auto& glyphs = inline_card ? scene.canvas_glyphs : scene.chrome_glyphs;
    auto& text_runs = inline_card ? scene.canvas_text_runs : scene.chrome_text_runs;
    const auto ink = stock_card_label_ink(theme);
    const auto resting = theme.is_light ? theme.shade_200 : RgbaColor{1.0f, 1.0f, 1.0f, 0.16f};
    const auto hovered = theme.is_light ? theme.shade_300 : RgbaColor{1.0f, 1.0f, 1.0f, 0.24f};
    const auto& focused = theme.accent;
    const float radius = 2.0f * scale;
    const float stroke = snapped_css_border(1.0f, css_scale) * scale;
    const float start_padding = (inline_card ? 8.0f : 12.0f) * scale + stroke;
    const float end_padding = 32.0f * scale + stroke;
    auto picker = [&](const preview::PaneRect& rect, std::string_view label, const PreviewSelectTint& tint) {
        if (!rect.valid()) return;
        const auto border = blend_preview_control_colors(resting, hovered, focused, tint.border.hover, tint.border.focus);
        if (tint.shadow > 0.0f) {
            const float spread = tint.shadow * scale;
            const preview::PaneRect shadow{rect.x0 - spread, rect.y0 - spread, rect.x1 + spread, rect.y1 + spread};
            rects.push_back({{shadow.x0, shadow.y0, shadow.x1, shadow.y1}, {},
                {focused.r, focused.g, focused.b, focused.a * tint.shadow * alpha},
                {radius + spread, spread, 1.0f, 0.0f}});
        }
        rects.push_back({{rect.x0, rect.y0, rect.x1, rect.y1}, {}, {border.r, border.g, border.b, border.a * alpha},
            {radius, stroke, 1.0f, 0.0f}});
        push_label_in(glyphs, text_runs, font, label,
            {rect.x0 + start_padding, rect.y0, rect.x1 - end_padding, rect.y1 - scale},
            (inline_card ? 12.0f : 14.0f) * scale, to_rgb(ink), ink.a * alpha, false);

        // The xs Select sits on the wrapper baseline. The icon centers on the whole wrapper.
        const float wrapper_offset = inline_card ? 0.5f * (kInlineCompareRowHeight - kSmallFieldHeight) * scale : 0.0f;
        const float icon_right = rect.x1 - (inline_card ? 6.0f : 10.0f) * scale;
        const float icon_top = rect.center_y() - wrapper_offset - 10.0f * scale;
        append_stock_icon(glyphs, font, "ChevronDownIcon",
            {icon_right - 20.0f * scale, icon_top, icon_right, icon_top + 20.0f * scale},
            {ink.r, ink.g, ink.b, ink.a * alpha});
    };
    picker(controls.pick_a, label_a, select_tints[0]);
    picker(controls.pick_b, label_b, select_tints[1]);
    append_preview_icon_button(rects, glyphs, font, controls.swap, scale, alpha, theme, "MdSwapHoriz",
        false, swap_tint, inline_card ? 12.0f : 14.0f);
    if (controls.backdrop.valid()) {
        append_preview_icon_button(rects, glyphs, font, controls.backdrop, scale, alpha, theme, "MdContrast",
            false, backdrop_tint, inline_card ? 12.0f : 14.0f);
    }
}

std::optional<size_t> hit_test_node(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
) {
    if (mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return hit_test_node(geom, viewport, mouse_x, mouse_y, viewport_h);
}

std::optional<PortHitResult> hit_test_port(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h
) {
    if (mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return hit_test_port(geom, store, viewport, mouse_x, mouse_y, viewport_h);
}

std::optional<EdgeHitResult> hit_test_edge(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    float mouse_x,
    float mouse_y,
    float viewport_h,
    float edge_hit_radius_dip
) {
    if (store.edges().empty() || mouse_y < kTopBarHeight || mouse_y > viewport_h - kBottomBarHeight) {
        return std::nullopt;
    }
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return hit_test_edge(geom, store, viewport, mouse_x, mouse_y, viewport_h, edge_hit_radius_dip);
}

std::optional<std::pair<float, float>> resolve_port_screen_position(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const Viewport& viewport,
    const PortRef& port
) {
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return resolve_port_screen_position(geom, store, viewport, port);
}

Viewport compute_fit_viewport(
    const GraphSceneGeometry& geom,
    float viewport_w,
    float viewport_h,
    float top_inset,
    float bottom_inset
) noexcept {
    Viewport vp{0.0, static_cast<double>(top_inset), 1.0};
    if (geom.empty() || viewport_w <= 64.0f || viewport_h <= top_inset + bottom_inset + 64.0f) {
        return vp;
    }

    const double min_x = geom.bounds_min_x();
    const double min_y = geom.bounds_min_y();
    const double max_x = geom.bounds_max_x();
    const double max_y = geom.bounds_max_y();

    const double avail_w = static_cast<double>(viewport_w);
    const double avail_h = static_cast<double>(viewport_h - top_inset - bottom_inset);
    const double graph_w = std::max(1.0, max_x - min_x);
    const double graph_h = std::max(1.0, max_y - min_y);

    constexpr double padded_scale = 1.1; // ReactFlow's default fit padding is 0.1
    const double zoom = std::clamp(
        std::min(avail_w / graph_w, avail_h / graph_h) / padded_scale, Viewport::kMinZoom, Viewport::kMaxZoom
    );
    const double cx = 0.5 * (min_x + max_x);
    const double cy = 0.5 * (min_y + max_y);

    vp.zoom = zoom;
    vp.x = static_cast<double>(viewport_w) * 0.5 - cx * zoom;
    vp.y = static_cast<double>(top_inset) + static_cast<double>(viewport_h - top_inset - bottom_inset) * 0.5 - cy * zoom;
    return vp;
}

Viewport compute_fit_viewport(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    float viewport_w,
    float viewport_h
) {
    GraphSceneGeometry geom;
    geom.sync(store, catalog);
    return compute_fit_viewport(geom, viewport_w, viewport_h);
}

namespace {

void push_popover_shadow(std::vector<RectInstance>& rects, const preview::PaneRect& bounds, float scale,
                         float opacity = 1.0f) {
    push_rect(rects, bounds.x0 - 2.0f * scale, bounds.y0 + 2.0f * scale,
        bounds.x1 + 2.0f * scale, bounds.y1 + 5.0f * scale,
        0.0f, 0.0f, 0.0f, 0.18f * opacity, 0, 0, 0, 0, 8.0f * scale, 0.0f, 3.0f * scale);
}

void push_popover_arrow(std::vector<RectInstance>& rects, const preview::PaneRect& bounds,
                        float target_x, bool above, const Rgb& color, float scale, int depth, float opacity = 1.0f) {
    if (bounds.width() < 20.0f * scale) return;
    const float y = above ? bounds.y1 : bounds.y0;
    const float x = std::clamp(target_x, bounds.x0 + 10.0f * scale, bounds.x1 - 10.0f * scale);
    for (int i = 0; i < depth; ++i) {
        const float offset = static_cast<float>(i) * scale;
        const float half_width = static_cast<float>(depth - i) * scale;
        const float tip_y = above ? y + offset : y - offset - scale;
        push_box(rects, {x - half_width, tip_y, x + half_width, tip_y + scale}, color, opacity);
    }
}

void append_slider_value_tooltip(FrameScene& scene, const FontAtlas& font, const ThemePalette& theme,
    const preview::PaneRect& canvas, float scale, const SliderValueTooltip& tooltip) {
    const auto& [thumb, label] = tooltip;
    if (!canvas.valid() || !thumb.valid() || scale <= 0.0f || label.empty()) return;
    const float size = 14.0f * scale;
    const float pad_x = 8.0f * scale;
    const float height = 29.0f * scale; // 21px line height and 4px above and below.
    if (height > canvas.height() || canvas.width() <= 2.0f * pad_x) return;
    const float width = std::min({canvas.width(), 320.0f * scale, 2.0f * pad_x
        + std::ceil(measure_node_header_text_width(label, size, font, TextWeight::Medium))});

    // The thumb follows the graph transform. Chakra portals the tooltip at editor scale.
    const float above = thumb.y0 - 8.0f * scale - height;
    const float below = thumb.y1 + 8.0f * scale;
    const bool place_above = above >= canvas.y0 || below + height > canvas.y1;
    const float x = std::clamp(thumb.center_x() - width * 0.5f, canvas.x0, canvas.x1 - width);
    const float y = std::clamp(place_above ? above : below, canvas.y0, canvas.y1 - height);
    const preview::PaneRect bounds{x, y, x + width, y + height};
    const auto accent = type_color(kTypeNumber, theme);
    scene.chrome_z_layers.push_back({scene.chrome_rects.size(), scene.chrome_glyphs.size(), scene.chrome_text_runs.size()});
    push_popover_shadow(scene.chrome_rects, bounds, scale);
    push_box(scene.chrome_rects, bounds, accent, 1.0f, 8.0f * scale);
    const float arrow_tip = place_above ? bounds.y1 + 6.0f * scale : bounds.y0 - 6.0f * scale;
    if (arrow_tip >= canvas.y0 && arrow_tip <= canvas.y1) {
        push_popover_arrow(scene.chrome_rects, bounds, thumb.center_x(), place_above, accent, scale, 6);
    }
    push_label_in(scene.chrome_glyphs, scene.chrome_text_runs, font, label,
        {bounds.x0 + pad_x, bounds.y0, bounds.x1 - pad_x, bounds.y1}, size,
        rgb(0xffffff), 1.0f, true, TextFontRole::Body, TextWeight::Medium);
}

} // namespace

void append_node_footer_overlays(FrameScene& scene, const FontAtlas& font, const ThemePalette& theme,
                                 float scale, const preview::PaneRect& viewport,
                                 const NodeModeMenu* menu, const NodeFooterTip* tip) {
    if (!viewport.valid() || (!menu && !tip)) return;
    auto& rects = scene.chrome_rects;
    auto& glyphs = scene.chrome_glyphs;
    if (menu && menu->bounds.valid()) {
        const float opacity = menu->opacity;
        if (opacity <= 0.0f) return;
        const float paint_scale = scale * menu->transform_scale;
        const auto background = theme.is_light ? rgb(0xffffff) : to_rgb(theme.shade_700);
        scene.chrome_z_layers.push_back({rects.size(), glyphs.size(), scene.chrome_text_runs.size()});
        push_popover_shadow(rects, menu->bounds, paint_scale, opacity);
        push_box(rects, menu->bounds, background, opacity, 6.0f * paint_scale, to_rgb(theme.divider), menu->border_width);
        push_popover_arrow(rects, menu->bounds, menu->arrow_center_x, menu->opens_above, background, paint_scale, 6, opacity);
        const auto text_color = theme_card_text(theme);
        for (size_t i = 0; i < menu->rows.size(); ++i) {
            const auto& row = menu->rows[i];
            if (!row.valid()) continue;
            const auto mode = static_cast<NodeMode>(i);
            const bool selected = mode == menu->current;
            if (!selected && menu->highlighted == mode) {
                push_box(rects, row, to_rgb(theme.controls_bg_hover), opacity);
            }
            const float alpha = opacity * (selected ? 0.4f : 1.0f);
            const preview::PaneRect icon_column{row.x0 + 16.0f * paint_scale, row.y0, row.x0 + 32.0f * paint_scale, row.y1};
            append_stock_icon(glyphs, font, node_mode_icon(mode), icon_box(icon_column, 16.0f * paint_scale),
                {text_color[0], text_color[1], text_color[2], alpha});
            push_label_in(glyphs, scene.chrome_text_runs, font, menu->labels[i],
                {row.x0 + 40.0f * paint_scale, row.y0, row.x1 - 16.0f * paint_scale, row.y1},
                16.0f * paint_scale, text_color, alpha, false, TextFontRole::Body, TextWeight::SemiBold);
        }
        return;
    }
    if (!tip || tip->text.empty() || !tip->anchor.valid()) return;

    const float size = 14.0f * scale;
    const float padding = 8.0f * scale;
    const float line_height = 20.0f * scale;
    const float max_width = std::min(330.0f * scale, viewport.width() - 2.0f * padding);
    if (max_width < 20.0f * scale) return;
    std::vector<std::string_view> lines;
    const std::string_view text = tip->text;
    size_t start = 0;
    size_t end = 0;
    float width = 0.0f;
    while (start < text.size()) {
        const size_t next = text.find_first_of(" \n", std::min(end + 1, text.size()));
        const size_t stop = next == std::string_view::npos ? text.size() : next;
        const auto pending = text.substr(start, stop - start);
        if (stop > end && end > start
            && (text[end] == '\n' || font.measure_width(pending, size) > max_width)) {
            const auto line = text.substr(start, end - start);
            width = std::max(width, font.measure_width(line, size));
            lines.push_back(line);
            start = end + 1;
        }
        end = stop;
        if (stop == text.size()) {
            const auto line = text.substr(start);
            width = std::max(width, font.measure_width(line, size));
            lines.push_back(line);
            break;
        }
    }
    const float w = std::min(width, max_width) + 2.0f * padding;
    const float h = static_cast<float>(lines.size()) * line_height + 2.0f * padding;
    if (w < 20.0f * scale || h > viewport.height()) return;
    const float gap = (tip->part == NodeFooterPart::Mode ? 8.0f : 24.0f) * scale;
    const bool above = tip->anchor.y0 - gap >= viewport.y0 + h;
    const float x = std::clamp(tip->anchor.center_x() - w * 0.5f, viewport.x0, viewport.x1 - w);
    const float y = std::clamp(above ? tip->anchor.y0 - gap - h : tip->anchor.y1 + gap,
        viewport.y0, viewport.y1 - h);
    const preview::PaneRect bounds{x, y, x + w, y + h};
    const auto background = to_rgb(theme.shade_700);
    push_popover_shadow(rects, bounds, scale);
    push_box(rects, bounds, background, 1.0f, 8.0f * scale);
    push_popover_arrow(rects, bounds, tip->anchor.center_x(), above, background, scale, 6);
    float top = y + padding;
    for (const auto line : lines) {
        push_label_in(glyphs, scene.chrome_text_runs, font, line, {x + padding, top, x + w - padding, top + line_height},
            size, {1.0f, 1.0f, 1.0f}, 1.0f, true);
        top += line_height;
    }
}

void append_connection_error_tooltip(
    FrameScene& scene, const FontAtlas& font, const ThemePalette& theme, float scale,
    const preview::PaneRect& viewport, const preview::PaneRect& anchor, std::string_view text
) {
    if (!viewport.valid() || !anchor.valid() || scale <= 0.0f || text.empty()) return;

    const float font_size = 14.0f * scale;
    const float pad_x = 8.0f * scale;
    const float pad_y = 4.0f * scale;
    const float line_height = 21.0f * scale;
    const float max_width = std::min(320.0f * scale, viewport.width()) - 2.0f * pad_x;
    if (max_width < 20.0f * scale || viewport.height() < line_height + 2.0f * pad_y) return;
    const size_t max_lines = static_cast<size_t>((viewport.height() - 2.0f * pad_y) / line_height);
    const auto measure = [&](std::string_view line) {
        return measure_node_header_text_width(line, font_size, font, TextWeight::Medium);
    };
    constexpr std::string_view space = " \t\r\n";
    std::vector<std::string_view> lines;
    float text_width = 0.0f;
    while (!text.empty() && lines.size() < max_lines) {
        const auto start = text.find_first_not_of(space);
        if (start == std::string_view::npos) break;
        text.remove_prefix(start);
        size_t line_end = 0;
        float line_width = 0.0f;
        size_t word_start = 0;
        for (;;) {
            const size_t word_end = std::min(text.find_first_of(space, word_start), text.size());
            const float width = measure(text.substr(0, word_end));
            if (width > max_width) break;
            line_end = word_end;
            line_width = width;
            word_start = text.find_first_not_of(space, word_end);
            if (word_start == std::string_view::npos || text[word_end] == '\n') break;
        }
        if (line_end == 0) {
            // Schema IDs and words without spaces can still wrap at glyph clusters.
            do {
                const size_t next = utf8_next_cluster_boundary(text, line_end);
                const float width = measure(text.substr(0, next));
                if (line_end > 0 && width > max_width) break;
                line_end = next;
                line_width = width;
            } while (line_end < text.size());
        }
        lines.push_back(text.substr(0, line_end));
        text.remove_prefix(line_end);
        text_width = std::max(text_width, line_width);
    }
    if (lines.empty()) return;
    std::string last_line;
    const bool truncated = text.find_first_not_of(space) != std::string_view::npos;
    if (truncated) {
        last_line = std::string(lines.back()) + "\xE2\x80\xA6";
        lines.back() = last_line;
    }
    const float width = std::min(viewport.width(),
        (truncated ? max_width : std::min(text_width + scale, max_width)) + 2.0f * pad_x);
    const float height = std::min(viewport.height(), static_cast<float>(lines.size()) * line_height + 2.0f * pad_y);
    const float below = anchor.y1 + 12.0f * scale; // Popper's 8-DIP gutter and Handle's 4-DIP margin.
    const float above = anchor.y0 - 8.0f * scale;
    const bool flip = below + height > viewport.y1 && above - viewport.y0 > viewport.y1 - below;
    const float x = std::clamp(anchor.center_x() - width * 0.5f, viewport.x0, viewport.x1 - width);
    const float y = std::clamp(flip ? above - height : below, viewport.y0, viewport.y1 - height);
    const preview::PaneRect bounds{x, y, x + width, y + height};
    const auto background = to_rgb(theme.is_light ? theme.shade_700 : theme.shade_300);
    const Rgb foreground = theme.is_light ? Rgb{1.0f, 1.0f, 1.0f} : to_rgb(theme.shade_900);
    auto& rects = scene.chrome_rects;
    push_popover_shadow(rects, bounds, scale);
    push_box(rects, bounds, background, 1.0f, 8.0f * scale);
    const float arrow_y = flip ? bounds.y1 + 7.0f * scale : bounds.y0 - 7.0f * scale;
    if (arrow_y >= viewport.y0 && arrow_y <= viewport.y1) {
        push_popover_arrow(rects, bounds, anchor.center_x(), flip, background, scale, 7);
    }
    float top = y + pad_y;
    for (const auto line : lines) {
        push_label_in(scene.chrome_glyphs, scene.chrome_text_runs, font, line,
            {x + pad_x, top, x + width - pad_x, top + line_height}, font_size, foreground,
            theme.is_light ? 0.92f : 1.0f, false, TextFontRole::Body, TextWeight::Medium);
        top += line_height;
    }
}

preview::PaneRect project_selected_nodes_bounds(
    const GraphSceneGeometry& geometry, const GraphStore& store, const Viewport& viewport
) noexcept {
    preview::PaneRect bounds;
    for (const size_t i : store.selected_node_indices()) {
        if (i >= geometry.nodes().size()) continue;
        const auto& box = geometry.nodes()[i].box;
        const preview::PaneRect node{
            static_cast<float>(viewport.world_to_screen_x(box.x)),
            static_cast<float>(viewport.world_to_screen_y(box.y)),
            static_cast<float>(viewport.world_to_screen_x(box.x + box.width)),
            static_cast<float>(viewport.world_to_screen_y(box.y + box.height)),
        };
        if (!node.valid()) continue;
        if (!bounds.valid()) {
            bounds = node;
        } else {
            bounds = {std::min(bounds.x0, node.x0), std::min(bounds.y0, node.y0),
                std::max(bounds.x1, node.x1), std::max(bounds.y1, node.y1)};
        }
    }
    return bounds;
}

FrameScene build_frame_scene(
    const GraphSceneGeometry& geometry,
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome,
    const FontAtlas& font,
    uint32_t viewport_w,
    uint32_t viewport_h
) {
    FrameScene scene;
    scene.viewport_width = viewport_w;
    scene.viewport_height = viewport_h;
    const float vw = static_cast<float>(viewport_w);
    const float vh = static_cast<float>(viewport_h);
    scene.canvas_bounds = chrome.canvas_bounds;
    const auto canvas = scene.canvas_bounds.value_or(
        preview::PaneRect{0.0f, kTopBarHeight, vw, std::max(kTopBarHeight, vh - kBottomBarHeight)});

    const ThemePalette& theme = chrome.theme;

    scene.grid_pc.viewport_w = vw;
    scene.grid_pc.viewport_h = vh;
    const double physical_zoom = std::max(0.001, viewport.zoom);
    const double pitch = 16.0 * physical_zoom;
    scene.grid_pc.pitch = static_cast<float>(pitch);
    scene.grid_pc.dot_radius = static_cast<float>(0.5 * physical_zoom);
    // The SVG circle center cancels the pattern's negative radius offset. The viewport
    // already includes the canvas origin, monitor DPI, and renderer page zoom.
    scene.grid_pc.center_x = static_cast<float>(canvas.x0 + std::fmod(viewport.x - canvas.x0, pitch));
    scene.grid_pc.center_y = static_cast<float>(canvas.y0 + std::fmod(viewport.y - canvas.y0, pitch));
    scene.grid_pc.top_bar_h = canvas.y0;
    scene.grid_pc.bottom_bar_h = vh - canvas.y1;
    scene.grid_pc.bg_rgba[0] = theme.chain_editor_bg.r;
    scene.grid_pc.bg_rgba[1] = theme.chain_editor_bg.g;
    scene.grid_pc.bg_rgba[2] = theme.chain_editor_bg.b;
    scene.grid_pc.bg_rgba[3] = 1.0f;
    scene.grid_pc.dot_rgba[0] = theme.grid_dot_color.r;
    scene.grid_pc.dot_rgba[1] = theme.grid_dot_color.g;
    scene.grid_pc.dot_rgba[2] = theme.grid_dot_color.b;
    scene.grid_pc.dot_rgba[3] = 1.0f;
    scene.window_bg_rgba[0] = theme.window_bg.r;
    scene.window_bg_rgba[1] = theme.window_bg.g;
    scene.window_bg_rgba[2] = theme.window_bg.b;
    scene.window_bg_rgba[3] = 1.0f;
    if (chrome.canvas_bounds && !chrome.hide_canvas_controls) {
        scene.grid_pc.canvas_bounds[0] = canvas.x0;
        scene.grid_pc.canvas_bounds[1] = canvas.y0;
        scene.grid_pc.canvas_bounds[2] = canvas.x1;
        scene.grid_pc.canvas_bounds[3] = canvas.y1;
        scene.grid_pc.surround_rgb[0] = theme.window_bg.r;
        scene.grid_pc.surround_rgb[1] = theme.window_bg.g;
        scene.grid_pc.surround_rgb[2] = theme.window_bg.b;
        scene.grid_pc.canvas_radius = 8.0f * chrome.dpi_scale; // ReactFlowBox's .5rem radius.
    }
    scene.edge_pc.viewport_w = vw;
    scene.edge_pc.viewport_h = vh;
    scene.edge_pc.underlay_rgba[0] = theme.bg_700.r;
    scene.edge_pc.underlay_rgba[1] = theme.bg_700.g;
    scene.edge_pc.underlay_rgba[2] = theme.bg_700.b;
    scene.edge_pc.underlay_rgba[3] = 1.0f;

    // Stock ExecutionContext clears nodeStatusMap when READY and keeps preview renders out of
    // chain-execution wire styling.
    const bool exec_active = chrome.node_timing_current
        && !exec.frame_preview
        && !exec.node_progress.empty()
        && (exec.exec_status == ExecutionStatus::Running
            || exec.exec_status == ExecutionStatus::Paused
            || exec.exec_status == ExecutionStatus::Killing);
    const bool exec_paused = (exec.exec_status == ExecutionStatus::Paused);
    const float wrapped_phase = chrome.animation_phase - std::floor(chrome.animation_phase);
    const int dash_step = std::clamp(static_cast<int>(std::floor(wrapped_phase * 5.0f + 1e-5f)), 0, 4);
    const float running_dash_offset = static_cast<float>(20 - 4 * dash_step);

    const float z = static_cast<float>(viewport.zoom);
    const float spinner_border = snapped_css_border(2.0f, chrome.dpi_scale) * z;
    const auto& store_nodes = store.nodes();
    const auto& store_edges = store.edges();
    const auto& geom_nodes = geometry.nodes();
    const auto& in_ports = geometry.input_ports();
    const auto& out_ports = geometry.output_ports();

    const auto canvas_boundary = [&] {
        return CanvasPreviewInsertion{
            .rect_count = scene.canvas_rects.size(),
            .glyph_count = scene.canvas_glyphs.size(),
            .text_run_count = scene.canvas_text_runs.size(),
            .edge_count = scene.canvas_edges.size(),
        };
    };
    const auto finish_canvas_layer = [&] { scene.canvas_z_layers.push_back(canvas_boundary()); };
    std::optional<Rgb> colliding_edge_color;
    const bool show_unlink_button = shows_edge_unlink_button(store, chrome);

    const auto append_unlink_button = [&](const EdgeGeometryEntry& edge, Rgb fill, float alpha) {
        const preview::PaneRect btn = project_edge_unlink_button(edge.center_x, edge.center_y, viewport);
        if (!btn.valid() || btn.x1 < canvas.x0 || btn.x0 > canvas.x1
            || btn.y1 < canvas.y0 || btn.y0 > canvas.y1) return;

        if (chrome.hovered_edge_unlink) {
            for (float& ch : fill) ch = std::min(1.0f, ch * 1.15f + 0.08f);
        }
        const Rgb border_col = theme_card_border(theme);
        const float radius = btn.width() * 0.5f;
        push_box(scene.canvas_rects, btn, fill, alpha, radius, border_col, 2.0f * z);
        const auto ink = theme.is_light ? theme.shade_800 : RgbaColor{1.0f, 1.0f, 1.0f, 0.92f};
        append_stock_icon(scene.canvas_glyphs, font, "TbUnlink", icon_box(btn, 20.0f * z),
            {ink.r, ink.g, ink.b, ink.a * alpha});
        // A stock unlink button belongs to its SVG edge group. Later wires can cover it.
        finish_canvas_layer();
    };

    const auto append_edge = [&](const EdgeGeometryEntry& eg) {
        if (eg.edge_index >= store_edges.size()
            || eg.src_node_index >= store_nodes.size()
            || eg.dst_node_index >= store_nodes.size()) {
            return;
        }
        const float sx = static_cast<float>(viewport.world_to_screen_x(eg.sx));
        const float sy = static_cast<float>(viewport.world_to_screen_y(eg.sy));
        const float c1x = static_cast<float>(viewport.world_to_screen_x(eg.c1x));
        const float c1y = static_cast<float>(viewport.world_to_screen_y(eg.c1y));
        const float c2x = static_cast<float>(viewport.world_to_screen_x(eg.c2x));
        const float c2y = static_cast<float>(viewport.world_to_screen_y(eg.c2y));
        const float tx = static_cast<float>(viewport.world_to_screen_x(eg.tx));
        const float ty = static_cast<float>(viewport.world_to_screen_y(eg.ty));

        const EdgeRecord& e = store_edges[eg.edge_index];
        const bool edge_selected = chrome.is_edge_selected(e.id);
        const bool edge_hovered = (!chrome.hovered_edge_id.empty() && e.id == chrome.hovered_edge_id);
        const bool edge_colliding = !chrome.colliding_edge_id.empty() && e.id == chrome.colliding_edge_id;
        const auto& source_state = geometry.card_state(eg.src_node_index);
        const bool disabled = source_state.mode.effectively_disabled();
        const NodeGeometryEntry& source = geom_nodes[eg.src_node_index];
        uint32_t mask = source_state.breakpoint_type_mask;
        if (!source.is_breakpoint && eg.src_row >= 0) {
            mask = socket_fact(source_state,
                out_ports[source.output_begin + static_cast<uint32_t>(eg.src_row)], PortDirection::Output).type;
        }
        if ((mask == kTypeUnknown || (mask & kTypeAny) != 0u) && geom_nodes[eg.dst_node_index].is_breakpoint) {
            mask = geometry.card_state(eg.dst_node_index).breakpoint_type_mask;
        }
        Rgb color = type_color(mask, theme);
        if (edge_colliding) colliding_edge_color = color;
        const float alpha = disabled ? 0.5f : 1.0f;
        if (edge_selected) {
            for (float& channel : color) channel *= 0.6f;
        }

        // Cull edges far outside the screen
        const bool draw_unlink_button = edge_hovered && show_unlink_button;
        const float pad_dip = draw_unlink_button ? static_cast<float>(kEdgeUnlinkButtonRadiusDip) : 8.0f;
        const float pad_px = std::max(pad_dip * z, 16.0f);
        const float min_ex = static_cast<float>(viewport.world_to_screen_x(eg.min_x)) - pad_px;
        const float max_ex = static_cast<float>(viewport.world_to_screen_x(eg.max_x)) + pad_px;
        const float min_ey = static_cast<float>(viewport.world_to_screen_y(eg.min_y)) - pad_px;
        const float max_ey = static_cast<float>(viewport.world_to_screen_y(eg.max_y)) + pad_px;
        if (max_ex < canvas.x0 || min_ex > canvas.x1 || max_ey < canvas.y0 || min_ey > canvas.y1) {
            return;
        }

        const float normal_half_w = edge_hovered ? 2.0f : 1.0f;
        float half_w = edge_colliding ? 4.0f : normal_half_w;
        if (!chrome.edge_collision_poses.empty()) {
            const auto pose = std::ranges::lower_bound(chrome.edge_collision_poses, eg.edge_index,
                {}, &UiChromeState::EdgeCollisionPose::edge_index);
            if (pose != chrome.edge_collision_poses.end() && pose->edge_index == eg.edge_index) {
                half_w = std::lerp(normal_half_w, 4.0f, pose->amount);
            }
        }
        EdgeDashSpec dash{};
        if (exec_active) {
            const NodeExecStatus source_status = resolve_edge_node_status(
                exec.node_progress, store_nodes[eg.src_node_index].id
            );
            const NodeExecStatus target_status = resolve_edge_node_status(
                exec.node_progress, store_nodes[eg.dst_node_index].id
            );
            const EdgeExecPaint paint = resolve_edge_exec_paint(
                source_status, target_status, exec_paused, chrome.animate_chain
            );
            if (paint.kind != EdgeExecPaintKind::Solid) {
                dash.px_per_graph = std::max(z, 1e-4f);
                dash.underlay_half_width_px = paint.show_underlay
                    ? ((edge_hovered ? 2.0f : 1.0f) * z)
                    : 0.0f;
                dash.dash_offset_graph = (paint.kind == EdgeExecPaintKind::Running)
                    ? running_dash_offset
                    : 0.0f;
                dash.dash_length_graph = kStockEdgeDashLengthGraph;
            }
        }
        push_cubic_bezier_edge(
            scene.canvas_edges, sx, sy, c1x, c1y, c2x, c2y, tx, ty, eg.is_straight,
            half_w * z, color[0], color[1], color[2], alpha, dash
        );
        if (draw_unlink_button) append_unlink_button(eg, color, alpha);
    };
    const auto selected_edges = chrome.selected_edge_ids();
    const bool has_edge_elevation = store.has_selection() || !selected_edges.empty();
    const auto append_edge_layer = [&](bool elevated) {
        const size_t start = scene.canvas_edges.size();
        for (const EdgeGeometryEntry& path : geometry.edges()) {
            if (elevated == (has_edge_elevation && edge_is_elevated(path, store, selected_edges))) {
                append_edge(path);
            }
        }
        if (scene.canvas_edges.size() != start
            && (scene.canvas_z_layers.empty() || scene.canvas_edges.size() != scene.canvas_z_layers.back().edge_count)) {
            finish_canvas_layer();
        }
    };
    append_edge_layer(false);

    bool elevated_wires_added = false;
    const auto append_elevated_wires = [&] {
        elevated_wires_added = true;
        if (has_edge_elevation) append_edge_layer(true);
        if (!chrome.connection_draft.active) return;
        const auto& draft = chrome.connection_draft;
        if (const auto anchor_pos = resolve_port_screen_position(geometry, store, viewport, draft.anchor);
            anchor_pos.has_value()) {
            const float ax = anchor_pos->first;
            const float ay = anchor_pos->second;
            const float sx = (draft.anchor.direction == PortDirection::Output) ? ax : draft.cursor_x;
            const float sy = (draft.anchor.direction == PortDirection::Output) ? ay : draft.cursor_y;
            const float tx = (draft.anchor.direction == PortDirection::Output) ? draft.cursor_x : ax;
            const float ty = (draft.anchor.direction == PortDirection::Output) ? draft.cursor_y : ay;

            const float offset = static_cast<float>(standard_bezier_control_offset((tx - sx) / z)) * z;
            constexpr Rgb draft_color = rgb(0xb1b1b7);
            push_bezier_edge(scene.canvas_edges, sx, sy, tx, ty, offset, 0.5f * z,
                draft_color[0], draft_color[1], draft_color[2], 1.0f);
            finish_canvas_layer();
        }
    };

    std::optional<SliderValueTooltip> slider_tooltip;
    const auto& hover = chrome.hovered_inline_control;
    const auto* field_hover = hover && hover->input_id && !hover->maximized && hover->document_id == store.document_id()
        ? &*hover : nullptr;
    const OutputActivity activity{chrome.node_timing_current ? &exec : nullptr,
        chrome.individual_output_sources};
    const bool can_create_viewer = store.envelope().can_edit_and_save() && image_viewer_available(catalog);
    // 2. Nodes (frustum-culled BEFORE any label/value string formatting or JSON preview work)
    const float title_px = kNodeTitleTextSize * z;
    const float corner = 8.0f * z;

    for (size_t i : geometry.node_paint_order()) {
        const NodeGeometryEntry& entry = geom_nodes[i];
        if (entry.box.node_index >= store_nodes.size()) continue;
        // At z=1000, React Flow places the elevated edge SVGs, the connection SVG,
        // and then the selected nodes in DOM order.
        if (!elevated_wires_added && store_nodes[i].selected) append_elevated_wires();

        const NodeWorldBox& box = entry.box;
        const float sx0 = static_cast<float>(viewport.world_to_screen_x(box.x));
        const float sy0 = static_cast<float>(viewport.world_to_screen_y(box.y));
        const float sx1 = static_cast<float>(viewport.world_to_screen_x(box.x + box.width));
        const float sy1 = static_cast<float>(viewport.world_to_screen_y(box.y + box.height));

        // Screen-space frustum cull FIRST: zero schema lookups or string/value formatting for offscreen nodes.
        const float socket_overhang = std::max(16.0f, 12.0f * z);
        if (sx1 + socket_overhang < canvas.x0 || sx0 - socket_overhang > canvas.x1
            || sy1 + socket_overhang < canvas.y0 || sy0 - socket_overhang > canvas.y1) {
            continue;
        }

        const NodeRecord& n = store_nodes[entry.box.node_index];
        if (is_note_schema(n.schema_id)) {
            float scroll_y_css = 0.0f;
            if (const auto sit = chrome.note_scroll_offsets.find(n.id); sit != chrome.note_scroll_offsets.end()) {
                scroll_y_css = std::max(0.0f, sit->second);
            }
            const int hovered_link = (chrome.hovered_note_link && chrome.hovered_note_link->node_id == n.id)
                ? static_cast<int>(chrome.hovered_note_link->link_index)
                : -1;
            const int focused_link = (chrome.focused_note_link && chrome.focused_note_link->node_id == n.id)
                ? static_cast<int>(chrome.focused_note_link->link_index)
                : -1;
            const auto tints = chrome.note_mode_button_tints.find(n.id);
            append_note_node(
                scene, entry, n, viewport, catalog, font,
                chrome.editing_note_node_id == n.id,
                scroll_y_css,
                hovered_link,
                focused_link,
                chrome.scrolling_note_node_id == n.id,
                chrome.presented_node_selection(n),
                tints != chrome.note_mode_button_tints.end() ? &tints->second : nullptr
            );
            finish_canvas_layer();
            continue;
        }
        const auto& state = geometry.card_state(box.node_index);
        const bool disabled = state.mode.effectively_disabled();

        if (entry.is_breakpoint) {
            const float cx = 0.5f * (sx0 + sx1);
            const float cy = 0.5f * (sy0 + sy1);
            const bool bp_hovered = !chrome.hovered_breakpoint_node_id.empty()
                && chrome.hovered_breakpoint_node_id == n.id;
            const float radius = static_cast<float>(bp_hovered ? kBreakpointHoverRadiusDip : kBreakpointRadiusDip) * z;
            Rgb fill = type_color(state.breakpoint_type_mask, theme);
            const float bp_alpha = disabled ? 0.5f : 1.0f;
            Rgb bp_border{};
            float bp_border_w = 0.0f;
            if (n.selected) {
                for (float& ch : fill) ch *= 0.82f;
                bp_border = to_rgb(theme.accent);
                bp_border_w = std::max(1.5f * z, 1.0f);
            }
            push_box(
                scene.canvas_rects,
                {cx - radius, cy - radius, cx + radius, cy + radius},
                fill, bp_alpha, radius, bp_border, bp_border_w
            );
            finish_canvas_layer();
            continue;
        }

        const NodeSchema* schema = catalog.find(n.schema_id);

        const auto header_accent = node_header_accent(catalog, n, schema, disabled);
        const float ar = header_accent[0], ag = header_accent[1], ab = header_accent[2];

        const float bw = entry.card_border * z;
        const float header_bottom = sy0 + bw + static_cast<float>(box.header_h) * z;
        const float header_rule_top = header_bottom - kNodeHeaderRuleHeight * z;
        const Rgb accent{ar, ag, ab};
        const Rgb card_body = theme_card_body(theme);
        const Rgb card_header = theme_card_header(theme, disabled);
        const Rgb card_text = theme_card_text(theme);
        const float selection = chrome.presented_node_selection(n);
        const auto prog_it = chrome.node_timing_current ? exec.node_progress.find(n.id) : exec.node_progress.end();
        const NodeExecStatus nstat = (prog_it != exec.node_progress.end())
            ? prog_it->second.status : NodeExecStatus::NotExecuting;
        const bool preview_failure = chrome.preview_failures().contains(n.id);
        RgbaColor border = node_selection_color(theme.node_border_color, accent, selection);
        if (!chrome.colliding_node_id.empty() && n.id == chrome.colliding_node_id) {
            const Rgb color = colliding_edge_color.value_or(to_rgb(theme.accent));
            border = {color[0], color[1], color[2], 1.0f};
        } else if (preview_failure) {
            const Rgb color = rgb(0xe53e3e);
            border = {color[0], color[1], color[2], 1.0f};
        }
        const float alpha = disabled ? 0.75f : 1.0f;
        const preview::PaneRect card{sx0, sy0, sx1, sy1};

        push_rect(scene.canvas_rects, sx0, sy0 + 4.0f * z, sx1, sy1 + 6.0f * z,
            0.0f, 0.0f, 0.0f, 0.16f, 0, 0, 0, 0, corner, 0.0f, 7.0f * z);
        push_rect(scene.canvas_rects, card.x0, card.y0, card.x1, card.y1,
            card_header[0], card_header[1], card_header[2], alpha,
            border.r, border.g, border.b, border.a * alpha, corner, bw);
        push_card_header(scene.canvas_rects, {sx0 + bw, sy0 + bw, sx1 - bw, header_bottom},
            accent, card_body, alpha, std::max(corner - bw, 0.0f));
        push_box(scene.canvas_rects, {sx0 + bw, header_rule_top, sx1 - bw, header_bottom},
            accent, alpha);

        {
            const bool renaming = chrome.renaming_header_id() == n.id;
            const std::string title = renaming ? std::string{} : node_header_label(n, schema);
            const float title_width = measure_node_header_text_width(title, title_px, font);
            const float key_size = kNodeKeyInfoTextSize * z;
            const auto header = project_node_header_layout(entry, viewport, title_width, renaming,
                renaming ? 0.0f : measure_node_header_text_width(state.key_info, key_size, font, TextWeight::Medium));
            const auto ink = stock_card_label_ink(theme);
            const auto text_color = to_rgb(ink);
            const float header_alpha = ink.a * alpha;
            const float cx = header.chevron.center_x(), cy = header.chevron.center_y();
            const float half = 6.0f * z;
            if (!chrome.documentation_valid.has_value()) {
                append_stock_icon(scene.canvas_glyphs, font, entry.is_collapsed ? "ChevronRightIcon" : "ChevronDownIcon",
                    {cx - half, cy - half, cx + half, cy + half}, {ink.r, ink.g, ink.b, header_alpha});
            }
            const bool has_icon = schema && find_stock_icon(schema->icon);
            const auto icon = has_icon ? std::string_view(schema->icon) : std::string_view{"BsQuestionDiamond"};
            const auto icon_color = node_selection_color(theme.node_icon_color, accent,
                has_icon ? selection : static_cast<float>(n.selected));
            append_stock_icon(scene.canvas_glyphs, font, icon, header.icon,
                {icon_color.r, icon_color.g, icon_color.b, icon_color.a * alpha});
            if (!renaming) {
                push_label(scene, font, title, header.title, title_px, text_color,
                    header_alpha * (disabled ? 0.5f : 1.0f), true, TextFontRole::Heading, TextWeight::Bold,
                    TextEllipsisMode::None);
                push_label(scene, font, state.key_info, header.key_info, key_size, text_color, header_alpha, false,
                    TextFontRole::Body, TextWeight::Medium, TextEllipsisMode::None);
            }
        }
        if (entry.has_progress_row && prog_it != exec.node_progress.end()) {
            const auto bounds = project_node_progress_row(entry, viewport);
            if (bounds.y1 > canvas.y0 && bounds.y0 < canvas.y1 && bounds.x1 > canvas.x0 && bounds.x0 < canvas.x1) {
                const float radius = entry.is_collapsed ? std::max(corner - bw, 0.0f) : 0.0f;
                append_node_progress_row(scene, font, bounds, prog_it->second, exec,
                    chrome, accent, card_body, theme, z, alpha, radius);
            }
        }

        auto paint_row = [&](const preview::PaneRect& row) {
            if (row.valid()) {
                push_box(scene.canvas_rects, {row.x0 + bw, row.y0, row.x1 - bw, row.y1}, card_body, alpha);
            }
        };
        std::span<const UiChromeState::SocketHoverPose> socket_poses;
        if (!entry.is_collapsed && !chrome.socket_hover_poses.empty()) {
            const auto range = std::ranges::equal_range(chrome.socket_hover_poses, box.node_index, {},
                &UiChromeState::SocketHoverPose::node_index);
            socket_poses = {range.begin(), range.end()};
        }
        std::span<const UiChromeState::SocketValidityPose> validity_poses;
        if (!entry.is_collapsed && !chrome.socket_validity_poses.empty()) {
            const auto range = std::ranges::equal_range(chrome.socket_validity_poses, box.node_index, {},
                &UiChromeState::SocketValidityPose::node_index);
            validity_poses = {range.begin(), range.end()};
        }
        auto paint_socket = [&](const NodeGeometryPort& port, PortDirection direction) {
            if (!is_port_exposed(entry, port)) return;
            const bool hovered = chrome.hovered_port
                && port_ref_matches(*chrome.hovered_port, n.id, port.port_id, direction);
            float hover_amount = hovered ? 1.0f : 0.0f;
            const auto same_port = [&](const auto& sample) {
                return sample.port_id == port.port_id && sample.direction == direction;
            };
            const auto pose = std::ranges::find_if(socket_poses, same_port);
            if (pose != socket_poses.end()) hover_amount = pose->amount;
            const auto& draft = chrome.connection_draft;
            const auto fade = std::ranges::find_if(validity_poses, same_port);
            const float invalid_amount = fade != validity_poses.end()
                ? chrome.socket_invalidity_amounts[fade->motion_index]
                : static_cast<float>(!entry.is_collapsed && !draft.socket_is_valid(box.node_index, n.id, port.port_id, direction));
            const float x = static_cast<float>(viewport.world_to_screen_x(port_world_x(box, direction)));
            const float y = static_cast<float>(viewport.world_to_screen_y(port_world_y(entry, &port)));
            push_socket(scene.canvas_rects, x, y, z, direction, socket_fact(state, port, direction),
                theme, disabled ? alpha * 0.75f : alpha, port.is_connected, entry.is_collapsed, hover_amount, invalid_amount);
        };

        for (uint32_t k = 0; k < entry.input_count; ++k) {
            const NodeGeometryPort& port = in_ports[entry.input_begin + k];
            const auto layout = project_node_input_layout(entry, port, viewport);
            if (!port.grouped_row_follower) paint_row(layout.row);
            paint_socket(port, PortDirection::Input);
            if (!layout.row.valid()) continue;
            const InputSchema* input = schema ? &schema->inputs[port.schema_port_index] : nullptr;
            const bool grouped_icons = port.field_presentation == InputFieldPresentation::GroupedIcons;
            if (input && port.field_presentation == InputFieldPresentation::Regular
                && layout.field.valid() && is_inline_checkbox(*input)) {
                const bool editable = !port.is_connected && !n.is_locked && store.envelope().can_edit_and_save();
                const bool hovered = chrome.hovered_checkbox
                    && port_ref_matches(*chrome.hovered_checkbox, n.id, input->id, PortDirection::Input);
                const auto* value = resolve_effective_input_value(*schema, n.input_data, input->id);
                append_inline_checkbox_field(scene, font, *input, value, layout.field, z, editable, hovered, theme, alpha);
                continue;
            }
            const bool slider = input && input->kind == "slider" && layout.field.valid();
            if (layout.label.valid() && !slider) {
                if (port.field_presentation == InputFieldPresentation::ConversionPair) {
                    if (!append_stock_icon(scene.canvas_glyphs, font, "IoMdArrowForward", layout.label,
                        {card_text[0], card_text[1], card_text[2], alpha})) {
                        push_label(scene, font, "→", layout.label, 16.0f * z, card_text, alpha, false);
                    }
                } else {
                    const std::string fallback = input ? std::string{} : "Input " + std::to_string(port.port_id);
                    const auto caption = input ? node_input_caption(*schema, n, port, layout) : NodeInputCaption{fallback, false};
                    const bool stacked = layout.field.valid() && layout.label.y1 <= layout.field.y0;
                    const bool generic = input && input->kind == "generic";
                    const auto* data = port.schema_port_index < state.input_sockets.size()
                        ? &state.input_sockets[port.schema_port_index] : nullptr;
                    std::array<TypeTagView, 3> tags{};
                    const size_t tag_count = input && !grouped_icons
                        ? collect_input_tags(tags, *input, data, chrome.optional_input_label, stacked) : 0u;
                    const bool editing = generic && chrome.renaming_input_id == input->id && chrome.renaming_node_id == n.id;
                    const auto overflow = generic && is_nameable_image_input(*schema, input->id)
                        ? TextEllipsisMode::CssEnd : TextEllipsisMode::None;
                    append_input_label(scene, font, layout.label, caption.text, std::span(tags).first(tag_count),
                        caption.hint, stacked, data && !grouped_icons && data->conditionally_inactive, theme, z, alpha, overflow, editing);
                }
            }
            if (input && layout.field.valid()) {
                const bool editable = !port.is_connected && !n.is_locked && store.envelope().can_edit_and_save();
                const bool hovered = editable && field_hover && field_hover->input_id == input->id
                    && field_hover->node_id == n.id;
                if (input->kind == "text") {
                    std::string_view value;
                    if (port.is_connected) {
                        value = state.connected_value_display(port.schema_port_index);
                    } else {
                        const auto* saved = resolve_effective_input_value(*schema, n.input_data, input->id);
                        if (saved && saved->is_string()) value = saved->as_string();
                    }
                    append_inline_text_field(scene, font, *input, value, layout, z, editable, theme, alpha);
                    if (input->multiline && !is_note_schema(n.schema_id) && store.envelope().can_edit_and_save()) {
                        append_widget_resize_grip(scene.canvas_rects,
                            layout_widget_resize_handles(layout, NodeWidgetKind::MultilineInput, n.is_locked, z),
                            theme.fg_300, alpha);
                    }
                    continue;
                }
                if (input->kind == "file" || input->kind == "directory") {
                    const auto display = resolve_path_field_display(
                        *schema, n, *input, port.schema_port_index, port.is_connected, state);
                    const bool directory = input->kind == "directory";
                    const std::string_view cue = directory ? chrome.directory_input_placeholder : chrome.file_input_placeholder;
                    append_inline_path_field(scene, font, directory, display.display_text, cue,
                        layout, z, editable, theme, alpha);
                    continue;
                }
                const JsonValue* effective = port.is_connected ? nullptr
                    : resolve_effective_input_value(*schema, n.input_data, input->id);
                if (input->kind == "color") {
                    append_inline_color_swatch(scene, font, *input, effective, layout.field, z,
                        layout.control_border_px, theme, alpha);
                    continue;
                }
                if (port.field_presentation != InputFieldPresentation::Regular)
                    effective = grouped_dropdown_value(*input, effective);
                if (editable && input->kind == "dropdown") {
                    if (const auto* preview = chrome.provisional_select_value(store.document_id(), n.id, input->id)) effective = preview;
                }
                std::string_view invalid_number;
                if (editable && input->kind == "number") {
                    if (const auto* invalid = chrome.find_number_draft({store.document_id(), n.id, input->id});
                        invalid && invalid->matches_effective(effective)) invalid_number = invalid->text;
                }
                JsonValue draft;
                if (port.is_connected && (input->kind == "number" || slider)) {
                    if (const auto number = state.connected_number(port.schema_port_index)) {
                        draft = JsonValue(*number);
                        effective = &draft;
                    }
                }
                if (slider) {
                    const auto display = resolve_inline_slider_display(chrome, store.document_id(), n.id, *input, effective, editable);
                    invalid_number = display.invalid_number;
                    const double value = display.value;
                    if (display.has_draft && std::isfinite(value)) {
                        draft = JsonValue(value);
                        effective = &draft;
                    }
                    const bool inactive = port.schema_port_index < state.input_sockets.size()
                        && state.input_sockets[port.schema_port_index].conditionally_inactive;
                    if (hovered && !field_hover->is_dropdown && layout.label.valid()) {
                        if (const auto fraction = slider_fraction_for_value(*input, value)) {
                            const auto thumb = slider_thumb_bounds(layout.label, *fraction, z, display.pointer_drag);
                            slider_tooltip = SliderValueTooltip{thumb,
                                format_number_for_input(*input, value) + input->unit};
                        }
                    }
                    if (input->slider_note.empty()) {
                        append_inline_slider_track(scene, font, *input, value, layout, z, editable, inactive, theme, alpha);
                    } else {
                        append_slider_with_note(scene, font, *input, layout, value, z, editable, inactive, theme, alpha);
                    }
                    append_slider_endpoints(scene, font, *input, layout, z, theme, alpha);
                }
                if (is_inline_input(*input)) {
                    const auto enabled = state.option_flags_for(port.schema_port_index, input->options.size());
                    std::span<const GroupedChoicePose> poses;
                    if (!chrome.grouped_choice_poses.empty() && input->kind == "dropdown") {
                        const auto matching = std::ranges::equal_range(chrome.grouped_choice_poses,
                            std::pair{entry.box.node_index, input->id}, {}, [](const GroupedChoicePose& pose) {
                                return std::pair{pose.node_index, pose.input_id};
                            });
                        poses = {matching.begin(), matching.end()};
                    }
                    append_inline_input_field(scene, font, *input, effective, layout, z, editable, theme,
                        alpha, grouped_icons, enabled, invalid_number, /*modal=*/false, hovered && field_hover->is_dropdown, poses);
                } else {
                    append_fallback_inline_field(scene, font, *input, effective, layout.field, z, alpha, theme);
                }
            }
        }
        const InlinePreviewVisual* card_preview = nullptr;
        WidgetResizeLayout image_resize{};
        for (uint32_t k = 0; k < entry.optional_button_count; ++k) {
            const auto& button = geometry.optional_input_buttons()[entry.optional_button_begin + k];
            const auto row = project_port_rect(box, button.row, viewport);
            push_box(scene.canvas_rects, {row.x0 + bw, row.y0, row.x1 - bw, row.y1}, card_header, alpha);
        }
        for (uint32_t k = 0; k < entry.optional_button_count; ++k) {
            const auto& button = geometry.optional_input_buttons()[entry.optional_button_begin + k];
            const auto bounds = project_optional_input_button(entry, button, viewport);
            push_box(scene.canvas_rects, bounds, card_body, alpha, 8.0f * z);
            append_stock_icon(scene.canvas_glyphs, font, "IoAddOutline", icon_box(bounds, kChakraRem * z),
                {card_text[0], card_text[1], card_text[2], alpha});
        }
        if (schema) for (uint32_t k = 0; k < entry.input_group_button_count; ++k) {
            const auto& button = geometry.input_group_buttons()[entry.input_group_button_begin + k];
            const auto& group = schema->input_group_controls[button.schema_index];
            const auto bounds = project_input_group_button(entry, button, viewport);
            const bool enabled = !n.is_locked && !button.all_connected && store.envelope().can_edit_and_save();
            const float opacity = alpha * (enabled ? 1.0f : 0.42f);
            const float x = bounds.center_x(), y = bounds.center_y();
            const auto draw = [&](const preview::PaneRect& rect, float radius, float border_width) {
                push_rect(scene.canvas_rects, rect.x0, rect.y0, rect.x1, rect.y1,
                    0, 0, 0, 0, card_text[0], card_text[1], card_text[2], opacity,
                    radius, border_width, 1.0f);
            };
            if (group.kind == InputGroupControlKind::Seed) {
                push_box(scene.canvas_rects, bounds, card_body, opacity, 7.0f * z, to_rgb(theme.input_border), z);
                // SeedGroup.tsx's HiOutlineRefresh at the md button's 1rem icon size
                append_stock_icon(scene.canvas_glyphs, font, "HiOutlineRefresh", icon_box(bounds, kChakraRem * z),
                    {card_text[0], card_text[1], card_text[2], opacity});
            } else {
                const auto row = project_port_rect(box, button.row, viewport);
                const float line = z;
                const float reach = 7.0f * z;
                push_box(scene.canvas_rects, {x - reach, row.y0 + 8.0f * z, x + line, row.y0 + 9.0f * z},
                    card_text, opacity * 0.48f);
                push_box(scene.canvas_rects, {x, row.y0 + 8.0f * z, x + line, bounds.y0},
                    card_text, opacity * 0.48f);
                push_box(scene.canvas_rects, {x, bounds.y1, x + line, row.y1 - 8.0f * z},
                    card_text, opacity * 0.48f);
                push_box(scene.canvas_rects, {x - reach, row.y1 - 9.0f * z, x + line, row.y1 - 8.0f * z},
                    card_text, opacity * 0.48f);
                const auto* linked = geometry.linked_input_state(n.id, group.group_id);
                const float gap = linked && linked->linked ? 1.0f * z : 4.0f * z;
                draw({x - 3.0f * z, y - gap - 6.0f * z, x + 3.0f * z, y - gap + 2.0f * z}, 3.0f * z, z);
                draw({x - 3.0f * z, y + gap - 2.0f * z, x + 3.0f * z, y + gap + 6.0f * z}, 3.0f * z, z);
            }
        }
        for (uint32_t k = 0; k < entry.output_count; ++k) {
            const NodeGeometryPort& port = out_ports[entry.output_begin + k];
            if (port.label.valid()) {
                const auto layout = project_node_input_layout(entry, port, viewport);
                const auto& row = layout.row;
                paint_row(row);
                const auto& label = layout.label;
                const auto& preview = layout.field;
                const auto* output = schema ? &schema->outputs[port.schema_port_index] : nullptr;
                const bool tagged = output && output->kind == "tagged";
                const bool generic = output && output->kind == "generic";
                const auto* data = port.schema_port_index < state.output_sockets.size()
                    ? &state.output_sockets[port.schema_port_index] : nullptr;
                const std::string fallback = output ? std::string{} : "Output " + std::to_string(port.port_id);
                const std::string_view text = output ? std::string_view(output->label) : std::string_view(fallback);
                if (generic && data) {
                    const auto eye = data->image_eye && !chrome.documentation_valid.has_value() ? project_output_eye(entry, port, viewport) : preview::PaneRect{};
                    const bool enabled = !chrome.canvas_interaction_locked && data->eye_enabled(can_create_viewer);
                    const auto matches = [&](const std::optional<PortRef>& button) {
                        return button && button->port_id == port.port_id && button->node_id == n.id;
                    };
                    const bool hover = enabled && matches(chrome.hovered_output_eye)
                        && (!chrome.pressed_output_eye || matches(chrome.pressed_output_eye));
                    append_generic_output(scene, font, row, eye, text, *data, theme, entry.card_border, z, alpha,
                        enabled, hover);
                } else if (tagged) {
                    const float pad = (kNodeRowPadding + kNodeBorderWidth) * z;
                    const preview::PaneRect body{row.x0 + pad, label.y1, row.x1 - pad, row.y1 - kTaggedFooterPadding * z};
                    const auto* fact = tagged_port_fact(store, n, port.port_id);
                    append_tagged_output(scene, font, body, fact,
                        activity.loading(n.id), chrome.model_data_unavailable, theme, z, alpha,
                        spinner_border, chrome.node_spinner_step);
                } else if (preview.valid()) {
                    const auto background = theme.node_bg_color;
                    push_box(scene.canvas_rects, preview, to_rgb(background), alpha * background.a, 6.0f * z);
                    if (store.envelope().can_edit_and_save()) {
                        image_resize = layout_widget_resize_handles(layout, NodeWidgetKind::LargeImageOutput, n.is_locked, z);
                    }
                    const auto visual_it = std::find_if(chrome.inline_previews.begin(), chrome.inline_previews.end(),
                        [&](const InlinePreviewVisual& visual) {
                            return visual.node_index == box.node_index && visual.layout_output_id == port.port_id;
                        });
                    const InlinePreviewVisual* visual = visual_it != chrome.inline_previews.end()
                        ? &*visual_it : nullptr;
                    if (visual) card_preview = visual;
                    if (!visual || visual->draws.empty()) {
                        if ((!visual || visual->error.empty())
                            && ((visual && visual->loading) || activity.loading(n.id))) {
                            append_stock_spinner(scene, preview, theme, 24.0f * z, spinner_border,
                                alpha, chrome.node_spinner_step);
                        } else {
                            const std::string_view message = visual && !visual->error.empty()
                                ? std::string_view(visual->error) : chrome.image_unavailable;
                            append_view_off_label(scene, font, preview, message, theme, z, alpha);
                        }
                    }
                }
                if (!generic && data && (tagged || preview.valid())) {
                    append_output_heading(scene, font, label, text, *data, theme, z, alpha);
                } else if (!generic) {
                    push_label(scene, font, text, label, 16.0f * z, card_text, alpha, true);
                }
            }
            paint_socket(port, PortDirection::Output);
        }
        if (schema && entry.seek_rows.valid()) {
            if (const auto seek = inspect_frame_seek(store, catalog, chrome.seek_videos(), box.node_index)) {
                const bool readable = can_preview_video_source(store, *schema, box.node_index)
                    || can_preview_connected_clip(store, *schema, box.node_index);
                if (auto tip = append_frame_seek_controls(scene, font, project_frame_seek_controls(entry, viewport),
                        *seek, chrome, exec, n, store.document_id(), readable, z, alpha)) {
                    slider_tooltip = std::move(tip);
                }
            }
        }
        if (entry.vsview_pane.valid()) {
            const auto layout = project_vsview_card(entry, viewport);
            const auto it = std::ranges::lower_bound(chrome.vsview_previews, box.node_index, {}, &VsviewCardVisual::node_index);
            const auto* visual = it != chrome.vsview_previews.end() && it->node_index == box.node_index ? &*it : nullptr;
            const auto background = theme.window_bg;
            push_box(scene.canvas_rects, layout.pane, to_rgb(background), alpha * background.a, 6.0f * z);
            const std::string_view status = visual ? std::string_view(visual->status) : "Run to open vsview";
            if (visual && visual->draw) {
                auto insertion = canvas_boundary();
                insertion.first_draw = scene.preview_draws.size();
                insertion.draw_count = 1;
                scene.canvas_preview_insertions.push_back(insertion);
                finish_canvas_layer();
                auto draw = *visual->draw;
                draw.params.opacity = alpha;
                scene.preview_draws.push_back(draw);
                if (visual->focused) {
                    const auto& pane = layout.pane;
                    const auto& ink = theme.accent;
                    push_rect(scene.canvas_rects, pane.x0, pane.y0, pane.x1, pane.y1,
                        0.0f, 0.0f, 0.0f, 0.0f, ink.r, ink.g, ink.b, alpha * ink.a, 6.0f * z, 2.0f * z);
                }
                if (!status.empty()) {
                    const auto ink = stock_card_label_ink(theme);
                    push_label(scene, font, status, layout.status, 14.0f * z, to_rgb(ink), alpha * ink.a, false);
                }
            } else {
                append_view_off_label(scene, font, layout.pane, status, theme, z, alpha);
            }
            if (visual && visual->can_toggle) {
                append_preview_icon_button(scene.canvas_rects, scene.canvas_glyphs, font,
                    layout.toggle, z, alpha, theme, visual->maximized ? "MdFullscreenExit" : "MdOpenInFull",
                    false, visual->toggle_tint, 16.0f);
            }
        }
        if (card_preview) {
            const auto& draws = card_preview->draws;
            if (!draws.empty()) {
                auto insertion = canvas_boundary();
                insertion.first_draw = scene.preview_draws.size();
                insertion.draw_count = draws.size();
                scene.canvas_preview_insertions.push_back(insertion);
                finish_canvas_layer();
                scene.preview_draws.insert(scene.preview_draws.end(), draws.begin(), draws.end());
                const auto& preview_background = theme.node_bg_color;
                for (size_t i = insertion.first_draw; i < scene.preview_draws.size(); ++i) {
                    auto& params = scene.preview_draws[i].params;
                    params.theme_bg_color[0] = preview_background.r;
                    params.theme_bg_color[1] = preview_background.g;
                    params.theme_bg_color[2] = preview_background.b;
                    params.theme_bg_color[3] = preview_background.a;
                    params.theme_bg_from_scene = true;
                    if (card_preview->has_comparison_pictures) {
                        // ComparePicture centers a 20 CSS px checker repeat behind each image.
                        params.checker_size_px = 10.0f * z;
                        params.checker_centered_on_image = true;
                    }
                }
                auto& primary = scene.preview_draws[insertion.first_draw].params;
                if (primary.backdrop == preview::PreviewBackdrop::Theme
                    || primary.backdrop == preview::PreviewBackdrop::Checker
                    || primary.backdrop == preview::PreviewBackdrop::DarkChecker) {
                    // The canvas already painted the pane over the node body. B in a comparison
                    // still has its own background over A, with the same theme token and alpha.
                    primary.draw_empty_background = false;
                }
                append_preview_icon_button(scene.canvas_rects, scene.canvas_glyphs, font,
                    card_preview->backdrop_button, z, alpha, theme, "MdContrast", true, card_preview->backdrop_tint);
                append_preview_icon_button(scene.canvas_rects, scene.canvas_glyphs, font,
                    card_preview->maximize_button, z, alpha, theme, "MdOpenInFull",
                    !card_preview->comparison.maximize.valid(), card_preview->maximize_tint);
                if (card_preview->has_comparison_pictures
                    && append_preview_comparison_captions(scene, font, draws.front().params,
                        card_preview->label_a, card_preview->label_b, z, true, alpha)) {
                    finish_canvas_layer();
                }
                append_preview_comparison_split(scene, card_preview->comparison_split, z, true, alpha);
            }
            append_preview_comparison_controls(scene, font, card_preview->comparison,
                card_preview->label_a, card_preview->label_b, z, chrome.dpi_scale, true, theme,
                alpha, card_preview->backdrop_tint, card_preview->swap_tint, card_preview->select_tints);
            if (!draws.empty() && card_preview->stale) {
                append_outdated_preview_badge(scene, font, draws.front().params.pane_rect,
                    chrome.image_outdated, theme, z, alpha);
            }
        }
        append_widget_resize_grip(scene.canvas_rects, image_resize, theme.fg_300, alpha);

        const NodeFooterTime* time = nullptr;
        if (!entry.is_collapsed && chrome.node_footer_times) {
            const auto it = chrome.node_footer_times->find(n.id);
            if (it != chrome.node_footer_times->end()) time = &it->second;
        }
        const auto badge = chrome.documentation_valid.has_value()
            ? (*chrome.documentation_valid ? NodeFooterBadge::Valid : NodeFooterBadge::Invalid)
            : node_footer_badge(state, entry.is_collapsed, nstat, exec.exec_status,
            preview_failure, activity.individually_running(n.id));
        auto footer = project_node_footer(entry, viewport, state.mode, badge,
            time ? measure_node_footer_timer_label(time->label, font, z) : 0.0f);
        if (chrome.documentation_valid.has_value()) footer.mode = {};
        append_card_footer(scene, font, theme, footer, state.mode, badge, time, z, alpha, spinner_border,
            chrome.node_spinner_step, chrome.focused_node_footer == box.node_index, chrome.pressed_node_footer == box.node_index);

        // Flush this card's rects, static base-atlas sprites, and shaped glyphs before any later card.
        finish_canvas_layer();
    }
    if (chrome.documentation_valid.has_value()) return scene;
    if (!elevated_wires_added) append_elevated_wires();

    // Chromium snaps a one-CSS-pixel border to device pixels before applying the graph transform.
    const float selection_border_px = std::max(1.0f, std::floor(chrome.dpi_scale));
    if (chrome.selection_marquee.active) {
        const float mx0 = std::clamp(std::min(chrome.selection_marquee.x0, chrome.selection_marquee.x1), canvas.x0, canvas.x1);
        const float mx1 = std::clamp(std::max(chrome.selection_marquee.x0, chrome.selection_marquee.x1), canvas.x0, canvas.x1);
        const float my0 = std::clamp(std::min(chrome.selection_marquee.y0, chrome.selection_marquee.y1), canvas.y0, canvas.y1);
        const float my1 = std::clamp(std::max(chrome.selection_marquee.y0, chrome.selection_marquee.y1), canvas.y0, canvas.y1);
        if (mx1 - mx0 >= 1.0f || my1 - my0 >= 1.0f) {
            push_selection_rect(scene.canvas_rects,
                {mx0, my0, std::max(mx1, mx0 + 1.0f), std::max(my1, my0 + 1.0f)}, selection_border_px);
        }
    } else if (!chrome.canvas_interaction_locked && chrome.marquee_selection_revision == store.selection_revision()) {
        push_selection_rect(scene.canvas_rects, project_selected_nodes_bounds(geometry, store, viewport),
            selection_border_px * static_cast<float>(viewport.zoom) / chrome.dpi_scale);
    }

    const auto overlay_canvas = chrome.canvas_overlay_bounds.value_or(canvas);
    if (!chrome.hide_canvas_controls && chrome.show_minimap) {
        const auto map = project_canvas_minimap(geometry, viewport, overlay_canvas, chrome.dpi_scale);
        if (map.bounds.valid()) {
            const auto& bounds = map.bounds;
            const auto& mask = map.main_view;
            const auto& projection = map.world_to_minimap;
            push_box(scene.chrome_rects, bounds, to_rgb(theme.minimap_bg), theme.minimap_bg.a, 8.0f * chrome.dpi_scale);
            for (const auto& entry : geom_nodes) {
                const auto& box = entry.box;
                const preview::PaneRect node{
                    static_cast<float>(projection.world_to_screen_x(box.x)),
                    static_cast<float>(projection.world_to_screen_y(box.y)),
                    static_cast<float>(projection.world_to_screen_x(box.x + box.width)),
                    static_cast<float>(projection.world_to_screen_y(box.y + box.height)),
                };
                push_box(scene.chrome_rects, node, to_rgb(theme.minimap_node),
                    theme.minimap_node.a, static_cast<float>(5.0 * projection.zoom));
            }
            const auto shade = [&](const preview::PaneRect& area) {
                if (area.valid()) push_box(scene.chrome_rects, area,
                    to_rgb(theme.minimap_mask_fill), theme.minimap_mask_fill.a);
            };
            shade({bounds.x0, bounds.y0, bounds.x1, mask.y0});
            shade({bounds.x0, mask.y1, bounds.x1, bounds.y1});
            shade({bounds.x0, mask.y0, mask.x0, mask.y1});
            shade({mask.x1, mask.y0, bounds.x1, mask.y1});
            const auto& stroke = theme.minimap_mask_stroke;
            push_rect(scene.chrome_rects, mask.x0, mask.y0, mask.x1, mask.y1, 0, 0, 0, 0,
                stroke.r, stroke.g, stroke.b, stroke.a, 0.0f, static_cast<float>(15.0 * projection.zoom), 1.0f);
        }
    }

    if (!chrome.hide_canvas_controls) {
        append_canvas_controls(scene, font, chrome, overlay_canvas, chrome.dpi_scale,
                               viewport.zoom / chrome.dpi_scale, !geometry.empty());
        if (chrome.canvas_overlay_bounds) {
            scene.canvas_chrome_end = CanvasPreviewInsertion{
                scene.chrome_rects.size(), scene.chrome_glyphs.size(), scene.chrome_text_runs.size()};
        }
    }

    const auto buttons = compute_toolbar_buttons(vw, vh, store, exec, chrome);
    // The stock shell paints its header in an owned child window.
    if (!scene.canvas_bounds) {
        // 3. Top Toolbar Chrome (rendered over canvas, following resolved stock --header-bg)
        push_rect(
            scene.chrome_rects,
            0.0f, 0.0f, vw, kTopBarHeight,
            theme.header_bg.r, theme.header_bg.g, theme.header_bg.b, 0.98f,
            theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
            0.0f, 1.0f, 1.0f
        );

        float buttons_right = 12.0f;
        for (const auto& b : buttons) {
            if (b.action == ToolbarAction::DismissError) continue;
            buttons_right = std::max(buttons_right, b.x1 + 12.0f);
            const bool hov = (chrome.hovered_action == b.action && b.enabled);
            const bool prs = (chrome.pressed_action == b.action && b.enabled);

            float fr = theme.bg_700.r, fg = theme.bg_700.g, fb = theme.bg_700.b, fa = b.enabled ? 1.0f : 0.45f;
            float tr = theme.fg_000.r, tg = theme.fg_000.g, tb = theme.fg_000.b;
            if (b.primary && b.enabled) {
                fr = prs ? 0.14f : (hov ? 0.22f : 0.18f);
                fg = prs ? 0.54f : (hov ? 0.68f : 0.60f);
                fb = prs ? 0.36f : (hov ? 0.46f : 0.40f);
                tr = 0.97f; tg = 0.99f; tb = 1.0f;
            } else if (b.danger && b.enabled) {
                fr = prs ? 0.62f : (hov ? 0.78f : 0.68f);
                fg = prs ? 0.18f : (hov ? 0.24f : 0.21f);
                fb = prs ? 0.18f : (hov ? 0.24f : 0.21f);
                tr = 0.98f; tg = 0.96f; tb = 0.96f;
            } else if (prs) {
                fr = theme.bg_800.r; fg = theme.bg_800.g; fb = theme.bg_800.b;
            } else if (hov) {
                fr = theme.bg_600.r; fg = theme.bg_600.g; fb = theme.bg_600.b;
            }

            push_rect(
                scene.chrome_rects,
                b.x0, b.y0, b.x1, b.y1,
                fr, fg, fb, fa,
                theme.divider.r, theme.divider.g, theme.divider.b, b.enabled ? 0.85f : 0.35f,
                5.0f, 1.0f, 1.0f
            );

            const float ty = 0.5f * (b.y0 + b.y1) - scaled_line_height(font, 13.0f) * 0.5f;
            UiTextStyle btn_style{};
            btn_style.role = TextFontRole::Body;
            btn_style.weight = TextWeight::SemiBold;
            btn_style.align = TextAlign::Center;
            btn_style.ellipsis = TextEllipsisMode::None;
            append_chrome_text(
                scene, font, b.label,
                0.5f * (b.x0 + b.x1), ty, 13.0f,
                tr, tg, tb, b.enabled ? 1.0f : 0.48f,
                btn_style
            );
        }

        // Top-right overall chain execution progress bar
        if (vw - buttons_right > 200.0f) {
            const float bar_w = std::min(220.0f, vw - buttons_right - 20.0f);
            const float bx1 = vw - 14.0f;
            const float bx0 = bx1 - bar_w;
            const float by0 = 11.0f;
            const float by1 = kTopBarHeight - 11.0f;
            push_rect(
                scene.chrome_rects,
                bx0, by0, bx1, by1,
                theme.window_bg.r, theme.window_bg.g, theme.window_bg.b, 1.0f,
                theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
                5.0f, 1.0f, 1.0f
            );
            const float p = static_cast<float>(std::clamp(exec.total_progress, 0.0, 1.0));
            if (p > 0.002f) {
                const float fill_r = (exec.exec_status == ExecutionStatus::Paused) ? 0.86f : 0.24f;
                const float fill_g = (exec.exec_status == ExecutionStatus::Paused) ? 0.66f : 0.76f;
                const float fill_b = (exec.exec_status == ExecutionStatus::Paused) ? 0.22f : 0.48f;
                push_rect(
                    scene.chrome_rects,
                    bx0 + 1.0f, by0 + 1.0f, bx0 + 1.0f + (bar_w - 2.0f) * p, by1 - 1.0f,
                    fill_r, fill_g, fill_b, 0.95f,
                    0,0,0,0,
                    4.0f, 0.0f, 1.0f
                );
            }
            char p_label[48]{};
            if (exec.exec_status == ExecutionStatus::Killing) {
                std::snprintf(p_label, sizeof(p_label), "Stopping...");
            } else if (exec.exec_status == ExecutionStatus::Running || exec.exec_status == ExecutionStatus::Paused) {
                std::snprintf(p_label, sizeof(p_label), "%.0f%%", p * 100.0f);
            } else if (exec.completed_runs > 0 && p >= 0.999f) {
                std::snprintf(p_label, sizeof(p_label), "Done (100%%)");
            } else {
                std::snprintf(p_label, sizeof(p_label), "Idle");
            }
            UiTextStyle p_style{};
            p_style.role = TextFontRole::Body;
            p_style.weight = TextWeight::SemiBold;
            p_style.align = TextAlign::Center;
            p_style.ellipsis = TextEllipsisMode::None;
            append_chrome_text(
                scene, font, p_label,
                bx0 + bar_w * 0.5f, 0.5f * (by0 + by1) - scaled_line_height(font, 12.0f) * 0.5f, 12.0f,
                theme.fg_000.r, theme.fg_000.g, theme.fg_000.b, 1.0f,
                p_style
            );
        }
    }

    // 4. Error Banner (if backend or file error active)
    const std::string error_msg = exec.has_global_error()
        ? exec.last_error
        : (chrome.has_local_error ? chrome.local_notice : std::string{});
    const float ui_scale = chrome.dpi_scale;
    const auto banner_bounds = scene.canvas_bounds.value_or(canvas);
    if (!error_msg.empty() && banner_bounds.width() > 200.0f * ui_scale) {
        const float ey0 = banner_bounds.y0 + 6.0f * ui_scale;
        const float ey1 = banner_bounds.y0 + 38.0f * ui_scale;
        push_rect(
            scene.chrome_rects,
            banner_bounds.x0 + 10.0f * ui_scale, ey0, banner_bounds.x1 - 10.0f * ui_scale, ey1,
            0.42f, 0.12f, 0.14f, 0.96f,
            0.88f, 0.34f, 0.36f, 1.0f,
            6.0f, 1.2f, 1.0f
        );
        const float err_px = 13.0f * ui_scale;
        UiTextStyle err_style{};
        err_style.role = TextFontRole::Body;
        err_style.weight = TextWeight::SemiBold;
        err_style.align = TextAlign::Left;
        err_style.max_width = std::max(0.0f, banner_bounds.width() - 115.0f * ui_scale);
        append_chrome_text(
            scene, font,
            "Error: " + error_msg,
            banner_bounds.x0 + 20.0f * ui_scale, 0.5f * (ey0 + ey1) - scaled_line_height(font, err_px) * 0.5f, err_px,
            1.0f, 0.90f, 0.90f, 1.0f,
            err_style
        );
        for (const auto& b : buttons) {
            if (b.action != ToolbarAction::DismissError) continue;
            const bool hov = (chrome.hovered_action == b.action);
            push_rect(
                scene.chrome_rects,
                b.x0, b.y0, b.x1, b.y1,
                hov ? 0.60f : 0.50f, 0.18f, 0.20f, 1.0f,
                0.92f, 0.45f, 0.47f, 0.9f,
                4.0f, 1.0f, 1.0f
            );
            const float dis_px = 12.0f * ui_scale;
            UiTextStyle dis_style{};
            dis_style.role = TextFontRole::Body;
            dis_style.weight = TextWeight::SemiBold;
            dis_style.align = TextAlign::Center;
            dis_style.ellipsis = TextEllipsisMode::None;
            append_chrome_text(
                scene, font, b.label,
                0.5f * (b.x0 + b.x1), 0.5f * (b.y0 + b.y1) - scaled_line_height(font, dis_px) * 0.5f, dis_px,
                1.0f, 0.95f, 0.95f, 1.0f,
                dis_style
            );
        }
    }

    if (slider_tooltip) {
        append_slider_value_tooltip(scene, font, theme, canvas, chrome.dpi_scale, *slider_tooltip);
    }
    if (scene.canvas_bounds) return scene;

    // 5. Bottom Status Bar (follows resolved stock --window-bg)
    const float sb_y0 = vh - kBottomBarHeight;
    push_rect(
        scene.chrome_rects,
        0.0f, sb_y0, vw, vh,
        theme.window_bg.r, theme.window_bg.g, theme.window_bg.b, 0.98f,
        theme.divider.r, theme.divider.g, theme.divider.b, 1.0f,
        0.0f, 1.0f, 1.0f
    );

    // Status indicator dot
    float dot_r = 0.55f, dot_g = 0.58f, dot_b = 0.64f;
    if (exec.lifecycle == BackendLifecycle::Ready) {
        dot_r = 0.26f; dot_g = 0.82f; dot_b = 0.50f;
    } else if (exec.lifecycle == BackendLifecycle::Starting || exec.lifecycle == BackendLifecycle::LoadingNodes) {
        dot_r = 0.92f; dot_g = 0.74f; dot_b = 0.24f;
    } else if (exec.lifecycle == BackendLifecycle::Error) {
        dot_r = 0.94f; dot_g = 0.34f; dot_b = 0.34f;
    }
    push_rect(
        scene.chrome_rects,
        10.0f, sb_y0 + 9.0f, 20.0f, sb_y0 + 19.0f,
        dot_r, dot_g, dot_b, 1.0f,
        0,0,0,0, 5.0f, 0.0f, 1.0f
    );

    std::string left_status = exec.status_text;
    if (!chrome.io_status.empty()) {
        left_status += "  |  " + chrome.io_status;
    }
    if (!chrome.has_local_error && !chrome.local_notice.empty()) {
        left_status += "  |  " + chrome.local_notice;
    }
    if (store.envelope().read_only) {
        left_status += "  |  [View-only]";
    }
    if (store.envelope().tampered_with) {
        left_status += "  |  [Checksum mismatch on load]";
    }
    const float left_max_w = std::max(0.0f, std::min(vw * 0.58f, vw * 0.60f - 36.0f));
    append_ui_text(
        scene.chrome_glyphs, scene.chrome_text_runs, font, left_status,
        28.0f, sb_y0 + 6.0f, 12.5f,
        theme.fg_000.r, theme.fg_000.g, theme.fg_000.b, 0.92f,
        left_max_w,
        TextAlign::Left
    );

    char suffix_buf[96]{};
    const int suffix_len = std::snprintf(
        suffix_buf,
        sizeof(suffix_buf),
        "  |  %zu nodes, %zu edges  |  Zoom %.0f%%",
        store.nodes().size(),
        store.edges().size(),
        viewport.zoom * 100.0
    );
    std::string right_str;
    const size_t suffix_n = (suffix_len > 0)
        ? std::min<size_t>(static_cast<size_t>(suffix_len), sizeof(suffix_buf) - 1u)
        : 0u;
    right_str.reserve(store.envelope().display_name.size() + 1u + suffix_n);
    right_str.append(store.envelope().display_name);
    if (store.is_dirty()) {
        right_str.push_back('*');
    }
    right_str.append(suffix_buf, suffix_n);

    const float right_anchor_x = vw - 14.0f;
    const float right_max_w = std::max(0.0f, std::min(vw * 0.39f, right_anchor_x - vw * 0.60f));
    append_ui_text(
        scene.chrome_glyphs, scene.chrome_text_runs, font, right_str,
        right_anchor_x, sb_y0 + 6.0f, 12.5f,
        theme.fg_300.r, theme.fg_300.g, theme.fg_300.b, 1.0f,
        right_max_w,
        TextAlign::Right
    );

    return scene;
}

FrameScene build_frame_scene(
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const ExecutionSnapshot& exec,
    const UiChromeState& chrome,
    const FontAtlas& font,
    uint32_t viewport_w,
    uint32_t viewport_h
) {
    GraphSceneGeometry geom;
    geom.sync(store, catalog, chrome.display_grid_spacing(),
        chrome.output_activity(chrome.node_timing_current ? &exec : nullptr, chrome.individual_output_sources),
        chrome.dpi_scale, chrome.renaming_header_id());
    return build_frame_scene(geom, store, viewport, catalog, exec, chrome, font, viewport_w, viewport_h);
}

} // namespace cn::app
