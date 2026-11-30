#include "render/node_footer.hpp"

#include "cn_image_dimension_math.hpp"
#include "core/i18n.hpp"
#include "core/json.hpp"
#include "render/frame_builder.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <string>
#include <string_view>

namespace cn::app {
namespace {

using preview::PaneRect;

PaneRect centered(float x, float y, float w, float h) noexcept {
    return {x - w * 0.5f, y - h * 0.5f, x + w * 0.5f, y + h * 0.5f};
}

double js_number(const std::string& text) {
    double value = 0.0;
    std::from_chars(text.data(), text.data() + text.size(), value);
    return value;
}

} // namespace

// Timer.tsx: Number(Number(time.toFixed(4)).toExponential(3)), then splitDuration.
NodeFooterDuration split_node_footer_duration(double seconds) {
    if (!std::isfinite(seconds)) return {0.0, 0.0, seconds};
    double duration = js_number(format_js_exponential(js_number(format_js_fixed(seconds, 4)), 3));
    const double hours = std::floor(duration / 3600.0);
    duration -= hours * 3600.0;
    const double minutes = std::floor(duration / 60.0);
    duration -= minutes * 60.0;
    return {hours, minutes, image_dimension::fix_rounding_error(duration)};
}

NodeFooterBadge node_footer_badge(const NodeCardState& state, bool collapsed, NodeExecStatus node_status,
                                ExecutionStatus execution_status, bool preview_failure, bool individually_running) noexcept {
    const bool active = node_status == NodeExecStatus::Running || node_status == NodeExecStatus::YetToRun;
    if ((active || individually_running) && execution_status == ExecutionStatus::Paused) return NodeFooterBadge::Paused;
    if (individually_running || (active && execution_status == ExecutionStatus::Running)) return NodeFooterBadge::Running;
    if (preview_failure || !state.invalid_reason.empty()) return NodeFooterBadge::Invalid;
    return collapsed ? NodeFooterBadge::Hidden : NodeFooterBadge::Valid;
}

NodeFooterLayout project_node_footer(const NodeGeometryEntry& node, const Viewport& viewport,
                                    NodeModeState mode, NodeFooterBadge badge, float time_label_width) noexcept {
    const auto& box = node.box;
    const float z = static_cast<float>(viewport.zoom);
    const float badge_size = (badge == NodeFooterBadge::Running ? 12.0f : kNodeFooterValiditySize) * z;
    const float x0 = static_cast<float>(viewport.world_to_screen_x(box.x));
    const float x1 = static_cast<float>(viewport.world_to_screen_x(box.x + box.width));
    if (node.is_collapsed) {
        if (badge == NodeFooterBadge::Hidden) return {};
        const auto chevron = project_node_header_layout(node, viewport, 0.0f).chevron;
        return {{}, centered(x1 - (chevron.center_x() - x0), chevron.center_y(), badge_size, badge_size), {}};
    }

    const float y = static_cast<float>(viewport.world_to_screen_y(
        box.y + box.height - node.card_border - kNodeFooterHeight * 0.5f));
    const float inset = (8.0f + node.card_border) * z;
    const float right = x1 - inset;
    NodeFooterLayout result;
    if (mode.has_switch()) result.mode = centered(x0 + inset + 14.0f * z, y, 28.0f * z, kNodeFooterHeight * z);
    result.validity = centered((x0 + x1) * 0.5f, y, badge_size, badge_size);
    if (time_label_width > 0.0f) {
        result.timer = {right - time_label_width - 22.0f * z, y - 8.0f * z, right, y + 8.0f * z};
    }
    return result;
}

NodeModeMenu layout_node_mode_menu(const PaneRect& anchor, const PaneRect& viewport,
                                  float scale, NodeModeState mode, float transform_scale) noexcept {
    NodeModeMenu result;
    if (!anchor.valid() || !viewport.valid()) return result;
    const float gap = 8.0f * scale;
    const float border = std::max(1.0f, std::floor(scale)); // CSS 1px snapped to device pixels.
    const float row = 40.0f * scale;
    const float height = 2.0f * (gap + border) + row * static_cast<float>(1 + mode.can_disable + mode.can_skip);
    const float width = std::min(200.0f * scale, viewport.width());
    if (height + gap > viewport.height() || width < 22.0f * scale) return result;
    // Popper tries the end variation when the start placement would run past the right edge.
    const float end_x = anchor.x1 - width;
    const bool align_end = anchor.x0 + width > viewport.x1 - gap && end_x >= viewport.x0 + gap;
    const float x = std::clamp(align_end ? end_x : anchor.x0, viewport.x0, viewport.x1 - width);
    const float below = anchor.y1 + gap;
    const float above = anchor.y0 - gap - height;
    result.opens_above = below + height > viewport.y1 - gap
        && (above >= viewport.y0 + gap || below + height > viewport.y1);
    const float y = std::clamp(result.opens_above ? above : below, viewport.y0, viewport.y1 - height);
    // The transform is fixed to the aligned corner nearest the trigger.
    const float origin_x = align_end ? x + width : x;
    const float origin_y = result.opens_above ? y + height : y;
    const auto project_x = [&](float value) { return origin_x + (value - origin_x) * transform_scale; };
    const auto project_y = [&](float value) { return origin_y + (value - origin_y) * transform_scale; };
    result.bounds = {project_x(x), project_y(y), project_x(x + width), project_y(y + height)};
    result.anchor = anchor;
    result.current = mode.mode;
    result.arrow_center_x = project_x(anchor.center_x());
    result.transform_scale = transform_scale;
    result.border_width = border * transform_scale;
    float top = y + border + gap;
    for (size_t i = 0; i < result.rows.size(); ++i) {
        if ((i == 1 && !mode.can_disable) || (i == 2 && !mode.can_skip)) continue;
        result.rows[i] = {result.bounds.x0 + result.border_width, project_y(top),
            result.bounds.x1 - result.border_width, project_y(top + row)};
        top += row;
    }
    return result;
}

std::string_view node_mode_icon(NodeMode mode) noexcept {
    switch (mode) {
        case NodeMode::Disabled: return "MdPlayDisabled";
        case NodeMode::Skipped: return "IoMdFastforward";
        case NodeMode::Enabled: return "MdPlayArrow";
    }
    return {};
}

NodeFooterTime format_node_footer_time(double seconds) {
    const auto duration = split_node_footer_duration(seconds);
    if (duration.hours > 0.0) {
        return {seconds, format_js_number(duration.hours) + "h " + format_js_number(duration.minutes) + "m"};
    }
    const double total = image_dimension::fix_rounding_error(duration.minutes * 60.0 + duration.seconds);
    if (total >= 100.0) {
        return {seconds, format_js_number(duration.minutes) + "m " + format_js_number(std::floor(duration.seconds)) + "s"};
    }
    // The shortest of toPrecision(2), toFixed(2) and String(), in that order on equal length, none in exponent form.
    std::string label;
    for (std::string candidate : {format_js_precision(total, 2), format_js_fixed(total, 2), format_js_number(total)}) {
        if (candidate.find("e+") == std::string::npos && (label.empty() || candidate.size() < label.size())) {
            label = std::move(candidate);
        }
    }
    return {seconds, label + 's'};
}

float measure_node_footer_timer_label(std::string_view label, const FontAtlas& font, float zoom) {
    return measure_node_header_text_width(label, kNodeFooterTimerFontSize * zoom, font, TextWeight::Medium);
}

std::string node_footer_badge_tip(NodeFooterBadge badge, const NodeCardState& state) {
    switch (badge) {
        case NodeFooterBadge::Valid: return "Node valid";
        case NodeFooterBadge::Invalid: return state.invalid_reason;
        case NodeFooterBadge::Running: return "This node is currently running...";
        case NodeFooterBadge::Paused: return "This node is currently paused";
        case NodeFooterBadge::Hidden: return {};
    }
    return {};
}

std::string node_footer_mode_tip(NodeModeState state, const I18nTranslator& translator) {
    std::string message;
    switch (state.mode) {
        case NodeMode::Enabled:
            message = "This node is enabled and will be executed.";
            message += state.can_skip ? "\nClick to skip or disable this node." : "\nClick to disable this node.";
            break;
        case NodeMode::Disabled:
            message = "This node is disabled. It and all of its downstream nodes will not be executed.";
            message += state.can_skip ? "\nClick to enable or skip this node." : "\nClick to enable this node.";
            break;
        case NodeMode::Skipped:
            message = "This node is skipped and will not be executed.\nClick to enable or disable this node.";
            break;
    }
    message += '\n';
    message += translator.translate("node.disableHint", "Hint: Use Ctrl+Click to cycle through options.");
    return message;
}

} // namespace cn::app
