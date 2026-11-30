#pragma once

#include "backend/execution_state.hpp"
#include "core/node_card_state.hpp"
#include "preview/preview_viewport.hpp"

#include <array>

namespace cn::app {

class I18nTranslator;
struct FontAtlas;
struct FrameScene;
struct NodeGeometryEntry;
struct ThemePalette;
struct Viewport;

inline constexpr float kNodeFooterHeight = 24.0f;
inline constexpr float kNodeFooterValiditySize = 16.0f;
inline constexpr float kNodeFooterTimerFontSize = 9.0f;

enum class NodeFooterBadge : uint8_t { Hidden, Valid, Invalid, Running, Paused };
enum class NodeFooterPart : uint8_t { Mode, Validity, Time };

struct NodeFooterTime {
    double seconds = 0.0;
    std::string label;
};
using NodeFooterTimes = std::unordered_map<std::string, NodeFooterTime>;

struct NodeFooterDuration {
    double hours;
    double minutes;
    double seconds;
};

struct NodeFooterLayout {
    preview::PaneRect mode;
    preview::PaneRect validity;
    preview::PaneRect timer;
};

struct NodeModeMenu {
    preview::PaneRect bounds;
    preview::PaneRect anchor;
    std::array<preview::PaneRect, 3> rows;
    std::array<std::string, 3> labels;
    NodeMode current = NodeMode::Enabled;
    std::optional<NodeMode> highlighted;
    bool opens_above = false;
    float arrow_center_x = 0.0f;
    float transform_scale = 1.0f;
    float border_width = 0.0f;
    float opacity = 1.0f;
};

struct NodeFooterTip {
    preview::PaneRect anchor;
    NodeFooterPart part = NodeFooterPart::Mode;
    std::string text;
};

NodeFooterBadge node_footer_badge(const NodeCardState& state, bool collapsed,
                                NodeExecStatus node_status, ExecutionStatus execution_status,
                                bool preview_failure, bool individually_running) noexcept;
NodeFooterLayout project_node_footer(const NodeGeometryEntry& node, const Viewport& viewport,
                                    NodeModeState mode, NodeFooterBadge badge, float time_label_width) noexcept;
NodeModeMenu layout_node_mode_menu(const preview::PaneRect& anchor, const preview::PaneRect& viewport,
                                  float scale, NodeModeState mode, float transform_scale = 1.0f) noexcept;
std::string_view node_mode_icon(NodeMode mode) noexcept;
NodeFooterDuration split_node_footer_duration(double seconds);
NodeFooterTime format_node_footer_time(double seconds);
float measure_node_footer_timer_label(std::string_view label, const FontAtlas& font, float zoom);
std::string node_footer_badge_tip(NodeFooterBadge badge, const NodeCardState& state);
std::string node_footer_mode_tip(NodeModeState state, const I18nTranslator& translator);

void append_node_footer_overlays(FrameScene& scene, const FontAtlas& font, const ThemePalette& theme,
                                 float scale, const preview::PaneRect& viewport,
                                 const NodeModeMenu* menu, const NodeFooterTip* tip);

} // namespace cn::app
