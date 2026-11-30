#pragma once

#include "platform/editor_modal_motion.hpp"
#include "platform/pane_scroll_tick.hpp"
#include "render/node_footer.hpp"

namespace cn::app {

class Win32App;

class NodeFooterInput {
public:
    bool press_menu(Win32App& app, float x, float y);
    bool press_mode(Win32App& app, size_t node, float x, float y);
    void release(Win32App& app, float x, float y);
    void cancel_press(Win32App& app);
    bool pointer_move(Win32App& app, float x, float y, bool allow_hover);
    void clear_hover(Win32App& app);
    bool on_timer(Win32App& app, uintptr_t timer);
    bool on_key(Win32App& app, uintptr_t key, bool control, bool backwards);
    bool focus(Win32App& app, size_t node, bool keyboard = true);
    void clear_focus(Win32App& app);
    std::optional<size_t> focused_index(const Win32App& app) const;
    void close_menu(Win32App& app);
    void reset(Win32App& app);
    void invalidate_time_tip(Win32App& app);
    void observe_times(Win32App& app, const ExecutionSnapshot& snapshot);
    void set_execution_time(Win32App& app, const std::string& node, double seconds);
    void synchronize(Win32App& app);
    void append_overlays(Win32App& app, FrameScene& scene);

private:
    friend class Win32App;

    struct Target {
        uint64_t document = 0;
        std::string node;
        bool operator==(const Target&) const = default;
    };
    struct Location {
        size_t index;
        const NodeCardState* card;
        const NodeFooterTime* time;
        const std::string* preview_failure;
        NodeFooterBadge badge;
        NodeFooterLayout layout;
    };
    struct Hover {
        Target target;
        NodeFooterPart part;
        bool operator==(const Hover&) const = default;
    };
    struct Press {
        Target target;
        std::optional<NodeMode> choice;
    };
    struct MenuMotion {
        Target target;
        editor_modal_motion::Fade fade;
        float opacity;
    };
    struct CachedTimeTip {
        double seconds = 0.0;
        std::string text;
    };

    std::optional<Location> locate(Win32App& app, size_t node);
    std::optional<Location> locate(Win32App& app, const Target& target);
    std::optional<NodeModeMenu> project_menu(Win32App& app, const Target& target);
    std::optional<NodeModeMenu> menu(Win32App& app);
    const std::string& time_tip_text(const Win32App& app, double seconds);
    void open_menu(Win32App& app, const Location& location, bool highlight_first = true);
    void start_menu_motion(Win32App& app, const Target& target, bool exiting, float opacity);
    void stop_menu_motion() noexcept;
    void begin_press(Win32App& app, const Target& target, std::optional<NodeMode> choice);
    void choose_mode(Win32App& app, const Target& target, NodeMode mode);

    std::optional<Target> focus_;
    std::optional<Press> press_;
    std::optional<Hover> hover_;
    std::optional<NodeMode> highlighted_;
    std::optional<MenuMotion> menu_motion_;
    PaneScrollTick menu_motion_tick_;
    std::optional<CachedTimeTip> cached_time_tip_;
    bool menu_open_ = false;
    bool focus_visible_ = false;
    bool show_tip_ = false;
    uint64_t tooltip_deadline_ = 0;
    uint64_t timing_document_ = 0;
    uint64_t timing_revision_ = 0;
    NodeFooterTimes times_;
};

} // namespace cn::app
