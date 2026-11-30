#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/editor_shell.hpp"

#include <windows.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace cn::app {

class SchemaCatalog;

// Node Selector discovery popups:
// - Hover description tooltip (bottom placement, arrow, non-interactive Markdown, 320 DIP max)
// - Delayed single-click add-node hint tooltip (top placement, arrow, 320 DIP max)
// - Sidebar context menu powered by the shared StockContextMenu renderer
class SelectorDiscovery {
public:
    enum class TooltipKind : uint8_t {
        HoverDescription,
        AddNodeHint,
        InputHint,
        OutputTagHint,
        HeaderTooltip,
        PathFieldHint,
        ViewerControlHint,
        InlinePreviewHint,
        NodeControlHint,
    };

    enum class MenuAction : uint8_t {
        ToggleFavorite,
        OpenDocumentation,
    };

    struct MenuRequest {
        std::string schema_id;
        bool is_favorite = false;
        std::wstring favorite_label;
        std::wstring documentation_label;
        POINT anchor_screen{};
        bool opened_by_keyboard = false;
    };

    struct Callbacks {
        std::function<void(std::string_view schema_id, MenuAction action)> on_menu_action;
        std::function<void(bool restore_focus)> on_menu_dismissed;
    };

    SelectorDiscovery();
    ~SelectorDiscovery();
    SelectorDiscovery(const SelectorDiscovery&) = delete;
    SelectorDiscovery& operator=(const SelectorDiscovery&) = delete;

    bool create(HWND owner, HWND sidebar, HINSTANCE instance,
                std::span<const uint8_t> icon_masks, bool has_open_sans,
                Callbacks callbacks);
    void destroy() noexcept;

    void set_theme(const EditorShellTheme& theme);
    void set_scale(float scale);

    void show_hover_tooltip(const RECT& anchor_screen_rect,
                            std::string_view description_markdown,
                            const SchemaCatalog& catalog);
    void show_click_hint(const RECT& anchor_screen_rect);
    void show_input_hint(const RECT& anchor_screen_rect, std::string_view description_markdown,
                         const SchemaCatalog& catalog, bool align_start = true);
    void show_output_tag_hint(const RECT& anchor_screen_rect, std::string_view text);
    // A node button's tooltip (seed, link toggle, Note mode): centred below the button, above when there is no room.
    void show_node_control_hint(const RECT& anchor_screen_rect, std::string_view text);
    void show_header_tooltip(const RECT& anchor_screen_rect, std::wstring_view text);
    void show_path_field_hint(const RECT& anchor_screen_rect, std::string_view text);
    void show_viewer_control_hint(const RECT& anchor_screen_rect, std::string_view text, bool secondary);
    void hide_viewer_control_hint(bool secondary, bool immediate = false) noexcept;
    void show_inline_preview_hint(const RECT& anchor_screen_rect, std::string_view text);
    void update_inline_preview_hint_text(std::string_view text);
    void hide_inline_preview_hint(bool animate = false) noexcept;
    void hide_tooltip() noexcept;
    bool tooltip_visible() const noexcept;
    std::optional<TooltipKind> active_tooltip_kind() const noexcept;

    bool show_context_menu(const MenuRequest& request);
    void dismiss_context_menu(bool restore_focus = false);
    bool menu_visible() const noexcept;

    void dismiss_all(bool restore_focus = false);
    bool translate_message(const MSG& message);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::unique_ptr<Impl> secondary_viewer_hint_;
};

} // namespace cn::app
