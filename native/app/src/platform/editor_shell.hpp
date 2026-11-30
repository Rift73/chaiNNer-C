#pragma once

#include "preview/preview_viewport.hpp"

#include <windows.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

class I18nTranslator;
class SchemaCatalog;
struct ViewerUnderlayBitmap;

struct EditorShellLayout {
    preview::PaneRect header;
    preview::PaneRect nodes;
    preview::PaneRect graph_area;
};

// All returned rectangles are in physical client pixels. The graph owns a
// logical viewport within graph_area and may reserve part of it for a dock.
inline constexpr float kNodesExpandedWidth = 300.0f;
EditorShellLayout layout_editor_shell(
    unsigned width, unsigned height, float scale, float selector_width = kNodesExpandedWidth,
    unsigned menu_height = 0
) noexcept;

inline constexpr UINT kEditorShellSettingsCommand = 7202;
inline constexpr UINT kEditorShellDocumentationCommand = 7203;
inline constexpr UINT kEditorShellDependenciesCommand = 7204;
inline constexpr UINT kEditorShellSupportCommand = 7205;
inline constexpr UINT kEditorShellFilterLibraryCommand = 7206;
inline constexpr UINT kEditorShellUpdateCommand = 7207;
inline constexpr UINT kInputHintDelayMs = 500;

struct EditorShellCommands {
    unsigned run = 0;
    unsigned pause_resume = 0;
    unsigned stop = 0;
    unsigned save = 0;
    unsigned save_as = 0;
    unsigned settings = kEditorShellSettingsCommand;
    unsigned documentation = kEditorShellDocumentationCommand;
    unsigned dependencies = kEditorShellDependenciesCommand;
    unsigned support = kEditorShellSupportCommand;
    unsigned filter_library = kEditorShellFilterLibraryCommand;
    unsigned update = kEditorShellUpdateCommand;
};

struct EditorShellTheme {
    COLORREF window_bg = RGB(23, 25, 35);
    COLORREF header_bg = RGB(26, 32, 44);
    COLORREF node_selector_bg = RGB(26, 32, 44);
    COLORREF selector_node_bg = RGB(45, 55, 72);
    COLORREF selector_icon = RGB(160, 174, 192);
    BYTE selector_icon_opacity = 255;
    COLORREF pane_icon = RGB(226, 232, 240);
    COLORREF input_bg = RGB(33, 38, 50);
    COLORREF bg_700 = RGB(45, 55, 72);
    COLORREF fg_000 = RGB(237, 242, 247);
    COLORREF fg_300 = RGB(160, 174, 192);
    COLORREF body_ink = RGB(255, 255, 255);
    COLORREF neutral_100 = RGB(237, 242, 247);
    COLORREF neutral_200 = RGB(226, 232, 240);
    COLORREF neutral_300 = RGB(203, 213, 224);
    COLORREF neutral_500 = RGB(113, 128, 150);
    COLORREF neutral_700 = RGB(45, 55, 72);
    COLORREF neutral_750 = RGB(36, 44, 58);
    COLORREF neutral_900 = RGB(23, 25, 35);
    COLORREF divider = RGB(55, 65, 80);
    COLORREF subheading = RGB(101, 118, 140);
    COLORREF accent = RGB(99, 179, 237);
    bool is_light = false;
    COLORREF tooltip_bg = RGB(203, 213, 224);
    COLORREF tooltip_fg = RGB(23, 25, 35);
    COLORREF menu_bg = RGB(45, 55, 72);
    COLORREF menu_hover_bg = RGB(74, 85, 104);
    COLORREF menu_fg = RGB(237, 242, 247);
    COLORREF menu_border = RGB(74, 85, 104);
    COLORREF muted_icon = RGB(113, 128, 150);
    COLORREF header_icon = RGB(255, 255, 255);
    COLORREF node_preview_bg = RGB(36, 44, 58);
    COLORREF node_valid_bg = RGB(26, 32, 44);
    COLORREF node_valid_fg = RGB(237, 242, 247);
    COLORREF node_invalid_bg = RGB(197, 48, 48);
    COLORREF node_invalid_fg = RGB(26, 32, 44);

    bool operator==(const EditorShellTheme&) const noexcept = default;
};

class EditorShell {
public:
    struct Drop {
        POINT client;
        double grab_x;
        double grab_y;
    };

    using AddNode = std::function<void(std::string_view schema_id, std::optional<Drop>)>;
    using FavoritesChanged = std::function<void(const std::vector<std::string>&)>;
    using CanAddNode = std::function<bool()>;
    using OpenDocumentation = std::function<void(std::string_view schema_id)>;
    using SelectorLayoutChanged = std::function<void(bool collapsed, bool remember)>;
    using NodeDropBounds = std::function<preview::PaneRect()>;

    EditorShell();
    ~EditorShell();
    EditorShell(const EditorShell&) = delete;
    EditorShell& operator=(const EditorShell&) = delete;

    bool create(HWND owner, HINSTANCE instance, EditorShellCommands commands, AddNode add_node,
                FavoritesChanged favorites_changed = {}, CanAddNode can_add_node = {},
                OpenDocumentation open_documentation = {}, SelectorLayoutChanged selector_layout_changed = {},
                NodeDropBounds node_drop_bounds = {});
    void destroy() noexcept;
    bool active() const noexcept;
    const wchar_t* body_font_face() const noexcept;
    void layout(const EditorShellLayout& layout, float scale);
    void set_overlay_active(bool active, bool wait_for_present = false);
    bool paint_viewer_underlay(std::vector<ViewerUnderlayBitmap>& surfaces);
    void set_client_enabled(bool enabled);
    void dismiss_popups();
    void show_input_hint(const RECT& screen_anchor, std::string_view markdown,
                         const SchemaCatalog& catalog, bool align_start = true);
    void show_output_tag_hint(const RECT& screen_anchor, std::string_view text);
    void show_node_control_hint(const RECT& screen_anchor, std::string_view text);
    void show_path_field_hint(const RECT& screen_anchor, std::string_view text);
    void show_viewer_control_hint(const RECT& screen_anchor, std::string_view text, bool secondary);
    void hide_viewer_control_hint(bool secondary) noexcept;
    void show_inline_preview_hint(const RECT& screen_anchor, std::string_view text);
    void update_inline_preview_hint_text(std::string_view text);
    void hide_inline_preview_hint(bool animate = false) noexcept;
    void hide_input_hint() noexcept;
    void set_catalog(std::shared_ptr<const SchemaCatalog> catalog);
    bool set_selector_collapsed(bool collapsed);
    float selector_width() const noexcept;
    void set_favorites(std::span<const std::string> schema_ids);
    std::span<const std::string> favorites() const noexcept;
    void set_theme(const EditorShellTheme& theme);
    const EditorShellTheme& theme() const noexcept;
    void set_translator(const I18nTranslator& translator);
    void set_header(bool can_run, bool can_pause, bool can_stop, bool paused,
                    std::string_view status, bool stopping = false, unsigned stop_spinner_step = 0u);
    void set_dependency_updates(size_t count);
    size_t dependency_updates() const noexcept;
    // The title of the known update release, or empty: shows the update button after the version tag.
    void set_update_release(std::string_view title);
    // The Updates Available popover's body in the owner's client pixels while it shows; the owner's frame draws
    // its shadow there.
    preview::PaneRect updates_popover_bounds() const;
    void set_usage_source(uint16_t backend_port, bool enabled = true);
    bool translate_message(const MSG& message);
    bool focus_from_graph(bool backwards);
    bool create_menu_bar(HMENU menu);
    void destroy_menu_bar() noexcept;
    void layout_menu_bar(unsigned width, unsigned height, bool visible);
    unsigned menu_bar_height() const noexcept;
    bool translate_menu_key(const MSG& message, bool suppress_alt);
    bool activate_menu_mnemonic(wchar_t mnemonic);
    void reset_menu_keyboard() noexcept;
    void menu_popup_changed(HMENU menu, bool showing);
    void menu_popup_selection(HMENU menu, UINT flags);
    void update_menu_appearance(HMENU menu, bool light, bool high_contrast);
    void paint_menu_bottom_edge() const;
    void style_menu(HMENU menu);
    // Takes the labels of a menu relabelled in place (the bar's buttons and the styled popup items).
    void reload_menu_labels(HMENU menu);
    bool measure_menu_item(MEASUREITEMSTRUCT& item) const;
    bool draw_menu_item(const DRAWITEMSTRUCT& item) const;
    std::optional<LRESULT> menu_char(HMENU menu, wchar_t key);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
