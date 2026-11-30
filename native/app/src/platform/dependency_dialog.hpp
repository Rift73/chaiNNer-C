#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/dependencies.hpp"
#include "core/i18n.hpp"
#include "core/settings.hpp"
#include "platform/editor_modal_layout.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/stock_icon_painter.hpp"

#include <cstdint>
#include <functional>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {

struct DependencyDialogHostCallbacks {
    // Refreshes /python-info, /packages, /installed-dependencies, and /features when backend is ready,
    // or starts/reloads the owned isolated backend when offline/errored.
    std::function<void()> on_refresh_all;

    // Refreshes /features on the owned backend (Features -> Refresh button).
    std::function<void()> on_refresh_features;

    // Explicitly starts or reloads the owned isolated backend session.
    std::function<void()> on_reload_backend;

    // Invoked on explicit Install/Update click in Normal mode (matches stock DependencyContext.tsx).
    // Enforces owned session id and experimental interpreter containment in BackendManager.
    std::function<bool(
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    )> on_install_packages;

    // Invoked ONLY after explicit user confirmation (+ unsaved-changes confirmation when dirty).
    std::function<bool(
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    )> on_uninstall_packages;

    // Returns whether the active chain document has unsaved edits (stock Uninstall second confirmation).
    std::function<bool()> has_unsaved_changes;

    std::function<void(UINT command)> on_editor_zoom;
};

// Source-measured native Win32 modal Dependency Manager matching src/renderer/contexts/DependencyContext.tsx:
//   - Centered content-driven modal (maxW 750 CSS px, maxH viewport - 120 CSS px) scaled cleanly via
//     Per-Monitor v2 DPI and editor zoom
//   - Top Python (<version>) [Integrated] row with Copy Python path button + collapsible Advanced
//     section (Normal vs Manual/Copy mode dropdown + scrollable read-only monospace console)
//   - Packages section with Install/Update All Packages button, expandable per-package accordions
//     with Missing/Outdated tags, version transitions, deduplicated size estimates, and live progress bars
//   - Features section with Refresh button and expandable feature descriptions + Enabled/Disabled/Unavailable states
//   - Full localization via shared I18nTranslator, shared ThemePalette, clipboard copy, confirmations,
//     and truthful offline/loading/error status without manufactured installed states.
class DependencyDialog {
public:
    DependencyDialog() = default;
    ~DependencyDialog();
    DependencyDialog(const DependencyDialog&) = delete;
    DependencyDialog& operator=(const DependencyDialog&) = delete;

    void show_modal(
        HINSTANCE hinstance,
        HWND owner_hwnd,
        const DependencyBackendSnapshot& initial_state,
        const ThemePalette& initial_theme,
        I18nTranslator initial_translator,
        const DependencyDialogHostCallbacks& callbacks,
        const wchar_t* body_font_face,
        float editor_zoom,
        bool keyboard_focus_visible
    );

    bool is_open() const noexcept { return modal_hwnd_ != nullptr; }
    bool accepts_editor_zoom() const noexcept { return is_open() && !in_confirm_box_ && !closing(); }
    void restore_focus();
    void sync_owner_bounds();

    // Requests forceful modal shutdown (e.g. parent WM_DESTROY / app exit).
    void request_close() noexcept;

    // Safe live updates pushed by Win32App while the modal is open.
    void notify_state_updated(const DependencyBackendSnapshot& next_state);
    void notify_theme_updated(const ThemePalette& theme);
    void notify_editor_zoom(float editor_zoom);
    void notify_translator_updated(I18nTranslator translator);

private:
    enum class ToastKind : uint8_t {
        None = 0,
        Success = 1,
        Error = 2,
        Info = 3,
    };

    enum class FocusKind : uint8_t {
        HeaderClose,
        CopyPythonPath,
        AdvancedToggle,
        ModeCombo,
        ConsoleEdit,
        ToastDismiss,
        ConnStart,
        ConnRefresh,
        InstallAll,
        PackageHeader,
        PackageInstallBtn,
        PackageUpdateBtn,
        PackageUninstallBtn,
        FeaturesRefresh,
        FeatureHeader,
        FooterClose,
    };

    struct FocusEntry {
        FocusKind kind = FocusKind::FooterClose;
        int item_index = -1;
        std::string item_id;
        HWND hwnd = nullptr;
        int content_y0 = 0;
        int content_y1 = 0;
        bool enabled = true;
        RECT pointer_bounds{};
        // A second area that acts the same: an accordion header's separate chevron button.
        RECT chevron_pointer_bounds{};
    };

    struct PointerPress {
        HWND capture;
        FocusKind kind;
        std::string item_id;
        uint64_t session_id;
        DependencyInstallMode install_mode;
    };

    struct Disclosure {
        struct Motion {
            editor_modal_motion::Clock::time_point started;
            float initial_height;
            float target_height;
            float initial_opacity;
            bool opening;
        };
        std::optional<Motion> motion;
        std::optional<float> fixed_height_css = 0.0f; // Open and settled uses intrinsic height.
        float opacity = 0.0f;

        void advance(editor_modal_motion::Clock::time_point now) noexcept;
        void finish() noexcept;
    };

    struct PackageRowLayout {
        size_t package_index = 0; // index into *state_.packages
        std::string package_id;
        bool disabled = false;
        bool expanded = false;
        bool is_modifying = false;
        PackageUpdateInfo update_info;

        bool has_primary_btn = false;   // Install or Update
        bool primary_is_update = false; // false => Install, true => Update
        std::string primary_label;
        bool has_uninstall_btn = false;
        std::string uninstall_label;

        int y0 = 0;
        int y1 = 0;
        RECT header_rc{};
        RECT info_icon_rc{};
        RECT primary_btn_rc{};
        RECT uninstall_btn_rc{};
        RECT chevron_rc{};
        RECT progress_rc{};
        RECT panel_rc{};
    };

    struct FeatureRowLayout {
        std::string feature_id;
        std::string name;
        std::string description_plain;
        bool has_state = false;
        bool enabled = false;
        std::string details;
        bool expanded = false;

        int y0 = 0;
        int y1 = 0;
        RECT header_rc{};
        RECT info_icon_rc{};
        RECT state_rc{};
        RECT chevron_rc{};
        RECT panel_rc{};
    };

    static LRESULT CALLBACK modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK viewport_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    LRESULT modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT viewport_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    void update_content_dpi(UINT monitor_dpi);
    void rebuild_theme_resources();
    void destroy_theme_resources() noexcept;
    void create_viewport_controls();
    void destroy_viewport_controls();
    void repopulate_mode_combo();
    void sync_console_control_text(bool scroll_to_end);

    void apply_pending_state_refresh();
    void apply_pending_locale_refresh();
    void reflow_layout_and_bounds();
    void reflow_layout_and_bounds(const RECT& renderer, bool pin_bottom = false);
    bool place_modal_windows(bool refresh_clip = false) noexcept;
    void place_viewport_controls() noexcept;
    void remember_mode_combo_popup() noexcept;
    void sync_mode_combo_popup() noexcept;
    bool place_content_bounds(const RECT& renderer, int width, bool measure_footer, bool refresh_clip = false);
    void layout_modal_frame(int cw, int ch, bool measure_footer);
    bool layout_viewport_content(int vw);
    void rebuild_focus_order(bool show_conn_banner);
    void update_scrollbar(bool pin_bottom = false);
    void apply_scroll_y(int next_y);
    void set_scroll_y(int next_y);
    bool is_mode_combo_dropped() const noexcept;
    void ensure_content_range_visible(int y0, int y1);

    void paint_modal(HDC hdc);
    void paint_viewport(HDC hdc);
    void draw_icon_label(HDC dc, const RECT& button, std::string_view icon, const std::string& label, COLORREF color);
    void paint_tooltip_overlay(HDC hdc, int vw, int vh);
    static LRESULT CALLBACK advanced_control_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam,
        UINT_PTR subclass_id, DWORD_PTR reference);
    bool paint_advanced_control(HWND control, float opacity) const noexcept;

    bool closing() const noexcept { return close_requested_ || (modal_motion_ && modal_motion_->exiting); }
    void close_from_user() noexcept;
    bool begin_modal_motion(bool exiting) noexcept;
    bool present_modal_motion(float opacity) noexcept;
    void advance_modal_motion() noexcept;
    void restore_modal_presentation() noexcept;
    void toggle_advanced();
    void start_disclosure(Disclosure& disclosure, bool opening, float intrinsic_height_css);
    void advance_disclosures();
    void present_disclosures();
    int update_advanced_extent() noexcept;
    RECT advanced_clip() const noexcept;
    RECT console_clip() const noexcept;

    bool handle_modal_key_down(MSG& msg);
    void set_keyboard_focus_visible(bool visible);
    void move_focus_by(int delta);
    void apply_focus_to_index(int index, bool reveal = true);
    int find_focus_index(FocusKind kind, std::string_view item_id) const noexcept;
    int find_focus_index_for_hwnd(HWND hwnd) const noexcept;
    void activate_custom_item(int index);
    int pointer_target_at(HWND surface, POINT point) const noexcept;
    bool matches_pointer_press(const PointerPress& press, const FocusEntry& entry) const noexcept;
    void begin_pointer_press(HWND surface, POINT point);
    void release_pointer_press(HWND surface, POINT point);
    void cancel_pointer_press(HWND surface = nullptr) noexcept;
    bool handle_set_cursor(HWND surface, LPARAM lparam) const noexcept;

    void handle_modal_mouse_move(int mx, int my);
    void handle_viewport_mouse_move(int vx, int vy);
    void update_hover_tooltip(int vx, int vy);

    void show_toast(ToastKind kind, std::string title, std::string description, bool reflow = true);
    bool clear_toast();
    void copy_text_with_feedback(std::string_view text, std::string toast_title, std::string toast_desc);

    void trigger_copy_python_path();
    void trigger_install_packages(const std::vector<const DependencyPackage*>& pkgs);
    void trigger_uninstall_packages(const std::vector<const DependencyPackage*>& pkgs);
    void trigger_install_all();
    void trigger_refresh_features();
    void trigger_banner_action();
    void note_package_rows(bool showable);
    bool initial_installed_packages_loading() const noexcept;
    bool mutation_blocks_close() const noexcept;
    bool close_blocked() const noexcept;
    bool packages_loading() const noexcept;
    std::string active_banner_message() const;

    std::string tr(std::string_view key, std::string_view fallback) const;
    std::string tr_format(
        std::string_view key,
        std::string_view fallback,
        std::initializer_list<std::pair<std::string_view, std::string_view>> vars
    ) const;

    HINSTANCE hinstance_ = nullptr;
    HWND owner_hwnd_ = nullptr;
    HWND modal_hwnd_ = nullptr;
    HWND viewport_hwnd_ = nullptr;
    EditorModalBackdrop backdrop_;
    HWND mode_combo_hwnd_ = nullptr;
    HWND console_edit_hwnd_ = nullptr;
    HFONT mode_combo_font_ = nullptr;
    HFONT console_edit_font_ = nullptr;
    std::optional<RECT> mode_combo_clip_;
    std::optional<RECT> console_edit_clip_;
    struct ModeComboPopup {
        HWND window;
        POINT trigger_offset;
    };
    std::optional<ModeComboPopup> mode_combo_popup_;
    UINT dpi_ = 96;
    float editor_zoom_ = 1.0f;

    DependencyBackendSnapshot state_;
    DependencyBackendSnapshot pending_state_;
    bool has_pending_state_ = false;
    ThemePalette theme_;
    I18nTranslator translator_;
    DependencyDialogHostCallbacks callbacks_;

    DependencyInstallMode install_mode_ = DependencyInstallMode::Normal;
    bool show_advanced_ = false;
    Disclosure advanced_disclosure_;
    Disclosure console_disclosure_;
    PaneScrollTick disclosure_tick_;
    int advanced_intrinsic_height_ = 0;
    int advanced_visible_height_ = 0;
    int console_visible_height_ = 0;
    std::unordered_set<std::string> expanded_packages_;
    std::unordered_set<std::string> expanded_features_;

    uint64_t last_seen_mutation_seq_ = 0;
    uint64_t last_synced_console_rev_ = 0;
    bool console_text_dirty_ = true;

    // Active dismissible alert/toast inside body
    ToastKind toast_kind_ = ToastKind::None;
    std::string toast_title_;
    std::string toast_description_;

    // Window geometry and the viewport rectangle as last placed.
    RECT resting_bounds_{};
    RECT presented_viewport_rect_{};
    SIZE viewport_client_size_{};
    RECT header_rect_{};
    RECT close_x_rect_{};
    RECT viewport_rect_{};
    RECT footer_rect_{};
    RECT close_btn_rect_{};

    // Viewport content layout rects (physical px, un-scrolled)
    RECT python_row_rc_{};
    RECT copy_python_btn_rc_{};
    RECT advanced_btn_rc_{};
    RECT advanced_panel_rc_{};
    RECT mode_help_icon_rc_{};
    RECT mode_combo_rc_{};
    RECT console_rc_{};
    RECT toast_rc_{};
    RECT toast_close_rc_{};
    RECT conn_banner_rc_{};
    RECT conn_action_rc_{};
    RECT packages_header_rc_{};
    RECT install_all_btn_rc_{};
    bool show_install_all_btn_ = false;
    std::string install_all_label_;
    AllPackagesOperation cached_all_op_;
    RECT packages_empty_rc_{};
    RECT features_header_rc_{};
    RECT features_refresh_btn_rc_{};
    RECT features_empty_rc_{};

    std::vector<PackageRowLayout> package_rows_;
    std::vector<FeatureRowLayout> feature_rows_;
    std::vector<FocusEntry> focus_order_;
    int focused_index_ = -1;
    std::optional<PointerPress> pointer_press_;
    bool keyboard_focus_visible_ = false;

    // Scroll state (physical px)
    int content_height_ = 0;
    int content_height_without_scrollbar_ = 0;
    int scroll_y_ = 0;
    int max_scroll_y_ = 0;
    PaneWheelScroll wheel_scroll_;

    // Hover & floating tooltip state
    int hover_modal_part_ = 0; // 0=none, 1=header close, 2=footer close
    int hover_vp_kind_ = 0;    // 0=none, 1=copyPy, 2=adv, 3=modeHelp, 4=toastClose, 5=connAct, 6=installAll, 7=pkgHdr, 8=pkgInfo, 9=pkgPrimary, 10=pkgUninstall, 11=featRefresh, 12=featHdr, 13=featInfo
    int hover_vp_index_ = -1;
    std::string active_tooltip_text_;
    POINT tooltip_anchor_vp_{0, 0};

    // GDI resources
    const wchar_t* body_font_face_ = L"Segoe UI"; // Static family name supplied by EditorShell.
    HFONT title_font_ = nullptr;
    HFONT section_font_ = nullptr;
    HFONT body_font_ = nullptr;
    HFONT bold_font_ = nullptr;
    HFONT small_font_ = nullptr;
    HFONT footer_button_font_ = nullptr;
    HFONT tag_font_ = nullptr;
    std::span<const uint8_t> icon_masks_;
    StockIconPainter icon_painter_;
    bool has_bundled_console_font_ = false;
    HBRUSH input_bg_brush_ = nullptr;

    SIZE renderer_size_{};
    bool reflowing_ = false;
    std::optional<editor_modal_motion::Fade> modal_motion_;
    editor_modal_motion::EnterClock modal_enter_clock_;
    // When each list the package rows need was first seen after an open, for app.log.
    std::optional<editor_modal_motion::Clock::time_point> package_list_seen_;
    std::optional<editor_modal_motion::Clock::time_point> installed_list_seen_;
    bool package_rows_logged_ = false;
    PaneScrollTick modal_motion_tick_;
    float modal_opacity_ = 1.0f;

    bool suppress_control_events_ = false;
    bool in_confirm_box_ = false;
    bool pending_locale_refresh_ = false;
    bool close_requested_ = false;
    bool force_close_ = false;
};

} // namespace cn::app
