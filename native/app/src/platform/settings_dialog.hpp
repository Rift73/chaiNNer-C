#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "backend/execution_state.hpp"
#include "core/i18n.hpp"
#include "core/settings.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_layout.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/stock_icon_painter.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

struct OpenDialogSessionState;
class SimpleSelectTypeAhead;

// Agreed Win32 WM_COMMAND ID triggered by the header gear button (and Settings menu/shortcut).
inline constexpr UINT kCommandOpenSettings = 7202;

enum class SettingsModalTab : uint8_t {
    Appearance = 0,
    Environment = 1,
    Python = 2,
    Advanced = 3,
};

struct SettingsDialogHostCallbacks {
    // Invoked on the UI thread immediately whenever any setting changes in the modal.
    // Returns the resolved active ThemePalette (e.g. resolving default-system).
    std::function<ThemePalette(const ChainnerSettings& next_settings)> on_settings_changed;

    // Invoked when a Python schema CacheSetting is enabled (clear_contents == false)
    // or its Clear Cache button is clicked (clear_contents == true).
    // Returns whether the request was queued. Enable commits after successful completion.
    std::function<bool(
        const std::string& package_id,
        const std::string& setting_key,
        const std::string& cache_directory_key,
        bool clear_contents
    )> on_cache_action;

    // Invoked when the user clicks "Start Backend" in the Python tab while backend is offline.
    std::function<void()> on_start_backend;

    // Invoked if the user clicks "Restart chaiNNer" in the modal footer (after modal closes cleanly).
    std::function<void()> on_restart_requested;

    std::function<void(UINT command)> on_editor_zoom;
    std::function<void(const RECT& screen_anchor, std::string_view path)> on_show_path_hint;
    std::function<void()> on_hide_path_hint;

    // Shared UI-session open-dialog starting directory state (non-owning; null when standalone).
    OpenDialogSessionState* open_dialog_session = nullptr;
};

// Source-measured native Win32 modal Settings dialog matching src/renderer/components/SettingsModal.tsx:
//   - Centered, with a 750 CSS px base width and room for the installed package tabs
//   - True modal ownership, focus trap, Escape/Tab/Shift+Tab/Ctrl+Tab/Arrow/Wheel keyboard support
//   - 4 fitted tabs: Appearance, Environment, Python (schema-driven from GET /packages), Advanced
//   - Clipped vertically scrollable viewport with native ComboBox/Edit controls + theme-painted switches
//   - Live immediate application and zero UI-thread settings/cache disk writes
class SettingsDialog {
public:
    SettingsDialog() = default;
    ~SettingsDialog();
    SettingsDialog(const SettingsDialog&) = delete;
    SettingsDialog& operator=(const SettingsDialog&) = delete;

    // Runs the native modal synchronously on the UI thread while pumping messages so
    // background FileWorker / BackendManager / Vulkan paint updates stay responsive.
    // Returns true if the user requested "Restart chaiNNer".
    bool show_modal(
        HINSTANCE hinstance,
        HWND owner_hwnd,
        const ChainnerSettings& initial_settings,
        const ThemePalette& initial_theme,
        I18nTranslator initial_translator,
        BackendLifecycle backend_lifecycle,
        std::shared_ptr<const std::vector<PackageSettingsGroup>> packages,
        const SettingsDialogHostCallbacks& callbacks,
        const wchar_t* body_font_face,
        float editor_zoom,
        SettingsModalTab initial_tab,
        bool keyboard_focus_visible
    );

    bool is_open() const noexcept { return modal_hwnd_ != nullptr; }
    bool accepts_editor_zoom() const noexcept { return is_open() && !in_child_file_dialog_; }
    void restore_focus();
    void sync_owner_bounds();
    void request_close() noexcept;

    // Safe live updates pushed by Win32App while the modal is open (e.g. backend finishes
    // loading /packages, selected locale JSON finishes loading, or OS dark/light mode changes).
    void notify_backend_updated(
        BackendLifecycle lifecycle,
        std::shared_ptr<const std::vector<PackageSettingsGroup>> packages
    );
    void notify_settings_loaded(const ChainnerSettings& settings, const ThemePalette& theme);
    void notify_theme_updated(const ThemePalette& theme);
    void notify_editor_zoom(float editor_zoom);
    void notify_translator_updated(I18nTranslator translator);
    void notify_status_message(std::string message);
    void notify_package_cache_enabled(
        const JsonValue& package_settings, std::string_view package_id, std::string_view setting_key
    );

private:
    enum class RowKind : uint8_t {
        AppearanceTheme,
        AppearanceLanguage,
        AppearanceAnimateChain,
        AppearanceShowMinimap,
        AppearanceSnapToGrid,
        AppearanceSnapToGridAmount,
        AppearanceViewportExportPadding,
        EnvironmentStartupTemplate,
        AdvancedCheckUpdates,
        AdvancedHardwareAcceleration,
        AdvancedAllowMultipleInstances,
        PackageToggle,
        PackageDropdown,
        PackageNumber,
        PackageCache,
        InfoBanner,
    };

    enum class FocusKind : uint8_t {
        HeaderClose,
        MainTabBar,
        MainTabPanel,
        PythonSubTabBar,
        PythonSubTabPanel,
        NativeControl, // ComboBox or Edit HWND inside viewport
        RowToggle,
        RowTemplatePick,
        RowTemplateClear,
        RowCacheClear,
        RowStartBackend,
        FooterRestart,
        FooterClose,
    };

    class TemplateTextDrag;
    struct TemplateSelectionPress {
        WPARAM keys;
        LPARAM position;
        POINT screen;
        DWORD start;
        DWORD end;
        bool tried_drag = false;
    };

    struct RowControlPress {
        FocusKind kind;
        size_t row; // Index remains valid until the active tab rows are rebuilt.
        HWND capture = nullptr;
        std::optional<TemplateSelectionPress> template_selection{};
    };

    enum class ModalPart : uint8_t {
        None, HeaderClose, AppearanceTab, EnvironmentTab, PythonTab, AdvancedTab, FooterRestart, FooterClose,
    };

    using AnimationClock = std::chrono::steady_clock;
    struct ToggleTransition {
        explicit ToggleTransition(bool initial) noexcept : from(initial ? 1.0f : 0.0f), target(initial) {}
        float update(bool next, float full_ms, AnimationClock::time_point now) noexcept;
        float value(AnimationClock::time_point now) const noexcept;
        bool active() const noexcept { return duration_ms > 0.0f; }
        bool unfinished(AnimationClock::time_point now) const noexcept {
            return active() && now - started < std::chrono::duration<float, std::milli>(duration_ms);
        }
        void finish() noexcept { duration_ms = 0.0f; }

        float eased_progress(AnimationClock::time_point now) const noexcept;
        AnimationClock::time_point started{};
        float from;
        float duration_ms = 0.0f;
        float shortening = 1.0f;
        bool target;
    };

    struct SwitchVisual {
        struct Frame {
            float track;
            float thumb;
            float halo;
        };

        SwitchVisual(bool checked, bool focused) noexcept : track(checked), thumb(checked), halo(focused) {}
        bool active() const noexcept { return track.active() || thumb.active() || halo.active(); }
        bool unfinished(AnimationClock::time_point now) const noexcept {
            return track.unfinished(now) || thumb.unfinished(now) || halo.unfinished(now);
        }
        void finish() noexcept { track.finish(); thumb.finish(); halo.finish(); }

        ToggleTransition track;
        ToggleTransition thumb;
        ToggleTransition halo;
    };

    struct TabVisual {
        ToggleTransition selection{false};
        ToggleTransition press{false};
        ToggleTransition focus{false};

        bool active() const noexcept { return selection.active() || press.active() || focus.active(); }
        bool unfinished(AnimationClock::time_point now) const noexcept {
            return selection.unfinished(now) || press.unfinished(now) || focus.unfinished(now);
        }
    };

    struct RowModel {
        RowKind kind = RowKind::InfoBanner;
        std::string title;
        std::string description;
        bool disabled = false;

        // Dropdown data
        std::vector<std::pair<std::string, std::string>> options; // (value, label)
        bool dropdown_small = true;
        std::string current_string;

        // Toggle / cache data
        bool current_bool = false;
        std::optional<SwitchVisual> switch_visual;

        // Number data
        double current_number = 0.0;
        double min_number = 0.0;
        double max_number = 100.0;
        bool is_integer = true;
        bool number_out_of_range = false;

        // Package setting metadata
        std::string package_id;
        std::string setting_key;
        std::string cache_directory_key;

        // Computed layout inside viewport content coordinates (physical px, un-scrolled)
        int y0 = 0;
        int y1 = 0;
        RECT divider_rect{};
        RECT title_rect{};
        RECT description_rect{};
        std::vector<std::wstring> title_lines;
        std::vector<std::wstring> description_lines;
        RECT primary_rect{};   // control rect in content coords
        RECT secondary_rect{}; // clear button / stepper up rect
        RECT tertiary_rect{};  // stepper down rect
        RECT number_edit_rect{};
        RECT template_edit_rect{};
        HWND native_ctrl = nullptr;
        int control_id = 0;
    };

    struct FocusEntry {
        FocusKind kind = FocusKind::FooterClose;
        int row_index = -1; // index into rows_ when inside viewport
        HWND hwnd = nullptr;
        int content_y0 = 0;
        int content_y1 = 0;
        bool enabled = true;
    };

    struct FocusAnchor {
        bool valid = false;
        FocusKind kind = FocusKind::FooterClose;
        RowKind row_kind = RowKind::InfoBanner;
        std::string package_id;
        std::string setting_key;
    };

    static LRESULT CALLBACK modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK viewport_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK combo_subclass_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK number_edit_proc(
        HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
    );
    static LRESULT CALLBACK template_control_proc(
        HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
    );
    static LRESULT CALLBACK switch_control_proc(
        HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
    );
    void paint_template_edit(HWND edit, HDC dc);
    void paint_template_clear(const DRAWITEMSTRUCT& item);
    void paint_switch_control(RowModel& row, HDC dc);
    static bool is_switch_kind(RowKind kind) noexcept;
    static void sync_switch_check(const RowModel& row) noexcept;
    bool switch_control_focused(const RowModel& row) const noexcept;
    SwitchVisual::Frame sample_switch(RowModel& row, bool focused, AnimationClock::time_point now) noexcept;

    LRESULT modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT viewport_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    bool compute_and_apply_window_bounds(bool force_round = false);
    bool position_modal(bool force_round = false) noexcept;
    bool position_viewport() noexcept;
    RECT viewport_bounds() const noexcept;
    void invalidate_layout_rect(HWND window, RECT rectangle) const noexcept;
    void update_content_dpi(UINT monitor_dpi);
    void rebuild_fonts_for_dpi();
    void destroy_fonts() noexcept;
    void refresh_theme_brushes_and_controls();
    void destroy_brushes() noexcept;
    void destroy_theme_resources() noexcept;
    void destroy_viewport_controls();
    void apply_control_theme(HWND ctrl, bool is_combo) noexcept;
    void attach_combo_subclass(HWND combo) noexcept;
    void paint_themed_combo(HWND combo, HDC hdc, bool hovered);
    int measure_select_width(const RowModel& row, int available) const;
    bool select_focus_visible(HWND combo) const noexcept;
    bool handle_combo_draw_item(const DRAWITEMSTRUCT& dis);
    std::optional<size_t> dropdown_row_for(HWND combo) const;
    bool handle_closed_select_key(HWND combo, SimpleSelectTypeAhead& type_ahead, UINT message, WPARAM key);
    void show_settings_select(HWND combo);
    void discard_settings_select() noexcept;
    HWND find_dropped_combo() const noexcept;
    bool is_owned_modal_hwnd(HWND hwnd) const noexcept;
    bool closing() const noexcept { return close_requested_ || (modal_fade_ && modal_fade_->exiting); }
    void close_from_user(bool want_restart);
    bool begin_modal_fade(bool exiting) noexcept;
    bool set_modal_opacity(float opacity) noexcept;
    void advance_modal_fade() noexcept;
    void restore_modal_opacity() noexcept;

    void switch_main_tab(SettingsModalTab tab);
    void switch_python_sub_tab(size_t index);
    void rebuild_tab_rows();
    int preferred_dialog_width() const;
    void layout_modal_and_viewport();
    void update_scrollbar();
    void bind_scroll_accessibility();
    RECT scrollbar_thumb() const noexcept;
    int scrollbar_page_direction(POINT point) const noexcept;
    bool begin_scrollbar_gesture(POINT point, bool center_thumb);
    void move_scrollbar_thumb(int pointer_y);
    void page_scrollbar();
    void update_scrollbar_page_timer(POINT point, UINT delay) noexcept;
    void stop_scrollbar_gesture() noexcept;
    void set_scroll_y(int next_y);
    void apply_scroll_y(int next_y);
    bool place_scrolled_controls(std::optional<int> previous_scroll_y = std::nullopt) noexcept;
    void refresh_anchored_windows();
    void ensure_content_range_visible(int y0, int y1);
    void reveal_python_tab_header();

    void paint_modal(HDC hdc);
    void paint_viewport(HDC hdc);
    void draw_tab_contents(HDC hdc, const RECT& tab, std::string_view icon, std::wstring_view label, COLORREF ink,
                           bool full_label = false);
    COLORREF paint_tab_background(HDC hdc, const RECT& tab,
        TabVisual& visual, bool selected, bool pressed, bool focused, AnimationClock::time_point now);
    void on_tab_animation_tick() noexcept;

    bool handle_modal_key_down(MSG& msg);
    void set_keyboard_focus_visible(bool visible) noexcept;
    const FocusEntry* visible_focus_entry() const noexcept;
    void move_focus_by(int delta);
    void apply_focus_to_index(int index, bool reveal_scroll = true);
    int find_focus_index(FocusKind kind) const noexcept;
    int find_focus_index_for_hwnd(HWND hwnd) const noexcept;
    FocusAnchor capture_focus_anchor() const;
    void restore_focus_anchor(const FocusAnchor& anchor, bool fallback_to_main_tab);
    void activate_focused_custom_item();

    void handle_viewport_click(int vx, int vy, UINT message, WPARAM mouse_keys);
    static int control_part_at(const RowModel& row, int x, int y) noexcept;
    static ModalPart modal_tab_part(int index) noexcept;
    ModalPart modal_part_at(int mx, int my) const noexcept;
    void handle_modal_press(int mx, int my);
    void handle_modal_release(int mx, int my);
    void cancel_modal_press() noexcept;
    void cancel_python_tab_press() noexcept;
    void handle_modal_mouse_move(int mx, int my);
    void handle_viewport_mouse_move(int vx, int vy);
    void refresh_viewport_hover();
    void clear_viewport_hover();
    void set_template_hint_hover(bool inside);
    void arm_template_hint() noexcept;
    void cancel_template_hint() noexcept;
    void refresh_template_hint(bool open = false);
    std::optional<RECT> template_hint_anchor() const noexcept;
    bool handle_modal_set_cursor(HWND hwnd, LPARAM lparam);
    bool handle_viewport_set_cursor(HWND hwnd, LPARAM lparam);

    void commit_dropdown_row(size_t row_idx);
    void commit_all_number_rows(bool normalize_text);
    void commit_number_row_text(size_t row_idx, bool normalize_text, bool keep_caret_end = false);
    void step_number_row(size_t row_idx, double delta, bool focus_edit);
    void start_number_spinner(size_t row_idx, int dir);
    void stop_number_spinner() noexcept;
    void on_number_spinner_timer();
    void on_switch_animation_tick() noexcept;
    const RECT* row_control_bounds(RowControlPress press) const noexcept;
    void invalidate_row_button(RowControlPress press) noexcept;
    void begin_row_control_press(FocusKind kind, size_t row, HWND capture = nullptr) noexcept;
    void cancel_row_control_press() noexcept;
    bool row_control_release_inside(RowControlPress press, POINT point) const noexcept;
    bool release_row_control_press(int x, int y);
    void refresh_package_cache_row(size_t row_idx);
    bool defer_template_selection_press(HWND edit, WPARAM keys, LPARAM position) noexcept;
    void try_start_template_text_drag(HWND edit, LPARAM position);
    void toggle_row(size_t row_idx);
    void pick_startup_template();
    void clear_startup_template();
    void update_startup_template_field();
    void clear_cache_row(size_t row_idx);
    void emit_settings_change();
    void set_package_setting_value(const std::string& pkg_id, const std::string& key, JsonValue val);
    std::string tr(std::string_view key, std::string_view fallback) const;
    void apply_pending_locale_refresh();
    std::vector<const PackageSettingsGroup*> packages_with_settings() const;

    HINSTANCE hinstance_ = nullptr;
    std::span<const uint8_t> icon_masks_;
    StockIconPainter icon_painter_;
    HWND owner_hwnd_ = nullptr;
    HWND modal_hwnd_ = nullptr;
    HWND viewport_hwnd_ = nullptr;
    HWND template_clear_hwnd_ = nullptr;
    int next_switch_control_id_ = 0;
    EditorModalBackdrop backdrop_;
    PaneScrollTick modal_fade_tick_;
    std::optional<editor_modal_motion::Fade> modal_fade_;
    editor_modal_motion::EnterClock modal_enter_clock_;
    float modal_opacity_ = 1.0f;
    RECT resting_modal_bounds_{};
    HWND select_trigger_ = nullptr;
    HWND select_popup_ = nullptr;
    HWND suppress_select_reopen_ = nullptr;
    struct SelectOwnerMessage {
        MSG message;
        HWND previous_trigger;
    };
    std::optional<SelectOwnerMessage> select_owner_message_;
    UINT dpi_ = 96;
    float editor_zoom_ = 1.0f;

    ChainnerSettings settings_;
    ThemePalette theme_;
    I18nTranslator translator_;
    BackendLifecycle backend_lifecycle_ = BackendLifecycle::Offline;
    std::shared_ptr<const std::vector<PackageSettingsGroup>> packages_;
    SettingsDialogHostCallbacks callbacks_;

    SettingsModalTab active_tab_ = SettingsModalTab::Appearance;
    size_t active_python_sub_tab_ = 0;

    // Layout at the resting size. Presentation projects these rectangles into each HWND.
    RECT header_rect_{};
    RECT close_x_rect_{};
    RECT tab_bar_rect_{};
    RECT tab_rects_[4]{};
    RECT viewport_rect_{};
    RECT footer_rect_{};
    RECT restart_btn_rect_{};
    RECT close_btn_rect_{};

    // Python sub-tabs inside viewport content space
    int sub_tab_bar_h_ = 0;
    std::vector<RECT> sub_tab_rects_;

    std::vector<RowModel> rows_;
    std::vector<FocusEntry> focus_order_;
    int focused_index_ = -1;
    bool keyboard_focus_visible_ = false;

    // Viewport layout and scroll state (physical px)
    int content_left_ = 0;
    int content_width_ = 0;
    int content_height_ = 0;
    int scroll_y_ = 0;
    int max_scroll_y_ = 0;
    PaneWheelScroll wheel_scroll_;
    accessibility::Window scroll_accessibility_;
    RECT scroll_track_{};
    int scroll_thumb_length_ = 0;
    int scroll_thumb_grab_ = -1;
    int scroll_page_direction_ = 0;
    bool scroll_page_timer_armed_ = false;
    PaneScrollTick switch_animation_tick_;
    PaneScrollTick tab_animation_tick_;
    std::array<TabVisual, 4> main_tab_visuals_{};
    std::vector<TabVisual> python_tab_visuals_;
    std::optional<RowControlPress> pressed_row_control_;
    int space_pressed_focus_ = -1;

    // Hover state for crisp interactive feedback
    ModalPart hover_modal_part_ = ModalPart::None;
    ModalPart pressed_modal_part_ = ModalPart::None;
    int pressed_python_tab_ = -1;
    int hover_row_ = -1;
    int hover_row_part_ = 0; // 1=primary, 2=secondary, 3=tertiary
    bool template_hint_under_pointer_ = false;
    bool template_hint_shown_ = false;
    ULONGLONG template_hint_deadline_ = 0;
    std::string footer_status_;

    // GDI resources (fonts rebuilt on DPI change; brushes rebuilt on theme change)
    const wchar_t* body_font_face_ = L"Segoe UI"; // Static family name supplied by EditorShell.
    HFONT title_font_ = nullptr;
    HFONT label_font_ = nullptr;
    HFONT tab_glyph_font_ = nullptr;
    HFONT footer_font_ = nullptr;
    HFONT body_font_ = nullptr;
    HFONT desc_font_ = nullptr;
    HFONT small_font_ = nullptr;
    int number_text_h_ = 22;
    HBRUSH input_bg_brush_ = nullptr;
    HBRUSH number_bg_brush_ = nullptr;

    std::string startup_template_last_path_;
    int spinner_row_ = -1;
    int spinner_dir_ = 0;
    bool spinner_repeating_ = false;
    bool pending_package_fallback_emit_ = false;

    bool suppress_control_events_ = false;
    bool applying_window_bounds_ = false;
    bool in_child_file_dialog_ = false;
    bool template_text_drag_active_ = false;
    bool pending_locale_refresh_ = false;
    bool close_requested_ = false;
    bool restart_requested_ = false;
};

} // namespace cn::app
