#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>

#include "core/filter_library_model.hpp"
#include "core/i18n.hpp"
#include "core/settings.hpp"
#include "platform/editor_modal_layout.hpp"
#include "platform/open_dialog.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {

struct FilterLibraryHostCallbacks {
    // BackendManager::request_filter_job on the owned session; false when it is not ready or a job runs.
    std::function<bool(FilterJob job)> request_job;
    std::function<FilterJobSnapshot()> snapshot;
    // The per-user lists in settings.storage (kFilterFavouritesStorageKey, kFilterRecentStorageKey).
    std::function<std::vector<std::string>(std::string_view key)> read_list;
    std::function<void(std::string_view key, const std::vector<std::string>& ids)> write_list;
    OpenDialogSessionState* open_dialog_session = nullptr;
    // Whether the owned backend is ready for a filter job; before it is, the dialog waits and says so.
    std::function<bool()> backend_ready;
    // app.log: the catalog's refused entries are written there and shown nowhere.
    std::function<void(const std::string& line)> log;
    // The method ids the open chain's VapourSynth nodes choose (their Method input), for the Manage view's warning.
    std::function<std::vector<std::string>()> chain_functions;
};

// The Filter Library (DESIGN 8): browse vsrepo's catalog and install from it, add the user's own files,
// and choose each staged function's node. A modal like DependencyDialog (owner-centred popup over the
// renderer, backdrop, its own message loop); its decisions come from filter_library_model.
class FilterLibraryDialog {
public:
    FilterLibraryDialog() = default;
    ~FilterLibraryDialog();
    FilterLibraryDialog(const FilterLibraryDialog&) = delete;
    FilterLibraryDialog& operator=(const FilterLibraryDialog&) = delete;

    void show_modal(
        HINSTANCE hinstance,
        HWND owner_hwnd,
        const ThemePalette& initial_theme,
        I18nTranslator initial_translator,
        const FilterLibraryHostCallbacks& callbacks,
        const wchar_t* body_font_face,
        float editor_zoom,
        std::string initial_identifier = {}   // a catalog entry to select (the node search's "Available to install")
    );

    bool is_open() const noexcept { return modal_hwnd_ != nullptr; }
    void restore_focus();
    void sync_owner_bounds();
    void request_close() noexcept;

    // Win32App calls this on every backend event: the filter jobs' revision and whether the backend is ready.
    void notify_backend_updated(uint64_t revision, bool backend_ready);
    void notify_theme_updated(const ThemePalette& theme);
    void notify_editor_zoom(float editor_zoom);
    void notify_translator_updated(I18nTranslator translator);

private:
    enum class Page : uint8_t { Library, AddFile, Manage, Placement };
    // The Manage view's panel above its action bar: a name to type, or a question before an action is saved.
    enum class ManagePanel : uint8_t { None, NewNode, MoveToNewNode, RenameNode, RenameEntry, Confirm };

    struct PlacementControls {
        HWND function = nullptr;
        HWND node = nullptr;
        HWND new_name = nullptr;
        HWND label = nullptr;
        HWND hide = nullptr;
        HWND problem = nullptr;
    };

    // The two texts of a shelf or node list row, laid out once for drawing and for the cursor.
    struct ListRowTexts {
        std::string name;
        HFONT name_font = nullptr;
        RECT name_rc{};
        std::string count;
        HFONT count_font = nullptr;
        RECT count_rc{};
    };

    static LRESULT CALLBACK modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK rows_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK button_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR subclass_id,
        DWORD_PTR reference);
    static LRESULT CALLBACK cards_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR subclass_id,
        DWORD_PTR reference);
    static LRESULT CALLBACK list_proc(HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR subclass_id,
        DWORD_PTR reference);
    LRESULT modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT rows_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    void rebuild_theme_resources();
    void destroy_theme_resources() noexcept;
    void create_controls();
    void apply_control_texts();
    void layout_controls();
    void place_modal_bounds();

    void apply_job_state();
    void on_job_finished(const FilterJobReply& reply);
    bool start_job(FilterJob job);
    bool close_blocked() const noexcept;
    void close_from_user();

    void refresh_shelves();
    void refresh_cards(bool keep_selection);
    void refresh_details();
    void select_card(int index, bool viewed);
    const FilterCatalogEntry* selected_entry() const noexcept;
    void trigger_card_action(const FilterCatalogEntry& entry);
    void trigger_stage_files(std::vector<std::filesystem::path> files);
    void pick_files(bool folder);
    void handle_drop(HDROP drop);
    void toggle_favourite();
    void open_website();
    void advance_loading();
    void begin_remove();
    void confirm_remove();

    void show_page(Page page);
    // `rebuild_lists`: false for a new entry selection, which only changes the actions' state.
    void refresh_manage(bool rebuild_lists = true);
    void layout_manage(int top, int bottom, int pad, int gap, int control_h);
    void draw_manage_node(const DRAWITEMSTRUCT& item);
    void draw_manage_entry(const DRAWITEMSTRUCT& item);
    void paint_manage(HDC hdc);
    const FilterManageEntry* selected_manage_entry() const noexcept;
    const FilterManageNode* selected_manage_node() const noexcept;
    void open_manage_panel(ManagePanel panel, std::string text = {});
    void ask_or_save(FilterManageAction action, std::string target, std::string move_to = {});
    void manage_panel_ok(bool alternative);
    void open_move_choice();
    void save_layout_edit(const FilterLayoutEdit& edit);
    void build_placement_rows();
    void destroy_placement_rows();
    void layout_placement_rows();
    void refresh_placement_problems();
    void sync_row_from_controls(size_t row);
    void open_node_choice(size_t row);
    void commit_placement();
    void discard_placement();

    void show_error(const FilterError& error);
    void show_info(std::string text);
    void clear_message();

    void paint_modal(HDC hdc);
    void draw_shelf_item(const DRAWITEMSTRUCT& item);
    void draw_card_item(const DRAWITEMSTRUCT& item);
    void draw_button(const DRAWITEMSTRUCT& item);
    void draw_field_frame(HDC hdc, RECT outer, bool focused) const;
    void theme_scrollbars() const;
    RECT card_button_rect(const RECT& item) const noexcept;
    RECT row_edit_frame(HWND edit) const noexcept;
    RECT card_content_rect(const RECT& item) const noexcept;
    ListRowTexts shelf_row_texts(const FilterShelfRow& row, const RECT& item) const;
    ListRowTexts manage_node_texts(const FilterManageNode& node, const RECT& item) const;
    bool handle_list_set_cursor(HWND list) const;
    bool handle_set_cursor(HWND surface, LPARAM lparam) const noexcept;
    bool handle_modal_key_down(MSG& msg);

    std::string tr(FilterText text) const;
    std::string tr(std::string_view key, std::string_view fallback) const;
    std::string tr_format(std::string_view key, std::string_view fallback,
        std::initializer_list<std::pair<std::string_view, std::string_view>> vars) const;
    std::string shelf_label(const FilterShelfRow& row) const;

    HINSTANCE hinstance_ = nullptr;
    HWND owner_hwnd_ = nullptr;
    HWND modal_hwnd_ = nullptr;
    EditorModalBackdrop backdrop_;
    UINT dpi_ = 96;
    float editor_zoom_ = 1.0f;
    ThemePalette theme_;
    I18nTranslator translator_;
    FilterLibraryHostCallbacks callbacks_;

    // Child controls
    HWND search_hwnd_ = nullptr;
    HWND view_library_hwnd_ = nullptr;
    HWND view_add_file_hwnd_ = nullptr;
    HWND view_manage_hwnd_ = nullptr;
    HWND manage_search_hwnd_ = nullptr;
    HWND manage_nodes_hwnd_ = nullptr;
    HWND manage_entries_hwnd_ = nullptr;
    HWND move_hwnd_ = nullptr;
    HWND rename_entry_hwnd_ = nullptr;
    HWND hide_hwnd_ = nullptr;
    HWND remove_filter_hwnd_ = nullptr;
    HWND rename_node_hwnd_ = nullptr;
    HWND delete_node_hwnd_ = nullptr;
    HWND panel_edit_hwnd_ = nullptr;
    HWND panel_ok_hwnd_ = nullptr;
    HWND panel_alt_hwnd_ = nullptr;
    HWND panel_cancel_hwnd_ = nullptr;
    HWND shelves_hwnd_ = nullptr;
    HWND cards_hwnd_ = nullptr;
    HWND action_hwnd_ = nullptr;
    HWND favourite_hwnd_ = nullptr;
    HWND website_hwnd_ = nullptr;
    HWND pick_hwnd_ = nullptr;
    HWND rows_hwnd_ = nullptr;
    HWND place_cancel_hwnd_ = nullptr;
    HWND place_install_hwnd_ = nullptr;
    HWND job_cancel_hwnd_ = nullptr;
    HWND close_hwnd_ = nullptr;
    HWND retry_hwnd_ = nullptr;
    HWND pick_folder_hwnd_ = nullptr;
    HWND remove_hwnd_ = nullptr;
    HWND remove_confirm_hwnd_ = nullptr;
    HWND remove_cancel_hwnd_ = nullptr;
    HWND remove_deps_hwnd_ = nullptr;
    HWND hovered_button_ = nullptr;
    HWND node_choice_open_ = nullptr;   // the row dropdown whose list is shown
    std::vector<PlacementControls> row_controls_;
    int rows_scroll_y_ = 0;
    int rows_content_height_ = 0;

    // Model state
    Page page_ = Page::Library;
    FilterJobSnapshot snapshot_;
    uint64_t seen_revision_ = 0;
    uint64_t seen_seq_ = 0;
    uint64_t seen_cancel_seq_ = 0;
    bool close_pending_ = false;      // closes once the running job (or the discard of a stage) has ended
    std::shared_ptr<const FilterCatalog> catalog_;
    std::shared_ptr<const FilterLayout> layout_;
    std::vector<std::string> favourites_;
    std::vector<std::string> recent_;
    std::vector<FilterShelfRow> shelves_;
    size_t shelf_index_ = 0;
    std::vector<const FilterCatalogEntry*> cards_;
    std::string selected_id_;
    std::string pending_selection_;   // show_modal's initial_identifier until the cards list it

    // Manage view: the lists from the layout's placements, the selection by name and id, the open panel.
    std::vector<FilterManageNode> manage_nodes_;
    std::vector<FilterManageEntry> manage_entries_;
    std::string manage_node_name_;
    std::string manage_entry_id_;
    ManagePanel manage_panel_ = ManagePanel::None;
    FilterManageAction confirm_action_ = FilterManageAction::Move;
    FilterManageConfirm confirm_;
    std::string confirm_target_;      // the entry's id or the node's name
    std::string confirm_move_to_;     // Move: the chosen node
    std::string confirm_target_package_;   // Remove filter: the entry's package
    RECT manage_search_rect_{};
    RECT manage_header_rect_{};
    RECT panel_rect_{};
    RECT panel_edit_rect_{};
    std::optional<FilterStage> stage_;
    std::optional<FilterPlacement> placement_;
    std::vector<FilterPlacementProblem> placement_problems_;
    std::vector<std::string> placement_targets_;
    bool placement_wanted_ = false;   // a stage finished before the layout was loaded
    bool backend_ready_ = false;
    bool catalog_failed_ = false;     // the catalog's load failed: Retry starts it again
    std::optional<FilterJob> last_job_;   // the job last sent
    std::optional<FilterJob> retry_job_;  // a job refused because a chain runs: Retry sends it again
    bool remove_confirming_ = false;  // the details pane shows Remove's confirmation
    bool remove_unused_dependencies_ = true;

    // The message band at the top of the body: a translated title and the backend's own text.
    bool message_is_error_ = false;
    std::string message_title_;
    std::string message_detail_;

    // Layout (physical px)
    RECT header_rect_{};
    RECT close_x_rect_{};
    RECT message_rect_{};
    RECT details_rect_{};
    RECT add_file_text_rect_{};
    RECT placement_header_rect_{};
    RECT footer_rect_{};
    RECT status_rect_{};
    RECT search_rect_{};       // the search field's drawn frame; the edit sits inside it
    RECT progress_rect_{};
    int remove_text_top_ = 0;   // where the Remove confirmation's text starts
    int card_height_ = 0;
    int shelf_height_ = 0;
    int entry_height_ = 0;

    // GDI resources
    const wchar_t* body_font_face_ = L"Segoe UI";
    HFONT title_font_ = nullptr;
    HFONT body_font_ = nullptr;
    HFONT bold_font_ = nullptr;
    HFONT small_font_ = nullptr;
    HFONT mono_font_ = nullptr;
    HBRUSH bg_brush_ = nullptr;

    bool hover_close_x_ = false;
    bool suppress_control_events_ = false;
    bool close_requested_ = false;
};

} // namespace cn::app
