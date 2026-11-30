#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "authoring/catalog_query.hpp"
#include "authoring/graph_authoring.hpp"
#include "authoring/input_values.hpp"
#include "core/graph_store.hpp"
#include "core/schema_catalog.hpp"
#include "core/viewport.hpp"
#include "render/frame_builder.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace cn::app {

// Default Win32 application message posted to the owner window when AuthoringPanel
// queues one or more AuthoringActions (Win32App uses WM_APP+1 backend, WM_APP+2 file).
inline constexpr UINT kDefaultWmAppAuthoringEvent = WM_APP + 3;

struct OpenDialogResult;
struct OpenDialogSessionState;

OpenDialogResult browse_node_input_path(
    HWND owner,
    const InputSchema& input,
    std::string_view current,
    std::string_view initial_directory,
    OpenDialogSessionState* open_dialog_session
);

// Concrete editor actions emitted by CanvasAuthoringController and AuthoringPanel.
// Win32App dispatches these directly to GraphStore / panel visibility / Save without
// reimplementing authoring gestures, catalog filtering, or input validation.
struct AuthoringAction {
    enum class Kind : uint8_t {
        None,
        ApplyEdit,     // apply `edit` via GraphStore::apply_authoring(edit, catalog)
        SelectNodes,   // dispatch GraphCommand::Type::SelectNodes with `node_ids`
        SelectEdge,    // replace the edge selection with `edge_id` (empty clears)
        SelectEdges,   // replace the edge selection with `edge_ids` (empty clears)
        OpenPalette,   // show the pane search at world_x/world_y, with a connection anchor when present
        OpenInspector, // show & focus modeless Node Inspector for selected node
        DismissPanel,  // hide active panel and restore canvas keyboard focus
        Undo,          // GraphStore::undo()
        Redo,          // GraphStore::redo()
        Save,          // trigger File Save
        StatusNotice,  // show `message` (and `is_error`) in the chrome notice bar
        Cut,                 // Ctrl+X subgraph cut to stock clipboard
        Copy,                // Ctrl+C subgraph copy to stock clipboard
        Paste,               // Ctrl+V subgraph paste from stock clipboard
        Duplicate,           // Ctrl+D duplicate selected nodes + internal edges
        DuplicateWithInputs, // Ctrl+Shift+D duplicate selected nodes + internal + inbound edges
        SelectAll,           // Ctrl+A select all nodes
    };

    Kind kind = Kind::None;
    AuthoringEdit edit;
    std::vector<std::string> node_ids;
    std::string edge_id;
    std::vector<std::string> edge_ids;
    double world_x = 0.0;
    double world_y = 0.0;
    bool has_world_pos = false;
    std::string message;
    bool is_error = false;
    std::optional<PortRef> palette_anchor;
};

// Pure read-only canvas gesture & keyboard translator for port wiring, edge selection/rewiring/
// deletion, and node deletion (matching stock ReactFlow canvas behavior).
// Mutates ONLY UiChromeState visual preview fields and returns AuthoringActions for Win32App.
class CanvasAuthoringController {
public:
    // Returns true if the event was consumed by port drag or edge selection (caller should
    // SetCapture when is_dragging_connection() becomes true and skip node drag / canvas pan).
    bool on_left_down(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const Viewport& viewport,
        float mouse_x,
        float mouse_y,
        float viewport_h,
        UiChromeState& chrome,
        std::vector<AuthoringAction>& out_actions,
        bool ctrl = false,
        bool shift = false
    );

    // Queries all node IDs (in stable store order) whose world bounding boxes are fully
    // contained inside the screen-space marquee rectangle, independent of drag direction.
    std::vector<std::string> query_marquee_selection(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const Viewport& viewport,
        float sx0,
        float sy0,
        float sx1,
        float sy1,
        int display_grid = 0
    );

    // Queries all node indices (in ascending GraphStore::nodes() order) whose world bounding
    // boxes are fully contained inside the screen-space marquee rectangle, using an already-synced
    // GraphSceneGeometry (zero string copies or scene rebuilds).
    static std::vector<size_t> query_marquee_node_indices(
        const GraphSceneGeometry& geometry,
        const GraphStore& store,
        const Viewport& viewport,
        float sx0,
        float sy0,
        float sx1,
        float sy1
    );

    // Collects every live edge ID incident to any node in `node_indices` (source or target)
    // via GraphStore::topology_index() in O(sum of incident degrees).
    static std::vector<std::string> collect_incident_edge_ids(
        const GraphStore& store,
        std::span<const size_t> node_indices
    );

    // Returns true while actively dragging a connection wire (skip node drag / pan).
    // Also updates hover glow on ports and edges when idle.
    bool on_mouse_move(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const Viewport& viewport,
        float mouse_x,
        float mouse_y,
        float viewport_h,
        UiChromeState& chrome,
        bool allow_socket_hit = true
    );

    void refresh_connection_draft(
        const GraphStore& store, const SchemaCatalog& catalog, const Viewport& viewport,
        float viewport_h, UiChromeState& chrome
    );

    // Returns true if an active connection drag completed (caller should ReleaseCapture).
    bool on_left_up(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const Viewport& viewport,
        float mouse_x,
        float mouse_y,
        float viewport_h,
        UiChromeState& chrome,
        std::vector<AuthoringAction>& out_actions
    );

    // Handles stock canvas authoring keys when the canvas has focus:
    //   Escape                 -> cancel active wire drag or click-to-connect anchor
    //   Delete / Backspace     -> delete the selected nodes and edges in one edit
    bool on_key_down(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const Viewport& viewport,
        uint32_t vk,
        bool ctrl,
        bool shift,
        float client_w,
        float client_h,
        UiChromeState& chrome,
        std::vector<AuthoringAction>& out_actions
    );

    void cancel_drag(UiChromeState& chrome) noexcept;

    // Clears stale selected/hovered edge IDs or active draft anchors after graph mutations/undo.
    void reconcile_chrome(const GraphStore& store, UiChromeState& chrome);

    using SceneGeometryProvider = std::function<const GraphSceneGeometry&()>;

    // Binds a synchronous host-owned geometry provider returning an already-synchronized
    // GraphSceneGeometry so render, fit, hit-testing, and gestures share ONE authoritative
    // geometry owner without incomplete re-syncs or duplicate caches. Caller must unbind
    // before tearing down host dependencies; when unbound, CanvasAuthoringController syncs
    // its standalone internal cache for headless consumers.
    void bind_scene_geometry_provider(SceneGeometryProvider provider) noexcept {
        host_geometry_provider_ = std::move(provider);
        if (host_geometry_provider_) {
            owned_geometry_.clear();
        }
    }
    void unbind_scene_geometry() noexcept {
        host_geometry_provider_ = nullptr;
    }

    bool is_dragging_connection() const noexcept { return dragging_connection_; }
    const std::optional<std::pair<float, float>>& incompatible_socket_center() const noexcept {
        return incompatible_socket_center_;
    }
    const GraphSceneGeometry& scene_geometry() const {
        return host_geometry_provider_ ? host_geometry_provider_() : owned_geometry_;
    }

private:
    const GraphSceneGeometry& resolve_geometry(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        const UiChromeState& chrome
    ) {
        if (host_geometry_provider_) {
            return host_geometry_provider_();
        }
        owned_geometry_.sync(store, catalog, chrome.display_grid_spacing(),
            chrome.output_activity(nullptr, chrome.individual_output_sources), chrome.dpi_scale,
            chrome.renaming_header_id());
        return owned_geometry_;
    }

    const GraphSceneGeometry& resolve_geometry(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        int display_grid
    ) {
        if (host_geometry_provider_) {
            return host_geometry_provider_();
        }
        owned_geometry_.sync(store, catalog, display_grid);
        return owned_geometry_;
    }

    SceneGeometryProvider host_geometry_provider_;
    GraphSceneGeometry owned_geometry_;
    uint64_t reconciled_edge_topology_ = 0;
    bool dragging_connection_ = false;
    bool connection_moved_ = false;
    bool connection_pointer_in_canvas_ = false;
    bool connection_projection_dirty_ = false;
    PortRef drag_anchor_{};
    std::optional<PortRef> click_anchor_;
    uint64_t connection_document_ = 0;
    std::pair<float, float> connection_start_;
    std::pair<float, float> connection_pointer_;
    std::optional<std::pair<float, float>> incompatible_socket_center_;
    std::array<uint64_t, 6> connection_candidate_revision_{};
    Viewport connection_projection_viewport_;
    uint64_t connection_projection_geometry_ = 0;
    uint64_t connection_projection_selection_ = 0;
    float connection_projection_height_ = 0.0f;
    int connection_projection_grid_ = 0;
};

// Native Win32 Unicode modeless authoring host managing two lightweight owned tool windows:
//   1. Searchable Add-Node Palette (stock schema names/categories, Enter/double-click adds, Escape dismisses)
//   2. Typed Node Inspector (fixed O(1) native control set — no giant HWND subtree per graph —
//      supporting all inputs beyond the first 8, number/slider/text/dropdown/file/directory/color
//      editing, conditional value preservation, port connect/rewire/disconnect, lock/delete,
//      undo/redo/save, high-DPI Per-Monitor v2 scaling, and keyboard Tab/Enter/Escape navigation).
class AuthoringPanel {
public:
    AuthoringPanel() = default;
    ~AuthoringPanel();
    AuthoringPanel(const AuthoringPanel&) = delete;
    AuthoringPanel& operator=(const AuthoringPanel&) = delete;

    // Creates both hidden modeless tool windows owned by owner_hwnd.
    // Posts `notify_message` to owner_hwnd whenever actions are queued.
    bool create(
        HINSTANCE hinstance,
        HWND owner_hwnd,
        UINT notify_message = kDefaultWmAppAuthoringEvent
    );
    void destroy();

    bool is_created() const noexcept { return palette_hwnd_ != nullptr && inspector_hwnd_ != nullptr; }

    void show_palette(std::optional<std::pair<double, double>> world_pos = std::nullopt);
    void hide_palette(bool restore_owner_focus = true);
    void toggle_palette(std::optional<std::pair<double, double>> world_pos = std::nullopt);
    bool is_palette_visible() const noexcept;

    void show_inspector();
    void show_inspector(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        uint64_t catalog_revision
    );
    void hide_inspector(bool restore_owner_focus = true);
    void toggle_inspector();
    bool is_inspector_visible() const noexcept;
    bool visible_inspector_needs_runtime_sync(uint64_t output_revision) const noexcept;

    void set_placement_world_pos(double world_x, double world_y) noexcept;

    // Binds shared UI-session open-dialog state and optional per-input directory history callbacks.
    void set_open_dialog_host(
        OpenDialogSessionState* open_dialog_session,
        std::function<std::string(std::string_view)> lookup_input_directory = {},
        std::function<void(std::string, std::string)> remember_input_directory = {}
    );

    // Binds an immutable shared SchemaCatalog (zero deep copy; immune to host catalog replacement).
    void bind_catalog(std::shared_ptr<const SchemaCatalog> catalog, uint64_t catalog_revision);

    // Clears any borrowed or shared catalog reference (call before destroying a borrowed host catalog).
    void unbind_catalog() noexcept;

    // Synchronizes visible palette/inspector views from the authoritative GraphStore & SchemaCatalog:
    //   - Zero deep copy of SchemaCatalog (borrows `catalog` under formal lifetime contract: caller
    //     keeps `catalog` alive until rebound, unbind_catalog(), or AuthoringPanel destruction).
    //   - Zero rebuild work when a panel is hidden.
    //   - O(1) early-out before selection scan on unchanged tokens; skips input/candidate rebuilds
    //     on geometry-only MoveNodes and skips candidate queries on input-value-only edits.
    void sync_state(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        uint64_t catalog_revision
    );

    // Immutable shared-ownership overload (zero deep copy; safe across async/host catalog swaps).
    void sync_state(
        const GraphStore& store,
        const std::shared_ptr<const SchemaCatalog>& catalog,
        uint64_t catalog_revision
    );

    // Call in the Win32 message loop BEFORE TranslateMessage/DispatchMessageW.
    // Handles keyboard navigation (Tab/Shift+Tab via IsDialogMessageW, Escape dismissal,
    // Enter add/apply, Up/Down palette search steering, and Ctrl+Z/Ctrl+Y/Ctrl+S).
    bool translate_message(MSG* msg);

    // Drains queued editor actions emitted by user interaction in the palette or inspector.
    std::vector<AuthoringAction> take_actions();
    bool has_pending_actions() const noexcept { return !pending_actions_.empty(); }
    bool is_modal_dialog_open() const noexcept { return in_modal_dialog_; }

    HWND palette_hwnd() const noexcept { return palette_hwnd_; }
    HWND inspector_hwnd() const noexcept { return inspector_hwnd_; }

private:
    struct ConnectableSourceOption {
        std::string node_id;
        int output_id = -1;
        std::string label;
        bool valid = true;
        bool would_rewire = false;
        std::string reason;
    };

    struct DropdownComboItem {
        bool is_selectable = false; // false for non-selectable group headings / separators
        size_t option_index = 0;    // index into InputSchema::options when is_selectable == true
    };

    static LRESULT CALLBACK palette_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    static LRESULT CALLBACK inspector_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    LRESULT palette_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT inspector_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    void create_palette_controls();
    void create_inspector_controls();
    void update_palette_font_and_layout();
    void update_inspector_font_and_layout();
    void layout_palette();
    void layout_inspector();
    void position_window_near_owner(HWND hwnd, bool right_side);

    const SchemaCatalog* active_catalog() const noexcept {
        return owned_catalog_ ? owned_catalog_.get() : borrowed_catalog_;
    }

    void sync_state_impl(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        uint64_t catalog_revision
    );

    void rebuild_palette_categories();
    void refresh_palette_results();
    void update_palette_details();
    void commit_selected_palette_node();

    void refresh_inspector_from_snapshot(
        const GraphStore& store,
        const SchemaCatalog& catalog,
        bool preserve_focused_edit,
        bool refresh_inputs,
        bool refresh_sources
    );
    void refresh_connectable_sources(
        const GraphStore& store,
        const SchemaCatalog& catalog
    );
    void populate_inspector_input_list();
    void update_inspector_inputs_header();
    void populate_inspector_editor_for_selected_slot(bool preserve_focused_edit);
    const InputSchema* resolve_bound_input_schema(
        const SchemaCatalog* catalog,
        int input_id,
        size_t schema_index,
        bool has_schema
    ) const noexcept;
    void update_inspector_connection_controls();
    void update_inspector_action_buttons();
    void set_inspector_feedback(const std::string& text, bool is_error = false);
    void update_color_swatch_brush(const ColorValue& color);

    void commit_inspector_number_text(bool step_delta, int step_sign);
    void commit_inspector_slider_pos(int track_pos, bool end_session);
    void commit_inspector_text();
    void commit_inspector_dropdown();
    bool commit_inspector_path_text();
    void browse_inspector_file_or_directory();
    void commit_inspector_color_fields();
    void pick_inspector_color_dialog();
    void commit_inspector_clear();
    void commit_inspector_reset();
    void commit_inspector_connect();
    void commit_inspector_disconnect();

    void queue_action(AuthoringAction action);

    HINSTANCE hinstance_ = nullptr;
    HWND owner_hwnd_ = nullptr;
    UINT notify_message_ = kDefaultWmAppAuthoringEvent;

    // Modeless Palette window & constant child controls
    HWND palette_hwnd_ = nullptr;
    HWND pal_cat_label_ = nullptr;
    HWND pal_cat_combo_ = nullptr;
    HWND pal_search_label_ = nullptr;
    HWND pal_search_edit_ = nullptr;
    HWND pal_list_ = nullptr;
    HWND pal_desc_label_ = nullptr;
    HWND pal_add_btn_ = nullptr;
    HWND pal_close_btn_ = nullptr;
    UINT palette_dpi_ = 96;
    HFONT palette_font_ = nullptr;
    bool palette_positioned_ = false;

    // Modeless Inspector window & constant O(1) child controls
    HWND inspector_hwnd_ = nullptr;
    HWND insp_header_label_ = nullptr;
    HWND insp_add_btn_ = nullptr;
    HWND insp_lock_btn_ = nullptr;
    HWND insp_delete_btn_ = nullptr;
    HWND insp_undo_btn_ = nullptr;
    HWND insp_redo_btn_ = nullptr;
    HWND insp_save_btn_ = nullptr;
    HWND insp_inputs_label_ = nullptr;
    HWND insp_show_inactive_chk_ = nullptr;
    HWND insp_inputs_list_ = nullptr;
    HWND insp_slot_label_ = nullptr;
    HWND insp_hint_label_ = nullptr;

    // Shared typed editor controls (shown/hidden per selected input kind)
    HWND insp_num_edit_ = nullptr;
    HWND insp_num_dec_btn_ = nullptr;
    HWND insp_num_inc_btn_ = nullptr;
    HWND insp_num_slider_ = nullptr;
    HWND insp_text_single_ = nullptr;
    HWND insp_text_multi_ = nullptr;
    HWND insp_dropdown_ = nullptr;
    HWND insp_path_edit_ = nullptr;
    HWND insp_path_browse_btn_ = nullptr;
    HWND insp_color_swatch_ = nullptr;
    HWND insp_color_mode_ = nullptr;
    HWND insp_color_hex_ = nullptr;
    HWND insp_color_pick_btn_ = nullptr;

    // Shared value commit & port connection controls
    HWND insp_apply_btn_ = nullptr;
    HWND insp_clear_btn_ = nullptr;
    HWND insp_reset_btn_ = nullptr;
    HWND insp_conn_label_ = nullptr;
    HWND insp_conn_combo_ = nullptr;
    HWND insp_conn_apply_btn_ = nullptr;
    HWND insp_conn_disc_btn_ = nullptr;
    HWND insp_feedback_label_ = nullptr;

    UINT inspector_dpi_ = 96;
    HFONT inspector_font_ = nullptr;
    HBRUSH color_swatch_brush_ = nullptr;
    COLORREF color_swatch_rgb_ = RGB(128, 128, 128);
    COLORREF custom_colors_[16]{};
    bool inspector_positioned_ = false;

    // Non-owning borrowed catalog pointer OR immutable shared ownership (zero deep copy).
    // Panel never caches raw NodeRecord*/EdgeRecord*/NodeSchema*/InputSchema* pointers across calls;
    // all persistent context uses top-level immutable IDs + value DTOs.
    const SchemaCatalog* borrowed_catalog_ = nullptr;
    std::shared_ptr<const SchemaCatalog> owned_catalog_;
    uint64_t bound_catalog_generation_ = 0;
    uint64_t bound_catalog_rev_ = 0;
    bool catalog_bound_once_ = false;

    // Cached palette view state (refreshed ONLY while palette is visible or on first show)
    bool palette_dirty_ = true;
    bool palette_synced_once_ = false;
    uint64_t palette_synced_catalog_gen_ = 0;
    uint64_t palette_synced_catalog_rev_ = 0;
    bool palette_synced_read_only_ = false;
    std::vector<std::string> palette_category_ids_; // index 0 = "" ("All Categories")
    std::vector<CatalogSearchHit> palette_hits_;
    double place_x_ = 120.0;
    double place_y_ = 120.0;

    // Cached single-node inspector view state (NO full graph copy; refreshed ONLY while visible)
    uint64_t synced_store_instance_id_ = 0;
    uint64_t synced_doc_id_ = 0;
    uint64_t synced_content_rev_ = 0;
    uint64_t synced_topology_rev_ = 0;
    uint64_t synced_selection_rev_ = 0;
    uint64_t synced_runtime_output_rev_ = 0;
    uint64_t inspector_synced_catalog_gen_ = 0;
    uint64_t inspector_synced_catalog_rev_ = 0;
    bool inspector_catalog_dirty_ = true;
    bool synced_read_only_ = false;
    bool inspector_synced_read_only_ = false;
    bool synced_can_undo_ = false;
    bool synced_can_redo_ = false;
    bool synced_is_dirty_ = false;
    bool inspector_synced_once_ = false;
    bool force_inspector_resync_ = false;
    bool force_inspector_inputs_resync_ = false;

    std::string selected_node_id_;
    std::string selected_node_title_;
    std::string selected_node_schema_id_;
    bool selected_node_locked_ = false;
    bool selected_node_disabled_ = false;
    std::vector<NodeInputRowSummary> projected_rows_;
    std::optional<NodeSelectedInputState> selected_input_;
    size_t last_total_input_count_ = 0;
    size_t last_active_input_count_ = 0;
    size_t last_inactive_unconnected_count_ = 0;
    size_t last_hidden_input_count_ = 0;
    bool show_inactive_inputs_ = false;
    int selected_input_id_ = -1;
    // Exact (node_id, input_id) currently populated into the inspector editor widgets.
    std::string editor_bound_node_id_;
    int editor_bound_input_id_ = -1;
    std::string sources_synced_node_id_;
    int sources_synced_input_id_ = -1;
    uint64_t sources_synced_store_instance_id_ = 0;
    uint64_t sources_synced_doc_id_ = 0;
    uint64_t sources_synced_topology_rev_ = 0;
    uint64_t sources_synced_catalog_gen_ = 0;
    bool sources_synced_once_ = false;
    std::vector<DropdownComboItem> dropdown_combo_items_;
    int dropdown_last_valid_combo_idx_ = -1;
    int dropdown_nav_dir_ = 0;
    std::vector<ColorKind> color_mode_kinds_;
    std::vector<ConnectableSourceOption> connectable_sources_;

    // Coalescing session ID for continuous slider scrollbar drags
    uint64_t next_coalesce_id_ = 100000;
    uint64_t active_slider_coalesce_id_ = 0;

    // Re-entrancy & action queue
    bool suppress_control_events_ = false;
    bool in_modal_dialog_ = false;
    OpenDialogSessionState* open_dialog_session_ = nullptr;
    std::function<std::string(std::string_view)> lookup_input_directory_;
    std::function<void(std::string, std::string)> remember_input_directory_;
    std::vector<AuthoringAction> pending_actions_;
};

} // namespace cn::app
