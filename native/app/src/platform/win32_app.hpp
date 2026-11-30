#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <wrl/client.h>

struct IDataObject;

#include "authoring/edge_routing.hpp"
#include "authoring/graph_authoring.hpp"
#include "backend/backend_manager.hpp"
#include "core/backend_json.hpp"
#include "core/document_open_warning.hpp"
#include "core/file_worker.hpp"
#include "core/graph_store.hpp"
#include "core/i18n.hpp"
#include "core/offline_catalog.hpp"
#include "core/power_request.hpp"
#include "core/schema_catalog.hpp"
#include "core/settings.hpp"
#include "core/viewport.hpp"
#include "platform/authoring_panel.hpp"
#include "platform/dependency_dialog.hpp"
#include "platform/filter_library_dialog.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/editor_shell.hpp"
#include "platform/editor_automation.hpp"
#include "platform/format_chain_worker.hpp"
#include "platform/inline_node_editor.hpp"
#include "platform/inline_popup.hpp"
#include "platform/node_documentation_dialog.hpp"
#include "platform/open_dialog.hpp"
#include "platform/pane_search_popup.hpp"
#include "platform/pane_scroll_tick.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/node_footer_input.hpp"
#include "platform/simple_select_type_ahead.hpp"
#include "platform/preview_dock.hpp"
#include "platform/settings_dialog.hpp"
#include "platform/source_file_watcher.hpp"
#include "platform/stock_commands.hpp"
#include "platform/unsaved_dialog.hpp"
#include "platform/vsview_bridge.hpp"
#include "preview/preview_host.hpp"
#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"
#include "render/render_worker.hpp"
#include "render/startup_splash.hpp"
#include "update/staging.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <unordered_map>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {

class ExplorerDropTarget;
class SingleInstanceGuard;
struct NoteLinkTarget;
struct StockContextMenuItem;

struct AppStartupOptions {
    std::optional<std::filesystem::path> initial_file;
    std::vector<std::filesystem::path> additional_open_files;
    bool open_empty = false;
    bool open_example = false;
    bool no_autostart_backend = false; // prevents any unsolicited backend probing/start; explicit Start/Run still allowed
    BackendLaunchOptions backend;
    std::optional<IsolatedSettingsLoadResult> startup_settings;
};

enum class CatalogSource : uint8_t {
    None,
    OfflineManifest,
    LiveBackend,
};

enum class RenderLifecycle : uint8_t {
    NotStarted,
    Initializing,
    Ready,
    Releasing,
    SurfaceGone,
};

// Command-only facade owning GraphStore and Viewport.
// Win32App initializes documents explicitly via load_document() and mutates graph state ONLY
// by dispatching serializable GraphCommands or typed AuthoringEdits through GraphStore.
class GraphController {
public:
    const GraphStore& store() const noexcept { return store_; }
    const Viewport& viewport() const noexcept { return viewport_; }
    double last_viewport_move_zoom() const noexcept { return last_viewport_move_zoom_; }
    void set_display_grid(int grid) noexcept { store_.set_display_grid(grid); }

    void load_document(ChnDocument doc) {
        store_.load_document(std::move(doc));
        runtime_output_changes_.clear();
    }
    std::vector<DocumentOpenWarning> revalidate_editor_catalog(const SchemaCatalog& catalog) {
        return store_.revalidate_editor_catalog(catalog);
    }
    bool dispatch(const GraphCommand& cmd, bool record_undo = true) {
        return store_.apply(cmd, record_undo);
    }
    bool begin_move_gesture(const std::vector<std::string>& node_ids, uint64_t session_id = 0, int display_grid = 0) {
        return store_.begin_move_gesture(node_ids, session_id, display_grid);
    }
    bool update_move_gesture(double dx, double dy) {
        return store_.update_move_gesture(dx, dy);
    }
    bool finish_move_gesture(bool record_undo = true) {
        return store_.finish_move_gesture(record_undo);
    }
    bool cancel_move_gesture() {
        return store_.cancel_move_gesture();
    }
    void discard_move_gesture() noexcept {
        store_.discard_move_gesture();
    }
    bool has_active_move_gesture() const noexcept {
        return store_.has_active_move_gesture();
    }
    AuthoringApplyResult apply_authoring(
        const AuthoringEdit& edit,
        const SchemaCatalog& catalog,
        bool record_undo = true,
        std::span<const std::string> checkpoint_edge_selection = {}
    ) {
        return store_.apply_authoring(edit, catalog, record_undo, checkpoint_edge_selection);
    }
    AuthoringApplyResult paste_clipboard_chain(
        std::string_view utf8_json,
        const ClipboardPastePlacement& placement,
        bool select_created = true,
        bool record_undo = true,
        std::string_view deterministic_seed = {},
        const SchemaCatalog* catalog = nullptr,
        bool complete_catalog = false
    ) {
        return store_.paste_clipboard_chain(
            utf8_json, placement, select_created, record_undo, deterministic_seed, catalog, complete_catalog
        );
    }
    bool undo(std::vector<std::string>* restored_rewire_selection = nullptr) {
        return store_.undo(restored_rewire_selection);
    }
    bool redo() { return store_.redo(); }
    void mark_edges_selection_touched(std::span<const std::string> edge_ids) {
        store_.mark_edges_selection_touched(edge_ids);
    }
    uint64_t bind_runtime_output_types(std::string_view node, bool temporary) {
        return store_.bind_runtime_output_types(node, temporary);
    }
    bool update_runtime_output_types(std::string_view node, uint64_t generation, RuntimeOutputTypes types) {
        const bool changed = store_.update_runtime_output_types(node, generation, std::move(types));
        if (changed) runtime_output_changes_.emplace_back(node);
        return changed;
    }
    void invalidate_runtime_output_types(std::string_view node) {
        if (store_.invalidate_runtime_output_types(std::span{&node, 1u})) runtime_output_changes_.emplace_back(node);
    }
    void clear_runtime_output_types(bool temporary_only = false) {
        store_.clear_runtime_output_types(temporary_only, &runtime_output_changes_);
    }
    bool reconcile_runtime_dropdowns(const SchemaCatalog& catalog) {
        const bool changed = store_.reconcile_dropdowns_for_output_changes(runtime_output_changes_, catalog);
        runtime_output_changes_.clear();
        return changed;
    }
    bool mark_saved(
        uint64_t expected_doc_id,
        uint64_t snapshotted_state_token,
        std::shared_ptr<const CanonicalChainSnapshot> snapshotted_canonical,
        std::string path,
        std::string display_name,
        bool update_path = true
    ) {
        return store_.mark_saved(
            expected_doc_id,
            snapshotted_state_token,
            std::move(snapshotted_canonical),
            std::move(path),
            std::move(display_name),
            update_path
        );
    }

    bool set_viewport(const Viewport& vp, bool interactive = false) noexcept {
        if (vp == viewport_) return false;
        viewport_ = vp;
        if (interactive) remember_viewport_move();
        return true;
    }
    bool pan_viewport(double dx, double dy) noexcept {
        if (dx == 0.0 && dy == 0.0) return false;
        viewport_.pan_by(dx, dy);
        return true;
    }
    void remember_viewport_move() noexcept { last_viewport_move_zoom_ = viewport_.zoom; }

private:
    GraphStore store_;
    std::vector<std::string> runtime_output_changes_;
    Viewport viewport_;
    // The resize scale starts at 1 and follows interactive moves of the main canvas.
    double last_viewport_move_zoom_ = 1.0;
};

class Win32App {
public:
    Win32App() = default;
    ~Win32App();
    Win32App(const Win32App&) = delete;
    Win32App& operator=(const Win32App&) = delete;

    int run(HINSTANCE hinstance, int show_cmd, AppStartupOptions opts, SingleInstanceGuard* single_instance = nullptr);

    // Read-only catalog state exposed separately from backend execution status.
    // `editor_catalog*()` returns the composed authoring catalog (live authoritative over shared IDs
    // with staged offline edit-only fallback). `live_catalog*()` exposes ONLY the running backend's
    // authoritative runtime /nodes catalog and stays empty/null until the backend is live.
    bool is_offline_catalog_ready() const noexcept { return offline_catalog_ready_; }
    bool is_live_catalog_ready() const noexcept { return live_catalog_ != nullptr && !live_catalog_->empty(); }
    CatalogSource editor_catalog_source() const noexcept { return editor_catalog_source_; }
    const SchemaCatalog& editor_catalog() const noexcept { return *editor_catalog_; }
    std::shared_ptr<const SchemaCatalog> editor_catalog_shared() const noexcept { return editor_catalog_; }
    const SchemaCatalog* live_catalog() const noexcept {
        return (live_catalog_ && !live_catalog_->empty()) ? live_catalog_.get() : nullptr;
    }
    std::shared_ptr<const SchemaCatalog> live_catalog_shared() const noexcept { return live_catalog_; }
    uint64_t editor_catalog_revision() const noexcept { return editor_catalog_rev_; }

    // Render owner readiness is explicitly distinct from whether the first frame has been submitted.
    RenderLifecycle render_lifecycle() const noexcept { return render_lifecycle_; }
    bool is_render_ready() const noexcept { return render_lifecycle_ == RenderLifecycle::Ready; }
    bool has_submitted_first_frame() const noexcept { return has_submitted_first_frame_; }

    // Read-only execution/config observability accessors (UI-thread state).
    int execution_number() const noexcept { return execution_number_; }
    const BackendRunDiagnostics& last_run_diagnostics() const noexcept { return last_run_diagnostics_; }
    const std::string& isolated_settings_error() const noexcept { return isolated_settings_error_; }
    const std::string& last_notice() const noexcept { return chrome_.local_notice; }
    bool has_local_error() const noexcept { return chrome_.has_local_error; }

    // Live settings, resolved theme, i18n, storage, and restart-only Advanced flags seams for
    // sibling UI components (shell/sidebar, menus, canvas/cards, inline controls, etc.).
    // All mutations run on the UI thread through Win32App's single FileWorker settings writer.
    using AdvancedFlagsHook = std::function<void(const AdvancedRestartStatus&)>;

    bool is_isolated_settings_loaded() const noexcept { return isolated_settings_loaded_; }
    const ChainnerSettings& settings() const noexcept { return settings_; }
    const ThemePalette& resolved_theme() const noexcept { return resolved_theme_; }
    uint64_t settings_revision() const noexcept { return settings_revision_; }
    uint64_t subscribe_settings(SettingsObserverRegistry::Callback cb) {
        return settings_observers_.subscribe(std::move(cb));
    }
    void unsubscribe_settings(uint64_t token) {
        settings_observers_.unsubscribe(token);
    }

    // Localized string lookup for stock dotted keys (e.g. "settings.title", "common.close"),
    // backed by lazy on-demand locale JSON loading with stock English fallback.
    const I18nTranslator& translator() const noexcept { return translator_; }
    std::string translate(std::string_view key, std::string_view fallback = {}) const {
        return translator_.translate(key, fallback);
    }
    std::string translate_format(
        std::string_view key,
        std::string_view fallback,
        std::initializer_list<std::pair<std::string_view, std::string_view>> vars
    ) const {
        return translator_.translate_format(key, fallback, vars);
    }

    // Coordinated single-writer API for `settings.storage` (including stock `settings.storage.recent`
    // used by useOpenRecent) so other components never open a second settings.json writer.
    const JsonValue* settings_storage_value(std::string_view key) const noexcept;
    void set_settings_storage_value(std::string key, JsonValue value);
    void update_settings_storage_value(
        std::string key,
        const std::function<JsonValue(const JsonValue*)>& mutator
    );
    std::vector<std::string> recent_files() const;
    void push_recent_file(std::string_view path);
    void remove_recent_file(std::string_view path);
    void clear_recent_files();

    // Restart-only Advanced flags hook (hardwareAcceleration / allowMultipleInstances).
    // Exposes startup-applied vs configured values without overclaiming host subsystems
    // that are not yet wired, kept apart from any other chaiNNer install.
    AdvancedRestartStatus advanced_restart_status() const noexcept;
    void set_advanced_flags_hook(AdvancedFlagsHook hook);

    // Dependency Manager entry point & available-updates badge seam (also driven by WM_COMMAND 7204).
    // Coordinates cleanly with EditorShell header buttons without modifying shell layout here.
    void request_dependency_manager(bool keyboard_focus_visible);
    // The Filter Library (also WM_COMMAND kEditorShellFilterLibraryCommand): the entry for menus and search.
    // `identifier`: a catalog entry to select on opening (the node search's "Available to install").
    void request_filter_library(std::string identifier = {});
    size_t available_dependency_updates() const noexcept;

    // CSS-equivalent dialogs can combine this with their own monitor DPI.
    float renderer_zoom_factor() const noexcept { return renderer_zoom_factor_; }

private:
    friend class ExplorerDropTarget;
    friend class InlineNodeEditor;
    friend class NodeFooterInput;
    enum class OfflineCatalogState : uint8_t {
        Missing,
        Ready,
        Invalid,
    };

    enum class DragMode : uint8_t {
        None,
        PanCanvas,
        PanMinimap,
        DragNode,
        MarqueeSelect,
        ConnectPort,
        EdgeUnlink,
        CanvasControlButton,
        NodeFooter,
        OutputEye,
        ToolbarButton,
        PreviewHeaderButton,
        MaximizePreview,
        PreviewComparisonButton,
        PreviewComparisonSplit,
        ResizePreviewSplit,
        PanPreview,
        ResizeNote,
        ScrollNoteThumb,
    };

    struct UnreportedSaveFailure {
        std::filesystem::path real_path;
        std::string message;
        // Non-zero once submitted in a FrameScene whose error banner displayed `message`;
        // considered visibly shown only after render_worker_.last_presented_frame_seq() >= this.
        uint64_t presented_target_frame_seq = 0;
    };

    // Tracks user-selected Save As destination while async save(s) to that destination are in flight
    // so subsequent Ctrl+S follows the intended destination instead of the prior source_path.
    struct PendingSaveDestination {
        uint64_t doc_id = 0;
        uint64_t request_id = 0;
        std::filesystem::path path;
    };

    struct PendingAfterSave {
        enum class Kind : uint8_t {
            None,
            NewDocument,
            OpenDialog,
            OpenPath,
            OpenExample,
            CloseWindow,
        };
        Kind kind = Kind::None;
        uint64_t save_request_id = 0;
        uint64_t expected_doc_id = 0;
        uint64_t expected_state_token = 0;
        std::optional<FileWorkResult> parsed_open;
    };

    struct EditorAlertCloseRequest {
        uint64_t document = 0;
        uint64_t state_token = 0;
        std::optional<UnsavedChangesChoice> choice;
    };

    enum class SeekPreviewOrder { Single, TryInterimFirst, FinishAfterInterim };

    // Tracks one-click Run from cold idle while the isolated backend starts and fetches live /nodes.
    struct ScopedRunRequest {
        BackendRunPart part;
        bool individual_preview = false;
        uint64_t maximized_view_ticket = 0;
        std::optional<int64_t> preview_frame = std::nullopt;
        std::optional<int> preview_clip_output = std::nullopt;
        bool preserve_focused_edit = false;
        uint64_t seek_gesture = 0;
        BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
        SeekPreviewOrder seek_order = SeekPreviewOrder::Single;
        std::vector<std::pair<std::string, int>> seek_sources{};

        bool frame_preview() const noexcept { return individual_preview || preview_frame.has_value(); }
    };

    struct PendingRunRequest {
        bool active = false;
        uint64_t expected_doc_id = 0;
        uint64_t expected_state_token = 0;
        uint64_t armed_exec_rev = 0;
        std::optional<ScopedRunRequest> scoped;
    };
    struct EditorErrorAlert {
        uint64_t document_id;
        std::string message;
        std::string trace;
        bool from_file_open = false;
        uint64_t arrival = 0;
    };
    struct DocumentWarningQueue {
        uint64_t document_id;
        std::vector<DocumentOpenWarning> warnings;
        uint64_t arrival = 0;
    };
    struct FramePreviewOwner {
        uint64_t run_revision;
        uint64_t document_revision;
        std::string node_id;
        uint64_t seek_input_signature;
        uint64_t seek_gesture = 0;
        BackendPreviewMode mode = BackendPreviewMode::Ordinary;
        uint64_t view_ticket = 0;
        std::optional<int64_t> started_frame;
    };
    struct FrameSeekSteps {
        uint64_t document_id = 0;
        uint64_t gesture = 0;
        std::string node;
        std::vector<std::pair<std::string, int>> sources;
        int64_t frame = 0;
        uint64_t view_ticket = 0;
        ULONGLONG finish_at = 0;
        bool by_key = false;
    };
    struct ConnectedPreviewBinding {
        std::vector<ConnectedPreviewInput> inputs;
        uint64_t run_revision;
    };

    // Tracks a single in-flight offscreen Vulkan viewport export (Ctrl+P PNG or Ctrl+Shift+P clipboard).
    struct PendingViewportExport {
        enum class Target : uint8_t {
            None,
            File,
            Clipboard,
        };
        bool active = false;
        Target target = Target::None;
        uint64_t capture_request_id = 0;
        uint64_t file_work_request_id = 0;
        uint64_t document_id = 0;
        uint64_t graph_state = 0;
        uint64_t geometry_revision = 0;
        uint64_t preview_revision = 0;
        uint64_t catalog_revision = 0;
        uint64_t seek_videos_revision = 0;
        uint64_t seek_labels_revision = 0;
        uint64_t progress_layout_revision = 0;
        std::array<double, 4> graph_bounds{};
        uint32_t width = 0;
        uint32_t height = 0;
        double left = 0.0;
        double top = 0.0;
        std::filesystem::path output_path;
    };

    struct SubmittedState {
        bool valid = false;
        uint64_t store_rev = 0;
        Viewport viewport{};
        std::pair<double, double> canvas_scroll{};
        uint64_t exec_rev = 0;
        uint64_t catalog_rev = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        ToolbarAction hovered = ToolbarAction::None;
        ToolbarAction pressed = ToolbarAction::None;
        std::string io_status;
        std::string notice;
        bool has_local_error = false;
        bool has_error_banner = false;

        // Live authoring visual state (draft wire, port/edge hover, selected edge, marquee)
        uint64_t edge_selection_revision = 0;
        std::string hovered_edge_id;
        std::string hovered_breakpoint_node_id;
        bool hovered_edge_unlink = false;
        std::string colliding_edge_id;
        std::string colliding_node_id;
        bool alt_held = false;
        std::optional<PortRef> hovered_port;
        ConnectionDraftVisual connection_draft;
        SelectionMarqueeVisual selection_marquee;

        // Docked preview pane & texture state
        uint64_t preview_ui_rev = 0;
        uint64_t seek_layout_revision = 0;
        uint64_t progress_layout_revision = 0;
        uint64_t preview_texture_gen = 0;
        uint64_t provisional_dock_texture_gen = 0;
        uint64_t provisional_inline_texture_gen = 0;
        bool preview_dock_visible = false;
        float preview_dock_width = 0.0f;
        PreviewDockButton preview_hovered_btn = PreviewDockButton::None;
        PreviewDockButton preview_pressed_btn = PreviewDockButton::None;

        // Live appearance / theme / animation / shell state
        uint64_t settings_rev = 0;
        float animation_phase = 0.0f;
        float canvas_right_inset = 0.0f;
        float dpi_scale = 1.0f;
        CanvasControlAction hovered_canvas_control = CanvasControlAction::None;
        CanvasControlAction pressed_canvas_control = CanvasControlAction::None;
        bool canvas_interaction_locked = false;
        bool maximized_preview_active = false;
        std::optional<UiChromeState::NoteLinkRef> hovered_note_link;
        std::optional<UiChromeState::NoteLinkRef> focused_note_link;
        std::string scrolling_note_node_id;

        // Startup splash state
        bool startup_splash_active = false;
        double splash_overall_progress = 0.0;
        std::optional<double> splash_status_progress;
        float splash_dash_phase = 0.0f;
        std::string splash_status_text;
        uint64_t splash_bg_gen = 0u;
        uint64_t splash_front_gen = 0u;
        bool splash_is_dark = true;
    };

    static LRESULT CALLBACK wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    HMENU build_menu_bar();
    preview::PaneRect editor_content_area() const noexcept;
    bool stock_renderer_menu_enabled() const noexcept;
    void refresh_open_recent_menu();
    void update_menu_states(HMENU menu);
    void update_native_chrome();
    void refresh_text_display_settings(HWND hwnd);
    bool handle_stock_accelerator_keydown(const MSG& msg);
    void update_window_title();
    void set_notice(std::string msg, bool is_error);
    void report_run_failure(const std::optional<ScopedRunRequest>& scoped, std::string message);
    void queue_editor_error(std::string message, std::string trace = {});
    void enqueue_document_warnings(std::vector<DocumentOpenWarning> warnings);
    void present_editor_alerts();
    ChakraAlertWindowChanged editor_alert_window_changed();
    void request_close_during_editor_alert();
    void observe_run_failure();
    void set_preview_failure(const std::string& node_id, std::string message);
    void clear_notices();
    void refresh_io_status();
    bool has_active_error_banner() const noexcept;
    bool is_any_modal_open() const noexcept;
    bool has_unacknowledged_saves() const noexcept { return !outstanding_save_req_ids_.empty(); }

    // Startup splash, cached-vs-live readiness transition, and genuine startup failure handling.
    bool is_startup_editor_usable() const noexcept;
    void sync_startup_splash_state();
    void ensure_splash_logo_textures();
    void release_splash_logo_textures();
    void update_splash_animation_timer();
    std::string localized_backend_startup_status() const;
    std::string current_splash_status_text() const;
    void present_startup_failure_if_needed();
    void surface_startup_install_warning_if_needed();

    // Refreshes cached_exec_snap_ and live backend catalog ONLY on backend events / explicit commands,
    // never per frame or per mouse move.
    void refresh_backend_state();
    // Keeps the PC awake (a system-required power request) while a run is not Ready, as the
    // Electron app's power-save blocker did.
    void sync_run_power_request();
    void release_run_power_request() noexcept;
    void refresh_feature_states(bool quiet);
    void sync_taskbar_progress();
    void sync_live_backend_catalog();
    void start_backend(BackendLaunchOptions options);
    void bind_runtime_output_types(BackendRunPayloadResult& payload);
    void drain_runtime_output_types();
    void rebuild_editor_catalog();
    const RunSemanticsManifest* offline_run_semantics() const noexcept;
    bool is_waiting_for_run_prerequisites() const noexcept;
    std::string unavailable_run_semantics_detail() const;
    void check_pending_run();
    void queue_run_request(std::optional<ScopedRunRequest> scoped);
    void cancel_pending_run_if_stale();
    std::optional<BackendRunPayloadResult> build_run_payload_for_dispatch(
        const SchemaCatalog& editor_catalog,
        const SchemaCatalog& live_catalog,
        const std::optional<ScopedRunRequest>& scoped,
        BackendPreviewMode preview_mode
    ) const;
    void dispatch_backend_run(const std::optional<ScopedRunRequest>& scoped);
    bool can_read_video_source(size_t node_index) const;
    bool set_frame_seek(std::string_view node_id, int64_t frame,
                        std::span<const std::pair<std::string, int>> expected_sources = {});
    bool set_frame_seek_range_end(std::string_view node_id, int64_t frame, bool start);
    void run_this_frame(std::string_view node_id, int64_t frame);
    void read_video_source(std::string_view node_id);
    void preview_frame_seek(std::string_view node_id, bool preserve_focused_edit = false);
    bool request_frame_seek_preview(std::string_view node_id, std::optional<int64_t> frame,
                                    bool preserve_focused_edit, uint64_t gesture = 0, bool leaving_view = false);
    uint64_t begin_frame_seek_gesture(std::string_view node_id, uint64_t view_ticket, const FrameSeekTarget& target);
    std::optional<std::vector<int>> interim_viewer_omissions(const SchemaCatalog& catalog, size_t viewer,
                                                            const NodeSchema& schema) const;
    std::optional<std::vector<uint32_t>> frame_seek_preview_sizes(std::string_view node_id) const;
    bool step_frame_seek(std::string_view node_id, int64_t frame, bool by_key = false);
    int64_t displayed_frame_seek(std::string_view node_id, int64_t committed) const noexcept;
    std::optional<FrameSeekSteps> take_frame_seek_steps();
    void drop_frame_seek_steps();
    enum class FrameSeekFinish { Preview, LeavingView, CommitOnly };
    void finish_frame_seek_steps(FrameSeekFinish how = FrameSeekFinish::Preview);
    void finish_frame_seek_steps_for_edit(std::string_view node_id);
    void finish_frame_seek_key_steps();
    void clear_queued_frame_seek(uint64_t gesture);
    void abandon_frame_seek_preview(uint64_t gesture);
    void fail_frame_seek_gesture(uint64_t gesture);
    bool frame_seek_step_timer(UINT_PTR timer);
    bool frame_seek_key_up(WPARAM key);
    void clear_frame_seek_document();
    std::unordered_map<std::string, std::vector<ConnectedPreviewInput>> capture_connected_preview_sources(
        const BackendRunPayloadResult& payload, bool scoped_run) const;
    void discard_changed_connected_previews(std::optional<std::string_view> source = std::nullopt);
    uint64_t preview_input_signature(size_t node_index);
    void bind_preview_input_signatures(BackendRunPayloadResult& payload);
    void cancel_seeks_for_source_change(std::string_view node);
    FrameSeekControlLayout frame_seek_layout(std::string_view node_id);
    void layout_maximized_frame_seek(const preview::PaneRect& bounds, float scale);
    void append_maximized_frame_seek(FrameScene& scene, float scale);
    preview::PaneRect frame_seek_bounds() const noexcept;
    float frame_seek_scale() const noexcept;
    bool frame_seek_mouse_down(size_t node_index, float x, float y);
    bool execute_frame_seek_control(std::string_view node_id, FrameSeekControl control,
                                    const FrameSeekTarget& target, const FrameSeekControlLayout& layout,
                                    bool by_key = false);
    bool frame_seek_pointer(float x, float y, bool release);
    bool frame_seek_key(WPARAM key, bool shift);
    bool frame_seek_wheel(float x, float y, int delta);
    bool show_frame_seek_context_menu(float x, float y);
    bool show_frame_seek_context_menu_for_node(std::string_view id, POINT screen);
    void cancel_frame_seek(bool commit, FrameSeekFinish finish = FrameSeekFinish::CommitOnly);
    std::optional<NodeWidgetResizeHit> widget_resize_at(float x, float y);
    bool begin_widget_resize(size_t node_index, float x, float y);
    bool widget_resize_pointer(float x, float y, bool release);
    bool finish_widget_resize(bool commit);
    bool widget_resize_cursor(float x, float y);

    // Single explicitly-owned scene geometry cache shared by render, fit, hit-testing, and gestures.
    const GraphSceneGeometry& synced_scene_geometry();

    // Cancels or finalizes any active drag/marquee/wire capture cleanly (re-entrancy guarded).
    void cancel_active_interaction(bool release_capture, bool restore_selection_and_sync);
    bool marquee_selection_contains(float mx, float my);
    void update_marquee_selection(float cmx, float cmy);
    void select_canvas_node(std::string_view node_id, bool control = false);
    bool commit_node_drag_selection(bool starting_motion);
    bool begin_selected_nodes_drag(float mx, float my, bool from_marquee,
        std::string_view pressed_node = {}, bool control = false);
    void focus_canvas_node_from_pointer(std::string_view node_id);
    bool can_nudge_canvas_selection() const;
    std::pair<double, double> node_drag_world_point(
        float mx, float my, const Viewport& vp) const noexcept;
    bool update_active_node_drag_to_screen(float mx, float my);
    std::pair<double, double> canvas_drag_pan_step(float x, float y) const;
    void update_canvas_drag_auto_pan(float x, float y);
    void stop_canvas_drag_auto_pan() noexcept;
    bool on_canvas_drag_auto_pan_timer(UINT_PTR timer);
    void synchronize_socket_tooltip();
    void clear_socket_tooltip() noexcept;
    bool on_socket_tooltip_timer(UINT_PTR timer);
    void append_socket_tooltip(FrameScene& scene) const;
    struct InlineCard;
    struct InputHint;
    struct NodeHintKey {
        enum class Kind : uint8_t {
            Label, SelectedOption, Tabs, OutputTag, PathField, PreviewBackdrop, PreviewMaximize, PreviewSwap,
            ViewerControl, SeedButton, LinkToggle, NoteMode
        };
        size_t node_index = 0;
        int port_id = 0;
        Kind kind = Kind::Label;
        size_t tag_index = 0;
        bool tracks_runtime = false;
        PreviewDockButton viewer_action = PreviewDockButton::None;
        uint64_t viewer_ticket = 0;

        bool is_preview_control() const noexcept {
            return kind == Kind::PreviewBackdrop || kind == Kind::PreviewMaximize || kind == Kind::PreviewSwap;
        }
        bool is_viewer_control() const noexcept { return kind == Kind::ViewerControl; }
        bool operator==(const NodeHintKey&) const noexcept = default;
    };
    struct NodeHintTarget {
        NodeHintKey key;
        preview::PaneRect anchor;
        std::string text;
    };
    enum class NodeHintSource { Pointer, Focus };
    std::string_view preview_control_hint_label(NodeHintKey::Kind kind) const noexcept;
    std::optional<NodeHintTarget> preview_control_hint(const InlineCard& card, NodeHintKey::Kind kind) const;
    std::string_view viewer_control_hint_label(PreviewDockButton button) const noexcept;
    std::string_view visible_viewer_control_hint_label(PreviewDockButton button) const noexcept;
    std::optional<NodeHintTarget> viewer_control_hint(PreviewDockButton button) const;
    std::optional<NodeHintTarget> hit_viewer_input_hint(float x, float y) const;
    std::optional<NodeHintTarget> hit_input_hint(size_t node_index, float x, float y);
    std::optional<NodeHintTarget> pointed_input_hint();
    std::optional<NodeHintTarget> focused_input_hint();
    bool input_hints_available() const noexcept;
    bool keep_preview_hint_on_press(float x, float y);
    void update_input_hint(float x, float y, std::optional<size_t> node);
    void update_viewer_pointer_hint(float x, float y);
    void leave_viewer_hint_source(NodeHintSource source, const NodeHintKey* keep = nullptr) noexcept;
    void dismiss_viewer_control_hint(PreviewDockButton button) noexcept;
    void update_focused_input_hint();
    void synchronize_input_hint();
    void synchronize_viewer_input_hints();
    void set_input_hint(const NodeHintTarget& target, NodeHintSource source);
    void show_input_hint(const NodeHintTarget& target, bool secondary = false);
    void clear_input_hint_slot(std::optional<InputHint>& slot, bool dismiss = false,
        bool animate_preview = false) noexcept;
    void clear_pointer_input_hint() noexcept;
    void clear_input_hint(bool dismiss = false, bool animate_preview = false) noexcept;
    bool on_input_hint_timer(UINT_PTR timer);
    bool update_active_note_resize_to_screen(float mx, float my);
    void finish_or_cancel_note_resize(bool cancel);
    bool update_active_note_scroll_thumb(float my);
    void finish_note_scroll_thumb();
    void scroll_note_with_wheel(const NodeRecord& node, const NodeGeometryEntry& entry, const Viewport& viewport,
                                int delta);
    void stop_note_wheel_scroll() noexcept;
    bool note_wheel_target_is_current() const noexcept;
    bool on_note_wheel_timer(UINT_PTR timer);
    void set_note_wheel_offset(float& scroll_css, double position_px);
    void activate_note_link(const NoteLinkTarget& link);

    // Lazy authoring panel creation & visibility-gated sync (zero work while hidden).
    bool ensure_authoring_panel_created();
    void sync_authoring_panel_if_visible();
    void open_palette_at(std::optional<std::pair<double, double>> world_pos,
                         std::optional<PortRef> anchor = std::nullopt);
    void open_inspector();
    void drain_authoring_actions();
    void dispatch_authoring_actions(const std::vector<AuthoringAction>& actions);
    void on_graph_mutated(bool selection_may_have_changed);
    void bind_graph_accessibility();
    std::optional<accessibility::Element> describe_graph_accessibility(
        const accessibility::Key& key, preview::PaneRect* projected = nullptr,
        float* projected_control_border_px = nullptr, bool viewer_layout_coordinates = false);
    std::vector<accessibility::Key> graph_accessibility_children(const accessibility::Key& key, bool visible_only = true);
    std::optional<accessibility::Key> graph_accessibility_child_at(
        const accessibility::Key& parent, float x, float y, bool visible_only = true);
    std::optional<accessibility::Key> graph_accessibility_hit(
        POINT point, std::optional<std::pair<double, double>>* node_offset = nullptr);
    std::optional<accessibility::Key> take_graph_pointer_tab_key();
    void perform_graph_accessibility(const accessibility::Key& key, const accessibility::Action& action);
    bool focus_graph_accessibility(const accessibility::Key& key, bool reveal, bool show_focus = true);
    bool focus_graph_accessibility_input(uint64_t document, const std::string& node_id, int input_id,
                                         bool keyboard = true);
    bool focus_graph_accessibility_tab(uint64_t document, const std::string& node_id, int input_id,
                                      size_t choice, bool keyboard);
    struct GraphTabStop {
        accessibility::Key key;
        bool slider_thumb = false;
        float row = 0.0f;
    };
    bool advance_graph_tab(const std::optional<GraphTabStop>& from, bool backwards);
    std::vector<GraphTabStop> graph_node_tab_stops(size_t index, const accessibility::Key* from);
    bool focus_graph_tab_stop(const GraphTabStop& stop);
    bool focus_after_header_rename(uint64_t document, const std::string& node_id, bool backwards);
    bool focus_after_inline_input(uint64_t document, const std::string& node_id, int input_id, bool backwards);
    std::optional<accessibility::Key> graph_choice_tab_stop(const accessibility::Key& field,
        const accessibility::Key* focused = nullptr);
    bool is_focused_inline_slider_track(const accessibility::Key& key) const noexcept;
    bool on_graph_accessibility_key(WPARAM key, bool shift, bool repeated = false);
    bool on_focused_simple_select_message(const MSG& message);
    bool on_graph_checkbox_space(bool down, bool repeated = false);
    void graph_accessibility_pointer_focus(POINT point);
    void append_graph_accessibility_focus(FrameScene& scene);
    void update_graph_accessibility_events();
    void notify_graph_progress_values(const ExecutionSnapshot& previous, const ExecutionSnapshot& next);

    // Docked zoomable preview pane lifecycle, layout, and RenderWorker texture handoff.
    bool is_preview_pane_open() const noexcept;
    preview::PaneRect canvas_area() const noexcept;
    preview::PaneRect canvas_bounds() const noexcept;
    preview::PaneRect canvas_overlay_bounds(preview::PaneRect bounds) const noexcept;
    Viewport canvas_screen_viewport() const noexcept;
    void reveal_graph_keyboard_bounds(const preview::PaneRect& bounds);
    void set_canvas_scroll(std::pair<double, double> scroll);
    void clamp_canvas_scroll();
    float shell_scale() const noexcept;
    float visible_canvas_width() const noexcept;
    float canvas_hit_height() const noexcept;
    std::optional<size_t> canvas_node_at(float x, float y);
    static constexpr UINT_PTR kTimerVsview = 0x742A;
    struct VsviewHit {
        const std::string* node_id;
        preview::PaneRect picture;
        bool toggle;
    };
    struct VsviewPointerCapture {
        std::string node_id;
        preview::PaneRect picture;
        int32_t buttons;
        bool toggle;
    };
    void update_vsview_cards(const Viewport& viewport);
    void clear_vsview_document();
    void poll_vsview(bool frames_only = false);
    void update_vsview_timer();
    std::optional<VsviewHit> vsview_at(float x, float y);
    bool on_vsview_pointer(VsviewInputKind kind, float x, float y, int32_t value, UINT key_state, bool horizontal = false);
    bool vsview_has_keyboard_focus() const;
    bool on_vsview_key(UINT message, WPARAM key);
    void focus_vsview(std::string node_id = {});
    void release_vsview_capture();
    void toggle_vsview(const std::string& node_id);
    void set_vsview_toggle_hover(std::string_view node_id = {});
    void set_checkbox_hover(std::optional<PortRef> checkbox);
    void set_inline_control_hover(std::optional<UiChromeState::InlineControlHover> hover);
    bool frame_seek_thumb_at(const NodeRecord& node, const preview::PaneRect& track, float x, float y,
        const FrameSeekTarget* known_target = nullptr);
    std::optional<UiChromeState::InlineControlHover> frame_seek_slider_hover_at(const NodeRecord& node, float x, float y);
    void refresh_inline_control_hover(float x, float y);
    void synchronize_inline_control_hover();
    std::optional<PortRef> output_eye_at(size_t node, float x, float y);
    std::optional<PortRef> output_eye_at(float x, float y);
    void set_output_eye_hover(std::optional<PortRef> output);
    void activate_output_eye(const PortRef& output, bool pointer);
    Viewport fit_canvas_viewport();
    enum class ViewportZoomInput { Direct, Wheel, Detent, DoubleClick };
    using ViewportMotionClock = std::chrono::steady_clock;
    bool zoom_canvas_at(double x, double y, double factor, ViewportZoomInput input = ViewportZoomInput::Direct);
    ViewportZoomInput wheel_zoom_input(int delta, bool ctrl);
    bool zoom_view_at(double x, double y, double factor, ViewportZoomInput input, std::optional<uint64_t> view_ticket = {});
    bool can_animate_viewport(std::optional<uint64_t> view_ticket) const noexcept;
    bool begin_viewport_zoom_motion(const Viewport& start, const Viewport& target, ViewportZoomInput input,
                                   ViewportMotionClock::time_point now, std::optional<uint64_t> view_ticket);
    void advance_viewport_zoom_motion(ViewportMotionClock::time_point now);
    void stop_viewport_zoom_motion() noexcept;
    void update_shell_layout();
    void sync_shell_header(std::optional<unsigned> stop_spinner_step = std::nullopt);
    void sync_shell_usage_source(std::optional<bool> visible_override = std::nullopt);
    void add_sidebar_node(std::string_view schema, std::optional<EditorShell::Drop> drop);
    preview::PreviewDisplayInfo update_preview_pane_layout();
    const PreviewDockLayout& active_preview_layout() const noexcept;
    bool owns_uploaded_preview(const preview::PreviewDisplayInfo& info) const noexcept;
    bool owns_uploaded_provisional_dock(const preview::PreviewDisplayInfo& info) const noexcept;
    bool owns_uploaded_provisional_inline(const preview::InlinePreviewFrame& frame) const noexcept;
    bool clear_provisional_dock_texture();
    bool clear_provisional_inline_texture();
    void open_maximized_preview(preview::PreviewProducerIdentity producer, int layout_output_id);
    void request_close_maximized_preview();
    void close_maximized_preview();
    PreviewDockButton maximized_viewer_button_at(float x, float y) const noexcept;
    void set_maximized_viewer_button_hover(PreviewDockButton button);
    bool on_viewer_button_space(bool down, bool repeated = false);
    void cancel_viewer_button_space() noexcept;
    PreviewDockButton keyboard_focused_viewer_button() const noexcept;
    void reset_viewer_button_motion() noexcept;
    bool begin_maximized_viewer_motion(bool exiting, float opacity);
    void advance_maximized_viewer_motion();
    void stop_maximized_viewer_motion(bool keep_viewer = true);
    std::pair<float, float> maximized_viewer_layout_point(float x, float y) const noexcept;
    preview::PaneRect maximized_viewer_presented_rect(const preview::PaneRect& logical) const noexcept;
    POINT maximized_viewer_presented_point(float x, float y) const noexcept;
    static preview::PaneRect project_maximized_viewer_rect(
        const preview::PaneRect& logical, const MaximizedViewerPose& pose) noexcept;
    void append_docked_preview(FrameScene& scene, preview::PreviewDisplayInfo info, bool viewer_underlay);
    void remember_maximized_preview_opener(const std::string& node_id, int layout_output_id);
    void initialize_maximized_preview_focus();
    void toggle_preview_fullscreen();
    void update_inline_card_previews(const Viewport& screen_viewport);
    void refresh_inline_image_inventory();
    void refresh_inline_preview_textures();
    void queue_preview_texture_update(uint32_t texture_slot, PreviewTextureUpdate update);
    const InlineCard* find_inline_card(size_t node_index) const noexcept;
    const preview::PreviewProducerIdentity* inline_preview_maximize_source(const InlineCard& card) const noexcept;
    const preview::PreviewProducerIdentity* inline_preview_maximize_on_node(size_t node_index, float x, float y) const noexcept;
    const preview::PreviewProducerIdentity* inline_preview_maximize_at(float x, float y);
    void synchronize_inline_preview_buttons();
    bool inline_preview_has_image(const InlineCard& card) const noexcept;
    preview::PaneRect inline_preview_backdrop_rect_for_card(const InlineCard& card) const noexcept;
    const InlineCard* inline_preview_backdrop_on_node(size_t node_index, float x, float y,
                                                      bool include_comparison = false) const noexcept;
    const InlineCard* inline_preview_backdrop_at(float x, float y, bool include_comparison = false);
    enum class InlinePreviewButtonKind : uint8_t { Backdrop, Maximize, Swap, PickA, PickB };
    static PreviewDockButton inline_comparison_select(InlinePreviewButtonKind kind) noexcept;
    std::optional<InlinePreviewButtonKind> inline_preview_button_at(const InlineCard& card, float x, float y) const noexcept;
    void set_preview_button_hover(std::string_view node_id,
        InlinePreviewButtonKind kind = InlinePreviewButtonKind::Backdrop, bool pressed = false);
    void synchronize_control_motion_scope();
    void sample_control_motion(editor_modal_motion::Clock::time_point now);
    void clear_inline_preview_button_motion() noexcept;
    void clear_socket_hover_motion() noexcept;
    bool sample_socket_hover_motion(editor_modal_motion::Clock::time_point now);
    void clear_edge_collision_motion() noexcept;
    bool sample_edge_collision_motion(editor_modal_motion::Clock::time_point now);
    void finish_socket_validity_motion() noexcept;
    bool sample_socket_validity_motion(editor_modal_motion::Clock::time_point now);
    void set_note_mode_button_hover(std::optional<InlineNodeEditor::NoteModeButton> next);
    void remember_note_mode_buttons(const NodeRecord& node);
    void clear_note_mode_button_motion() noexcept;
    bool sample_note_mode_button_motion(editor_modal_motion::Clock::time_point now, bool finish);
    void remember_grouped_choice_buttons(const InlineNodeEditor::Target& target, const InlineNodeEditor::Field& field);
    void clear_grouped_choice_motion() noexcept;
    bool sample_grouped_choice_motion(editor_modal_motion::Clock::time_point now, bool finish);
    void stop_control_motion() noexcept;
    std::string_view preview_backdrop_label() const noexcept;
    std::optional<InlineCard> make_inline_card(const preview::NodePreviewInventory& image_node,
        const InlinePreviewLayout& layout, float zoom, bool modal) const;
    std::optional<preview::InlinePreviewSource> inline_preview_source(
        const InlineCard& card, int output, uint32_t* ready_slot = nullptr) const;
    std::optional<InlineCard> graph_inline_preview_card(size_t node_index, const GraphSceneGeometry& geometry,
        const Viewport& viewport, preview::PreviewProducerIdentity* primary_source = nullptr) const;
    void collect_inline_cards(const GraphSceneGeometry& geometry, const Viewport& viewport,
                              const preview::PaneRect& canvas, bool modal_view, std::vector<InlineCard>& cards);
    InlinePreviewVisual card_preview_visual(InlineCard& card, const preview::PaneRect& pane,
        const preview::PaneRect& clip, preview::PreviewBackdrop backdrop, bool inline_card,
        float projected_zoom, float logical_zoom, bool allow_provisional = true);
    const InlineCard* comparison_card_at(float x, float y);
    static PreviewDockButton comparison_button_at(const InlineCard& card, float x, float y) noexcept;
    bool begin_comparison_interaction(float x, float y);
    void execute_comparison_button(const InlineCard& card, PreviewDockButton button);
    const accessibility::Key* comparison_select_focus_key() const noexcept;
    double comparison_split_value(const NodeRecord& node) const noexcept;
    void commit_comparison_split(std::string_view node_id, double split);
    void set_comparison_split(const InlineCard& card, double split);
    bool on_comparison_split_key(WPARAM key);
    void focus_inline_comparison_split(const InlineCard& card);
    bool save_image_comparison(std::string_view node_id, const JsonValue& changed_fields);
    void poll_preview_updates_for_render();
    void execute_preview_button(PreviewDockButton btn);
    void show_canvas_or_preview_context_menu(float mx, float my);
    void show_node_context_menu(std::string node_id, POINT screen_point, bool opened_by_keyboard = false);
    void show_selected_nodes_context_menu(POINT screen_point, bool opened_by_keyboard = false);
    StockContextMenuItem graph_context_item(UINT command, std::string_view key, std::string_view fallback,
                                            std::string_view icon, bool enabled = true) const;
    UINT track_graph_context_menu(POINT screen_point, std::span<const StockContextMenuItem> items,
                                  bool opened_by_keyboard = false);
    bool apply_node_context_edit(const AuthoringEdit& edit, bool selection_may_change = false);
    void reset_node_context_outputs(std::span<const std::string> nodes);
    void show_note_body_context_menu(std::string node_id, POINT screen_point);
    void show_edge_context_menu(std::string edge_id, double world_x, double world_y, POINT screen_point);
    void show_breakpoint_context_menu(std::string node_id, POINT screen_point);
    void action_remove_edge(const std::string& edge_id);
    void action_add_edge_breakpoint(const std::string& edge_id, double world_x, double world_y);
    void action_remove_edge_breakpoint(const std::string& node_id);
    bool try_edge_routing_left_down(float mx, float my, bool alt, bool ctrl, bool shift);
    bool try_edge_routing_double_click(size_t node_index);
    void update_edge_routing_hover(float mx, float my);
    void update_alt_wire_insertion_preview(float mx, float my);
    bool try_commit_alt_wire_insertion_on_drop(float mx, float my);
    void clear_edge_routing_transient_state() noexcept;
    void on_alt_key_transition(bool pressed);
    void set_node_mode(const std::string& node_id, NodeMode mode);
    void request_node_documentation(std::string_view schema_id);

    void begin_document_transition(PendingAfterSave::Kind kind, std::filesystem::path open_path = {},
                                   std::optional<EditorAlertCloseRequest> confirmed_close = {});
    void defer_document_transition_until_save(PendingAfterSave::Kind kind, uint64_t save_request,
                                              uint64_t document, uint64_t state_token);
    void execute_document_transition(PendingAfterSave::Kind kind, const std::filesystem::path& open_path, bool discard_approved);
    void finish_or_defer_close(bool discard_approved);
    void begin_render_release_for_close();
    void destroy_window_once();
    // False when the render thread did not release the surface within 5 s.
    bool pump_until_surface_released();

    void apply_empty_document(bool show_notice);
    void apply_example_document();
    void apply_loaded_document(ChnDocument doc);

    void prompt_and_enqueue_open_dialog();
    bool enqueue_open_path(
        const std::filesystem::path& path,
        bool is_startup_open,
        bool from_second_instance = false,
        bool needs_unsaved_choice = false
    );
    bool has_save_for_current_state();
    bool is_live_catalog_pending() const noexcept;
    bool request_catalog_for_open();
    void clear_pending_open();
    void check_deferred_open();
    void track_staged_catalog_document();
    bool check_live_catalog_revalidation();
    // A Warning (the backend's, during a run) stays until its close button is used.
    enum class EditorToastKind { OpenInformation, Error, Warning, ExecutionRunning, ExecutionPaused };
    struct EditorToast {
        struct Reflow {
            float from_stack_offset;
            editor_modal_motion::Clock::time_point started_at;
        };

        uint32_t id;
        EditorToastKind kind;
        std::string message;
        std::string title;
        editor_modal_motion::Clock::time_point shown_at;
        std::optional<editor_modal_motion::Clock::time_point> deadline;
        std::optional<editor_modal_motion::Clock::time_point> closing_at;
        bool animate;
        preview::PaneRect bounds;
        preview::PaneRect close;
        std::optional<float> stack_offset{};
        std::optional<Reflow> reflow{};

        bool is_execution_warning() const noexcept {
            return kind == EditorToastKind::ExecutionRunning || kind == EditorToastKind::ExecutionPaused;
        }
        bool has_accessible_close() const noexcept { return kind != EditorToastKind::OpenInformation; }
    };
    void observe_authored_graph_change();
    void show_open_information(std::string message);
    void clear_open_information();
    void show_editor_error_toast(std::string message, std::string title = {});
    void show_editor_toast(std::string message, EditorToastKind kind, std::string title = {});
    void notify_editor_toast_added(uint32_t id);
    void notify_editor_toast_removed(uint32_t id);
    bool focus_editor_toast_close(uint32_t id, bool keyboard);
    bool is_editor_toast_close_keyboard_focused(uint32_t id) const;
    EditorToast* find_editor_toast(uint32_t id);
    const EditorToast* editor_toast_at(float x, float y) const;
    void remove_editor_toast(uint32_t id);
    void dismiss_editor_toast(EditorToast& toast, editor_modal_motion::Clock::time_point now);
    void schedule_editor_toast_timer(editor_modal_motion::Clock::time_point now);
    void stop_editor_toast_timers() noexcept;
    bool on_editor_toast_timer(UINT_PTR timer);
    bool update_editor_toast_hover(std::optional<std::pair<float, float>> point);
    bool press_editor_toast(float x, float y);
    bool release_editor_toast(float x, float y);
    void append_editor_toasts(FrameScene& scene);
    std::optional<std::filesystem::path> prompt_save_as_path(bool for_export_sharing = false);
    std::optional<std::filesystem::path> prompt_export_viewport_png_path();
    uint64_t enqueue_save_current(bool force_save_as, const EditorAlertCloseRequest* confirmed_close = nullptr);

    void drain_file_work_results(bool only_save_results = false);
    void drain_live_settings_and_cache_results();
    void handle_offline_catalog_result(FileWorkResult& res);
    // The stock critical alert for a node list that could not be read (Open Logs Folder / Exit Application).
    void show_node_list_failure(std::string_view error, bool fetch_failed);
    void handle_isolated_settings_result(FileWorkResult& res);
    void handle_settings_save_result(FileWorkResult& res);
    void handle_cache_dir_result(FileWorkResult& res);
    void handle_locale_load_result(FileWorkResult& res);
    void handle_viewport_png_save_result(FileWorkResult& res);
    void handle_viewport_clipboard_encode_result(FileWorkResult& res);
    void handle_clipboard_image_paste_result(FileWorkResult& res);
    void handle_open_result(FileWorkResult& res);
    void handle_save_result(
        FileWorkResult& res,
        bool& any_save_failed_in_batch,
        std::optional<PendingAfterSave>& completed_transition,
        std::string& completed_transition_fname
    );

    // Live stock Settings dialog, isolated settings.json persistence, i18n, and Appearance hooks.
    void apply_settings(ChainnerSettings next, bool schedule_save);
    void on_shell_favorites_changed(const std::vector<std::string>& favorites);
    void request_locale_for_language(std::string_view language_code);
    void sync_localized_canvas_labels();
    void notify_advanced_flags_hook_if_changed();
    void sync_theme_from_settings(bool notify_observers);
    void sync_preview_backdrop_from_settings();
    void show_main_window();
    void remember_main_window_size();
    void schedule_settings_save(bool window_size_only = false);
    void flush_pending_settings_save();
    void stop_settings_and_anim_timers();
    void update_chain_animation_timer();
    void synchronize_node_selection_motion(const GraphStore& store);
    void stop_node_selection_motion();
    void schedule_node_progress_change(std::chrono::steady_clock::time_point deadline);
    OutputActivity output_activity() const noexcept;
    bool has_output_animation();
    void set_individual_output_loading(const std::string& node, bool loading);
    struct RelaunchCommandPlan {
        bool ok = false;
        std::wstring exe_path;
        std::wstring cmdline;
        std::vector<std::filesystem::path> open_paths;
        std::wstring error_detail;
    };
    void action_open_settings(SettingsModalTab initial_tab, bool keyboard_focus_visible);
    void request_relaunch_application();
    std::vector<std::filesystem::path> collect_relaunch_open_paths() const;
    RelaunchCommandPlan build_relaunch_command_plan() const;
    bool validate_relaunch_plan_while_live();
    void clear_active_open_if_matching(uint64_t request_id) noexcept;
    void requeue_or_clear_active_open_for_close(uint64_t request_id);
    void launch_restarted_instance_if_requested();

    void drain_render_events();
    void handle_viewport_captured_event(RenderEvent& ev);
    void handle_fatal_render_after_surface_gone();

    void action_new();
    void action_open_dialog();
    void action_open_recent(size_t index);
    void action_clear_recent();
    void action_open_example();
    void action_save();
    void action_save_as();
    void action_export_for_sharing();
    void action_export_viewport(bool to_clipboard);
    void service_viewport_export();
    void release_viewport_export_images(bool renderer_available = true);
    void fail_viewport_export(std::string message);
    void action_undo();
    void action_redo();
    void action_cut();
    void action_copy();
    void copy_nodes(const std::vector<std::string>& node_ids);
    void action_paste(std::optional<std::pair<double, double>> target_world_pos = std::nullopt);
    void action_duplicate(
        bool include_inbound_edges, std::optional<std::vector<std::string>> node_ids = std::nullopt);
    void action_format_chain();
    FormatChainIdentity format_chain_identity() const noexcept;
    void finish_format_chain();
    void cancel_format_chain();
    void action_select_all();
    void set_selected_edges(std::vector<std::string> ids);
    void record_edge_selection_checkpoint();
    void action_delete_selected();
    void action_toggle_lock_selected();
    void action_run(std::optional<ScopedRunRequest> scoped = std::nullopt);
    void action_pause();
    void action_pause_resume();
    void action_stop();
    void action_view_reload(bool force_reload);
    void action_fit_view();
    bool accepts_editor_zoom() const noexcept;
    bool apply_editor_zoom_command(UINT command);
    void set_editor_zoom_level(double level, bool remember = true);
    void action_toggle_fullscreen();
    void action_help_open_url(const wchar_t* url);
    void action_help_about();
    void action_help_check_for_updates();
    // In-app update (src/renderer/components/Header/AppInfo.tsx, src/main/gui/main-window.ts).
    enum class UpdateJob : uint8_t { TakeResult, AutomaticCheck, ManualCheck, Stage, Discard };
    void start_update_job(UpdateJob job);
    void on_update_window_ready();
    void drain_update_results();
    void present_update_notices();
    void discard_update_without_restart();
    void show_update_dialog();
    bool finish_update_at_exit();
    void action_help_collect_system_info();
    void present_help_alert(ChakraAlertKind kind, const ChakraAlertPage& page, std::string_view failure_notice);
    void action_help_open_logs_folder();
    void action_toggle_disable_selected();
    void action_nudge_selected(double dx, double dy);
    void action_toggle_preview_pane();
    void action_preview_fit();
    void action_preview_actual();
    void action_preview_cycle_output(int delta);
    void action_preview_cycle_backdrop();
    void action_preview_auto_follow();
    void action_preview_clear();
    void action_open_documentation(std::optional<std::string_view> schema_id = std::nullopt);
    void action_open_support();
    void execute_toolbar_action(ToolbarAction action);
    CanvasControlAction canvas_control_at(float x, float y) const noexcept;
    bool minimap_at(float x, float y) const noexcept;
    void execute_canvas_control(CanvasControlAction action, bool export_to_clipboard = false);

    void on_left_down(float mx, float my, bool double_click = false);
    void on_left_double_click(float mx, float my);
    void on_middle_down(float mx, float my);
    void clear_pane_selection();
    void begin_canvas_pan(float mx, float my, bool clear_selection_on_click);
    void on_mouse_move(float mx, float my);
    void on_mouse_up(float mx, float my, bool left_button);
    void on_right_up(float mx, float my);
    void on_mouse_wheel(float mx, float my, int delta, bool horizontal, UINT key_state);
    void on_key_down(WPARAM vk, bool repeated = false);
    void on_menu_command(UINT id, bool from_control_click = false);
    void install_explorer_drop_target();
    void revoke_explorer_drop_target() noexcept;
    void clear_explorer_drag_state() noexcept;
    void on_explorer_drag_enter(IDataObject* data, DWORD key_state, POINT screen_pt, DWORD& effect);
    void on_explorer_drag_over(DWORD key_state, POINT screen_pt, DWORD& effect);
    void on_explorer_drag_leave() noexcept;
    void on_explorer_drop(IDataObject* data, DWORD key_state, POINT screen_pt, DWORD& effect);
    void process_pending_dropped_open_path();
    void restore_and_focus_window();
    void drain_second_instance_handoffs(bool allow_focus);
    void process_pending_second_instance();
    UnsavedChangesChoice prompt_unsaved_changes_for_transition();
    void on_drop_files(HDROP hdrop);
    void sync_automatic_source_previews();
    void schedule_automatic_source_previews();
    void dispatch_automatic_source_preview();
    void clear_automatic_source_previews(bool release_cache = false);
    void on_automatic_source_files_changed();
    bool automatic_source_window_visible() const;
    void reload_automatic_source(const std::string& node);
    bool is_automatic_source(std::string_view node) const;
    bool on_automatic_source_timer(UINT_PTR timer);
    void consume_automatic_source(const std::string& node);
    struct InlineFieldHit {
        const InputSchema* input;
        bool connected;
        preview::PaneRect checkbox_square{};
        bool on_slider_track = false;
        bool on_slider_thumb = false;
        std::optional<size_t> grouped_choice = std::nullopt;

        std::optional<UiChromeState::InlineControlHover> hover_target(uint64_t document, const std::string& node_id) const;
    };
    std::optional<InlineFieldHit> inline_field_at(size_t node_index, float x, float y);
    bool inline_slider_thumb_at(const NodeSchema& schema, const NodeRecord& node, const InputSchema& input,
        const preview::PaneRect& track, float zoom, float x, float y) const;
    bool slider_thumb_over_port(size_t node_index, float x, float y);
    void prefer_inline_slider_thumb(CanvasHitResult& hit, float x, float y);
    bool show_inline_field_context_menu(size_t node_index, float x, float y, POINT screen_point);
    void show_inline_number_context_menu(size_t node_index, InlineFieldHit field, POINT screen_point);
    void show_inline_text_context_menu(size_t node_index, const InputSchema& input, POINT screen_point);
    bool can_extract_inline_input_value(std::string_view node, int input) const;
    void extract_inline_input_value(const std::string& node, int input);
    void select_node_input_path(const std::string& node, int input);
    bool set_node_input_path(const std::string& node, int input, std::optional<std::string> path, bool pair_ncnn = true);
    void probe_ncnn_companion(std::string_view node_id, std::optional<int> picked_input = std::nullopt);
    void probe_missing_ncnn_companions();
    void handle_ncnn_companion_probe(const FileWorkResult& result);
    std::string last_input_directory(std::string_view key) const;
    void remember_input_directory(std::string key, std::string directory);
    QueryInlinePopupPlacement inline_popup_placement(const preview::PaneRect& field, bool clip_to_view = false);
    bool apply_outgoing_list_choice(HWND popup);
    std::optional<JsonValue> choose_inline_input_popup(
        std::string_view node_id, const InputSchema& input, const NodeSelectedInputState& state, const JsonValue* selected,
        const preview::PaneRect& field
    );
    bool inline_select_is_open(uint64_t document, std::string_view node_id, int input_id) const noexcept;
    bool close_inline_select(uint64_t document, std::string_view node_id, int input_id);
    void notify_inline_select_expanded(uint64_t document, const std::string& node_id, int input_id, bool expanded);
    std::optional<std::string> browse_inline_input_path(const InputSchema& input, std::string_view current,
                                                       std::string_view initial_directory);
    void edit_inline_input_color(
        uint64_t document, std::string_view node, const InputSchema& input, ColorValue initial,
        const preview::PaneRect& field,
        const std::function<bool(const ColorValue&)>& apply
    );

    // Builds and moves a complete FrameScene + optional PreviewDrawParams + atomic preview texture
    // update into RenderWorker's bounded 1-slot mailbox ONLY when state actually changed.
    void submit_frame_if_changed(bool force = false);

    struct ExplorerDragPayload {
        bool active = false;
        bool has_hdrop = false;
        UINT count = 0;
        std::filesystem::path single_path;
        bool single_is_chn = false;
    };
    ExplorerDropTarget* explorer_drop_target_ = nullptr;
    ExplorerDragPayload explorer_drag_{};
    std::optional<std::filesystem::path> pending_dropped_open_path_;
    std::optional<uint64_t> pending_canvas_drop_warning_document_;
    uint64_t pending_canvas_drop_warning_arrival_ = 0;
    struct ActiveOpenRequest {
        uint64_t request_id = 0;
        std::filesystem::path path;
        bool from_second_instance = false;
        bool needs_unsaved_choice = false;
    };
    struct ForwardedOpenRequest {
        std::filesystem::path path;
        bool needs_unsaved_choice = false;
    };
    SingleInstanceGuard* single_instance_ = nullptr;
    std::deque<ForwardedOpenRequest> pending_second_instance_opens_;
    std::optional<ActiveOpenRequest> active_open_;
    uint64_t in_flight_open_req_id_ = 0;
    size_t unsaved_prompt_done_ = 0;
    uint64_t unsaved_prompt_document_ = 0;

    HINSTANCE hinstance_ = nullptr;
    HWND hwnd_ = nullptr;
    uint32_t client_w_ = 1280;
    uint32_t client_h_ = 760;
    int show_cmd_ = SW_SHOWNORMAL;

    AppStartupOptions startup_opts_;
    GraphController controller_;
    FileWorker file_worker_;
    BackendManager backend_;

    // Cached backend execution & dependency snapshots (updated strictly on kWmAppBackendEvent / explicit commands).
    ExecutionSnapshot cached_exec_snap_;
    std::deque<EditorErrorAlert> editor_errors_;
    // Alerts take their turn in the order they came; the shown count numbers them "(i/n)" until none is left.
    uint64_t next_editor_alert_arrival_ = 1;
    size_t editor_alerts_shown_ = 0;
    std::optional<DocumentWarningQueue> document_open_warnings_;
    std::optional<FramePreviewOwner> frame_preview_owner_;
    std::unordered_map<std::string, ConnectedPreviewBinding> connected_preview_sources_;
    uint64_t last_observed_run_failure_ = 0;
    uint64_t preview_failure_content_ = 0;
    DependencyBackendSnapshot cached_dep_snap_;
    std::atomic<bool> backend_notify_pending_{false};

    // Read-only catalog state (strictly separate from GraphStore/mutable document).
    // Runtime execution uses `live_catalog_` exclusively; `offline_catalog_` remains immutable
    // across backend resets (and retains its embedded `run_semantics()`); Win32/canvas/panel
    // consumers share the single `editor_catalog_` pointer.
    std::shared_ptr<const SchemaCatalog> offline_catalog_;
    std::shared_ptr<const SchemaCatalog> live_catalog_;
    std::shared_ptr<const SchemaCatalog> editor_catalog_ = std::make_shared<const SchemaCatalog>();
    uint64_t editor_catalog_rev_ = 0;
    CatalogSource editor_catalog_source_ = CatalogSource::None;
    bool offline_catalog_ready_ = false;
    bool offline_catalog_complete_ = false;
    bool offline_catalog_load_pending_ = false;
    OfflineCatalogState offline_catalog_state_ = OfflineCatalogState::Missing;
    std::filesystem::path offline_catalog_path_;
    std::string offline_catalog_error_;
    RunSemanticsStatus run_semantics_state_ = RunSemanticsStatus::Missing;
    std::string run_semantics_error_;
    size_t offline_catalog_node_count_ = 0;
    size_t offline_staged_edit_only_count_ = 0;
    uint64_t live_backend_catalog_rev_ = 0;

    // Single explicitly-owned geometry cache shared across render, fit, hit-tests, and gestures.
    GraphSceneGeometry scene_geometry_;

    // Opt-in isolated settings.json (portable root or explicit --storage-dir; loaded/saved off-UI).
    std::filesystem::path isolated_settings_file_path_;
    bool isolated_settings_load_pending_ = false;
    bool isolated_settings_loaded_ = false;
    ChainnerSettings settings_;
    ThemePalette resolved_theme_ = resolve_theme_palette("default-dark", false);
    uint64_t settings_revision_ = 0;
    bool settings_save_dirty_ = false;
    bool window_size_save_dirty_ = false;
    bool settings_save_timer_active_ = false;
    bool settings_mutated_since_load_enqueue_ = false;
    bool track_main_window_size_ = false;
    bool changing_window_fullscreen_ = false;
    bool chain_anim_timer_active_ = false;
    std::chrono::steady_clock::time_point progress_deadline_ = std::chrono::steady_clock::time_point::max();
    bool relaunch_after_close_ = false;
    bool startup_template_applied_ = false;
    uint64_t initial_empty_doc_id_ = 0;
    uint64_t initial_empty_open_req_id_ = 0;
    std::string isolated_settings_error_;
    std::shared_ptr<const std::vector<PackageSettingsGroup>> live_packages_;
    uint64_t live_backend_packages_rev_ = 0;
    struct PendingCacheEnable {
        uint64_t request_id;
        std::string directory_key;
    };
    std::map<std::pair<std::string, std::string>, PendingCacheEnable> pending_cache_enables_;
    std::vector<FileWorkResult> deferred_file_results_;
    struct NcnnCompanionProbe {
        uint64_t document = 0u;
        std::string node;
        int source_input = -1;
        int target_input = -1;
        std::string source;
        std::string companion;
        std::optional<JsonValue> previous_target;
    };
    std::unordered_map<uint64_t, NcnnCompanionProbe> ncnn_companion_probes_;
    uint64_t ncnn_probe_topology_revision_ = 0u;
    SettingsObserverRegistry settings_observers_;
    OpenDialogSessionState open_dialog_session_;
    SettingsDialog settings_dialog_;
    DependencyDialog dependency_dialog_;
    FilterLibraryDialog filter_library_dialog_;
    std::string filter_library_request_entry_;   // the node search's chosen entry, for the posted command

    // Lazy stock i18n translator (English fallback + at most one active language JSON).
    I18nTranslator translator_;
    uint64_t latest_locale_request_id_ = 0;
    bool english_locale_requested_ = false;
    std::string pending_locale_language_;
    std::array<std::string, 3> preview_backdrop_labels_ = {
        "Background: theme colour",
        "Background: white",
        "Background: black",
    };
    std::string preview_maximize_label_ = "Maximize";
    std::string preview_swap_label_ = "Swap A and B";
    std::string viewer_real_size_label_ = "Real size";
    std::string viewer_fit_label_ = "Fit to the window (double click)";
    std::string viewer_fullscreen_label_ = "Full screen (F)";
    std::string viewer_close_label_ = "Close (Esc)";

    // Stock startup splash, cached vs live readiness, and genuine startup failure state.
    bool startup_editor_ready_ = false;
    bool startup_splash_active_ = false;
    bool initial_locale_ready_ = true;
    bool initial_backend_ready_ = false;
    void* run_power_request_ = nullptr;
    Microsoft::WRL::ComPtr<ITaskbarList3> taskbar_progress_;
    bool startup_failure_exit_pending_ = false;
    bool backend_autostart_enabled_ = false;
    bool splash_logo_decode_attempted_ = false;
    uint64_t splash_bg_texture_gen_ = 0u;
    uint64_t splash_front_texture_gen_ = 0u;
    bool splash_anim_timer_active_ = false;
    uint64_t splash_anim_origin_ms_ = 0u;
    float splash_dash_phase_ = 0.0f;
    StartupSplashProgress splash_logo_progress_;
    uint64_t last_handled_startup_failure_attempt_ = 0u;
    uint64_t startup_install_warning_shown_attempt_ = 0u;

    // Restart-only Advanced flags startup snapshot & host hook.
    bool startup_advanced_flags_captured_ = false;
    RestartOnlyAdvancedFlags startup_advanced_flags_{};
    AdvancedRestartStatus last_notified_advanced_status_{};
    bool has_notified_advanced_status_ = false;
    AdvancedFlagsHook advanced_flags_hook_;

    // Session execution counter (1-based, matching stock ExecutionContext / StaticValueInput).
    int execution_number_ = 1;
    BackendRunDiagnostics last_run_diagnostics_;

    // Authoring canvas gestures + lazily created native modeless Palette & Inspector.
    CanvasAuthoringController canvas_authoring_;
    AuthoringPanel authoring_panel_;
    EditorShell shell_;
    PaneSearchPopup pane_search_;
    std::optional<PortRef> pane_search_anchor_;
    uint64_t pane_search_runtime_revision_ = 0;
    uint64_t pane_search_catalog_revision_ = 0;
    accessibility::Window graph_accessibility_;
    std::optional<accessibility::Key> graph_accessibility_focus_;
    struct GraphPointerTabAnchor {
        accessibility::Key key;
        std::optional<std::pair<double, double>> node_offset;
        uint64_t layout_revision = 0;
    };
    std::optional<GraphPointerTabAnchor> graph_pointer_tab_anchor_;
    struct SimpleSelectTyping {
        accessibility::Key owner;
        uint64_t view_ticket = 0;
        SimpleSelectTypeAhead session;
    };
    std::optional<SimpleSelectTyping> simple_select_typing_;
    std::optional<accessibility::Key> graph_accessibility_preview_return_focus_;
    bool preview_opener_hint_pending_ = false;
    bool graph_accessibility_show_focus_ = false;
    bool graph_accessibility_modal_ = false;
    bool graph_accessibility_mode_menu_ = false;
    std::optional<NodeMode> graph_accessibility_mode_highlight_;
    uint64_t graph_accessibility_seek_revision_ = 0u;
    std::optional<uint64_t> graph_accessibility_preview_signature_;
    std::string graph_accessibility_backdrop_label_;
    std::string graph_accessibility_viewer_size_caption_;
    uint64_t graph_accessibility_progress_revision_ = 0u;
    uint64_t graph_accessibility_layout_revision_ = 0u;
    uint64_t graph_accessibility_selection_revision_ = 0u;
    uint64_t graph_accessibility_document_ = 0u;
    InlineNodeEditor inline_node_editor_;
    HWND inline_select_popup_ = nullptr;
    struct InlineSelectOwnerInput {
        MSG message;
        InlineNodeEditor::Target closed_select;
    };
    std::optional<InlineSelectOwnerInput> pending_inline_select_input_;
    std::optional<InlineNodeEditor::Target> inline_select_reopen_suppressed_;
    NodeDocumentationDialog node_docs_;
    struct AutomaticSource {
        std::string inputs;
        std::string early_shape;
        uint64_t early_attempt = 0;
        uint64_t due = 0;
        uint64_t ticket = 0;
        uint64_t minimum_run_revision = 0;
        bool eligible = false;
        bool can_keep_committed_image = false;
        bool retain_presentation_on_refresh = false;
        bool ran_individually = false;
        std::vector<uint64_t> watched_files;
    };
    bool source_file_is_settling(const AutomaticSource& source) const;
    enum class SourcePreviewInvalidation { Clear, KeepImage, KeepPresentation };
    void revoke_automatic_source_preview(const std::string& node, AutomaticSource& source,
        SourcePreviewInvalidation invalidation = SourcePreviewInvalidation::Clear);
    std::unordered_map<std::string, AutomaticSource> automatic_sources_;
    SourceFileWatcher source_file_watcher_;
    std::map<std::wstring, uint64_t, WindowsPathLess> watched_source_files_;
    std::unordered_set<uint64_t> settling_source_files_;
    uint64_t next_watched_source_file_ = 0;
    uint64_t next_source_ticket_ = 0;
    uint64_t source_document_ = 0;
    uint64_t source_content_ = 0;
    uint64_t source_topology_ = 0;
    uint64_t source_catalog_ = 0;
    uint64_t source_backend_catalog_ = 0;
    uint64_t armed_source_deadline_ = 0;
    NodeFooterInput node_footer_input_;
    VsviewBridge vsview_bridge_;
    std::optional<VsviewPointerCapture> vsview_pointer_;
    std::string vsview_focus_node_;
    std::string vsview_toggle_hover_;
    uint16_t vsview_high_surrogate_ = 0;
    UINT vsview_timer_interval_ = 0;
    bool vsview_releasing_capture_ = false;
    float monitor_scale_ = 1.0f;
    HMONITOR text_display_monitor_ = nullptr;
    bool editor_zoom_initialized_ = false;
    double editor_zoom_level_ = 0.0;
    float renderer_zoom_factor_ = 1.0f;

    // Docked zoomable preview host (weakly attached to BackendManager broadcasts).
    preview::PreviewHost preview_host_;
    std::atomic<bool> preview_notify_pending_{false};
    bool preview_has_ready_image_ = false;
    bool preview_has_available_preview_ = false;
    bool preview_user_hidden_ = false;
    bool preview_user_requested_dock_ = false;
    float preview_pane_width_dip_ = 420.0f;
    PreviewDockLayout preview_dock_;
    PreviewDockLayout preview_modal_;
    std::optional<InlinePreviewLayout> inline_preview_layout_;
    std::array<uint64_t, 4> preview_input_signature_key_{};
    std::vector<uint64_t> preview_input_signatures_;
    struct InlineCard {
        InlinePreviewLayout layout;
        std::string node_id;
        std::vector<int> outputs;
        int primary = 0;
        std::optional<int> secondary;
        uint32_t slot_a = 0u;
        uint32_t slot_b = 0u;
        bool pane_visible = false;
        float split = 0.5f;
        PreviewComparisonControls controls;
        std::string label_a;
        std::string label_b;
        preview::PaneRect picture;
        PreviewComparisonSplit comparison_split;

        preview::PaneRect maximize_button() const noexcept {
            return secondary ? controls.maximize : layout.maximize_button;
        }

        void clear_comparison() noexcept {
            secondary.reset();
            controls = {};
        }
    };
    std::vector<InlineCard> inline_cards_;
    struct InlinePreviewButton {
        std::string node_id;
        int layout_output_id = 0;
        InlinePreviewButtonKind kind = InlinePreviewButtonKind::Backdrop;
        bool over_picture = false;
        bool operator==(const InlinePreviewButton&) const noexcept = default;
    };
    struct ControlMotionTiming {
        float duration_ms;
        float x1, y1, x2, y2;
    };
    static constexpr ControlMotionTiming kPreviewButtonTiming{200.0f, 0.25f, 0.1f, 0.25f, 1.0f};
    static constexpr ControlMotionTiming kCanvasFeedbackTiming{150.0f, 0.42f, 0.0f, 0.58f, 1.0f};
    template <class T>
    struct ControlMotion {
        editor_modal_motion::Clock::time_point started{};
        T from{};
        T target{};
        T reversing_start{};
        float duration_ms = 0.0f;
        float progress(editor_modal_motion::Clock::time_point now,
                       const ControlMotionTiming& timing = kPreviewButtonTiming) const noexcept;
        T value(float eased) const noexcept;
        void retarget(T to, editor_modal_motion::Clock::time_point now, bool animate,
                      const ControlMotionTiming& timing = kPreviewButtonTiming) noexcept;
    };
    struct InlinePreviewButtonMotion {
        InlinePreviewButton button;
        ControlMotion<PreviewButtonTint> motion;
    };
    struct ViewerButtonMotion {
        ControlMotion<PreviewButtonTint> background;
        ControlMotion<float> halo;
    };
    struct ViewerButtonTargets {
        PreviewDockButton hovered = PreviewDockButton::None;
        PreviewDockButton active = PreviewDockButton::None;
        PreviewDockButton focused = PreviewDockButton::None;
        bool operator==(const ViewerButtonTargets&) const noexcept = default;
    };
    struct ComparisonSelect {
        size_t node_index;
        int layout_output_id;
        PreviewDockButton button;
        bool maximized;
        bool operator==(const ComparisonSelect&) const noexcept = default;
    };
    struct ComparisonSelectMotion {
        ComparisonSelect select;
        ControlMotion<PreviewSelectBorderTint> border;
        ControlMotion<float> shadow;
    };
    struct SocketHoverMotion {
        size_t node_index;
        int port_id;
        PortDirection direction;
        ControlMotion<float> motion;
    };
    struct EdgeCollisionMotion {
        size_t edge_index;
        ControlMotion<float> motion;
    };
    struct GroupedChoiceMotion {
        struct Button {
            ControlMotion<RgbaColor> background;
            ControlMotion<RgbaColor> border;
        };
        InlineNodeEditor::Target field;
        std::vector<Button> buttons;
    };
    std::optional<ComparisonSelect> focused_comparison_select() const;
    bool sample_comparison_select_motion(editor_modal_motion::Clock::time_point now, bool finish);
    std::optional<InlinePreviewButton> hovered_inline_preview_button_;
    bool inline_preview_button_pressed_ = false;
    std::vector<InlinePreviewButtonMotion> inline_preview_button_motions_;
    std::optional<PortRef> socket_hover_target_;
    std::vector<SocketHoverMotion> socket_hover_motions_;
    std::string edge_collision_motion_target_;
    std::vector<EdgeCollisionMotion> edge_collision_motions_;
    ConnectionDraftVisual socket_validity_target_;
    std::vector<std::string> socket_validity_nodes_;
    std::vector<ControlMotion<float>> socket_validity_motions_;
    std::optional<InlineNodeEditor::NoteModeButton> hovered_note_mode_button_;
    std::unordered_map<std::string, std::array<ControlMotion<PreviewButtonTint>, 2>> note_mode_button_motions_;
    std::vector<GroupedChoiceMotion> grouped_choice_motions_;
    std::array<uint64_t, 3> control_motion_scope_{};
    PaneScrollTick control_motion_tick_;
    std::array<ViewerButtonMotion, kPreviewDockButtonCount> viewer_button_motions_{};
    ViewerButtonTints viewer_button_tints_{};
    std::array<float, kPreviewDockButtonCount> viewer_button_halos_{};
    ViewerButtonTargets viewer_button_targets_{};
    bool viewer_button_animating_ = false;
    std::optional<accessibility::Key> viewer_space_button_;
    std::vector<ComparisonSelectMotion> comparison_select_motions_;
    std::optional<ComparisonSelect> comparison_select_in_menu_;
    PreviewComparisonSelectTints viewer_comparison_select_tints_{};
    std::vector<preview::NodePreviewInventory> image_inventory_;
    uint64_t image_inventory_revision_ = 0u;
    preview::InlinePreviewRequests inline_requests_{1u};
    preview::InlinePreviewFrames inline_frames_{1u};
    bool inline_preview_loading_ = false;
    std::vector<uint64_t> inline_texture_generations_;
    uint64_t next_inline_texture_generation_ = 0u;
    std::optional<float> comparison_split_draft_;
    float comparison_split_start_ = 0.5f;
    std::string comparison_drag_node_;
    PreviewDockButton comparison_pressed_btn_ = PreviewDockButton::None;
    int maximized_output_choice_ = 0;
    preview::MaximizedPreviewViewport modal_preview_viewport_;
    preview::PreviewDisplayInfo modal_preview_info_;
    std::string modal_preview_size_caption_;
    struct PreviewFullscreenState {
        WINDOWPLACEMENT placement{};
        LONG_PTR style = 0;
        HMENU menu = nullptr;
    };
    std::optional<PreviewFullscreenState> preview_fullscreen_;
    std::optional<preview::PreviewProducerIdentity> maximized_preview_;
    struct MaximizedViewerMotion {
        editor_modal_motion::Fade fade;
        MaximizedViewerPose presented;
        uint64_t first_frame_seq = 0u;
        uint64_t last_frame_seq = 0u;
    };
    std::optional<MaximizedViewerMotion> maximized_viewer_motion_;
    bool maximized_preview_needs_initial_focus_ = false;
    std::vector<accessibility::Key> measured_maximized_preview_openers_;
    uint64_t measured_maximized_preview_inventory_revision_ = 0u;
    uint64_t maximized_view_ticket_ = 0;
    MaximizedFrameSeekLayout maximized_frame_seek_{};
    std::optional<preview::PreviewProducerIdentity> pressed_preview_maximize_;
    PreviewDockButton preview_hovered_btn_ = PreviewDockButton::None;
    PreviewDockButton preview_pressed_btn_ = PreviewDockButton::None;
    uint64_t preview_texture_gen_ = 0;
    std::optional<preview::PreviewProducerIdentity> preview_texture_producer_;
    bool provisional_dock_has_image_ = false;
    uint64_t provisional_dock_texture_gen_ = 0u;
    std::optional<preview::PreviewProducerIdentity> provisional_dock_producer_;
    bool provisional_inline_has_image_ = false;
    uint64_t provisional_inline_texture_gen_ = 0u;
    std::optional<preview::PreviewProducerIdentity> provisional_inline_producer_;
    PreviewTextureUpdates pending_render_preview_updates_;

    // FontAtlas metrics retained on UI thread (CPU pixel buffer moved to RenderWorker on start).
    FontAtlas font_atlas_;
    RenderWorker render_worker_;
    RenderLifecycle render_lifecycle_ = RenderLifecycle::NotStarted;
    bool has_submitted_first_frame_ = false;
    UiChromeState chrome_;
    struct NodeSelectionSnapshot {
        uint64_t instance = 0;
        uint64_t document = 0;
        uint64_t revision = 0;
        std::unordered_set<std::string> selected;
    } node_selection_snapshot_;
    bool node_selection_timer_active_ = false;
    uint64_t edge_selection_checkpoint_token_ = 0;
    std::vector<std::string> edge_selection_checkpoint_;
    struct FrameSeekPress {
        uint64_t document_id = 0;
        std::string node;
        FrameSeekControl control = FrameSeekControl::None;
        preview::PaneRect track{};
        float scrub_start_x = 0.0f;
        int64_t scrub_start_frame = 0;
        int64_t last_frame = 0;
        bool scrub_picture = false;
        uint64_t gesture = 0;
        std::vector<std::pair<std::string, int>> sources{};
    };
    std::optional<FrameSeekPress> frame_seek_press_;
    std::optional<FrameSeekSteps> frame_seek_steps_;
    uint64_t next_frame_seek_gesture_ = 0;
    uint64_t failed_frame_seek_gesture_ = 0;
    struct WidgetResizeGesture {
        uint64_t document_id = 0;
        std::string node_id;
        NodeWidgetResizeHit field;
        NodeWidgetSize current;
        double start_x = 0.0;
        double start_y = 0.0;
        double resize_scale = 1.0;
        double mouse_css_scale = 0.0;
        int output_grid = 1;
    };
    std::optional<WidgetResizeGesture> widget_resize_;
    SubmittedState last_submitted_;
    bool force_present_ = true;

    // Teardown & fatal-error gating (keeps HWND pumping until Vulkan surface is released)
    bool closing_for_render_release_ = false;
    bool destroy_window_called_ = false;
    bool exiting_message_loop_ = false;
    bool fatal_exit_pending_ = false;
    bool fatal_dialog_handled_ = false;
    bool pending_fatal_finalize_ = false;
    std::string fatal_error_message_;
    // Errors from already-accepted async saves that failed while draining before fatal teardown
    // (or failed before visible acknowledgement / same-destination recovery).
    std::vector<std::string> fatal_save_failures_;
    std::vector<UnreportedSaveFailure> unrendered_save_failures_;
    uint64_t next_submit_frame_seq_ = 0;
    int exit_code_ = 0;

    // Nonblocking file workflow, save destination identity, cold-start Run & modal guards
    uint64_t latest_open_request_id_ = 0;
    std::optional<FileWorkResult> deferred_open_;
    uint64_t catalog_revalidation_doc_id_ = 0;
    std::optional<uint64_t> backend_start_after_revision_;
    bool backend_start_requested_ = false;
    std::optional<std::pair<uint64_t, uint64_t>> observed_authored_graph_;
    SettledNodeIds settled_node_ids_;
    std::vector<EditorToast> editor_toasts_;
    bool editor_toast_stack_changed_ = false;
    std::optional<editor_modal_motion::Clock::time_point> editor_toast_deadline_;
    PaneScrollTick editor_toast_tick_;
    uint32_t next_editor_toast_id_ = 1u;
    std::optional<uint32_t> hovered_editor_toast_;
    std::optional<uint32_t> pressed_editor_toast_close_;
    bool editor_toast_close_hovered_ = false;
    uint64_t latest_save_req_id_ = 0;
    uint64_t latest_save_doc_id_ = 0;
    uint64_t latest_save_state_token_ = 0;
    int latest_save_display_grid_ = 0;
    std::shared_ptr<const CanonicalChainSnapshot> latest_save_snapshot_;
    uint64_t last_committed_save_doc_id_ = 0;
    uint64_t last_committed_save_req_id_ = 0;
    // UI-level outstanding durable save requests not yet acknowledged via drain_file_work_results().
    // Close / deferred transitions never fire while any save remains unacknowledged or failed.
    std::vector<uint64_t> outstanding_save_req_ids_;
    std::vector<uint64_t> export_save_req_ids_;
    PendingSaveDestination pending_save_dest_;
    PendingAfterSave pending_after_save_;
    PendingRunRequest pending_run_;
    bool closing_after_saves_ = false;
    // A Windows sign-out / shutdown was refused for unsaved work; its block reason is registered.
    bool session_end_blocked_ = false;
    uint64_t close_approved_doc_id_ = 0;
    uint64_t close_approved_state_token_ = 0;
    std::optional<EditorAlertCloseRequest> close_after_editor_alert_;
    HWND editor_alert_hwnd_ = nullptr;
    std::array<HWND, 2> editor_alert_disabled_panels_{};
    bool in_modal_dialog_ = false;
    bool pending_file_drain_ = false;
    uint32_t modal_loop_depth_ = 0;

    // Stock Windows menu bar, isolated Open Recent state, fullscreen state, viewport export & Settings seam
    StockMenuHandles menu_handles_{};
    bool detached_editor_menu_ = false;
    RecentFilesStore recent_files_;
    uint64_t styled_recent_menu_rev_ = UINT64_MAX;
    uint32_t max_gpu_texture_dimension_ = 4096u;
    uint64_t next_viewport_capture_id_ = 1;
    PendingViewportExport pending_viewport_export_{};
    WindowFullscreenState fullscreen_state_{};
    FormatChainWorker format_chain_worker_;
    bool format_chain_pending_ = false;

    // In-app update. A job runs on a thread of its own with copies of what it reads; its result
    // reaches this thread through kWmAppUpdateEvent.
    struct UpdateJobResult {
        UpdateJob job = UpdateJob::TakeResult;
        std::optional<update::UpdateResult> installed;
        std::optional<update::GitHubRelease> release;
        std::optional<update::StagedUpdate> staged;
        bool development_build = false;
        std::optional<std::string> error;
    };
    struct UpdateJobs {
        std::mutex mutex;
        std::condition_variable staging_done;
        std::deque<UpdateJobResult> results;
        bool staging = false;
        std::atomic<bool> cancel{false};
        std::atomic<int> percentage{0};
    };
    // Empty when the program's own file name cannot be read: no update then (logged).
    std::optional<update::InstallContext> update_context_;
    std::optional<update::UpdateHost> update_host_;
    std::shared_ptr<UpdateJobs> update_jobs_ = std::make_shared<UpdateJobs>();
    bool update_window_ready_ = false;
    // one Help menu check at a time; the automatic check runs once, beside it
    bool update_check_running_ = false;
    // The release the update dialog shows, and whether it waits to be shown.
    std::optional<update::GitHubRelease> update_release_;
    bool update_prompt_pending_ = false;
    std::deque<std::pair<ChakraAlertKind, ChakraAlertPage>> update_alerts_;
    // The update dialog while it is open, its downloading text, and the staging it started.
    HWND update_dialog_hwnd_ = nullptr;
    std::wstring update_dialog_text_;
    bool update_dialog_staging_ = false;
    std::optional<UpdateJobResult> update_stage_result_;
    // A downloaded update: the installer gets it at the relaunch Update now asked for
    // (install_staged_update_at_relaunch_, set there only); at any other exit it is removed.
    std::optional<update::StagedUpdate> staged_update_;
    bool install_staged_update_at_relaunch_ = false;

    // Interaction state (never writes graph directly; always emits GraphCommands / AuthoringEdits)
    struct ViewportZoomMotion {
        Viewport start;
        Viewport target;
        ViewportMotionClock::time_point began;
        std::chrono::milliseconds duration;
        ViewportZoomInput input;
        std::optional<uint64_t> view_ticket;
        uint64_t awaited_frame_seq = 0;
    };
    std::optional<ViewportZoomMotion> viewport_zoom_motion_;
    ViewportMotionClock::time_point precise_wheel_until_{};
    std::pair<double, double> canvas_scroll_{}; // CSS pixels in the outer canvas.
    DragMode drag_mode_ = DragMode::None;
    bool canceling_interaction_ = false;
    float drag_last_mx_ = 0.0f;
    float drag_last_my_ = 0.0f;
    float drag_start_mx_ = 0.0f;
    float drag_start_my_ = 0.0f;
    double drag_start_world_x_ = 0.0;
    double drag_start_world_y_ = 0.0;
    Viewport drag_start_viewport_{};
    bool drag_moved_ = false;
    bool pane_click_pending_ = false;
    bool drag_from_marquee_ = false;
    bool node_drag_uses_css_mouse_coordinates_ = false;
    bool node_drag_started_with_control_ = false;
    struct PendingNodeDragSelection {
        uint64_t document;
        std::string node;
    };
    std::optional<PendingNodeDragSelection> node_drag_selection_;
    std::optional<std::pair<float, float>> canvas_auto_pan_pointer_;
    struct SocketTooltip {
        PortRef anchor;
        PortRef target;
        uint64_t deadline;
        std::array<uint64_t, 4> reason_revision{};
        std::string reason;
    };
    std::optional<SocketTooltip> socket_tooltip_;
    struct InputHint {
        NodeHintKey key;
        std::string preview_node_id;
        preview::PaneRect anchor;
        Viewport viewport;
        std::string shown_text;
        uint64_t document = 0;
        uint64_t graph_revision = 0;
        uint64_t runtime_revision = 0;
        uint64_t progress_layout_revision = 0;
        uint64_t deadline = 0;
        bool from_focus = false;
        bool under_pointer = false;
        bool dismissed = false;
    };
    std::optional<InputHint> input_hint_;
    std::optional<InputHint> secondary_viewer_hint_;
    std::vector<std::string> marquee_initial_selection_;
    std::vector<std::string> marquee_initial_edge_selection_;
    std::vector<size_t> marquee_last_node_indices_;
    enum class MarqueePhase { Selecting, ModifierReleased, LeftPane };
    MarqueePhase marquee_phase_ = MarqueePhase::Selecting;
    bool marquee_started_with_outline_ = false;
    bool marquee_selection_synced_ = false;
    uint64_t next_drag_session_id_ = 1;
    uint64_t active_drag_session_id_ = 0;
    struct EdgeUnlinkPress {
        uint64_t document_id;
        std::string edge_id;
    };
    std::optional<EdgeUnlinkPress> pressed_edge_unlink_;
    std::optional<EdgeInsertionCandidate> pending_edge_insertion_;
    bool suppress_next_alt_menu_ = false;

    // Live Note node resize gesture (coalesced SetNodeProperty transaction with Esc revert).
    std::string resize_note_id_;
    double resize_note_start_w_ = 240.0;
    double resize_note_start_h_ = 120.0;
    std::optional<double> resize_note_orig_node_width_;
    JsonValue resize_note_orig_input_height_ = JsonValue::make_object();
    uint64_t resize_note_coalesce_id_ = 0;
    bool resize_note_changed_ = false;

    // Live Note vertical scrollbar thumb drag state.
    std::string scroll_note_id_;
    float scroll_note_start_my_ = 0.0f;
    float scroll_note_start_y_css_ = 0.0f;
    float scroll_note_track_span_px_ = 1.0f;
    float scroll_note_max_y_css_ = 0.0f;

    struct NoteWheelTarget {
        std::string node_id;
        uint64_t document;
        uint64_t layout_revision;
        double zoom;
        double page_scale;
        float limit_css;
    };
    std::optional<NoteWheelTarget> note_wheel_target_;
    PaneWheelScroll note_wheel_scroll_;
};

} // namespace cn::app
