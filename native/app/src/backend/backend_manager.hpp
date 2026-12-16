#pragma once

#include "backend/execution_state.hpp"
#include "backend/http_client.hpp"
#include "backend/sse_parser.hpp"
#include "core/backend_json.hpp"
#include "core/dependencies.hpp"
#include "core/filter_library_model.hpp"
#include "core/frame_run.hpp"
#include "core/schema_catalog.hpp"
#include "core/settings.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cn::app {

struct BackendLaunchOptions {
    std::filesystem::path exe_dir;
    std::optional<std::filesystem::path> explicit_storage_dir;
    bool report_missing_as_error = false;
    bool is_initial_startup = false;
    // The command line's start, as src/main/cli/run.ts: Ready after the node list and the event stream, without the
    // editor's /packages, /python-info, /installed-dependencies and /features (left unloaded).
    bool node_list_only = false;
};

struct BackendResourcePaths {
    bool found = false;
    std::filesystem::path python_exe;
    std::filesystem::path run_py;
    std::filesystem::path runtime_dir; // the backend's --storage-dir (backend-child.log goes to resolve_isolated_logs_dir)
    std::string diagnostic;
};

// Strictly isolated package discovery beside exe_dir ONLY:
//   <exe_dir>/resources/src/run.py
//   <exe_dir>/python/python/python.exe
// Never searches cwd, parent directories, environment variables, PATH, or remote URLs.
BackendResourcePaths discover_backend_resources(const BackendLaunchOptions& opts);

// The app.log line of a start that failed: its reason, and the backend's exit code when one was read.
std::string startup_failure_log_line(const BackendStartupInfo& startup);

using AutomaticSourceTickets = std::unordered_map<std::string, uint64_t>;

// Read-only view of a verified, run-correlated "node-broadcast" SSE event.
// Delivered on BackendManager's SSE thread with NO internal mutexes held.
// Carries cheap immutable run identity + owned loopback port (never a raw BackendManager pointer).
struct NodeBroadcastEventView {
    uint64_t document_revision = 0;
    uint64_t run_revision = 0;
    std::string_view run_token;
    uint16_t backend_port = 0;          // owned loopback 127.0.0.1 port for lazy /preview/image fetches
    const JsonValue* payload = nullptr; // valid only for the duration of on_node_broadcast()
    uint64_t source_ticket = 0;         // independent /run/individual request
    bool frame_preview = false;
    uint64_t input_signature = 0;     // editable inputs at dispatch, for the inline image's outdated badge
    bool sized_preview = false;       // true when the node-broadcast carries a "previewSizes" marker
    BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
    bool retain_preview_session = false; // local seek behavior, even when no handle owner existed
    bool interim_seek = false;        // true when owning run is InterimSeek
    bool terminal_seek = false;       // true when owning run is TerminalSeek (all-tiers full terminal update)
    std::shared_ptr<const AutomaticSourceTickets> adopted_sources; // same gates for UI and SSE-initiated run advance
};

struct SeekVideoUpdate {
    std::optional<SeekVideo> video;
    std::optional<std::string> source_file;
    uint64_t run_revision = 0;
    uint64_t source_ticket = 0;
};

struct AutomaticSourceResult {
    struct Rejection { std::string message; };

    uint64_t document_revision = 0;
    uint64_t ticket = 0;
    std::string node_id;
    // Request completion (empty on success), backend rejection, SSE execution time, or transfer retirement.
    std::variant<std::string, Rejection, double, std::monostate> outcome;
};

struct RuntimeOutputUpdate {
    uint64_t document = 0;
    uint64_t run_revision = 0;
    uint64_t source_ticket = 0;
    uint64_t generation = 0;
    RuntimeOutputTypes types;
};

// Safe lifetime-managed broadcast consumer registered via std::weak_ptr.
class NodeBroadcastListener {
public:
    virtual ~NodeBroadcastListener() = default;
    virtual void on_node_broadcast(const NodeBroadcastEventView& ev) = 0;
};

// Lightweight asynchronous backend process owner & loopback HTTP/SSE bridge.
// Deterministic bounded concurrency without join races:
//   - control_thread_: SOLE owner of start / run / pause / resume / stop / shutdown,
//                      and sole creator/joiner of run_thread_ and sse_thread_.
//   - run_thread_: active POST /run request only (always joined by control_thread_).
//   - sse_thread_: /sse event stream while owned backend is ready (always joined by control_thread_).
class BackendManager {
public:
    using NotifyCallback = std::function<void()>;

    BackendManager();
    ~BackendManager();
    BackendManager(const BackendManager&) = delete;
    BackendManager& operator=(const BackendManager&) = delete;

    void set_notify_callback(NotifyCallback cb);

    // Registers a weak broadcast listener (e.g. PreviewHost::broadcast_listener()).
    // Invoked on sse_thread_ while holding a temporary shared_ptr and ZERO internal mutexes.
    void set_broadcast_listener(std::weak_ptr<NodeBroadcastListener> listener);

    // Starts the isolated packaged backend asynchronously.
    void start_async(BackendLaunchOptions opts);
    void refresh_owned_process_state();

    // Dispatches a real /run payload to the owned backend asynchronously, tagged with a
    // unique correlation token bound to (document_revision, run_revision).
    // The main graph Run supplies adopted_sources to keep exact automatic preview tickets live.
    bool start_run(BackendRunPayloadResult payload, uint64_t document_revision = 0,
                   std::string* rejection_reason = nullptr,
                   std::shared_ptr<const AutomaticSourceTickets>* adopted_sources = nullptr);
    bool start_automatic_source(BackendRunPayloadResult payload, const NodeSchema& schema,
                                uint64_t document_revision, uint64_t ticket);
    bool automatic_sources_idle() const;
    bool can_start_automatic_source(const std::string& node, const std::string& schema) const;
    void revoke_automatic_source(std::string_view node, bool keep_completed_cache = false);
    std::vector<AutomaticSourceResult> take_automatic_source_results();
    // Drains only the validated seek metadata received for the current document.
    std::unordered_map<std::string, SeekVideoUpdate> take_seek_videos(uint64_t document_revision);
    std::unordered_map<std::string, RuntimeOutputUpdate> take_runtime_output_types();
    // Drains the backend's run warnings in their order of arrival, each once.
    std::vector<std::string> take_warnings();
    void request_pause();
    void request_resume();
    // Idempotently initiates stopping an active Running/Paused execution (returns true iff
    // this call transitioned the active run into ExecutionStatus::Killing).
    // Clears a submitted pending handle when the named run no longer owns it.
    bool request_stop(uint64_t preview_run_revision, std::string& pending_preview_handle);
    void clear_node_cache(std::string node_id);
    void clear_error();

    // Revokes active run-token correlation (call on document switch or explicit clear)
    // so late SSE events from an earlier run are discarded immediately, and asynchronously
    // schedules POST /preview/release off-UI for the old matching token (even if completed).
    void invalidate_run_correlation();

    // Asynchronously schedules POST /preview/release off-UI on control_thread_ for `token`
    // (or the current tracked handle sessions if `token` is empty). In-flight sessions retire on reply.
    void release_preview_run(std::string_view token = {});

    // Dependency Manager async actions on the currently owned loopback backend session.
    // All HTTP/SSE work runs off the UI thread on dep_thread_ (owned/joined by control_thread_).
    // Package writes enforce owned-session identity AND strict experimental interpreter containment.
    void request_refresh_dependencies(bool include_packages_and_python = true);
    // A quiet read (the editor's background re-read) shows no refreshing state and changes nothing when the
    // answer equals the stored states; the Dependency Manager's Refresh is not quiet.
    void request_refresh_features(bool quiet = false);
    bool request_install_packages(
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    );
    bool request_uninstall_packages(
        uint64_t expected_session_id,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    );

    // The filter library's requests on the owned backend session, one at a time on filter_thread_
    // (handle_change_packages' pattern); false when the session is not ready or a filter job runs.
    // A Cancel job goes on its own thread while a stage or update runs. Every reply, error and
    // `busy` reaches filter_job_snapshot() as a value; after a commit, removal or layout change
    // /nodes is fetched again (the live catalog swaps as after a package change), then the layout
    // and, after a commit or removal, the catalog.
    bool request_filter_job(uint64_t expected_session_id, FilterJob job);
    FilterJobSnapshot filter_job_snapshot() const;
    uint64_t filter_job_revision() const noexcept { return filter_revision_.load(std::memory_order_acquire); }

    // Cleanly stops active runs, closes SSE, posts /shutdown, and terminates owned child job tree.
    void shutdown();
    // shutdown() without asking the backend to stop a run or exit first: the job tree is
    // terminated as soon as the control thread is free (for a Windows session that is ending).
    void shutdown_now();

    // Read-only snapshots and lock-free revisions for UI and frame computation.
    ExecutionSnapshot snapshot() const;
    DependencyBackendSnapshot dependency_snapshot() const;
    size_t available_dependency_updates() const;
    // Immutable live runtime /nodes catalog snapshot (O(1) shared_ptr copy; null when offline/reset).
    std::shared_ptr<const SchemaCatalog> live_catalog() const;
    // Immutable live runtime /packages settings schema snapshot (O(1) shared_ptr copy; null when offline/reset).
    std::shared_ptr<const std::vector<PackageSettingsGroup>> live_packages() const;
    // Compatibility value copy; prefer live_catalog() to avoid copying catalog tables on the UI thread.
    SchemaCatalog catalog_copy() const;
    uint64_t execution_revision() const noexcept { return state_revision_.load(std::memory_order_acquire); }
    uint64_t active_run_revision() const noexcept { return active_run_revision_.load(std::memory_order_acquire); }
    uint64_t catalog_revision() const noexcept { return catalog_revision_.load(std::memory_order_acquire); }
    uint64_t packages_revision() const noexcept { return packages_revision_.load(std::memory_order_acquire); }
    uint64_t dependency_revision() const noexcept { return dep_revision_.load(std::memory_order_acquire); }
    bool is_ready() const;
    // The processes of the owned backend's job: the backend and every worker it starts, which the
    // job ends with it; not a preview viewer, which leaves the job to outlive the app. Empty
    // without an owned backend. Throws when Windows does not list the job. Any thread.
    std::vector<uint32_t> owned_process_ids() const;

private:
    struct PreviewSessionLease {
        std::string token;
        uint64_t document_revision = 0;
        uint64_t backend_session_id = 0;
        uint16_t port = 0;
        bool stopped = false;
    };

    struct ControlTask {
        enum class Kind : uint8_t {
            Start,
            Run,
            Pause,
            Resume,
            Stop,
            ReleasePreview,
            RefreshDependencies,
            RefreshFeatures,
            ChangePackages,
            FilterJob,
            FilterCancel,
            ClearNodeCache,
            Shutdown,
        };
        Kind kind = Kind::Shutdown;
        BackendLaunchOptions launch_opts;
        uint16_t run_port = 0;
        uint64_t backend_session_id = 0;
        uint64_t run_gen = 0;
        bool frame_preview = false;
        JsonValue run_request;
        std::shared_ptr<const AutomaticSourceTickets> run_adopted_sources;
        PreviewSessionLease preview_release;
        std::string stop_preview_handle;

        // Dependency Manager task payload
        bool dep_include_packages = true;
        bool dep_quiet = false;
        uint64_t dep_expected_session_id = 0;
        uint64_t dep_mutation_gen = 0;
        DependencyMutationKind dep_mutation_kind = DependencyMutationKind::None;
        std::vector<std::string> dep_package_ids;
        std::string dep_failure_title;
        std::string node_id;
        uint64_t source_document = 0;
        uint64_t cache_clear_ticket = 0;

        // Filter library task payload
        cn::app::FilterJob filter_job;
        uint64_t filter_gen = 0;
    };

    void control_loop();
    // setup.ts getIntegratedPythonInfo: installs the integrated Python when it is missing or older, then
    // finds `paths` again; false when it could not be installed or did not run (the start has failed).
    bool ensure_integrated_python(const BackendLaunchOptions& opts, BackendResourcePaths& paths);
    void handle_start(const BackendLaunchOptions& opts);
    void handle_run(ControlTask task);
    bool can_start_automatic_source_locked(const std::string& node, const std::string& schema) const;
    void cancel_automatic_sources_locked();
    void set_preview_stream_connected(uint16_t port, bool connected);
    void stop_automatic_sources();
    static std::optional<double> read_execution_time(const JsonValue& data);
    bool dispatch_automatic_source_event(std::string_view event, const JsonValue& payload, uint16_t port);
    void handle_pause(uint64_t generation);
    void handle_resume(uint64_t generation);
    void handle_stop(const ControlTask& task);
    void queue_preview_release(PreviewSessionLease lease);
    void handle_release_preview(const PreviewSessionLease& lease);
    void handle_refresh_dependencies(bool include_packages_and_python);
    void handle_refresh_features(bool quiet);
    void handle_change_packages(const ControlTask& task);
    void handle_filter_job(const ControlTask& task);
    void handle_filter_cancel(const ControlTask& task);
    void finish_filter_job_locked(uint64_t generation, FilterJobReply reply);
    void bump_filter_revision_locked() noexcept;
    void reset_filter_state_locked() noexcept;
    // Swaps in a /nodes catalog fetched again from the running worker, with the reply it was read from
    // (sync_live_backend_catalog then rebuilds the editor's catalog).
    void install_live_catalog_locked(std::shared_ptr<SchemaCatalog> catalog, std::string nodes_reply);
    void handle_clear_node_cache(const ControlTask& task);
    void handle_shutdown_internal();

    bool spawn_owned_process(
        const BackendResourcePaths& paths,
        const BackendLaunchOptions& launch_opts,
        uint16_t port,
        uint64_t& out_session_id,
        std::string& error
    );
    void terminate_owned_process(bool ask_shutdown_first);
    bool is_owned_process_alive() const;
    std::optional<int> owned_process_exit_code(uint64_t session_id = 0u) const;
    bool report_owned_process_exit(uint16_t port, uint64_t session_id);
    uint16_t owned_active_port() const;
    bool owns_backend_session(uint16_t port, uint64_t session_id) const;
    struct OwnedSessionInfo {
        bool valid = false;
        uint64_t session_id = 0;
        uint16_t port = 0;
        std::filesystem::path exe_dir;
        std::filesystem::path python_exe;
    };
    OwnedSessionInfo owned_session_info() const;
    bool check_owned_ready_session_locked(
        const OwnedSessionInfo& session,
        bool process_alive,
        uint64_t expected_session_id,
        bool require_session_match,
        bool require_idle_execution,
        bool reject_if_mutating,
        std::string& out_error
    ) const;
    bool verify_live_owned_experimental_interpreter(
        const OwnedSessionInfo& session,
        HttpCancelToken* cancel,
        PythonRuntimeInfo& out_py,
        std::string& out_error
    ) const;
    std::string read_backend_log_tail() const;
    std::string read_backend_log_tail_lines(size_t max_lines = 12u) const;

    void start_sse_thread(uint16_t port, uint64_t session_id);
    void stop_sse_thread();
    void sse_loop(uint16_t port, uint64_t session_id);
    void handle_sse_event(const SseEvent& ev, uint16_t port);
    void handle_setup_sse_event(const SseEvent& ev, uint64_t session_id, uint64_t mutation_gen);
    bool handle_startup_setup_sse_event(const SseEvent& ev, uint64_t attempt_id);

    void join_run_thread();
    void join_dep_thread();
    void join_filter_threads();
    void purge_queued_tasks_for_reset();
    void notify();
    void bump_state_revision_locked() noexcept;
    bool clear_node_progress_rows_locked() noexcept;
    void set_execution_ready_locked() noexcept;
    static bool is_sized_preview_broadcast(const JsonValue& event) noexcept;
    bool queue_runtime_output_types_locked(const std::string& node, const JsonValue& event,
        uint64_t document, uint64_t run, uint64_t source_ticket, uint64_t generation,
        bool interim_seek = false);
    void bump_dep_revision_locked() noexcept;
    void reset_dep_state_locked() noexcept;
    bool enqueue_package_change(
        uint64_t expected_session_id,
        DependencyMutationKind kind,
        std::vector<std::string> package_ids,
        std::string log_start_line,
        std::string failure_title
    );

    struct ActiveRunBinding {
        bool valid = false;
        std::string token;
        uint64_t document_revision = 0;
        uint64_t run_revision = 0;
        std::unordered_map<std::string, BackendRunPayloadResult::SeekOutputs> seek_outputs;
        std::unordered_map<std::string, uint64_t> runtime_type_generations;
        std::unordered_map<std::string, uint64_t> preview_input_signatures;
        std::string individual_preview_node;
        std::shared_ptr<const ExecutionFailure> event_failure;
        bool reply_settled = false;
        BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
        // A whole chain's /run (no frame or node preview), whose token is remembered once it ends.
        bool whole_chain = false;
        // An ordinary /run can create handles while running. It is eligible for retention only after sealing.
        std::optional<PreviewSessionLease> preview_candidate;
        bool release_preview_on_reply = false;
        std::shared_ptr<const AutomaticSourceTickets> adopted_sources;
        bool waiting_for_sources = false;
    };

    mutable std::mutex state_mutex_;
    ExecutionSnapshot state_;
    size_t node_progress_rows_ = 0;
    DependencyBackendSnapshot dep_state_;
    std::shared_ptr<const SchemaCatalog> live_catalog_;
    // The /nodes reply live_catalog_ was read from.
    std::string live_nodes_reply_;
    std::shared_ptr<const std::vector<PackageSettingsGroup>> live_packages_;
    std::atomic<uint64_t> state_revision_{0};
    std::atomic<uint64_t> catalog_revision_{0};
    std::atomic<uint64_t> packages_revision_{0};
    std::atomic<uint64_t> dep_revision_{0};
    std::atomic<uint64_t> active_run_revision_{0};
    uint64_t run_generation_ = 0;
    uint64_t dep_mutation_generation_ = 0;
    ActiveRunBinding active_run_;
    // The tokens of this backend's last whole-chain runs that ended (run_event_gate.hpp), whose run warnings are
    // still shown; cleared when the backend starts again.
    std::deque<std::string> ended_run_tokens_;
    // Remembers active_run_'s token when it is a whole chain's run (before the binding is cleared or replaced).
    void remember_ended_run_locked();
    uint64_t seek_update_document_revision_ = 0;
    std::unordered_map<std::string, SeekVideoUpdate> seek_updates_;
    // read_seek_video's frame times by node id, for the broadcasts that carry only their key.
    std::unordered_map<std::string, SeekFrameTimes> seek_frame_times_;
    std::unordered_map<std::string, RuntimeOutputUpdate> runtime_output_updates_;
    std::vector<std::string> warnings_;
    std::optional<PreviewSessionLease> sealed_preview_session_;
    bool backend_supports_broadcast_tokens_ = false;
    bool backend_supports_lifecycle_tokens_ = false;
    struct AutomaticSourceBinding {
        enum class RequestStatus { Starting, Dispatching, Succeeded, Failed };
        uint64_t document = 0;
        uint64_t ticket = 0;
        std::string token;
        std::optional<BackendRunPayloadResult::SeekOutputs> seek;
        uint64_t type_generation = 0;
        uint64_t input_signature = 0;
        uint64_t after_run_revision = 0;
        JsonValue cache_request;
        RequestStatus request_status = RequestStatus::Starting;
        bool deliver_broadcasts = true;
    };
    std::unordered_map<std::string, AutomaticSourceBinding> automatic_sources_;
    std::vector<AutomaticSourceResult> automatic_source_results_;
    std::condition_variable source_cv_;
    uint64_t next_cache_clear_ticket_ = 0;
    std::unordered_map<std::string, uint64_t> pending_source_clears_;
    struct AutomaticSourceWorker {
        std::string node;
        HttpCancelToken cancel;
        std::jthread thread;
    };
    // Leave two of stock's six concurrent connections for its two event streams.
    static constexpr size_t kSourceConcurrency = 4;
    std::array<AutomaticSourceWorker, kSourceConcurrency> source_workers_;
    void run_automatic_source(AutomaticSourceWorker& worker, uint16_t port, const std::string& node,
                              uint64_t document, uint64_t ticket, const std::string& body);
    AutomaticSourceTickets match_automatic_sources_locked(const BackendRunPayloadResult& payload,
                                                          uint64_t document) const;
    std::optional<std::string> prepare_run_with_adopted_sources(const AutomaticSourceTickets& adopted, uint16_t port,
        uint64_t session, uint64_t generation, JsonValue request);
    bool is_adopted_source_locked(const std::string& node, uint64_t ticket) const;
    void revoke_automatic_source_locked(const std::string& node, bool keep_completed_cache);
    bool revoke_adopted_source_locked(const std::string& node, bool keep_completed_cache = false);
    bool source_shutdown_ = false;
    NotifyCallback notify_cb_;

    mutable std::mutex listener_mutex_;
    std::weak_ptr<NodeBroadcastListener> broadcast_listener_;

    std::mutex shutdown_mutex_;
    std::atomic<bool> shutdown_now_{false};

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::deque<ControlTask> queue_;
    bool control_exit_ = false;
    std::thread control_thread_;

    // Exclusively created/joined by control_thread_.
    std::thread run_thread_;
    HttpCancelToken run_cancel_;
    std::atomic<bool> run_in_flight_{false};

    // Exclusively created/joined by control_thread_.
    std::thread dep_thread_;
    HttpCancelToken dep_cancel_;
    HttpCancelToken dep_setup_sse_cancel_;
    std::atomic<bool> dep_mutation_in_flight_{false};

    FilterJobSnapshot filter_state_;          // guarded by state_mutex_
    uint64_t filter_job_generation_ = 0;      // guarded by state_mutex_
    std::atomic<uint64_t> filter_revision_{0};
    // Exclusively created/joined by control_thread_.
    std::thread filter_thread_;
    std::thread filter_cancel_thread_;
    HttpCancelToken filter_cancel_;
    HttpCancelToken filter_setup_sse_cancel_;
    HttpCancelToken filter_cancel_request_;
    std::atomic<bool> filter_in_flight_{false};

    // Exclusively created/joined by control_thread_.
    std::thread sse_thread_;
    HttpCancelToken sse_cancel_;
    std::atomic<bool> sse_stop_{false};
    std::mutex sse_ready_mutex_;
    std::condition_variable sse_ready_cv_;
    bool sse_subscribed_ = false;
    uint64_t sse_retry_gen_ = 0;

    HttpCancelToken start_cancel_;
    HttpCancelToken startup_setup_sse_cancel_;
    uint64_t startup_attempt_counter_ = 0;

    // Owned child handles (Win32 Job Object + Process handle stored as opaque uintptr_t in header)
    mutable std::mutex proc_mutex_;
    uintptr_t job_handle_ = 0;
    uintptr_t proc_handle_ = 0;
    std::filesystem::path log_file_path_;
    std::uintmax_t log_file_start_ = 0; // where this session's lines begin in log_file_path_
    std::filesystem::path owned_exe_dir_;
    std::filesystem::path owned_python_exe_;
    uint64_t next_session_id_ = 0;
    uint64_t owned_session_id_ = 0;
    uint16_t active_port_ = 0;
    bool owns_process_ = false;
};

#ifdef _WIN32
// A backend log over this size at a backend start moves to <name>.1 (replacing the older copy), as the old app's
// log moved to main.old.log past its 64 MB.
inline constexpr std::uintmax_t kBackendLogMaxBytes = 64u * 1024u * 1024u;

// Opens the backend's log in `logs_dir` for appending and sets `path` to it: backend-child.log, or, while a
// running backend (another instance's) writes that one, backend-child-2.log up to backend-child-9.log, so that no
// start writes into a log another backend writes. Earlier sessions' lines stay, as the old app appended to its
// log. The handle is inheritable when `inheritable` is set; INVALID_HANDLE_VALUE (path empty) when no name can be
// opened.
void* open_backend_log(const std::filesystem::path& logs_dir, bool inheritable, std::filesystem::path& path);
#endif

} // namespace cn::app
