#pragma once

#include "core/json.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cn::app {

enum class BackendLifecycle : uint8_t {
    Offline,
    Starting,
    LoadingNodes,
    Ready,
    Error,
};

enum class BackendStartupStage : uint8_t {
    Idle,
    CheckingPython,
    CheckingPort,
    StartingBackend,
    WaitingForHost,
    LiveBackendStatus,
    LoadingNodes,
    Ready,
    Failed,
};

struct BackendStartupInfo {
    uint64_t attempt_id = 0;
    BackendStartupStage stage = BackendStartupStage::Idle;
    double overall_progress = 0.0;         // [0, 1] matching stock Splash overallProgress
    std::optional<double> status_progress; // [0, 1] when backend-status supplies statusProgress
    std::string status_i18n_key;           // e.g. "setup.checkingPython", "setup.startingBackend"
    std::string status_fallback;           // English fallback or raw live backend-status message
    bool is_live_backend_message = false;  // true => display status_fallback directly
    bool is_initial_startup = false;       // true ONLY for the app's initial autostart launch
    bool resources_missing = false;
    bool spawn_error = false;              // true when spawning the owned child process failed
    bool exited_during_startup = false;
    bool python_setup_failed = false;      // true when installing the integrated Python failed (setup.ts)
    bool node_list_unreadable = false;     // true when /nodes was fetched but could not be read
    bool node_list_unfetched = false;      // true when /nodes could not be fetched
    std::optional<int> exit_code;
    std::string failure_reason;
    std::string failure_log_tail;
    std::vector<std::string> install_failed_packages;
    std::string install_failed_error;
    std::shared_ptr<const std::unordered_set<std::string>> registered_schemata;
};

enum class ExecutionStatus : uint8_t {
    Ready,
    Running,
    Paused,
    Killing,
};

enum class NodeExecStatus : uint8_t {
    NotExecuting,
    YetToRun,
    Running,
    Finished,
};

struct NodeProgressInfo {
    NodeExecStatus status = NodeExecStatus::NotExecuting;
    double progress = 0.0;       // 0..1
    double weight = 1.0;         // 4.0 for generators, 1.0 otherwise (matches chainProgress.ts)
    double chain_progress = 0.0; // contribution to overall chain bar
    int64_t index = 0;
    int64_t total = 0;
    double eta = 0.0;
    std::optional<double> execution_time;
    bool has_progress = false;  // An admitted node-progress report in the current visible run.
    std::chrono::steady_clock::time_point reported_at{};
};

struct ExecutionFailure {
    uint64_t document_revision = 0;
    uint64_t run_revision = 0;
    bool frame_preview = false;
    std::string message;
    std::string headline; // the reply's own message ("Error running nodes!"), empty without a reply
    // The run's request itself failed with this error (no reply): shown as execution.unexpectedErrorDetail.
    std::optional<std::string> request_error;
    std::string trace;
    JsonValue source;
};

struct ExecutionSnapshot {
    BackendLifecycle lifecycle = BackendLifecycle::Offline;
    ExecutionStatus exec_status = ExecutionStatus::Ready;
    uint16_t port = 0;
    bool owned_backend = false;
    bool preview_stream_connected = false;
    size_t registered_node_count = 0;

    std::string status_text = "Backend: Offline";
    std::string last_error;
    std::string last_warning;
    std::shared_ptr<const ExecutionFailure> run_failure;
    BackendStartupInfo startup;

    double total_progress = 0.0;
    int finished_nodes = 0;
    int total_run_nodes = 0;
    uint64_t broadcast_count = 0;
    uint64_t completed_runs = 0;

    std::unordered_map<std::string, NodeProgressInfo> node_progress;
    uint64_t document_revision = 0;
    uint64_t node_timing_revision = 0;
    uint64_t revision = 0;
    bool frame_preview = false;
    uint64_t node_progress_membership_revision = 0; // Progress rows appearing or disappearing.
    std::chrono::steady_clock::time_point resumed_at{};

    bool has_global_error() const noexcept { return !last_error.empty() && !run_failure; }

    double compute_weighted_progress() const noexcept {
        if (node_progress.empty()) return 0.0;
        double sum_p = 0.0;
        double sum_w = 0.0;
        for (const auto& [_, info] : node_progress) {
            sum_p += info.chain_progress * info.weight;
            sum_w += info.weight;
        }
        return sum_w > 0.0 ? (sum_p / sum_w) : 0.0;
    }
};

} // namespace cn::app
