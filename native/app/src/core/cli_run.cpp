#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/cli_run.hpp"

#include "backend/backend_manager.hpp"
#include "core/app_log.hpp"
#include "core/backend_json.hpp"
#include "core/editor_chain.hpp"
#include "core/input_override.hpp"
#include "core/offline_catalog.hpp"
#include "core/power_request.hpp"
#include "core/save_file.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>

namespace cn::app {

namespace {

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

void report(const CliLog& log, CliLogLevel level, std::string_view message) {
    if (level != CliLogLevel::Info) {
        write_app_log(std::string(level == CliLogLevel::Error ? "Command-line run error: " : "Command-line run warning: ")
            + std::string(message));
    }
    log(level, message);
}

// Wakes the run's wait on backend updates and on Ctrl+C / a closed console (the console handler runs on its own thread).
struct RunWake {
    std::mutex mutex;
    std::condition_variable cv;
    uint64_t updates = 0;

    void notify() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++updates;
        }
        cv.notify_all();
    }

    // Waits for the next notify after `seen`, then returns its count.
    uint64_t wait_after(uint64_t seen) {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return updates != seen; });
        return updates;
    }
};

std::atomic<bool> g_interrupted{false};
std::atomic<RunWake*> g_wake{nullptr};

BOOL WINAPI on_console_control(DWORD event) {
    switch (event) {
        case CTRL_C_EVENT:
        case CTRL_BREAK_EVENT:
        case CTRL_CLOSE_EVENT:
        case CTRL_LOGOFF_EVENT:
        case CTRL_SHUTDOWN_EVENT:
            g_interrupted.store(true);
            if (RunWake* wake = g_wake.load()) wake->notify();
            // Ending the process after a close, sign-out or shutdown ends the backend with it (its job object).
            return TRUE;
        default:
            return FALSE;
    }
}

struct ConsoleInterruptScope {
    explicit ConsoleInterruptScope(RunWake& wake) {
        g_interrupted.store(false);
        g_wake.store(&wake);
        ::SetConsoleCtrlHandler(&on_console_control, TRUE);
    }
    ~ConsoleInterruptScope() {
        ::SetConsoleCtrlHandler(&on_console_control, FALSE);
        g_wake.store(nullptr);
    }
    ConsoleInterruptScope(const ConsoleInterruptScope&) = delete;
    ConsoleInterruptScope& operator=(const ConsoleInterruptScope&) = delete;
};

struct PowerRequestScope {
    void* request = nullptr;
    ~PowerRequestScope() { end_system_required_request(request); }
};

std::string backend_start_failure(const ExecutionSnapshot& state) {
    const BackendStartupInfo& startup = state.startup;
    if (startup.python_setup_failed) {
        // src/main/cli/run.ts prints setup.ts's interrupt, then exits on its CriticalError
        return "Unable to install integrated Python\nchaiNNer needs a stable internet connection to install its integrated"
               " Python environment. Please make sure you have a stable internet connection and try again. The download"
               " uses your system's proxy settings, or HTTPS_PROXY if it is set.\n\nError: " + startup.failure_reason;
    }
    if (startup.exited_during_startup) {
        // Node reports a Windows exit code unsigned
        const std::string exit_status = startup.exit_code
            ? "exit code " + std::to_string(static_cast<uint32_t>(*startup.exit_code)) : "no exit code";
        const std::string last_output = startup.failure_log_tail.empty() ? "" : " Its last output:\n" + startup.failure_log_tail;
        return "The Python backend stopped (" + exit_status + "). ChaiNNer will now exit." + last_output;
    }
    std::string reason = !startup.failure_reason.empty() ? startup.failure_reason
        : !state.last_error.empty()                      ? state.last_error
                                                         : state.status_text;
    if (!startup.failure_log_tail.empty()) reason += "\n" + startup.failure_log_tail;
    return "Unable to connect to backend server: " + reason;
}

// The open warnings that keep the run from starting, in the Electron CLI's words: it runs only the whole chain as saved.
bool refuse_open_warnings(const std::vector<DocumentOpenWarning>& warnings, const CliLog& log) {
    for (const DocumentOpenWarning& warning : warnings) {
        const std::string count = std::to_string(warning.count);
        switch (warning.kind) {
            case DocumentOpenWarningKind::UnknownNodes:
                report(log, CliLogLevel::Error, "There are " + count + " unknown node(s) in the chain."
                    " This means that either (1) the chain was produced by a newer version of chaiNNer, (2) the node was"
                    " deprecated and has been removed, or (3) a third-party plugin is not installed.\n" + warning.details);
                return true;
            case DocumentOpenWarningKind::InvalidConnections:
                report(log, CliLogLevel::Error, "There are " + count + " connection(s) in the chain that do not fit their"
                    " nodes (a connection to an input or output that its node does not have, a second connection into one"
                    " input, or a loop). Open the chain in chaiNNer and save it to remove them.");
                return true;
            case DocumentOpenWarningKind::InvalidInputs:
                report(log, CliLogLevel::Error, "There are " + count + " value(s) in the chain that their inputs cannot take:\n"
                    + warning.details + "\nThis means that either (1) the chain was produced by a newer version of chaiNNer,"
                    " (2) the option was removed, or (3) a third-party plugin that provides it is not installed. Open the"
                    " chain in chaiNNer to see the default values these inputs would get, and save it to keep them.");
                return true;
            default:
                // A changed checksum was reported on reading; deprecated nodes still run.
                break;
        }
    }
    return false;
}

} // namespace

std::optional<CliRunInputs> read_cli_run_inputs(const CliRunOptions& options, const CliLog& log) {
    if (!options.settings.ok) {
        // The editor refuses to run with settings it could not load, too.
        report(log, CliLogLevel::Error, options.settings.error);
        return std::nullopt;
    }
    if (!options.settings.set_aside_reason.empty()) report(log, CliLogLevel::Warning, options.settings.set_aside_reason);

    CliRunInputs inputs;
    report(log, CliLogLevel::Info, "Read chain file " + path_to_utf8(options.chain_file));
    ChnLoadResult loaded = read_chn_file(options.chain_file);
    if (!loaded.ok) {
        report(log, CliLogLevel::Error, loaded.error);
        return std::nullopt;
    }
    if (!loaded.document.envelope.can_run()) {
        report(log, CliLogLevel::Error, loaded.document.envelope.read_only_reason.empty()
            ? std::string("This chain can only be viewed in this version of chaiNNer, not run.")
            : loaded.document.envelope.read_only_reason);
        return std::nullopt;
    }
    if (loaded.document.envelope.tampered_with) {
        report(log, CliLogLevel::Warning,
            "The save file has been tampered with. This might lead to errors in the execution of this chain.");
    }
    inputs.document = std::move(loaded.document);

    if (options.override_file) {
        report(log, CliLogLevel::Info, "Read override file " + path_to_utf8(*options.override_file));
        OverrideFileResult override_file = read_override_file(*options.override_file);
        if (!override_file.ok) {
            report(log, CliLogLevel::Error, override_file.error);
            return std::nullopt;
        }
        inputs.override_file = std::move(override_file.file);
    }
    return inputs;
}

int run_chain_in_cli(const CliRunOptions& options, const CliLog& log) {
    std::optional<CliRunInputs> inputs = read_cli_run_inputs(options, log);
    if (!inputs) return 1;

    // The packaged catalog gives the editor's run semantics and its offline-only schemas.
    std::shared_ptr<const SchemaCatalog> offline_catalog;
    {
        OfflineCatalogLoadResult offline = load_offline_catalog_file(offline_catalog_path(options.exe_dir));
        if (offline.ok && !offline.catalog.empty()) {
            if (offline.run_semantics_status == RunSemanticsStatus::Invalid && !offline.run_semantics_error.empty()) {
                report(log, CliLogLevel::Warning, offline.run_semantics_error);
            }
            offline_catalog = std::make_shared<const SchemaCatalog>(std::move(offline.catalog));
        } else if (!offline.missing) {
            report(log, CliLogLevel::Warning, offline.error.empty() ? "Offline node catalog could not be loaded." : offline.error);
        }
    }

    RunWake wake;
    ConsoleInterruptScope interrupt_scope(wake);
    BackendManager manager;
    struct ManagerScope {
        BackendManager& manager;
        ~ManagerScope() {
            manager.set_notify_callback({});
            manager.shutdown();
        }
    } manager_scope{manager};
    manager.set_notify_callback([&wake] { wake.notify(); });

    const auto interrupted = [&] {
        if (!g_interrupted.load()) return false;
        report(log, CliLogLevel::Warning, "Interrupted. Stopping the backend...");
        return true;
    };

    BackendLaunchOptions launch;
    launch.exe_dir = options.exe_dir;
    launch.explicit_storage_dir = options.storage_dir;
    launch.report_missing_as_error = true;
    launch.node_list_only = true;
    uint64_t seen = 0;
    // the integrated Python's download and unpacking when it is installed: each stage, then each tenth done
    std::string shown_stage;
    int shown_tenths = -1;
    manager.start_async(std::move(launch));
    for (;;) {
        if (interrupted()) return 1;
        const ExecutionSnapshot state = manager.snapshot();
        if (state.lifecycle == BackendLifecycle::Ready) break;
        const std::string& key = state.startup.status_i18n_key;
        if (key == "setup.waitingForPython" && key != shown_stage) {
            shown_stage = key;
            report(log, CliLogLevel::Info, state.startup.status_fallback);
        }
        if ((key == "setup.downloadingPython" || key == "setup.extractingPython") && state.startup.status_progress) {
            const int tenths = static_cast<int>(*state.startup.status_progress * 10.0);
            if (key != shown_stage || tenths > shown_tenths) {
                shown_stage = key;
                shown_tenths = tenths;
                report(log, CliLogLevel::Info, state.startup.status_fallback + " " + std::to_string(tenths * 10) + "%");
            }
        }
        const bool failed = state.lifecycle == BackendLifecycle::Error || !state.last_error.empty()
            || state.startup.stage == BackendStartupStage::Failed
            || (state.lifecycle == BackendLifecycle::Offline && seen > 0);
        if (failed) {
            report(log, CliLogLevel::Error, backend_start_failure(state));
            return 1;
        }
        seen = wake.wait_after(seen);
    }

    const std::shared_ptr<const SchemaCatalog> live_catalog = manager.live_catalog();
    if (!live_catalog || live_catalog->empty()) {
        report(log, CliLogLevel::Error, "Unable to connect to backend server: the backend reported no nodes.");
        return 1;
    }
    std::shared_ptr<const SchemaCatalog> editor_catalog = SchemaCatalog::compose_editor_catalog(live_catalog, offline_catalog);

    // Open the chain as the editor does, with the live catalog complete.
    ChnDocument& document = inputs->document;
    if (refuse_open_warnings(normalize_editor_document(document, *editor_catalog, true), log)) return 1;

    InputOverridesResult overrides = resolve_input_overrides(inputs->override_file, document, *editor_catalog, options.caller_dir);
    if (!overrides.ok) {
        // applyOverrides throws, and the old command line printed the error as "Error: <message>"
        report(log, CliLogLevel::Error, "Error: " + overrides.error);
        return 1;
    }
    for (const std::string& replaced : overrides.replaced_connections) report(log, CliLogLevel::Warning, replaced);
    if (overrides.unused > 0) report(log, CliLogLevel::Warning, std::to_string(overrides.unused) + " unused override(s).");

    GraphStore store;
    store.load_document(std::move(document));

    BackendRunOptions run_options;
    run_options.editor_catalog = editor_catalog.get();
    if (offline_catalog && !offline_catalog->run_semantics().empty()) run_options.semantics_manifest = &offline_catalog->run_semantics();
    if (options.settings.settings.package_settings.is_object()) run_options.package_settings = options.settings.settings.package_settings;
    run_options.input_overrides = std::move(overrides.overrides);
    BackendRunPayloadResult payload = build_backend_run_payload(store, *live_catalog, run_options);
    if (!payload.ok) {
        report(log, CliLogLevel::Error, payload.error);
        return 1;
    }
    for (const std::string& warning : payload.diagnostics.warnings) report(log, CliLogLevel::Warning, warning);

    const uint64_t completed_before = manager.snapshot().completed_runs;
    PowerRequestScope power;
    power.request = begin_system_required_request(L"Run");
    std::string rejection;
    if (!manager.start_run(std::move(payload), 0, &rejection)) {
        report(log, CliLogLevel::Error, rejection);
        return 1;
    }
    const uint64_t run_revision = manager.active_run_revision();

    int printed_nodes = 0;
    std::string last_warning;
    for (;;) {
        if (interrupted()) return 1;
        const ExecutionSnapshot state = manager.snapshot();
        if (state.finished_nodes > printed_nodes) {
            printed_nodes = state.finished_nodes;
            report(log, CliLogLevel::Info, "Executed " + std::to_string(printed_nodes) + "/"
                + std::to_string(std::max(state.total_run_nodes, printed_nodes)) + " nodes");
        }
        if (!state.last_warning.empty() && state.last_warning != last_warning) {
            last_warning = state.last_warning;
            report(log, CliLogLevel::Warning, last_warning);
        }
        if (state.lifecycle != BackendLifecycle::Ready) {
            report(log, CliLogLevel::Error, "The Python backend stopped. ChaiNNer will now exit. "
                + (state.last_error.empty() ? state.status_text : state.last_error));
            return 1;
        }
        if (state.exec_status == ExecutionStatus::Ready) {
            if (state.run_failure && state.run_failure->run_revision == run_revision) {
                // As src/main/cli/run.ts: the reply's message, then the formatted one.
                const auto& failure = *state.run_failure;
                report(log, CliLogLevel::Error, failure.headline.empty() ? failure.message : failure.headline);
                report(log, CliLogLevel::Error, format_execution_failure(failure, *editor_catalog, store,
                    ExecutionFailureForm::CommandLine));
                if (!failure.trace.empty()) write_app_log(failure.trace);
                return 1;
            }
            if (state.completed_runs > completed_before) break;
            report(log, CliLogLevel::Error, state.last_error.empty() ? state.status_text : state.last_error);
            return 1;
        }
        seen = wake.wait_after(seen);
    }
    report(log, CliLogLevel::Info, "Done.");
    return 0;
}

} // namespace cn::app
