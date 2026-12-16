#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "backend/backend_manager.hpp"

#include "backend/python_setup.hpp"
#include "backend/run_event_gate.hpp"

#include "core/app_log.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

using RequestClock = std::chrono::steady_clock;

// One app.log line per dependency request: when it ran, how long it took against its limit, and how it ended.
void log_dependency_request(std::string_view phase, std::string_view path, int limit_ms,
                            RequestClock::time_point started, const HttpResponse& response,
                            std::optional<size_t> loaded_items, bool loaded, const std::string& error) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(RequestClock::now() - started).count();
    std::string outcome;
    if (loaded) {
        outcome = loaded_items ? "loaded " + std::to_string(*loaded_items) + " items" : std::string("loaded");
    } else if (response.cancelled) {
        outcome = "cancelled";
    } else {
        outcome = "failed: " + (error.empty() ? std::string("no reason given") : error);
    }
    write_app_log("Dependency request (" + std::string(phase) + ") GET " + std::string(path) + ": "
        + std::to_string(elapsed) + " ms of " + std::to_string(limit_ms) + " ms allowed, " + outcome);
}

std::string_view error_field(const JsonValue& object, std::string_view key) noexcept {
    const auto* value = object.find(key);
    return value && value->is_string() ? std::string_view(value->as_string()) : std::string_view{};
}

std::string run_control_body(std::string token) {
    JsonValue body = JsonValue::make_object();
    body.set("token", std::move(token));
    return body.stringify_js();
}

int64_t progress_counter(const JsonValue* number) noexcept {
    if (!number) return -1;
    const int64_t value = number->as_int64(-1);
    return value >= 0 && number->as_number() == static_cast<double>(value) ? value : -1;
}

std::shared_ptr<const ExecutionFailure> read_run_failure(
    uint64_t document, uint64_t run, bool preview, std::string message, const JsonValue* payload = nullptr
) {
    auto failure = std::make_shared<ExecutionFailure>();
    failure->document_revision = document;
    failure->run_revision = run;
    failure->frame_preview = preview;
    failure->message = std::move(message);
    if (payload) {
        failure->headline = error_field(*payload, "message");
        failure->trace = error_field(*payload, "exceptionTrace");
        if (const auto* source = payload->find("source"); source && source->is_object()) failure->source = *source;
    }
    return failure;
}

void set_run_failure(ExecutionSnapshot& state, std::shared_ptr<const ExecutionFailure> failure) {
    state.last_error = failure->message;
    state.run_failure = std::move(failure);
}

// GET /setup-sse while a package or filter job runs, each event going to `on_event` on the reader's
// thread. The constructor waits up to 1.5 s for the stream to open (or `job_cancel`); stop() ends it.
class SetupSseReader {
public:
    SetupSseReader(uint16_t port, HttpCancelToken& cancel, const HttpCancelToken& job_cancel,
                   std::function<void(const SseEvent&)> on_event)
        : cancel_(cancel),
          thread_([this, port, on_event = std::move(on_event)]() {
              SseParser parser;
              std::string sse_err;
              loopback_http_stream_sse(
                  port,
                  "/setup-sse",
                  2000,
                  cancel_,
                  [&parser, &on_event](std::string_view chunk) { parser.feed(chunk, on_event); },
                  sse_err,
                  [this]() {
                      {
                          std::lock_guard<std::mutex> lk(open_mx_);
                          opened_ = true;
                      }
                      open_cv_.notify_all();
                  }
              );
              {
                  std::lock_guard<std::mutex> lk(open_mx_);
                  done_ = true;
              }
              open_cv_.notify_all();
          }) {
        std::unique_lock<std::mutex> lk(open_mx_);
        open_cv_.wait_for(lk, std::chrono::milliseconds(1500), [&]() {
            return opened_ || done_ || job_cancel.is_cancelled();
        });
    }
    SetupSseReader(const SetupSseReader&) = delete;
    SetupSseReader& operator=(const SetupSseReader&) = delete;
    ~SetupSseReader() { stop(); }

    void stop() {
        cancel_.cancel();
        if (thread_.joinable()) {
            thread_.join();
        }
    }

private:
    HttpCancelToken& cancel_;
    std::mutex open_mx_;
    std::condition_variable open_cv_;
    bool opened_ = false;
    bool done_ = false;
    std::thread thread_; // last: it starts once the members above exist
};

// GET /nodes after a package or filter change, with the reply it was read from; null when it fails or is
// cancelled. The worker answers once its nodes have loaded.
std::shared_ptr<SchemaCatalog> fetch_live_nodes_catalog(uint16_t port, HttpCancelToken& cancel, std::string& reply) {
    HttpResponse nodes_resp = loopback_http_request(port, "GET", "/nodes", "", 3000, 180000, &cancel);
    if (cancel.is_cancelled() || !nodes_resp.ok || nodes_resp.status_code != 200) {
        return nullptr;
    }
    const JsonParseResult nj = parse_json(nodes_resp.body);
    if (!nj.ok) {
        return nullptr;
    }
    auto cat = std::make_shared<SchemaCatalog>();
    if (!cat->load_from_nodes_response(nj.value)) {
        return nullptr;
    }
    cat->mark_live_backend();
    reply = std::move(nodes_resp.body);
    return cat;
}

// One filter library request; a stage, update or commit has no reply timeout (it ends on its own).
FilterJobReply send_filter_request(uint16_t port, const FilterJob& job, HttpCancelToken& cancel) {
    const FilterEndpoint endpoint = filter_job_endpoint(job);
    const HttpResponse resp = loopback_http_request(port, endpoint.method, endpoint.path, job.body, 5000, 0, &cancel);
    if (!resp.ok) {
        return filter_transport_failure(job.kind, resp.error, resp.cancelled || cancel.is_cancelled());
    }
    return parse_filter_job_reply(job.kind, resp.status_code, resp.body);
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path utf8_to_path(std::string_view s) {
    std::u8string u8(reinterpret_cast<const char8_t*>(s.data()), s.size());
    return std::filesystem::path(std::move(u8));
}

bool is_regular_file_safe(const std::filesystem::path& p) noexcept {
    std::error_code ec;
    return !p.empty() && std::filesystem::is_regular_file(p, ec);
}

#ifdef _WIN32
bool query_final_path_win32(
    const std::filesystem::path& path,
    DWORD& out_attrs,
    std::wstring& out_final
) {
    out_attrs = INVALID_FILE_ATTRIBUTES;
    out_final.clear();
    if (path.empty()) {
        return false;
    }
    const DWORD attrs = ::GetFileAttributesW(path.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        return false;
    }
    out_attrs = attrs;
    HANDLE h = ::CreateFileW(
        path.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    const DWORD needed = ::GetFinalPathNameByHandleW(h, nullptr, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (needed == 0 || needed > 32768u) {
        ::CloseHandle(h);
        return false;
    }
    std::wstring buf(static_cast<size_t>(needed), L'\0');
    const DWORD written = ::GetFinalPathNameByHandleW(h, buf.data(), needed, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    ::CloseHandle(h);
    if (written == 0 || written >= needed) {
        return false;
    }
    buf.resize(static_cast<size_t>(written));
    out_final = std::move(buf);
    return true;
}

bool win32_paths_equal_ci(const std::wstring& a, const std::wstring& b) noexcept {
    return !a.empty()
        && ::CompareStringOrdinal(
               a.c_str(), static_cast<int>(a.size()),
               b.c_str(), static_cast<int>(b.size()),
               TRUE
           ) == CSTR_EQUAL;
}

bool win32_path_has_dir_prefix_ci(const std::wstring& full, const std::wstring& dir_prefix) noexcept {
    if (dir_prefix.empty() || full.size() <= dir_prefix.size()) {
        return false;
    }
    return ::CompareStringOrdinal(
               full.c_str(), static_cast<int>(dir_prefix.size()),
               dir_prefix.c_str(), static_cast<int>(dir_prefix.size()),
               TRUE
           ) == CSTR_EQUAL;
}

// Strict experimental interpreter write guard:
// Ensures POST /packages/install and /packages/uninstall ONLY ever target the owned isolated
// portable interpreter under <exe_dir>\python\python\python.exe with zero reparse-point escapes
// into user reference paths (e.g. E:\Apps\chaiNNer, %APPDATA%\chaiNNer, or system Python).
bool verify_experimental_interpreter_for_write(
    const std::filesystem::path& exe_dir,
    const std::filesystem::path& owned_python_exe,
    std::string_view live_python_utf8,
    std::string& out_error
) {
    if (exe_dir.empty() || owned_python_exe.empty()) {
        out_error = "Package modification refused: owned experimental runtime paths are not established.";
        return false;
    }
    if (live_python_utf8.empty()) {
        out_error = "Package modification refused: backend /python-info did not report an interpreter path.";
        return false;
    }

    // Reject Windows reparse points on any component of <exe_dir>\python\python\python.exe.
    const std::filesystem::path py_root = exe_dir / L"python";
    const std::filesystem::path py_sub = py_root / L"python";
    const std::filesystem::path py_exe = py_sub / L"python.exe";
    for (const std::filesystem::path* step : {&py_root, &py_sub, &py_exe}) {
        const DWORD a = ::GetFileAttributesW(step->c_str());
        if (a == INVALID_FILE_ATTRIBUTES) {
            out_error = "Package modification refused: experimental interpreter component is missing ("
                + path_to_utf8(*step) + ").";
            return false;
        }
        if ((a & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
            out_error = "Package modification refused: experimental runtime path contains a junction or symlink ("
                + path_to_utf8(*step) + ").";
            return false;
        }
    }

    DWORD exe_dir_attrs = 0;
    DWORD owned_attrs = 0;
    DWORD live_attrs = 0;
    std::wstring exe_dir_final;
    std::wstring owned_final;
    std::wstring live_final;
    const std::filesystem::path live_path = utf8_to_path(live_python_utf8);

    if (!query_final_path_win32(exe_dir, exe_dir_attrs, exe_dir_final)
        || (exe_dir_attrs & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
        out_error = "Package modification refused: could not verify experimental executable directory.";
        return false;
    }
    if (!query_final_path_win32(owned_python_exe, owned_attrs, owned_final)
        || (owned_attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u
        || (owned_attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        out_error = "Package modification refused: could not verify owned experimental Python executable.";
        return false;
    }
    if (!query_final_path_win32(live_path, live_attrs, live_final)
        || (live_attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u
        || (live_attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        out_error = "Package modification refused: backend interpreter is missing or is a link ("
            + std::string(live_python_utf8) + ").";
        return false;
    }

    if (!win32_paths_equal_ci(live_final, owned_final)) {
        out_error = "Package modification refused: backend interpreter ("
            + std::string(live_python_utf8)
            + ") does not match the owned experimental interpreter ("
            + path_to_utf8(owned_python_exe) + ").";
        return false;
    }

    std::wstring required_prefix = exe_dir_final;
    if (!required_prefix.empty() && required_prefix.back() != L'\\') {
        required_prefix.push_back(L'\\');
    }
    required_prefix += L"python\\";
    if (!win32_path_has_dir_prefix_ci(live_final, required_prefix)) {
        out_error = "Package modification refused: interpreter resolves outside the experimental runtime directory ("
            + std::string(live_python_utf8) + ").";
        return false;
    }

    return true;
}
#else
bool verify_experimental_interpreter_for_write(
    const std::filesystem::path& /*exe_dir*/,
    const std::filesystem::path& /*owned_python_exe*/,
    std::string_view /*live_python_utf8*/,
    std::string& out_error
) {
    out_error = "Package modification isolation guard is implemented for Windows only.";
    return false;
}
#endif

#ifdef _WIN32
std::wstring quote_win32_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out;
    out.push_back(L'"');
    size_t backslashes = 0;
    for (wchar_t ch : arg) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            out.append(backslashes * 2 + 1, L'\\');
            out.push_back(L'"');
            backslashes = 0;
        } else {
            out.append(backslashes, L'\\');
            backslashes = 0;
            out.push_back(ch);
        }
    }
    out.append(backslashes * 2, L'\\');
    out.push_back(L'"');
    return out;
}

std::wstring uppercase_ascii_wide(std::wstring_view s) {
    std::wstring out(s);
    for (wchar_t& c : out) {
        if (c >= L'a' && c <= L'z') {
            c = static_cast<wchar_t>(c - L'a' + L'A');
        }
    }
    return out;
}

// The backend's environment, as the Electron app built it (src/main/env.ts): the user's own
// environment without the variables that move Python's standard library and module search
// (another Python's settings break the bundled one), and without user site-packages. The one
// addition tells the backend that this app embeds the preview viewer.
std::wstring build_backend_env() {
    static constexpr const wchar_t* kRemovedKeys[] = {
        L"PYTHONHOME",
        L"PYTHONPATH",
        L"PYTHONPLATLIBDIR",
        L"PYTHONSAFEPATH",
        L"PYTHONNOUSERSITE",
        L"CHAINNER_VSVIEW_BRIDGE",
    };

    std::vector<std::pair<std::wstring, std::wstring>> vars;
    std::unordered_set<std::wstring> present_upper;
    if (LPWCH raw = ::GetEnvironmentStringsW()) {
        for (const wchar_t* p = raw; *p != L'\0'; ) {
            const std::wstring entry(p);
            p += entry.size() + 1;
            const size_t eq = entry.find(L'=');
            if (eq == std::wstring::npos || eq == 0) continue;
            const std::wstring key = entry.substr(0, eq);
            const std::wstring upper = uppercase_ascii_wide(key);
            if (std::ranges::any_of(kRemovedKeys, [&](const wchar_t* removed) { return upper == removed; })) continue;
            if (!present_upper.insert(upper).second) continue;
            vars.emplace_back(key, entry.substr(eq + 1));
        }
        ::FreeEnvironmentStringsW(raw);
    }
    vars.emplace_back(L"PYTHONNOUSERSITE", L"1");
    vars.emplace_back(L"CHAINNER_VSVIEW_BRIDGE", L"1");

    std::sort(
        vars.begin(),
        vars.end(),
        [](const auto& a, const auto& b) noexcept {
            return ::CompareStringOrdinal(
                       a.first.c_str(), static_cast<int>(a.first.size()),
                       b.first.c_str(), static_cast<int>(b.first.size()),
                       TRUE
                   ) == CSTR_LESS_THAN;
        }
    );

    std::wstring block;
    for (const auto& [k, v] : vars) {
        block.append(k);
        block.push_back(L'=');
        block.append(v);
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}
#endif

} // namespace

std::string startup_failure_log_line(const BackendStartupInfo& startup) {
    std::string line = "The backend did not start";
    // Unsigned, as the window's message shows it (3221225477, not -1073741819)
    if (startup.exit_code.has_value()) {
        line += " (exit code " + std::to_string(static_cast<uint32_t>(*startup.exit_code)) + ")";
    }
    if (!startup.failure_reason.empty()) line += ": " + startup.failure_reason;
    return line;
}

BackendResourcePaths discover_backend_resources(const BackendLaunchOptions& opts) {
    BackendResourcePaths res;
    if (opts.exe_dir.empty()) {
        res.diagnostic = "Isolated package directory (exe_dir) is not configured.";
        return res;
    }

    // Strictly isolated package contract ONLY:
    //   <exe_dir>/resources/src/run.py
    //   <exe_dir>/python/python/python.exe
    const std::filesystem::path run_candidate = opts.exe_dir / "resources" / "src" / "run.py";
    const std::filesystem::path py_candidate = opts.exe_dir / "python" / "python" / "python.exe";

    if (is_regular_file_safe(run_candidate)) {
        std::error_code ec;
        res.run_py = std::filesystem::weakly_canonical(run_candidate, ec);
        if (ec) res.run_py = run_candidate;
    }
    if (is_regular_file_safe(py_candidate)) {
        std::error_code ec;
        res.python_exe = std::filesystem::weakly_canonical(py_candidate, ec);
        if (ec) res.python_exe = py_candidate;
    }

    // The backend's storage folder (FFmpeg, models, engines), as the Electron app passed it.
    res.runtime_dir = opts.explicit_storage_dir.has_value()
        ? *opts.explicit_storage_dir
        : (opts.exe_dir / "backend-storage");

    if (res.run_py.empty() || res.python_exe.empty()) {
        std::string msg = "Isolated portable backend package not staged beside executable.";
        if (res.run_py.empty()) {
            msg += " Missing " + path_to_utf8(run_candidate) + ".";
        }
        if (res.python_exe.empty()) {
            msg += " Missing " + path_to_utf8(py_candidate) + ".";
        }
        res.diagnostic = std::move(msg);
        res.found = false;
        return res;
    }

    res.found = true;
    res.diagnostic = "Python: " + path_to_utf8(res.python_exe) + " | Backend: " + path_to_utf8(res.run_py);
    return res;
}

BackendManager::BackendManager() {
    control_thread_ = std::thread([this]() { control_loop(); });
}

BackendManager::~BackendManager() {
    shutdown();
}

void BackendManager::set_notify_callback(NotifyCallback cb) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    notify_cb_ = std::move(cb);
}

void BackendManager::set_broadcast_listener(std::weak_ptr<NodeBroadcastListener> listener) {
    std::lock_guard<std::mutex> lock(listener_mutex_);
    broadcast_listener_ = std::move(listener);
}

void BackendManager::bump_state_revision_locked() noexcept {
    ++state_.revision;
    state_revision_.store(state_.revision, std::memory_order_release);
}

bool BackendManager::clear_node_progress_rows_locked() noexcept {
    if (node_progress_rows_ == 0u) return false;
    for (auto& [_, info] : state_.node_progress) info.has_progress = false;
    node_progress_rows_ = 0u;
    ++state_.node_progress_membership_revision;
    return true;
}

void BackendManager::set_execution_ready_locked() noexcept {
    state_.exec_status = ExecutionStatus::Ready;
    clear_node_progress_rows_locked();
}

void BackendManager::bump_dep_revision_locked() noexcept {
    ++dep_state_.revision;
    dep_revision_.store(dep_state_.revision, std::memory_order_release);
}

void BackendManager::reset_dep_state_locked() noexcept {
    const uint64_t next_rev = dep_state_.revision + 1u;
    const uint64_t next_mseq = dep_state_.mutation_seq;
    const uint64_t next_crev = dep_state_.console_revision;
    dep_state_ = DependencyBackendSnapshot{};
    dep_state_.revision = next_rev;
    dep_state_.mutation_seq = next_mseq;
    dep_state_.console_revision = next_crev;
    dep_revision_.store(dep_state_.revision, std::memory_order_release);
}

void BackendManager::notify() {
    NotifyCallback cb;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_revision_.store(state_.revision, std::memory_order_release);
        dep_revision_.store(dep_state_.revision, std::memory_order_release);
        cb = notify_cb_;
    }
    if (cb) cb();
}

void BackendManager::start_async(BackendLaunchOptions opts) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (control_exit_) return;
        ControlTask task;
        task.kind = ControlTask::Kind::Start;
        task.launch_opts = std::move(opts);
        queue_.push_back(std::move(task));
    }
    queue_cv_.notify_one();
}

void BackendManager::refresh_owned_process_state() {
    uint16_t port;
    uint64_t session_id;
    {
        std::lock_guard lock(state_mutex_);
        if (state_.lifecycle != BackendLifecycle::Ready || !state_.owned_backend) return;
        port = state_.port;
        session_id = dep_state_.session_id;
    }
    report_owned_process_exit(port, session_id);
}

bool BackendManager::start_run(BackendRunPayloadResult payload, uint64_t document_revision,
                               std::string* rejection_reason,
                               std::shared_ptr<const AutomaticSourceTickets>* adopted_sources) {
    if (rejection_reason) rejection_reason->clear();
    if (adopted_sources) adopted_sources->reset();
    const auto reject_locked = [&](std::string reason) {
        if (rejection_reason) {
            *rejection_reason = std::move(reason);
        } else {
            state_.last_error = std::move(reason);
            state_.run_failure.reset();
        }
    };
    if (!payload.ok) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            reject_locked(std::move(payload.error));
            bump_state_revision_locked();
        }
        notify();
        return false;
    }

    const auto preview_mode = payload.preview_mode;
    const bool effective_frame_preview = payload.frame_preview || preview_mode != BackendPreviewMode::Ordinary;

    uint16_t port = 0;
    uint64_t session_id = 0;
    uint64_t gen = 0;
    std::string run_token;
    std::shared_ptr<const AutomaticSourceTickets> adopted;
    std::optional<PreviewSessionLease> stopped_preview;
    JsonValue individual_cache_tokens = JsonValue::make_object();
    bool need_resume = false;
    bool rejected = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (state_.lifecycle != BackendLifecycle::Ready || state_.port == 0 || !state_.owned_backend
            || dep_state_.session_id == 0) {
            reject_locked("Backend is not ready yet (" + state_.status_text + ").");
            bump_state_revision_locked();
            rejected = true;
        } else if (dep_mutation_in_flight_.load(std::memory_order_acquire)) {
            reject_locked("Cannot run chain while installing or uninstalling dependencies.");
            bump_state_revision_locked();
            rejected = true;
        } else if (state_.exec_status == ExecutionStatus::Paused && !effective_frame_preview) {
            need_resume = true;
        } else if (state_.exec_status == ExecutionStatus::Killing) {
            reject_locked("Cannot start because a previous executor is still stopping.");
            bump_state_revision_locked();
            rejected = true;
        } else if (state_.exec_status != ExecutionStatus::Ready || run_in_flight_.load(std::memory_order_acquire)) {
            reject_locked("Cannot start because a previous executor is still running.");
            bump_state_revision_locked();
            rejected = true;
        } else {
            port = state_.port;
            session_id = dep_state_.session_id;
            gen = ++run_generation_;
            run_token = "cnapp-" + std::to_string(gen) + "-" + std::to_string(document_revision);
            if (sealed_preview_session_ && sealed_preview_session_->stopped) {
                stopped_preview = std::exchange(sealed_preview_session_, std::nullopt);
            }
            remember_ended_run_locked();
            active_run_ = {};
            active_run_.valid = true;
            active_run_.whole_chain = !effective_frame_preview && payload.individual_preview_node.empty();
            active_run_.token = run_token;
            active_run_.document_revision = document_revision;
            active_run_.run_revision = gen;
            active_run_.seek_outputs = std::move(payload.seek_outputs);
            active_run_.runtime_type_generations = std::move(payload.runtime_type_generations);
            active_run_.preview_input_signatures = std::move(payload.preview_input_signatures);
            active_run_.individual_preview_node = payload.individual_preview_node;
            active_run_.preview_mode = preview_mode;
            if (adopted_sources && !effective_frame_preview && payload.individual_preview_node.empty()) {
                auto matched = match_automatic_sources_locked(payload, document_revision);
                if (!matched.empty()) {
                    adopted = std::make_shared<const AutomaticSourceTickets>(std::move(matched));
                    active_run_.adopted_sources = adopted;
                    active_run_.waiting_for_sources = true;
                }
            }
            if (preview_mode == BackendPreviewMode::Ordinary && payload.individual_preview_node.empty()) {
                active_run_.preview_candidate = PreviewSessionLease{run_token, document_revision, session_id, port};
            }
            active_run_revision_.store(gen, std::memory_order_release);

            run_in_flight_.store(true, std::memory_order_release);
            state_.exec_status = ExecutionStatus::Running;
            state_.document_revision = document_revision;
            state_.frame_preview = effective_frame_preview;
            state_.status_text = effective_frame_preview ? "Rendering frame preview..." : "Running chain...";
            state_.last_error.clear();
            state_.run_failure.reset();
            state_.total_progress = 0.0;
            state_.finished_nodes = 0;
            state_.total_run_nodes = static_cast<int>(payload.runnable_node_ids.size());
            state_.resumed_at = {};
            clear_node_progress_rows_locked();
            state_.node_progress.clear();
            for (const auto& nid : payload.runnable_node_ids) {
                NodeProgressInfo info;
                info.status = NodeExecStatus::YetToRun;
                info.weight = payload.generator_node_ids.contains(nid) ? 4.0 : 1.0;
                state_.node_progress[nid] = info;
                const auto source = automatic_sources_.find(nid);
                if (payload.individual_preview_node.empty() && source != automatic_sources_.end()
                    && source->second.request_status == AutomaticSourceBinding::RequestStatus::Succeeded
                    && source->second.document == document_revision && !payload.generator_node_ids.contains(nid)
                    && (!adopted || !adopted->contains(nid))) {
                    individual_cache_tokens.set(nid, source->second.token);
                }
            }
            bump_state_revision_locked();
        }
    }
    if (rejected) {
        notify();
        return false;
    }
    if (need_resume) {
        request_resume();
        return true;
    }
    notify();

    payload.request_json.set("token", run_token);
    if (payload.individual_preview_node.empty()) {
        payload.request_json.set("individualCacheTokens", std::move(individual_cache_tokens));
    }

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!control_exit_) {
            ControlTask task;
            task.kind = ControlTask::Kind::Run;
            task.run_port = port;
            task.backend_session_id = session_id;
            task.run_gen = gen;
            task.source_document = document_revision;
            task.frame_preview = effective_frame_preview;
            task.node_id = std::move(payload.individual_preview_node);
            task.run_request = std::move(payload.request_json);
            task.run_adopted_sources = adopted;
            queue_.push_back(std::move(task));
            enqueued = true;
        }
    }
    if (!enqueued) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            reject_locked("Backend manager is shutting down.");
            if (run_generation_ == gen && active_run_.run_revision == gen) {
                active_run_ = ActiveRunBinding{};
                set_execution_ready_locked();
                state_.frame_preview = false;
                state_.status_text = "Backend: Ready";
                run_in_flight_.store(false, std::memory_order_release);
            }
            bump_state_revision_locked();
        }
        notify();
        return false;
    }
    if (stopped_preview) queue_preview_release(std::move(*stopped_preview));
    if (adopted_sources) *adopted_sources = std::move(adopted);
    queue_cv_.notify_one();
    return true;
}

std::unordered_map<std::string, SeekVideoUpdate> BackendManager::take_seek_videos(uint64_t document_revision) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (seek_update_document_revision_ != document_revision) {
        seek_updates_.clear();
        return {};
    }
    return std::exchange(seek_updates_, {});
}

std::unordered_map<std::string, RuntimeOutputUpdate> BackendManager::take_runtime_output_types() {
    std::lock_guard lock(state_mutex_);
    return std::exchange(runtime_output_updates_, {});
}

void BackendManager::remember_ended_run_locked() {
    if (active_run_.whole_chain) remember_ended_run(ended_run_tokens_, active_run_.token);
}

std::vector<std::string> BackendManager::take_warnings() {
    std::lock_guard lock(state_mutex_);
    return std::exchange(warnings_, {});
}

bool BackendManager::is_sized_preview_broadcast(const JsonValue& event) noexcept {
    const JsonValue* sizes = event.find("previewSizes");
    return sizes != nullptr && !sizes->is_null();
}

bool BackendManager::queue_runtime_output_types_locked(const std::string& node, const JsonValue& event,
    uint64_t document, uint64_t run, uint64_t source_ticket, uint64_t generation, bool interim_seek) {
    if (!generation || interim_seek || is_sized_preview_broadcast(event)) return false;
    auto types = read_runtime_output_types(event);
    if (!types) return false;
    runtime_output_updates_.insert_or_assign(node,
        RuntimeOutputUpdate{document, run, source_ticket, generation, std::move(*types)});
    return true;
}

void BackendManager::request_pause() {
    {
        std::scoped_lock lock(queue_mutex_, state_mutex_);
        if (control_exit_) return;
        ControlTask t;
        t.kind = ControlTask::Kind::Pause;
        t.run_gen = run_generation_;
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
}

void BackendManager::request_resume() {
    {
        std::scoped_lock lock(queue_mutex_, state_mutex_);
        if (control_exit_) return;
        ControlTask t;
        t.kind = ControlTask::Kind::Resume;
        t.run_gen = run_generation_;
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
}

bool BackendManager::request_stop(uint64_t preview_run_revision, std::string& pending_preview_handle) {
    std::string individual_preview_node;
    uint16_t port = 0;
    uint64_t session_id = 0;
    uint64_t stop_gen = 0;
    uint64_t stop_doc_rev = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        // Idempotent: only Running or Paused executions transition into Killing.
        // Repeated Stop while Killing or Ready is a no-op so duplicate /kill calls
        // never trigger unnecessary worker restarts or clobber completed run tokens.
        if (!state_.owned_backend
            || (state_.exec_status != ExecutionStatus::Running
                && state_.exec_status != ExecutionStatus::Paused)) {
            return false;
        }
        port = state_.port;
        session_id = dep_state_.session_id;
        individual_preview_node = active_run_.individual_preview_node;
        stop_doc_rev = active_run_.document_revision != 0u
            ? active_run_.document_revision
            : state_.document_revision;
        if (!active_run_.valid || active_run_.run_revision != preview_run_revision
            || state_.frame_preview || !active_run_.preview_candidate
            || active_run_.release_preview_on_reply) {
            pending_preview_handle.clear();
        }
        stop_gen = ++run_generation_;

        if (active_run_.adopted_sources) {
            for (const auto& [node, _] : *active_run_.adopted_sources) {
                revoke_adopted_source_locked(node, /*keep_completed_cache=*/true);
            }
            active_run_.adopted_sources.reset();
        }
        end_run_binding(ended_run_tokens_, active_run_);
        active_run_.event_failure.reset();
        active_run_.reply_settled = true;
        runtime_output_updates_.clear();

        // Suppress any stale run error from the stopped run; keep node_progress
        // intact until handle_stop confirms the worker is ready.
        state_.run_failure.reset();
        state_.last_error.clear();
        state_.exec_status = ExecutionStatus::Killing;
        state_.status_text = "Stopping run...";
        active_run_.waiting_for_sources = false;
        source_cv_.notify_all();
        bump_state_revision_locked();
    }

    // A pending visible fetch needs /kill to seal its exact handle before closing
    // /run, which would otherwise revoke the session. All other Stops cancel immediately.
    if (pending_preview_handle.empty()) run_cancel_.cancel();

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!control_exit_) {
            ControlTask t;
            t.kind = ControlTask::Kind::Stop;
            t.run_port = port;
            t.backend_session_id = session_id;
            t.run_gen = stop_gen;
            t.source_document = stop_doc_rev;
            t.node_id = std::move(individual_preview_node);
            t.stop_preview_handle = pending_preview_handle;
            queue_.push_back(std::move(t));
            enqueued = true;
        }
    }
    if (!enqueued) {
        run_cancel_.cancel();
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_.exec_status == ExecutionStatus::Killing && run_generation_ == stop_gen) {
                set_execution_ready_locked();
                state_.node_progress.clear();
                state_.total_progress = 0.0;
                state_.finished_nodes = 0;
                state_.total_run_nodes = 0;
                state_.frame_preview = false;
                bump_state_revision_locked();
            }
        }
        notify();
        return false;
    }

    notify();
    queue_cv_.notify_one();
    return true;
}

void BackendManager::clear_node_cache(std::string node_id) {
    if (node_id.empty()) return;
    revoke_automatic_source(node_id);
    const uint16_t port = owned_active_port();
    if (!port) return;
    {
        std::scoped_lock lock(queue_mutex_, state_mutex_);
        if (control_exit_ || state_.port != port || (state_.lifecycle != BackendLifecycle::LoadingNodes
            && state_.lifecycle != BackendLifecycle::Ready)) return;
        ControlTask task;
        task.kind = ControlTask::Kind::ClearNodeCache;
        task.cache_clear_ticket = ++next_cache_clear_ticket_;
        pending_source_clears_[node_id] = task.cache_clear_ticket;
        seek_frame_times_.erase(node_id);
        task.run_port = port;
        task.node_id = std::move(node_id);
        queue_.push_back(std::move(task));
    }
    queue_cv_.notify_one();
}

void BackendManager::invalidate_run_correlation() {
    std::optional<PreviewSessionLease> release;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        release = std::exchange(sealed_preview_session_, std::nullopt);
        if (active_run_.preview_candidate) active_run_.release_preview_on_reply = true;
        // Detach the old graph's events while keeping the execution controls for its run.
        active_run_.valid = false;
        active_run_.event_failure.reset();
        bool changed = clear_node_progress_rows_locked();
        if (state_.run_failure) {
            state_.run_failure.reset();
            state_.last_error.clear();
            changed = true;
        }
        if (changed) bump_state_revision_locked();
        runtime_output_updates_.clear();
        cancel_automatic_sources_locked();
    }
    if (release) queue_preview_release(std::move(*release));
}

void BackendManager::release_preview_run(std::string_view token) {
    std::optional<PreviewSessionLease> release;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (active_run_.preview_candidate && (token.empty() || token == active_run_.preview_candidate->token)) {
            active_run_.release_preview_on_reply = true;
        }
        if (sealed_preview_session_ && (token.empty() || token == sealed_preview_session_->token)) {
            release = std::exchange(sealed_preview_session_, std::nullopt);
        }
    }
    if (release) queue_preview_release(std::move(*release));
}

void BackendManager::queue_preview_release(PreviewSessionLease lease) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (control_exit_) return;
        ControlTask t;
        t.kind = ControlTask::Kind::ReleasePreview;
        t.preview_release = std::move(lease);
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
}

void BackendManager::clear_error() {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!state_.last_error.empty()) {
            state_.last_error.clear();
            state_.run_failure.reset();
            ++state_.revision;
            changed = true;
        }
    }
    if (changed) notify();
}

void BackendManager::request_refresh_dependencies(bool include_packages_and_python) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (control_exit_) return;
        ControlTask t;
        t.kind = ControlTask::Kind::RefreshDependencies;
        t.dep_include_packages = include_packages_and_python;
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
}

void BackendManager::request_refresh_features(bool quiet) {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (control_exit_) return;
        ControlTask t;
        t.kind = ControlTask::Kind::RefreshFeatures;
        t.dep_quiet = quiet;
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
}

bool BackendManager::request_install_packages(
    uint64_t expected_session_id,
    std::vector<std::string> package_ids,
    std::string log_start_line,
    std::string failure_title
) {
    return enqueue_package_change(
        expected_session_id,
        DependencyMutationKind::Install,
        std::move(package_ids),
        std::move(log_start_line),
        std::move(failure_title)
    );
}

bool BackendManager::request_uninstall_packages(
    uint64_t expected_session_id,
    std::vector<std::string> package_ids,
    std::string log_start_line,
    std::string failure_title
) {
    return enqueue_package_change(
        expected_session_id,
        DependencyMutationKind::Uninstall,
        std::move(package_ids),
        std::move(log_start_line),
        std::move(failure_title)
    );
}

bool BackendManager::enqueue_package_change(
    uint64_t expected_session_id,
    DependencyMutationKind kind,
    std::vector<std::string> package_ids,
    std::string log_start_line,
    std::string failure_title
) {
    if (package_ids.empty() || kind == DependencyMutationKind::None) {
        return false;
    }

    const OwnedSessionInfo session = owned_session_info();
    const bool process_alive = is_owned_process_alive();
    std::string reject_reason;
    uint64_t mut_gen = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (check_owned_ready_session_locked(
                session,
                process_alive,
                expected_session_id,
                /*require_session_match=*/true,
                /*require_idle_execution=*/true,
                /*reject_if_mutating=*/true,
                reject_reason
            )) {
            mut_gen = ++dep_mutation_generation_;
            dep_mutation_in_flight_.store(true, std::memory_order_release);
            dep_state_.mutation_in_progress = true;
            dep_state_.mutation_kind = kind;
            dep_state_.modifying_packages = package_ids;
            dep_state_.overall_progress = 0.0;
            dep_state_.individual_progress = 0.0;
            dep_state_.last_mutation_error.clear();
            dep_state_.last_mutation_error_title.clear();
            dep_state_.last_status_message = log_start_line;
            if (!log_start_line.empty()) {
                append_dependency_console_line(dep_state_.console_output, log_start_line);
                ++dep_state_.console_revision;
            }
            bump_dep_revision_locked();
        }
    }

    if (!reject_reason.empty()) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            dep_state_.last_mutation_error_title = failure_title;
            dep_state_.last_mutation_error = reject_reason;
            dep_state_.last_mutation_succeeded = false;
            ++dep_state_.mutation_seq;
            append_dependency_console_line(dep_state_.console_output, reject_reason);
            ++dep_state_.console_revision;
            bump_dep_revision_locked();
        }
        notify();
        return false;
    }

    notify();

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!control_exit_) {
            ControlTask task;
            task.kind = ControlTask::Kind::ChangePackages;
            task.dep_expected_session_id = expected_session_id;
            task.dep_mutation_gen = mut_gen;
            task.dep_mutation_kind = kind;
            task.dep_package_ids = std::move(package_ids);
            task.dep_failure_title = std::move(failure_title);
            queue_.push_back(std::move(task));
            enqueued = true;
        }
    }

    if (!enqueued) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (dep_mutation_generation_ == mut_gen) {
                dep_state_.mutation_in_progress = false;
                dep_state_.mutation_kind = DependencyMutationKind::None;
                dep_state_.modifying_packages.clear();
                dep_state_.last_mutation_error = "Backend manager is shutting down.";
                dep_state_.last_mutation_succeeded = false;
                ++dep_state_.mutation_seq;
                bump_dep_revision_locked();
                dep_mutation_in_flight_.store(false, std::memory_order_release);
            }
        }
        notify();
        return false;
    }

    queue_cv_.notify_one();
    return true;
}

void BackendManager::shutdown() {
    std::lock_guard<std::mutex> sd_lock(shutdown_mutex_);

    start_cancel_.cancel();
    startup_setup_sse_cancel_.cancel();
    run_cancel_.cancel();
    dep_cancel_.cancel();
    dep_setup_sse_cancel_.cancel();
    filter_cancel_.cancel();
    filter_setup_sse_cancel_.cancel();
    filter_cancel_request_.cancel();
    {
        std::lock_guard lock(state_mutex_);
        source_shutdown_ = true;
        cancel_automatic_sources_locked();
    }
    sse_stop_.store(true, std::memory_order_release);
    sse_cancel_.cancel();
    {
        std::lock_guard<std::mutex> slock(sse_ready_mutex_);
    }
    sse_ready_cv_.notify_all();

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!control_exit_) {
            ControlTask t;
            t.kind = ControlTask::Kind::Shutdown;
            queue_.push_back(std::move(t));
            control_exit_ = true;
        }
    }
    queue_cv_.notify_all();

    // control_thread_ exclusively owns joining run_thread_, sse_thread_, and shutting down the child.
    if (control_thread_.joinable()) {
        control_thread_.join();
    }
    terminate_owned_process(false);
}

void BackendManager::shutdown_now() {
    shutdown_now_.store(true, std::memory_order_release);
    shutdown();
}

ExecutionSnapshot BackendManager::snapshot() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_;
}

DependencyBackendSnapshot BackendManager::dependency_snapshot() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    DependencyBackendSnapshot snap = dep_state_;
    snap.lifecycle = state_.lifecycle;
    snap.owned_backend = state_.owned_backend;
    snap.port = state_.port;
    snap.backend_status_text = state_.status_text;
    snap.backend_last_error = state_.last_error;
    return snap;
}

size_t BackendManager::available_dependency_updates() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    if (state_.lifecycle != BackendLifecycle::Ready
        || !dep_state_.packages_loaded
        || !dep_state_.packages
        || !dep_state_.installed_loaded
        || !dep_state_.installed_pypi) {
        return 0;
    }
    return count_available_updates(*dep_state_.packages, dep_state_.installed_pypi.get());
}

std::shared_ptr<const SchemaCatalog> BackendManager::live_catalog() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return live_catalog_;
}

std::shared_ptr<const std::vector<PackageSettingsGroup>> BackendManager::live_packages() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return live_packages_;
}

SchemaCatalog BackendManager::catalog_copy() const {
    const std::shared_ptr<const SchemaCatalog> live = live_catalog();
    return live ? *live : SchemaCatalog{};
}

bool BackendManager::is_ready() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return state_.lifecycle == BackendLifecycle::Ready;
}

void BackendManager::join_run_thread() {
    if (run_thread_.joinable()) {
        run_thread_.join();
    }
}

void BackendManager::join_dep_thread() {
    if (dep_thread_.joinable()) {
        dep_thread_.join();
    }
}

void BackendManager::join_filter_threads() {
    if (filter_thread_.joinable()) {
        filter_thread_.join();
    }
    if (filter_cancel_thread_.joinable()) {
        filter_cancel_thread_.join();
    }
}

void BackendManager::purge_queued_tasks_for_reset() {
    std::scoped_lock lock(queue_mutex_, state_mutex_);
    pending_source_clears_.clear();
    queue_.erase(
        std::remove_if(
            queue_.begin(),
            queue_.end(),
            [](const ControlTask& t) noexcept {
                return t.kind != ControlTask::Kind::Start
                    && t.kind != ControlTask::Kind::Shutdown;
            }
        ),
        queue_.end()
    );
}

uint16_t BackendManager::owned_active_port() const {
    std::lock_guard<std::mutex> lock(proc_mutex_);
    return owns_process_ ? active_port_ : 0u;
}

bool BackendManager::owns_backend_session(uint16_t port, uint64_t session_id) const {
    std::lock_guard<std::mutex> lock(proc_mutex_);
    return owns_process_ && port != 0u && port == active_port_
        && session_id != 0u && session_id == owned_session_id_;
}

BackendManager::OwnedSessionInfo BackendManager::owned_session_info() const {
    std::lock_guard<std::mutex> lock(proc_mutex_);
    OwnedSessionInfo info;
    info.valid = owns_process_ && active_port_ != 0u && owned_session_id_ != 0u;
    info.session_id = owned_session_id_;
    info.port = active_port_;
    info.exe_dir = owned_exe_dir_;
    info.python_exe = owned_python_exe_;
    return info;
}

bool BackendManager::check_owned_ready_session_locked(
    const OwnedSessionInfo& session,
    bool process_alive,
    uint64_t expected_session_id,
    bool require_session_match,
    bool require_idle_execution,
    bool reject_if_mutating,
    std::string& out_error
) const {
    if (state_.lifecycle != BackendLifecycle::Ready
        || !state_.owned_backend
        || state_.port == 0u
        || !session.valid
        || !process_alive
        || session.port != state_.port) {
        out_error = "Backend is not ready or not owned by this session.";
        return false;
    }
    if (require_session_match && (expected_session_id == 0u || session.session_id != expected_session_id)) {
        out_error = "Backend session changed; please refresh Dependency Manager and try again.";
        return false;
    }
    if (reject_if_mutating
        && (dep_mutation_in_flight_.load(std::memory_order_acquire) || dep_state_.mutation_in_progress)) {
        out_error = "Cannot run two pip commands at once.";
        return false;
    }
    if (require_idle_execution
        && (state_.exec_status != ExecutionStatus::Ready || run_in_flight_.load(std::memory_order_acquire))) {
        out_error = "Cannot install or uninstall packages while a chain is running.";
        return false;
    }
    return true;
}

bool BackendManager::verify_live_owned_experimental_interpreter(
    const OwnedSessionInfo& session,
    HttpCancelToken* cancel,
    PythonRuntimeInfo& out_py,
    std::string& out_error
) const {
    out_py = {};
    const OwnedSessionInfo current = owned_session_info();
    if (!current.valid || !is_owned_process_alive()
        || current.session_id != session.session_id
        || current.port != session.port) {
        out_error = "Package modification refused: owned backend session is no longer active.";
        return false;
    }
    const HttpResponse py_resp = loopback_http_request(
        session.port, "GET", "/python-info", "", 2000, 5000, cancel
    );
    if (cancel && cancel->is_cancelled()) {
        out_error = "Package operation cancelled.";
        return false;
    }
    if (!py_resp.ok || py_resp.status_code != 200) {
        out_error = "Package modification refused: failed verifying owned backend /python-info ("
            + (!py_resp.error.empty() ? py_resp.error : ("HTTP " + std::to_string(py_resp.status_code)))
            + ").";
        return false;
    }
    const JsonParseResult parsed = parse_json(py_resp.body);
    if (!parsed.ok || !parse_python_info_response(parsed.value, out_py)) {
        out_error = "Package modification refused: backend /python-info returned invalid JSON.";
        return false;
    }
    return verify_experimental_interpreter_for_write(
        session.exe_dir,
        session.python_exe,
        out_py.python,
        out_error
    );
}

void BackendManager::control_loop() {
    for (;;) {
        ControlTask task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() { return !queue_.empty() || control_exit_; });
            if (queue_.empty() && control_exit_) {
                handle_shutdown_internal();
                return;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
        }

        switch (task.kind) {
            case ControlTask::Kind::Start:
                handle_start(task.launch_opts);
                break;
            case ControlTask::Kind::Run:
                handle_run(std::move(task));
                break;
            case ControlTask::Kind::Pause:
                handle_pause(task.run_gen);
                break;
            case ControlTask::Kind::Resume:
                handle_resume(task.run_gen);
                break;
            case ControlTask::Kind::Stop:
                handle_stop(task);
                break;
            case ControlTask::Kind::ReleasePreview:
                handle_release_preview(task.preview_release);
                break;
            case ControlTask::Kind::RefreshDependencies:
                handle_refresh_dependencies(task.dep_include_packages);
                break;
            case ControlTask::Kind::RefreshFeatures:
                handle_refresh_features(task.dep_quiet);
                break;
            case ControlTask::Kind::ChangePackages:
                handle_change_packages(task);
                break;
            case ControlTask::Kind::FilterJob:
                handle_filter_job(task);
                break;
            case ControlTask::Kind::FilterCancel:
                handle_filter_cancel(task);
                break;
            case ControlTask::Kind::ClearNodeCache:
                handle_clear_node_cache(task);
                break;
            case ControlTask::Kind::Shutdown:
                handle_shutdown_internal();
                return;
        }
    }
}

bool BackendManager::ensure_integrated_python(const BackendLaunchOptions& opts, BackendResourcePaths& paths) {
    const std::filesystem::path python_root = opts.exe_dir / "python";
    const PythonArchive& archive = integrated_python_archive();
    try {
        // another process's setup of this folder (a window, a command-line run, another storage folder) ends first
        const PythonSetupLock setup_lock(python_root, [this] {
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                state_.startup.status_progress.reset();
                state_.startup.status_i18n_key = "setup.waitingForPython";
                state_.startup.status_fallback = "Waiting for another chaiNNer-C to finish installing Python...";
                state_.startup.is_live_backend_message = false;
                bump_state_revision_locked();
            }
            notify();
        }, start_cancel_.flag());
        // the interpreter a replacement cut off left aside, when none is in place
        if (restore_set_aside_python(python_root)) paths = discover_backend_resources(opts);
        const PythonCheck check = paths.python_exe.empty() ? PythonCheck::Older
                                                           : check_python(paths.python_exe, archive.version);
        if (check == PythonCheck::DidNotRun) {
            // integratedPython.ts replaces only an interpreter that ran and is older: this one and its packages stay
            throw std::runtime_error(path_to_utf8(paths.python_exe) + " did not start, did not answer within 60 s,"
                                     " or exited with an error while its version was checked.");
        }
        if (check == PythonCheck::Usable) {
            // what a setup cut off earlier left; one that cannot be removed now is tried again at the next start
            try {
                remove_python_setup_leftovers(python_root);
            } catch (const std::exception& error) {
                write_app_log(std::string("Cannot remove what an earlier Python setup left: ") + error.what());
            }
            return true;
        }
        write_app_log("Integrated Python not found at " + path_to_utf8(integrated_python_exe(python_root))
                      + " or older than " + archive.version + "; downloading " + archive.url);
        PythonSetupStage shown_stage = PythonSetupStage::Download;
        double shown = -1.0;
        const auto source = update::make_winhttp_source();
        install_integrated_python(
            *source, python_root, archive,
            [&archive](const std::filesystem::path& python_exe) {
                return check_python(python_exe, archive.version) == PythonCheck::Usable;
            },
            [this, &shown_stage, &shown](PythonSetupStage stage, double done) {
                // a step of half a percent, not each block read
                if (stage == shown_stage && done < 1.0 && done - shown < 0.005) return;
                shown_stage = stage;
                shown = done;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    const bool download = stage == PythonSetupStage::Download;
                    state_.startup.overall_progress = download ? 0.005 : 0.015;
                    state_.startup.status_progress = done;
                    state_.startup.status_i18n_key = download ? "setup.downloadingPython" : "setup.extractingPython";
                    state_.startup.status_fallback = download ? "Downloading Integrated Python..."
                                                              : "Extracting downloaded files...";
                    state_.startup.is_live_backend_message = false;
                    bump_state_revision_locked();
                }
                notify();
            },
            start_cancel_.flag());
    } catch (const std::exception& error) {
        if (start_cancel_.is_cancelled()) {
            return false;
        }
        const std::string reason = error.what();
        write_app_log("Unable to install integrated Python: " + reason);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.port = 0;
            state_.owned_backend = false;
            state_.status_text = "Backend: Unable to install integrated Python";
            state_.last_error = reason;
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.status_progress.reset();
            state_.startup.python_setup_failed = true;
            state_.startup.failure_reason = reason;
            bump_state_revision_locked();
        }
        notify();
        return false;
    }
    paths = discover_backend_resources(opts);
    return true;
}

void BackendManager::handle_start(const BackendLaunchOptions& opts) {
    start_cancel_.reset();
    {
        std::lock_guard lock(state_mutex_);
        state_.lifecycle = BackendLifecycle::Starting;
    }
    startup_setup_sse_cancel_.cancel();
    stop_automatic_sources();
    stop_sse_thread();
    run_cancel_.cancel();
    join_run_thread();
    run_in_flight_.store(false, std::memory_order_release);
    dep_cancel_.cancel();
    dep_setup_sse_cancel_.cancel();
    join_dep_thread();
    dep_mutation_in_flight_.store(false, std::memory_order_release);
    filter_cancel_.cancel();
    filter_setup_sse_cancel_.cancel();
    filter_cancel_request_.cancel();
    join_filter_threads();
    filter_in_flight_.store(false, std::memory_order_release);
    purge_queued_tasks_for_reset();

    uint64_t attempt_id = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        attempt_id = ++startup_attempt_counter_;
        ++run_generation_;
        ++dep_mutation_generation_;
        if (live_catalog_) {
            live_catalog_.reset();
            live_nodes_reply_.clear();
            catalog_revision_.fetch_add(1, std::memory_order_release);
        }
        if (live_packages_) {
            live_packages_.reset();
            packages_revision_.fetch_add(1, std::memory_order_release);
        }
        reset_dep_state_locked();
        reset_filter_state_locked();
        state_.registered_node_count = 0;
        set_execution_ready_locked();
        state_.node_progress.clear();
        state_.total_progress = 0.0;
        state_.finished_nodes = 0;
        state_.total_run_nodes = 0;
        state_.frame_preview = false;
        state_.run_failure.reset();
        state_.last_error.clear();
        state_.startup = BackendStartupInfo{};
        state_.startup.attempt_id = attempt_id;
        state_.startup.is_initial_startup = opts.is_initial_startup;
        state_.startup.stage = BackendStartupStage::CheckingPython;
        state_.startup.overall_progress = 0.0;
        state_.startup.status_i18n_key = "setup.checkingPython";
        state_.startup.status_fallback = "Checking system environment for valid Python...";
        active_run_ = ActiveRunBinding{};
        ended_run_tokens_.clear();
        sealed_preview_session_.reset();
        backend_supports_broadcast_tokens_ = false;
        backend_supports_lifecycle_tokens_ = false;
        bump_state_revision_locked();
    }
    notify();
    terminate_owned_process(true);

    BackendResourcePaths paths = discover_backend_resources(opts);
    if (!paths.run_py.empty() && !ensure_integrated_python(opts, paths)) {
        return;
    }
    if (!paths.found) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Offline;
            state_.port = 0;
            state_.owned_backend = false;
            state_.status_text = "Backend: Offline (resources not staged)";
            if (opts.report_missing_as_error) {
                state_.last_error = paths.diagnostic;
            } else {
                state_.last_error.clear();
            }
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.overall_progress = 0.0;
            state_.startup.status_progress.reset();
            state_.startup.resources_missing = true;
            state_.startup.failure_reason = paths.diagnostic;
            bump_state_revision_locked();
        }
        notify();
        return;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.lifecycle = BackendLifecycle::Starting;
        state_.startup.stage = BackendStartupStage::CheckingPort;
        state_.startup.overall_progress = 0.025;
        state_.startup.status_progress.reset();
        state_.startup.status_i18n_key = "setup.checkingPort";
        state_.startup.status_fallback = "Checking for available port...";
        state_.startup.is_live_backend_message = false;
        bump_state_revision_locked();
    }
    notify();

    const uint16_t port = pick_free_loopback_port();
    if (port == 0) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.port = 0;
            state_.owned_backend = false;
            state_.status_text = "Backend: Failed (no free loopback port)";
            state_.last_error = "Unable to allocate a free loopback TCP port on 127.0.0.1.";
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.status_progress.reset();
            state_.startup.failure_reason = state_.last_error;
            bump_state_revision_locked();
        }
        notify();
        return;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.lifecycle = BackendLifecycle::Starting;
        state_.port = port;
        state_.owned_backend = true;
        state_.status_text = "Backend: Starting on 127.0.0.1:" + std::to_string(port) + "...";
        state_.last_error.clear();
        state_.startup.stage = BackendStartupStage::StartingBackend;
        state_.startup.overall_progress = 0.175;
        state_.startup.status_progress.reset();
        state_.startup.status_i18n_key = "setup.startingBackend";
        state_.startup.status_fallback = "Starting up backend process...";
        state_.startup.is_live_backend_message = false;
        bump_state_revision_locked();
    }
    notify();

    std::string spawn_err;
    uint64_t session_id = 0;
    if (!spawn_owned_process(paths, opts, port, session_id, spawn_err)) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.port = 0;
            state_.owned_backend = false;
            state_.status_text = "Backend: Launch failed";
            state_.last_error = spawn_err;
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.status_progress.reset();
            state_.startup.spawn_error = true;
            state_.startup.failure_reason = spawn_err;
            bump_state_revision_locked();
            bump_dep_revision_locked();
        }
        notify();
        return;
    }

    // Poll GET /status until { "ready": true } (or child exits / shutdown requested),
    // while streaming owned loopback /setup-sse for live stock backend-status progress.
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.lifecycle = BackendLifecycle::LoadingNodes;
        state_.port = port;
        state_.owned_backend = true;
        state_.status_text = "Backend: Waiting for host readiness...";
        state_.startup.stage = BackendStartupStage::WaitingForHost;
        state_.startup.overall_progress = 0.25;
        state_.startup.status_i18n_key = "setup.startingBackend";
        state_.startup.status_fallback = "Starting up backend process...";
        state_.startup.is_live_backend_message = false;
        dep_state_.session_id = session_id;
        bump_state_revision_locked();
        bump_dep_revision_locked();
    }
    notify();

    struct ScopedStartupSse {
        HttpCancelToken& cancel;
        std::thread thread;
        void stop() {
            cancel.cancel();
            if (thread.joinable()) {
                thread.join();
            }
        }
        ~ScopedStartupSse() { stop(); }
    };

    // The wait has no end while the backend shows signs of life (setup.ts and the window wait for it
    // without one): on a first start it installs its server packages with pip before it listens, then
    // its packages' dependencies before it is ready. It fails after 180 s without output or a setup event.
    using Clock = std::chrono::steady_clock;
    std::atomic<Clock::rep> last_activity{Clock::now().time_since_epoch().count()};
    startup_setup_sse_cancel_.reset();
    ScopedStartupSse startup_sse{startup_setup_sse_cancel_, {}};
    startup_sse.thread = std::thread([this, port, attempt_id, &last_activity]() {
        SseParser parser;
        while (!startup_setup_sse_cancel_.is_cancelled()
               && !start_cancel_.is_cancelled()
               && is_owned_process_alive()) {
            parser.reset();
            std::string err;
            bool nodes_loaded = false;
            loopback_http_stream_sse(
                port,
                "/setup-sse",
                1500,
                startup_setup_sse_cancel_,
                [this, attempt_id, &parser, &nodes_loaded, &last_activity](std::string_view chunk) {
                    last_activity.store(Clock::now().time_since_epoch().count());
                    parser.feed(chunk, [this, attempt_id, &nodes_loaded](const SseEvent& ev) {
                        if (handle_startup_setup_sse_event(ev, attempt_id)) {
                            nodes_loaded = true;
                            startup_setup_sse_cancel_.cancel();
                        }
                    });
                },
                err
            );
            if (nodes_loaded || startup_setup_sse_cancel_.is_cancelled() || start_cancel_.is_cancelled()) {
                break;
            }
            for (int i = 0; i < 5; ++i) {
                if (startup_setup_sse_cancel_.is_cancelled()
                    || start_cancel_.is_cancelled()
                    || !is_owned_process_alive()) {
                    return;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
    });

    constexpr auto kQuietLimit = std::chrono::seconds(180);
    std::filesystem::path log_path;
    {
        std::lock_guard<std::mutex> lock(proc_mutex_);
        log_path = log_file_path_;
    }
    uintmax_t log_size = 0;
    auto next_log_check = Clock::now();
    bool host_ready = false;
    while (!start_cancel_.is_cancelled()
           && Clock::now() - Clock::time_point(Clock::duration(last_activity.load())) < kQuietLimit) {
        if (!is_owned_process_alive()) {
            startup_sse.stop();
            const std::optional<int> exit_code = owned_process_exit_code();
            const std::string tail = read_backend_log_tail();
            const std::string tail_lines = read_backend_log_tail_lines(12u);
            std::string err = "Backend Python process exited during startup.";
            if (!tail.empty()) {
                err += " Last log: " + tail;
            }
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                state_.lifecycle = BackendLifecycle::Error;
                state_.status_text = "Backend: Exited on startup";
                state_.last_error = err;
                state_.startup.stage = BackendStartupStage::Failed;
                state_.startup.status_progress.reset();
                state_.startup.exited_during_startup = true;
                state_.startup.exit_code = exit_code;
                state_.startup.failure_reason = "Backend Python process exited during startup.";
                state_.startup.failure_log_tail = tail_lines;
                bump_state_revision_locked();
            }
            notify();
            return;
        }

        // pip's output while the backend installs its server packages, before it listens: shown as the
        // start's status until the backend's own setup events take over
        if (Clock::now() >= next_log_check) {
            next_log_check = Clock::now() + std::chrono::seconds(1);
            std::error_code size_error;
            const uintmax_t size = log_path.empty() ? 0 : std::filesystem::file_size(log_path, size_error);
            if (!size_error && size != log_size) {
                log_size = size;
                last_activity.store(Clock::now().time_since_epoch().count());
                const std::string line = read_backend_log_tail_lines(1u);
                bool changed = false;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    if (state_.startup.attempt_id == attempt_id
                        && state_.startup.stage == BackendStartupStage::WaitingForHost && !line.empty()) {
                        state_.startup.status_fallback = line;
                        state_.startup.is_live_backend_message = true;
                        bump_state_revision_locked();
                        changed = true;
                    }
                }
                if (changed) notify();
            }
        }

        const HttpResponse st = loopback_http_request(port, "GET", "/status", "", 1000, 2000, &start_cancel_);
        if (st.ok && st.status_code == 200) {
            const JsonParseResult parsed = parse_json(st.body);
            if (parsed.ok && parsed.value.is_object()) {
                if (const JsonValue* rdy = parsed.value.find("ready"); rdy && rdy->is_bool() && rdy->as_bool()) {
                    host_ready = true;
                    break;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    if (start_cancel_.is_cancelled()) {
        return;
    }
    if (!host_ready) {
        startup_sse.stop();
        const bool child_exited = !is_owned_process_alive();
        const std::optional<int> exit_code = owned_process_exit_code();
        const std::string tail_lines = read_backend_log_tail_lines(12u);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.status_text = "Backend: Startup timed out";
            state_.last_error = "Backend did not become ready: it showed no progress for 180 seconds.";
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.status_progress.reset();
            state_.startup.exited_during_startup = child_exited || exit_code.has_value();
            state_.startup.exit_code = exit_code;
            state_.startup.failure_reason = state_.last_error;
            state_.startup.failure_log_tail = tail_lines;
            bump_state_revision_locked();
        }
        notify();
        return;
    }

    // Individual previews use the worker's registration announcements while /nodes awaits the full catalog.
    start_sse_thread(port, session_id);

    // Fetch /nodes catalog (waits for worker node loading to complete, matching server.py).
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        state_.status_text = "Backend: Loading node catalog...";
        if (state_.startup.stage != BackendStartupStage::LiveBackendStatus) {
            state_.startup.stage = BackendStartupStage::LoadingNodes;
            state_.startup.status_i18n_key = "setup.loadingNodes";
            state_.startup.status_fallback = "Loading Nodes...";
            state_.startup.is_live_backend_message = false;
        }
        state_.startup.overall_progress = std::max(state_.startup.overall_progress, 0.90);
        bump_state_revision_locked();
    }
    notify();

    HttpResponse nodes_resp = loopback_http_request(port, "GET", "/nodes", "", 3000, 180000, &start_cancel_);
    startup_sse.stop();
    if (start_cancel_.is_cancelled()) {
        return;
    }
    if (!nodes_resp.ok || nodes_resp.status_code != 200) {
        const bool child_exited = !is_owned_process_alive();
        const std::optional<int> exit_code = owned_process_exit_code();
        const std::string tail_lines = read_backend_log_tail_lines(12u);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.status_text = "Backend: Failed loading /nodes";
            state_.last_error = "Failed fetching /nodes from backend: " + nodes_resp.error;
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.node_list_unfetched = true;
            state_.startup.status_progress.reset();
            state_.startup.exited_during_startup = child_exited || exit_code.has_value();
            state_.startup.exit_code = exit_code;
            state_.startup.failure_reason = state_.last_error;
            state_.startup.failure_log_tail = tail_lines;
            bump_state_revision_locked();
        }
        stop_sse_thread();
        stop_automatic_sources();
        notify();
        return;
    }

    const JsonParseResult nodes_json = parse_json(nodes_resp.body);
    auto new_catalog = std::make_shared<SchemaCatalog>();
    if (!nodes_json.ok || !new_catalog->load_from_nodes_response(nodes_json.value)) {
        const bool child_exited = !is_owned_process_alive();
        const std::optional<int> exit_code = owned_process_exit_code();
        const std::string tail_lines = read_backend_log_tail_lines(12u);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.status_text = "Backend: Invalid /nodes JSON";
            state_.last_error = "Backend returned unreadable /nodes metadata.";
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.node_list_unreadable = true;
            state_.startup.status_progress.reset();
            state_.startup.exited_during_startup = child_exited || exit_code.has_value();
            state_.startup.exit_code = exit_code;
            state_.startup.failure_reason = state_.last_error;
            state_.startup.failure_log_tail = tail_lines;
            bump_state_revision_locked();
        }
        stop_sse_thread();
        stop_automatic_sources();
        notify();
        return;
    }
    new_catalog->mark_live_backend();

    // Best-effort schema-driven GET /packages, /python-info, /installed-dependencies, and /features
    // right after /nodes (nodes_available() has already settled, so these return promptly), except for a
    // node-list-only start. Non-fatal if a mock/older server omits them; never fabricates installed states on failure.
    std::shared_ptr<std::vector<PackageSettingsGroup>> new_packages;
    std::shared_ptr<std::vector<DependencyPackage>> new_dep_packages;
    bool dep_packages_loaded = false;
    std::string dep_packages_error;
    PythonRuntimeInfo new_python_info{};
    std::string dep_python_error;
    std::shared_ptr<InstalledPyPiMap> new_installed;
    bool dep_installed_loaded = false;
    std::string dep_installed_error;
    std::shared_ptr<FeatureStateMap> new_features;
    bool dep_features_loaded = false;
    std::string dep_features_error;

    if (!opts.node_list_only && !start_cancel_.is_cancelled()) {
        const auto pkg_started = RequestClock::now();
        const HttpResponse pkg_resp = loopback_http_request(port, "GET", "/packages", "", 1500, 8000, &start_cancel_);
        if (start_cancel_.is_cancelled()) {
            return;
        }
        if (pkg_resp.ok && pkg_resp.status_code == 200) {
            const JsonParseResult pkg_json = parse_json(pkg_resp.body);
            if (pkg_json.ok && pkg_json.value.is_array()) {
                new_packages = std::make_shared<std::vector<PackageSettingsGroup>>(
                    parse_packages_response(pkg_json.value)
                );
                new_dep_packages = std::make_shared<std::vector<DependencyPackage>>(
                    parse_dependency_packages_response(pkg_json.value)
                );
                dep_packages_loaded = true;
            } else {
                dep_packages_error = "Backend returned unreadable /packages JSON.";
            }
        } else if (!pkg_resp.cancelled) {
            dep_packages_error = !pkg_resp.error.empty()
                ? pkg_resp.error
                : ("Backend /packages returned HTTP " + std::to_string(pkg_resp.status_code) + ".");
        }
        log_dependency_request("start-up", "/packages", 8000, pkg_started, pkg_resp,
            new_dep_packages ? std::optional<size_t>(new_dep_packages->size()) : std::nullopt,
            dep_packages_loaded, dep_packages_error);
    }

    if (!opts.node_list_only && !start_cancel_.is_cancelled()) {
        const auto py_started = RequestClock::now();
        const HttpResponse py_resp = loopback_http_request(port, "GET", "/python-info", "", 1500, 4000, &start_cancel_);
        if (start_cancel_.is_cancelled()) {
            return;
        }
        if (py_resp.ok && py_resp.status_code == 200) {
            const JsonParseResult py_json = parse_json(py_resp.body);
            if (!py_json.ok || !parse_python_info_response(py_json.value, new_python_info)) {
                dep_python_error = "Backend returned unreadable /python-info JSON.";
            }
        } else if (!py_resp.cancelled) {
            dep_python_error = !py_resp.error.empty()
                ? py_resp.error
                : ("Backend /python-info returned HTTP " + std::to_string(py_resp.status_code) + ".");
        }
        log_dependency_request("start-up", "/python-info", 4000, py_started, py_resp, std::nullopt,
            py_resp.ok && py_resp.status_code == 200 && dep_python_error.empty(), dep_python_error);
    }

    if (!opts.node_list_only && !start_cancel_.is_cancelled()) {
        const auto inst_started = RequestClock::now();
        const HttpResponse inst_resp = loopback_http_request(
            port, "GET", "/installed-dependencies", "", 1500, 6000, &start_cancel_
        );
        if (start_cancel_.is_cancelled()) {
            return;
        }
        if (inst_resp.ok && inst_resp.status_code == 200) {
            const JsonParseResult inst_json = parse_json(inst_resp.body);
            InstalledPyPiMap parsed_map;
            if (inst_json.ok && parse_installed_dependencies_response(inst_json.value, parsed_map)) {
                new_installed = std::make_shared<InstalledPyPiMap>(std::move(parsed_map));
                dep_installed_loaded = true;
            } else {
                dep_installed_error = "Backend returned unreadable /installed-dependencies JSON.";
            }
        } else if (!inst_resp.cancelled) {
            dep_installed_error = !inst_resp.error.empty()
                ? inst_resp.error
                : ("Backend /installed-dependencies returned HTTP " + std::to_string(inst_resp.status_code) + ".");
        }
        log_dependency_request("start-up", "/installed-dependencies", 6000, inst_started, inst_resp,
            new_installed ? std::optional<size_t>(new_installed->size()) : std::nullopt,
            dep_installed_loaded, dep_installed_error);
    }

    if (!opts.node_list_only && !start_cancel_.is_cancelled()) {
        const auto feat_started = RequestClock::now();
        const HttpResponse feat_resp = loopback_http_request(port, "GET", "/features", "", 1500, 6000, &start_cancel_);
        if (start_cancel_.is_cancelled()) {
            return;
        }
        if (feat_resp.ok && feat_resp.status_code == 200) {
            const JsonParseResult feat_json = parse_json(feat_resp.body);
            FeatureStateMap parsed_feats;
            if (feat_json.ok && parse_features_response(feat_json.value, parsed_feats)) {
                new_features = std::make_shared<FeatureStateMap>(std::move(parsed_feats));
                dep_features_loaded = true;
            } else {
                dep_features_error = "Backend returned unreadable /features JSON.";
            }
        } else if (!feat_resp.cancelled) {
            dep_features_error = !feat_resp.error.empty()
                ? feat_resp.error
                : ("Backend /features returned HTTP " + std::to_string(feat_resp.status_code) + ".");
        }
        log_dependency_request("start-up", "/features", 6000, feat_started, feat_resp,
            new_features ? std::optional<size_t>(new_features->size()) : std::nullopt,
            dep_features_loaded, dep_features_error);
    }

    // Full execution also requires the event stream to be connected when publishing Ready.
    bool sse_ready = false;
    {
        std::unique_lock<std::mutex> slock(sse_ready_mutex_);
        sse_ready_cv_.wait_for(slock, std::chrono::seconds(5), [this]() {
            return sse_subscribed_ || start_cancel_.is_cancelled() || sse_stop_.load(std::memory_order_acquire);
        });
        sse_ready = sse_subscribed_;
    }
    if (start_cancel_.is_cancelled()) {
        return;
    }
    if (!sse_ready) {
        stop_sse_thread();
        const bool child_exited = !is_owned_process_alive();
        const std::optional<int> exit_code = owned_process_exit_code();
        const std::string tail_lines = read_backend_log_tail_lines(12u);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            state_.lifecycle = BackendLifecycle::Error;
            state_.status_text = "Backend: Failed subscribing to /sse";
            state_.last_error = "Timed out waiting for verified HTTP 200 /sse stream headers.";
            state_.startup.stage = BackendStartupStage::Failed;
            state_.startup.status_progress.reset();
            state_.startup.exited_during_startup = child_exited || exit_code.has_value();
            state_.startup.exit_code = exit_code;
            state_.startup.failure_reason = state_.last_error;
            state_.startup.failure_log_tail = tail_lines;
            bump_state_revision_locked();
            bump_dep_revision_locked();
        }
        notify();
        return;
    }

    const size_t count = new_catalog->node_count();
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        live_catalog_ = std::move(new_catalog);
        live_nodes_reply_ = std::move(nodes_resp.body);
        catalog_revision_.fetch_add(1, std::memory_order_release);
        live_packages_ = std::move(new_packages);
        packages_revision_.fetch_add(1, std::memory_order_release);
        dep_state_.session_id = session_id;
        dep_state_.python_info = std::move(new_python_info);
        dep_state_.python_error = std::move(dep_python_error);
        dep_state_.packages_loaded = dep_packages_loaded;
        dep_state_.packages_error = std::move(dep_packages_error);
        dep_state_.packages = std::move(new_dep_packages);
        dep_state_.installed_loaded = dep_installed_loaded;
        dep_state_.installed_loading = false;
        dep_state_.installed_error = std::move(dep_installed_error);
        dep_state_.installed_pypi = std::move(new_installed);
        dep_state_.features_loaded = dep_features_loaded;
        dep_state_.features_refreshing = false;
        dep_state_.features_error = std::move(dep_features_error);
        dep_state_.feature_states = std::move(new_features);
        state_.lifecycle = BackendLifecycle::Ready;
        set_execution_ready_locked();
        state_.registered_node_count = count;
        state_.status_text = "Backend: Ready (" + std::to_string(count) + " nodes)";
        state_.startup.stage = BackendStartupStage::Ready;
        state_.startup.registered_schemata.reset();
        state_.startup.overall_progress = 1.0;
        state_.startup.status_progress.reset();
        bump_state_revision_locked();
        bump_dep_revision_locked();
    }
    notify();
}

void BackendManager::handle_run(ControlTask task) {
    join_run_thread();

    const bool same_session = owns_backend_session(task.run_port, task.backend_session_id);
    BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
    std::string retained_owner_token;
    auto adopted = std::move(task.run_adopted_sources);
    bool notify_rejected = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        const bool locally_paused = adopted && state_.exec_status == ExecutionStatus::Paused;
        if ((!locally_paused && state_.exec_status != ExecutionStatus::Running) || run_generation_ != task.run_gen) {
            if (state_.exec_status != ExecutionStatus::Running) {
                run_in_flight_.store(false, std::memory_order_release);
            }
            return;
        }
        const char* rejection = nullptr;
        if (state_.lifecycle != BackendLifecycle::Ready || !same_session || state_.port != task.run_port
            || dep_state_.session_id != task.backend_session_id) {
            rejection = "The backend session changed before the run could start.";
        } else if (dep_mutation_in_flight_.load(std::memory_order_acquire) || dep_state_.mutation_in_progress) {
            rejection = "Cannot run chain while installing or uninstalling dependencies.";
        }
        if (rejection) {
            set_run_failure(state_, read_run_failure(active_run_.document_revision, task.run_gen,
                task.frame_preview, rejection));
            if (active_run_.run_revision == task.run_gen) {
                active_run_ = ActiveRunBinding{};
            }
            set_execution_ready_locked();
            if (state_.lifecycle == BackendLifecycle::Ready) {
                state_.status_text = "Backend: Ready (Run error)";
            }
            bump_state_revision_locked();
            run_in_flight_.store(false, std::memory_order_release);
            notify_rejected = true;
        } else {
            preview_mode = active_run_.preview_mode;
            if (preview_mode != BackendPreviewMode::Ordinary && active_run_.valid && sealed_preview_session_
                && sealed_preview_session_->document_revision == task.source_document
                && sealed_preview_session_->backend_session_id == task.backend_session_id
                && sealed_preview_session_->port == task.run_port
                && sealed_preview_session_->token != active_run_.token) {
                retained_owner_token = sealed_preview_session_->token;
            }
            // Reset cancel token while holding state_mutex_ so a concurrent request_stop()
            // cannot cancel run_cancel_ before this reset clears it.
            run_cancel_.reset();
        }
    }
    if (notify_rejected) {
        notify();
        return;
    }

    const uint16_t port = task.run_port;
    const uint64_t session_id = task.backend_session_id;
    const uint64_t task_run_gen = task.run_gen;
    const bool individual_preview = !task.node_id.empty();
    const bool frame_preview = task.frame_preview;
    auto& request = task.run_request;
    if (!individual_preview && preview_mode == BackendPreviewMode::Ordinary) {
        request.set("previewTransport", "handle-v1");
    } else {
        request.erase("previewTransport");
    }
    // The seek's fresh correlation token is separate from the prior sealed handle owner.
    if (retained_owner_token.empty()) request.erase("retainPreviewSession");
    else request.set("retainPreviewSession", std::move(retained_owner_token));
    if (preview_mode != BackendPreviewMode::InterimSeek) request.erase("previewSizes");

    std::optional<std::string> body;
    if (!adopted) {
        body = request.stringify_js();
        request = JsonValue{};
    }
    run_thread_ = std::thread([this, port, session_id, task_run_gen, individual_preview, frame_preview,
                               adopted = std::move(adopted), request = std::move(request), body = std::move(body)]() mutable {
        const char* route = individual_preview ? "/run/individual" : "/run";
        if (adopted) {
            body = prepare_run_with_adopted_sources(*adopted, port, session_id, task_run_gen, std::move(request));
        }
        HttpResponse resp;
        if (body) {
            resp = loopback_http_request(port, "POST", route, *body, 5000, 0, &run_cancel_);
            if (!resp.ok && !resp.cancelled) report_owned_process_exit(port, session_id);
        } else {
            resp.cancelled = true;
        }
        const JsonParseResult parsed = resp.ok && !resp.cancelled ? parse_json(resp.body) : JsonParseResult{};
        const bool valid_reply = parsed.ok && parsed.value.is_object();
        const std::string_view response_type = valid_reply ? error_field(parsed.value, "type") : std::string_view{};
        const auto* success = valid_reply ? parsed.value.find("success") : nullptr;
        const bool explicit_success = valid_reply && resp.status_code == 200
            && (response_type == "success" || (success && success->is_bool() && success->as_bool()));
        const bool worker_restarted = !individual_preview && !resp.header_value("x-chainner-restart-worker").empty();
        // The Python executor seals partially produced handles on a node error as well as success.
        const auto* failure_source = response_type == "error" ? parsed.value.find("source") : nullptr;
        const bool server_sealed = !worker_restarted && (explicit_success
            || (resp.status_code == 500 && failure_source && failure_source->is_object()));

        bool should_notify = false;
        std::optional<PreviewSessionLease> release;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            const bool was_killing = (state_.exec_status == ExecutionStatus::Killing);
            const bool same_run = active_run_.run_revision == task_run_gen;
            const bool owns_run = active_run_.valid && same_run;
            const bool same_backend = state_.port == port && dep_state_.session_id == session_id;
            if (same_backend && worker_restarted) sealed_preview_session_.reset();
            if (same_run && !was_killing && active_run_.preview_candidate) {
                auto candidate = std::exchange(active_run_.preview_candidate, std::nullopt);
                if (same_backend && response_type != "already-running") {
                    // An ordinary /run replaces the previous server session. Local rejection and
                    // already-running are the two paths that never reached that boundary.
                    if (valid_reply && (response_type == "success" || response_type == "error")) {
                        sealed_preview_session_.reset();
                    }
                    if (server_sealed && owns_run && !active_run_.release_preview_on_reply) {
                        sealed_preview_session_ = std::move(candidate);
                    } else if (!worker_restarted && !resp.cancelled && (server_sealed || !valid_reply
                               || !owns_run || active_run_.release_preview_on_reply)) {
                        release = std::move(candidate);
                    }
                }
            }
            const auto fail = [&](std::string message, const JsonValue* data = nullptr, bool use_event = false) {
                set_run_failure(state_, use_event && active_run_.event_failure
                    ? std::move(active_run_.event_failure)
                    : read_run_failure(active_run_.document_revision, task_run_gen, frame_preview,
                        std::move(message), data));
            };
            const auto set_ready_status = [&](const char* status) {
                if (state_.lifecycle == BackendLifecycle::Ready) state_.status_text = status;
            };
            if (was_killing) {
                // Stop owns state_text, error suppression, run_in_flight_, and final transition to Ready
                // once /kill completes and the worker is ready.
                if (active_run_.run_revision == task_run_gen) {
                    end_run_binding(ended_run_tokens_, active_run_);
                    active_run_.event_failure.reset();
                    active_run_.reply_settled = true;
                }
            } else if (resp.cancelled) {
                if (active_run_.run_revision == task_run_gen) {
                    end_run_binding(ended_run_tokens_, active_run_);
                    active_run_.event_failure.reset();
                    active_run_.reply_settled = true;
                }
                if (run_generation_ == task_run_gen && state_.lifecycle == BackendLifecycle::Ready) {
                    state_.status_text = "Backend: Ready (Run stopped)";
                }
                if (run_generation_ == task_run_gen || state_.exec_status != ExecutionStatus::Running) {
                    set_execution_ready_locked();
                    run_in_flight_.store(false, std::memory_order_release);
                }
                bump_state_revision_locked();
                should_notify = true;
            } else if (!owns_run) {
                if (active_run_.run_revision == task_run_gen) {
                    active_run_.event_failure.reset();
                    active_run_.reply_settled = true;
                }
                if (run_generation_ == task_run_gen) {
                    if (state_.lifecycle == BackendLifecycle::Ready) {
                        state_.status_text = "Backend: Ready";
                    }
                    set_execution_ready_locked();
                    run_in_flight_.store(false, std::memory_order_release);
                    bump_state_revision_locked();
                    should_notify = true;
                } else if (state_.exec_status != ExecutionStatus::Running) {
                    run_in_flight_.store(false, std::memory_order_release);
                }
            } else if (!resp.ok) {
                if (active_run_.event_failure) {
                    fail({}, nullptr, true);
                } else {
                    // ExecutionContext.tsx: execution.unexpectedErrorDetail, translated where it is shown
                    auto failure = std::make_shared<ExecutionFailure>(*read_run_failure(active_run_.document_revision,
                        task_run_gen, frame_preview, "An unexpected error occurred: " + resp.error));
                    failure->request_error = resp.error;
                    set_run_failure(state_, std::move(failure));
                }
                set_ready_status("Backend: Ready (Run error)");
                active_run_.reply_settled = true;
                active_run_.event_failure.reset();
                set_execution_ready_locked();
                run_in_flight_.store(false, std::memory_order_release);
                bump_state_revision_locked();
                should_notify = true;
            } else {
                if (!valid_reply) {
                    fail((resp.status_code != 200)
                        ? (std::string("Backend ") + route + " returned HTTP " + std::to_string(resp.status_code) + ".")
                        : (std::string("Backend ") + route + " returned an invalid JSON reply."), nullptr, true);
                    set_ready_status("Backend: Ready (Run error)");
                } else {
                    if (explicit_success) {
                        state_.total_progress = 1.0;
                        if (!frame_preview) ++state_.completed_runs;
                        set_ready_status(frame_preview ? "Backend: Ready (Frame preview)" : "Backend: Ready (Run completed)");
                    } else if (individual_preview) {
                        const auto message = error_field(parsed.value, "error");
                        fail(message.empty() ? "Video preview request failed." : std::string(message), &parsed.value);
                        set_ready_status("Backend: Ready (Video read failed)");
                    } else if (response_type == "error") {
                        auto message = error_field(parsed.value, "exception");
                        if (message.empty()) message = error_field(parsed.value, "message");
                        fail(message.empty() ? "An unexpected error occurred." : std::string(message), &parsed.value);
                        set_ready_status("Backend: Ready (Run failed)");
                    } else if (response_type == "already-running") {
                        if (active_run_.run_revision == task_run_gen) {
                            active_run_.valid = false;
                            active_run_.token.clear();
                        }
                        fail("Cannot start because a previous executor is still running.");
                        set_ready_status("Backend: Ready (Already running)");
                    } else if (resp.status_code != 200) {
                        fail("Backend /run returned HTTP " + std::to_string(resp.status_code) + ".", nullptr, true);
                        set_ready_status("Backend: Ready (Run error)");
                    } else {
                        fail("Unexpected backend /run reply"
                            + (response_type.empty() ? std::string(" (missing type).")
                                : (" (type='" + std::string(response_type) + "').")), nullptr, true);
                        set_ready_status("Backend: Ready (Run error)");
                    }
                }
                active_run_.reply_settled = true;
                active_run_.event_failure.reset();
                set_execution_ready_locked();
                run_in_flight_.store(false, std::memory_order_release);
                bump_state_revision_locked();
                should_notify = true;
            }
        }
        if (release) queue_preview_release(std::move(*release));
        if (should_notify) {
            notify();
        }
    });
}

void BackendManager::handle_pause(uint64_t generation) {
    if (dep_mutation_in_flight_.load(std::memory_order_acquire)) return;
    const uint16_t port = owned_active_port();
    if (port == 0) return;
    const auto pause_locked = [&] {
        state_.exec_status = ExecutionStatus::Paused;
        state_.status_text = "Paused";
        bump_state_revision_locked();
    };
    bool local_pause = false;
    std::string run_token;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (generation != run_generation_ || state_.lifecycle != BackendLifecycle::Ready
            || state_.exec_status != ExecutionStatus::Running
            || state_.frame_preview) {
            return;
        }
        if (active_run_.waiting_for_sources) {
            pause_locked();
            local_pause = true;
        } else {
            run_token = active_run_.token;
        }
    }
    if (local_pause) {
        notify();
        return;
    }
    if (run_token.empty()) return;
    const auto body = run_control_body(std::move(run_token));
    const HttpResponse resp = loopback_http_request(port, "POST", "/pause", body, 2000, 5000, &start_cancel_);
    if (!resp.ok || resp.cancelled || resp.status_code != 200) return;
    const JsonParseResult parsed = parse_json(resp.body);
    if (!parsed.ok || !parsed.value.is_object() || error_field(parsed.value, "type") != "success") return;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (generation == run_generation_ && state_.exec_status == ExecutionStatus::Running && !state_.frame_preview) {
            pause_locked();
            changed = true;
        }
    }
    if (changed) notify();
}

void BackendManager::handle_resume(uint64_t generation) {
    if (dep_mutation_in_flight_.load(std::memory_order_acquire)) return;
    const uint16_t port = owned_active_port();
    if (port == 0) return;
    const auto resume_locked = [&] {
        state_.exec_status = ExecutionStatus::Running;
        state_.resumed_at = std::chrono::steady_clock::now();
        state_.status_text = "Running chain...";
        bump_state_revision_locked();
    };
    bool local_resume = false;
    std::string run_token;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (generation != run_generation_ || state_.lifecycle != BackendLifecycle::Ready
            || state_.exec_status != ExecutionStatus::Paused) {
            return;
        }
        if (active_run_.waiting_for_sources) {
            resume_locked();
            source_cv_.notify_all();
            local_resume = true;
        } else {
            run_token = active_run_.token;
        }
    }
    if (local_resume) {
        notify();
        return;
    }
    if (run_token.empty()) return;
    const auto body = run_control_body(std::move(run_token));
    const HttpResponse resp = loopback_http_request(port, "POST", "/resume", body, 2000, 5000, &start_cancel_);
    if (!resp.ok || resp.cancelled || resp.status_code != 200) return;
    const JsonParseResult parsed = parse_json(resp.body);
    if (!parsed.ok || !parsed.value.is_object() || error_field(parsed.value, "type") != "success") return;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (generation == run_generation_ && state_.exec_status == ExecutionStatus::Paused) {
            resume_locked();
            changed = true;
        }
    }
    if (changed) notify();
}

void BackendManager::handle_stop(const ControlTask& task) {
    std::string retained_token;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (run_generation_ != task.run_gen || state_.exec_status != ExecutionStatus::Killing) return;
        if (!task.stop_preview_handle.empty() && active_run_.preview_candidate
            && !active_run_.release_preview_on_reply) {
            retained_token = active_run_.preview_candidate->token;
        }
    }
    if (retained_token.empty()) run_cancel_.cancel();

    const uint16_t port = owns_backend_session(task.run_port, task.backend_session_id) ? task.run_port : 0;
    std::shared_ptr<const ExecutionFailure> kill_failure;
    bool kill_ok = false;

    if (port != 0) {
        if (task.node_id.empty()) {
            // Host /kill proxies to worker (3s timeout) and restarts the worker if needed,
            // which can take well over 5s. Wait without an artificial recv timeout (matching
            // stock Backend.ts), waking immediately if the host exits or start_cancel_ fires.
            std::string body;
            if (!retained_token.empty()) {
                JsonValue keep = JsonValue::make_object();
                keep.set("token", retained_token);
                keep.set("retainPreviewHandle", task.stop_preview_handle);
                body = keep.stringify_js();
            }
            const HttpResponse resp = loopback_http_request(port, "POST", "/kill", body, 2000, 0, &start_cancel_);
            if (resp.cancelled || start_cancel_.is_cancelled()) {
                // Shutdown or explicit backend restart interrupted /kill; do not invent an error.
            } else if (!resp.ok) {
                kill_failure = read_run_failure(
                    task.source_document,
                    task.run_gen,
                    false,
                    resp.error.empty()
                        ? "Failed to stop execution."
                        : ("Failed to stop execution: " + resp.error)
                );
            } else {
                const JsonParseResult parsed = parse_json(resp.body);
                if (!parsed.ok || !parsed.value.is_object()) {
                    kill_failure = read_run_failure(
                        task.source_document,
                        task.run_gen,
                        false,
                        (resp.status_code != 200)
                            ? ("Backend /kill returned HTTP " + std::to_string(resp.status_code) + ".")
                            : "Backend /kill returned an invalid JSON reply."
                    );
                } else {
                    const std::string_view rtype = error_field(parsed.value, "type");
                    if ((resp.status_code == 200 && rtype == "success")
                        || ((resp.status_code == 200 || resp.status_code == 400) && rtype == "no-executor")) {
                        kill_ok = true;
                    } else if (rtype == "error") {
                        auto message = error_field(parsed.value, "exception");
                        if (message.empty()) message = error_field(parsed.value, "message");
                        kill_failure = read_run_failure(
                            task.source_document,
                            task.run_gen,
                            false,
                            message.empty() ? "Error killing execution." : std::string(message),
                            &parsed.value
                        );
                    } else if (resp.status_code != 200) {
                        kill_failure = read_run_failure(
                            task.source_document,
                            task.run_gen,
                            false,
                            "Backend /kill returned HTTP " + std::to_string(resp.status_code) + ".",
                            &parsed.value
                        );
                    } else {
                        kill_failure = read_run_failure(
                            task.source_document,
                            task.run_gen,
                            false,
                            "Unexpected backend /kill reply"
                                + (rtype.empty()
                                    ? std::string(" (missing type).")
                                    : (" (type='" + std::string(rtype) + "').")),
                            &parsed.value
                        );
                    }
                }
            }
        } else {
            // Clearing the node ends its individual executor. A fresh ticket supersedes any clear queued for it.
            ControlTask clear;
            clear.run_port = port;
            clear.node_id = task.node_id;
            {
                std::lock_guard lock(state_mutex_);
                clear.cache_clear_ticket = ++next_cache_clear_ticket_;
                pending_source_clears_[clear.node_id] = clear.cache_clear_ticket;
            }
            handle_clear_node_cache(clear);
            kill_ok = true;
        }
    }

    run_cancel_.cancel();
    join_run_thread();
    run_in_flight_.store(false, std::memory_order_release);

    const bool cancelled = start_cancel_.is_cancelled();
    const bool host_alive = !cancelled && is_owned_process_alive();
    if (port != 0 && !host_alive && !cancelled) {
        stop_sse_thread();
    } else if (kill_ok && port != 0 && sse_thread_.joinable()
               && !sse_stop_.load(std::memory_order_acquire)) {
        // If host /kill restarted the worker, the prior /sse stream closed. Wake sse_loop out
        // of reconnect backoff and wait for verified re-subscription before publishing Ready so
        // an immediate next Run does not miss initial chain-start / node-broadcast events.
        std::unique_lock<std::mutex> slock(sse_ready_mutex_);
        if (!sse_subscribed_) {
            ++sse_retry_gen_;
            sse_ready_cv_.notify_all();
            sse_ready_cv_.wait_for(slock, std::chrono::seconds(5), [this]() {
                return sse_subscribed_
                    || start_cancel_.is_cancelled()
                    || sse_stop_.load(std::memory_order_acquire);
            });
        }
    }

    std::optional<PreviewSessionLease> prior_session;
    std::optional<PreviewSessionLease> stopped_session;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (task.node_id.empty()) {
            // Release every older session, plus the stopped session when there's no live
            // recipient for the one handle explicitly retained by /kill.
            prior_session = std::exchange(sealed_preview_session_, std::nullopt);
            stopped_session = std::move(active_run_.preview_candidate);
            if (!retained_token.empty() && stopped_session && kill_ok && host_alive
                && !active_run_.release_preview_on_reply) {
                stopped_session->stopped = true;
                sealed_preview_session_ = std::exchange(stopped_session, std::nullopt);
            }
        }
        remember_ended_run_locked();
        active_run_ = ActiveRunBinding{};
        active_run_.reply_settled = true;

        set_execution_ready_locked();
        state_.node_progress.clear();
        state_.total_progress = 0.0;
        state_.finished_nodes = 0;
        state_.total_run_nodes = 0;
        state_.frame_preview = false;
        state_.last_error.clear();
        state_.run_failure.reset();

        if (!cancelled && kill_failure) {
            set_run_failure(state_, std::move(kill_failure));
            if (port != 0 && !host_alive) {
                state_.lifecycle = BackendLifecycle::Error;
                state_.owned_backend = false;
                state_.port = 0;
                state_.status_text = "Backend: Error (Stop failed)";
            } else if (state_.lifecycle == BackendLifecycle::Ready) {
                state_.status_text = "Backend: Ready (Stop error)";
            }
        } else if (!cancelled && port != 0 && !host_alive) {
            state_.lifecycle = BackendLifecycle::Error;
            state_.owned_backend = false;
            state_.port = 0;
            state_.status_text = "Backend: Error (Process exited)";
            write_app_log("The backend process exited while a run was being stopped.");
        } else if (!cancelled && state_.lifecycle == BackendLifecycle::Ready) {
            state_.status_text = "Backend: Ready (Stopped)";
        }
        bump_state_revision_locked();
    }
    notify();
    if (host_alive && !cancelled) {
        if (!kill_ok && prior_session) handle_release_preview(*prior_session);
        // The stopped /run may have still been arriving when /kill checked its executor.
        if (stopped_session) handle_release_preview(*stopped_session);
    }
}

void BackendManager::handle_release_preview(const PreviewSessionLease& lease) {
    if (lease.token.empty() || !owns_backend_session(lease.port, lease.backend_session_id)
        || !is_owned_process_alive()) {
        return;
    }
    JsonValue req = JsonValue::make_object();
    req.set("token", lease.token);
    const std::string body = req.stringify_js();
    // Best-effort bounded loopback release; older unpatched backends ignore or return 404 harmlessly.
    loopback_http_request(lease.port, "POST", "/preview/release", body, 1500, 3000, &start_cancel_, 65536u);
}

void BackendManager::handle_refresh_dependencies(bool include_packages_and_python) {
    // Never interrupt an active install/uninstall mutation.
    if (dep_mutation_in_flight_.load(std::memory_order_acquire)) {
        return;
    }
    dep_cancel_.cancel();
    join_dep_thread();

    const OwnedSessionInfo session = owned_session_info();
    const bool alive = is_owned_process_alive();
    std::string guard_err;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!check_owned_ready_session_locked(
                session,
                alive,
                /*expected_session_id=*/0u,
                /*require_session_match=*/false,
                /*require_idle_execution=*/false,
                /*reject_if_mutating=*/true,
                guard_err
            )) {
            dep_state_.installed_loading = false;
            dep_state_.features_refreshing = false;
            bump_dep_revision_locked();
            return;
        }
        dep_state_.installed_loading = true;
        dep_state_.installed_error.clear();
        if (include_packages_and_python) {
            dep_state_.python_error.clear();
            dep_state_.packages_error.clear();
            dep_state_.features_refreshing = true;
            dep_state_.features_error.clear();
        }
        bump_dep_revision_locked();
    }
    notify();

    dep_cancel_.reset();
    dep_thread_ = std::thread([this, session, include_packages_and_python]() {
        std::shared_ptr<SchemaCatalog> new_catalog;
        std::string nodes_reply;
        bool py_updated = false;
        PythonRuntimeInfo py_info{};
        std::string py_err;
        bool pkg_updated = false;
        std::shared_ptr<std::vector<PackageSettingsGroup>> new_settings_pkgs;
        std::shared_ptr<std::vector<DependencyPackage>> new_dep_pkgs;
        std::string pkg_err;

        if (include_packages_and_python && !dep_cancel_.is_cancelled()) {
            const auto nodes_started = RequestClock::now();
            HttpResponse nodes_resp = loopback_http_request(
                session.port, "GET", "/nodes", "", 2000, 30000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled() && nodes_resp.ok && nodes_resp.status_code == 200) {
                const JsonParseResult parsed = parse_json(nodes_resp.body);
                if (parsed.ok) {
                    auto cat = std::make_shared<SchemaCatalog>();
                    if (cat->load_from_nodes_response(parsed.value)) {
                        cat->mark_live_backend();
                        new_catalog = std::move(cat);
                        nodes_reply = std::move(nodes_resp.body);
                    }
                }
            }
            log_dependency_request("refresh", "/nodes", 30000, nodes_started, nodes_resp,
                new_catalog ? std::optional<size_t>(new_catalog->node_count()) : std::nullopt, new_catalog != nullptr,
                !nodes_resp.error.empty() ? nodes_resp.error
                    : nodes_resp.status_code != 200 ? "HTTP " + std::to_string(nodes_resp.status_code)
                    : std::string("unreadable node list"));
        }

        if (include_packages_and_python && !dep_cancel_.is_cancelled()) {
            const auto py_started = RequestClock::now();
            const HttpResponse py_resp = loopback_http_request(
                session.port, "GET", "/python-info", "", 1500, 5000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (py_resp.ok && py_resp.status_code == 200) {
                    const JsonParseResult parsed = parse_json(py_resp.body);
                    if (parsed.ok && parse_python_info_response(parsed.value, py_info)) {
                        py_updated = true;
                    } else {
                        py_err = "Backend returned unreadable /python-info JSON.";
                    }
                } else if (!py_resp.cancelled) {
                    py_err = !py_resp.error.empty()
                        ? py_resp.error
                        : ("Backend /python-info returned HTTP " + std::to_string(py_resp.status_code) + ".");
                }
            }
            log_dependency_request("refresh", "/python-info", 5000, py_started, py_resp,
                std::nullopt, py_updated, py_err);
        }

        if (include_packages_and_python && !dep_cancel_.is_cancelled()) {
            const auto pkg_started = RequestClock::now();
            const HttpResponse pkg_resp = loopback_http_request(
                session.port, "GET", "/packages", "", 1500, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (pkg_resp.ok && pkg_resp.status_code == 200) {
                    const JsonParseResult parsed = parse_json(pkg_resp.body);
                    if (parsed.ok && parsed.value.is_array()) {
                        new_settings_pkgs = std::make_shared<std::vector<PackageSettingsGroup>>(
                            parse_packages_response(parsed.value)
                        );
                        new_dep_pkgs = std::make_shared<std::vector<DependencyPackage>>(
                            parse_dependency_packages_response(parsed.value)
                        );
                        pkg_updated = true;
                    } else {
                        pkg_err = "Backend returned unreadable /packages JSON.";
                    }
                } else if (!pkg_resp.cancelled) {
                    pkg_err = !pkg_resp.error.empty()
                        ? pkg_resp.error
                        : ("Backend /packages returned HTTP " + std::to_string(pkg_resp.status_code) + ".");
                }
            }
            log_dependency_request("refresh", "/packages", 15000, pkg_started, pkg_resp,
                new_dep_pkgs ? std::optional<size_t>(new_dep_pkgs->size()) : std::nullopt, pkg_updated, pkg_err);
        }

        bool inst_ok = false;
        std::shared_ptr<InstalledPyPiMap> new_installed;
        std::string inst_err;
        if (!dep_cancel_.is_cancelled()) {
            const auto inst_started = RequestClock::now();
            const HttpResponse inst_resp = loopback_http_request(
                session.port, "GET", "/installed-dependencies", "", 1500, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (inst_resp.ok && inst_resp.status_code == 200) {
                    const JsonParseResult parsed = parse_json(inst_resp.body);
                    InstalledPyPiMap map;
                    if (parsed.ok && parse_installed_dependencies_response(parsed.value, map)) {
                        new_installed = std::make_shared<InstalledPyPiMap>(std::move(map));
                        inst_ok = true;
                    } else {
                        inst_err = "Backend returned unreadable /installed-dependencies JSON.";
                    }
                } else if (!inst_resp.cancelled) {
                    inst_err = !inst_resp.error.empty()
                        ? inst_resp.error
                        : ("Backend /installed-dependencies returned HTTP "
                           + std::to_string(inst_resp.status_code) + ".");
                }
            }
            log_dependency_request("refresh", "/installed-dependencies", 15000, inst_started, inst_resp,
                new_installed ? std::optional<size_t>(new_installed->size()) : std::nullopt, inst_ok, inst_err);
        }

        bool feat_ok = false;
        std::shared_ptr<FeatureStateMap> new_features;
        std::string feat_err;
        if (include_packages_and_python && !dep_cancel_.is_cancelled()) {
            const auto feat_started = RequestClock::now();
            const HttpResponse feat_resp = loopback_http_request(
                session.port, "GET", "/features", "", 1500, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (feat_resp.ok && feat_resp.status_code == 200) {
                    const JsonParseResult parsed = parse_json(feat_resp.body);
                    FeatureStateMap fmap;
                    if (parsed.ok && parse_features_response(parsed.value, fmap)) {
                        new_features = std::make_shared<FeatureStateMap>(std::move(fmap));
                        feat_ok = true;
                    } else {
                        feat_err = "Backend returned unreadable /features JSON.";
                    }
                } else if (!feat_resp.cancelled) {
                    feat_err = !feat_resp.error.empty()
                        ? feat_resp.error
                        : ("Backend /features returned HTTP " + std::to_string(feat_resp.status_code) + ".");
                }
            }
            log_dependency_request("refresh", "/features", 15000, feat_started, feat_resp,
                new_features ? std::optional<size_t>(new_features->size()) : std::nullopt, feat_ok, feat_err);
        }

        const OwnedSessionInfo current = owned_session_info();
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (current.valid
                && current.session_id == session.session_id
                && dep_state_.session_id == session.session_id
                && !dep_cancel_.is_cancelled()
                && !dep_mutation_in_flight_.load(std::memory_order_acquire)) {
                // A new catalog revision discards the output types the worker reported and runs the
                // source nodes again: the same node list from the same worker keeps the catalog.
                if (new_catalog && !(live_catalog_ && nodes_reply == live_nodes_reply_)) {
                    install_live_catalog_locked(std::move(new_catalog), std::move(nodes_reply));
                }
                if (include_packages_and_python) {
                    if (py_updated) {
                        dep_state_.python_info = std::move(py_info);
                        dep_state_.python_error.clear();
                    } else if (!py_err.empty()) {
                        dep_state_.python_error = std::move(py_err);
                    }
                    if (pkg_updated) {
                        live_packages_ = std::move(new_settings_pkgs);
                        packages_revision_.fetch_add(1, std::memory_order_release);
                        dep_state_.packages = std::move(new_dep_pkgs);
                        dep_state_.packages_loaded = true;
                        dep_state_.packages_error.clear();
                    } else if (!pkg_err.empty()) {
                        dep_state_.packages_error = std::move(pkg_err);
                    }
                }
                if (inst_ok) {
                    dep_state_.installed_pypi = std::move(new_installed);
                    dep_state_.installed_loaded = true;
                    dep_state_.installed_error.clear();
                } else if (!inst_err.empty()) {
                    dep_state_.installed_error = std::move(inst_err);
                }
                if (include_packages_and_python) {
                    if (feat_ok) {
                        dep_state_.feature_states = std::move(new_features);
                        dep_state_.features_loaded = true;
                        dep_state_.features_error.clear();
                    } else if (!feat_err.empty()) {
                        dep_state_.features_error = std::move(feat_err);
                    }
                    dep_state_.features_refreshing = false;
                }
                dep_state_.installed_loading = false;
                bump_dep_revision_locked();
                should_notify = true;
            } else if (dep_state_.session_id == session.session_id) {
                dep_state_.installed_loading = false;
                dep_state_.features_refreshing = false;
                bump_dep_revision_locked();
                should_notify = true;
            }
        }
        if (should_notify) {
            notify();
        }
    });
}

void BackendManager::handle_refresh_features(bool quiet) {
    if (dep_mutation_in_flight_.load(std::memory_order_acquire)) {
        return;
    }
    dep_cancel_.cancel();
    join_dep_thread();

    const OwnedSessionInfo session = owned_session_info();
    const bool alive = is_owned_process_alive();
    std::string guard_err;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!check_owned_ready_session_locked(
                session,
                alive,
                /*expected_session_id=*/0u,
                /*require_session_match=*/false,
                /*require_idle_execution=*/false,
                /*reject_if_mutating=*/true,
                guard_err
            )) {
            if (quiet) return;
            dep_state_.features_refreshing = false;
            bump_dep_revision_locked();
            return;
        }
        if (!quiet) {
            dep_state_.features_refreshing = true;
            dep_state_.features_error.clear();
            bump_dep_revision_locked();
        }
    }
    if (!quiet) notify();

    dep_cancel_.reset();
    dep_thread_ = std::thread([this, session, quiet]() {
        bool feat_ok = false;
        std::shared_ptr<FeatureStateMap> new_features;
        std::string feat_err;
        if (!dep_cancel_.is_cancelled()) {
            const HttpResponse feat_resp = loopback_http_request(
                session.port, "GET", "/features", "", 1500, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (feat_resp.ok && feat_resp.status_code == 200) {
                    const JsonParseResult parsed = parse_json(feat_resp.body);
                    FeatureStateMap fmap;
                    if (parsed.ok && parse_features_response(parsed.value, fmap)) {
                        new_features = std::make_shared<FeatureStateMap>(std::move(fmap));
                        feat_ok = true;
                    } else {
                        feat_err = "Backend returned unreadable /features JSON.";
                    }
                } else if (!feat_resp.cancelled) {
                    feat_err = !feat_resp.error.empty()
                        ? feat_resp.error
                        : ("Backend /features returned HTTP " + std::to_string(feat_resp.status_code) + ".");
                }
            }
        }

        const OwnedSessionInfo current = owned_session_info();
        bool should_notify = false;
        std::string quiet_failure;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (dep_state_.session_id == session.session_id) {
                if (current.valid
                    && current.session_id == session.session_id
                    && !dep_cancel_.is_cancelled()
                    && !dep_mutation_in_flight_.load(std::memory_order_acquire)) {
                    // BackendContext.tsx's background re-read changes the states only when they differ,
                    // and its failure is only logged; the Refresh button's read shows both.
                    const bool changed = feat_ok
                        && (!dep_state_.feature_states || *dep_state_.feature_states != *new_features);
                    if (changed || (feat_ok && !quiet)) {
                        if (changed) dep_state_.feature_states = std::move(new_features);
                        dep_state_.features_loaded = true;
                        dep_state_.features_error.clear();
                        should_notify = true;
                    } else if (quiet && !feat_err.empty()) {
                        quiet_failure = std::move(feat_err);
                    } else if (!feat_err.empty()) {
                        dep_state_.features_error = std::move(feat_err);
                    }
                }
                if (!quiet) {
                    dep_state_.features_refreshing = false;
                    should_notify = true;
                }
                if (should_notify) bump_dep_revision_locked();
            }
        }
        if (!quiet_failure.empty()) write_app_log("Feature states could not be read again: " + quiet_failure);
        if (should_notify) {
            notify();
        }
    });
}

void BackendManager::handle_change_packages(const ControlTask& task) {
    // Cancel and join any prior read-only refresh thread and ensure no prior run thread is active.
    dep_cancel_.cancel();
    dep_setup_sse_cancel_.cancel();
    join_dep_thread();
    join_run_thread();

    const uint64_t task_mut_gen = task.dep_mutation_gen;
    const OwnedSessionInfo initial_session = owned_session_info();
    const bool alive = is_owned_process_alive();
    std::string preflight_err;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        // Drop stale tasks superseded by a newer Start/Reload/Shutdown without touching active state.
        if (task_mut_gen == 0u || dep_mutation_generation_ != task_mut_gen) {
            return;
        }
        (void)check_owned_ready_session_locked(
            initial_session,
            alive,
            task.dep_expected_session_id,
            /*require_session_match=*/true,
            /*require_idle_execution=*/true,
            /*reject_if_mutating=*/false,
            preflight_err
        );
    }

    auto fail_mutation_before_thread = [&](const std::string& reason) {
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (dep_mutation_generation_ == task_mut_gen) {
                dep_state_.mutation_in_progress = false;
                dep_state_.mutation_kind = DependencyMutationKind::None;
                dep_state_.modifying_packages.clear();
                dep_state_.overall_progress = 0.0;
                dep_state_.individual_progress = 0.0;
                dep_state_.last_mutation_succeeded = false;
                dep_state_.last_mutation_error_title = task.dep_failure_title;
                dep_state_.last_mutation_error = reason;
                dep_state_.last_status_message = reason;
                ++dep_state_.mutation_seq;
                append_dependency_console_line(dep_state_.console_output, reason);
                ++dep_state_.console_revision;
                bump_dep_revision_locked();
                dep_mutation_in_flight_.store(false, std::memory_order_release);
                should_notify = true;
            }
        }
        if (should_notify) {
            notify();
        }
    };

    if (!preflight_err.empty()) {
        fail_mutation_before_thread(preflight_err);
        return;
    }

    stop_automatic_sources();
    dep_cancel_.reset();
    dep_setup_sse_cancel_.reset();

    const DependencyMutationKind kind = task.dep_mutation_kind;
    const std::vector<std::string> pkg_ids = task.dep_package_ids;
    const std::string failure_title = task.dep_failure_title;

    dep_thread_ = std::thread([this, session = initial_session, task_mut_gen, kind, pkg_ids, failure_title]() {
        // 1. Verify the live owned backend's interpreter is strictly the experimental portable runtime
        //    under <exe_dir>\python\python\python.exe before issuing any package write endpoint.
        std::string guard_err;
        PythonRuntimeInfo live_py{};
        if (!verify_live_owned_experimental_interpreter(session, &dep_cancel_, live_py, guard_err)) {
            bool should_notify = false;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (dep_mutation_generation_ == task_mut_gen) {
                    dep_state_.mutation_in_progress = false;
                    dep_state_.mutation_kind = DependencyMutationKind::None;
                    dep_state_.modifying_packages.clear();
                    dep_state_.overall_progress = 0.0;
                    dep_state_.individual_progress = 0.0;
                    dep_state_.last_mutation_succeeded = false;
                    dep_state_.last_mutation_error_title = failure_title;
                    dep_state_.last_mutation_error = guard_err;
                    dep_state_.last_status_message = guard_err;
                    ++dep_state_.mutation_seq;
                    append_dependency_console_line(dep_state_.console_output, guard_err);
                    ++dep_state_.console_revision;
                    bump_dep_revision_locked();
                    dep_mutation_in_flight_.store(false, std::memory_order_release);
                    should_notify = true;
                }
            }
            if (should_notify) {
                notify();
            }
            return;
        }

        // 2. Subscribe to owned loopback /setup-sse to receive real-time `package-install-status`
        //    progress events from server_host.py while pip runs.
        SetupSseReader setup_sse(
            session.port, dep_setup_sse_cancel_, dep_cancel_,
            [this, sid = session.session_id, task_mut_gen](const SseEvent& ev) {
                handle_setup_sse_event(ev, sid, task_mut_gen);
            }
        );

        // 3. Dispatch real POST /packages/install or POST /packages/uninstall to owned loopback host.
        JsonValue payload = JsonValue::make_object();
        JsonValue arr = JsonValue::make_array();
        arr.as_array().reserve(pkg_ids.size());
        for (const auto& pid : pkg_ids) {
            arr.as_array().emplace_back(pid);
        }
        payload.set("packages", std::move(arr));
        const std::string body = payload.stringify_js();
        const std::string_view endpoint = (kind == DependencyMutationKind::Install)
            ? std::string_view("/packages/install")
            : std::string_view("/packages/uninstall");

        const HttpResponse resp = loopback_http_request(
            session.port, "POST", endpoint, body, 5000, 0, &dep_cancel_
        );

        // Stop /setup-sse reader cleanly now that the mutation HTTP call has returned.
        setup_sse.stop();

        const PackagesChangeReply reply = parse_packages_change_reply(
            resp.ok, resp.status_code, resp.body, resp.error
        );

        std::string mutation_error;
        bool succeeded = false;
        if (resp.cancelled || dep_cancel_.is_cancelled()) {
            mutation_error = "Operation cancelled.";
        } else if (reply.ok) {
            succeeded = true;
        } else {
            mutation_error = reply.message.empty() ? std::string("Package operation failed.") : reply.message;
        }

        if (!mutation_error.empty() && !dep_cancel_.is_cancelled()) {
            bool log_notify = false;
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                if (dep_mutation_generation_ == task_mut_gen) {
                    append_dependency_console_line(dep_state_.console_output, mutation_error);
                    ++dep_state_.console_revision;
                    dep_state_.last_status_message = mutation_error;
                    bump_dep_revision_locked();
                    log_notify = true;
                }
            }
            if (log_notify) {
                notify();
            }
        }

        // 4. Refresh /nodes, /python-info, /packages, /installed-dependencies, and /features after
        //    the worker restarts (matching stock DependencyContext.tsx:861-874 finally block).
        std::shared_ptr<SchemaCatalog> refreshed_catalog;
        std::string refreshed_nodes_reply;
        bool refreshed_py_ok = false;
        PythonRuntimeInfo refreshed_py{};
        std::string refreshed_py_err;
        std::shared_ptr<std::vector<PackageSettingsGroup>> refreshed_settings_pkgs;
        std::shared_ptr<std::vector<DependencyPackage>> refreshed_dep_pkgs;
        std::string refreshed_pkgs_err;
        std::shared_ptr<InstalledPyPiMap> refreshed_installed;
        std::string refreshed_installed_err;
        std::shared_ptr<FeatureStateMap> refreshed_features;
        std::string refreshed_features_err;

        if (!dep_cancel_.is_cancelled() && is_owned_process_alive()) {
            refreshed_catalog = fetch_live_nodes_catalog(session.port, dep_cancel_, refreshed_nodes_reply);
        }

        if (!dep_cancel_.is_cancelled() && is_owned_process_alive()) {
            const HttpResponse py_resp = loopback_http_request(
                session.port, "GET", "/python-info", "", 2000, 5000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (py_resp.ok && py_resp.status_code == 200) {
                    const JsonParseResult pyj = parse_json(py_resp.body);
                    if (pyj.ok && parse_python_info_response(pyj.value, refreshed_py)) {
                        refreshed_py_ok = true;
                    } else {
                        refreshed_py_err = "Backend returned unreadable /python-info JSON.";
                    }
                } else if (!py_resp.cancelled) {
                    refreshed_py_err = !py_resp.error.empty()
                        ? py_resp.error
                        : ("Backend /python-info returned HTTP " + std::to_string(py_resp.status_code) + ".");
                }
            }
        }

        if (!dep_cancel_.is_cancelled() && is_owned_process_alive()) {
            const HttpResponse pkg_resp = loopback_http_request(
                session.port, "GET", "/packages", "", 2000, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (pkg_resp.ok && pkg_resp.status_code == 200) {
                    const JsonParseResult pj = parse_json(pkg_resp.body);
                    if (pj.ok && pj.value.is_array()) {
                        refreshed_settings_pkgs = std::make_shared<std::vector<PackageSettingsGroup>>(
                            parse_packages_response(pj.value)
                        );
                        refreshed_dep_pkgs = std::make_shared<std::vector<DependencyPackage>>(
                            parse_dependency_packages_response(pj.value)
                        );
                    } else {
                        refreshed_pkgs_err = "Backend returned unreadable /packages JSON.";
                    }
                } else if (!pkg_resp.cancelled) {
                    refreshed_pkgs_err = !pkg_resp.error.empty()
                        ? pkg_resp.error
                        : ("Backend /packages returned HTTP " + std::to_string(pkg_resp.status_code) + ".");
                }
            }
        }

        if (!dep_cancel_.is_cancelled() && is_owned_process_alive()) {
            const HttpResponse inst_resp = loopback_http_request(
                session.port, "GET", "/installed-dependencies", "", 2000, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (inst_resp.ok && inst_resp.status_code == 200) {
                    const JsonParseResult ij = parse_json(inst_resp.body);
                    InstalledPyPiMap map;
                    if (ij.ok && parse_installed_dependencies_response(ij.value, map)) {
                        refreshed_installed = std::make_shared<InstalledPyPiMap>(std::move(map));
                    } else {
                        refreshed_installed_err = "Backend returned unreadable /installed-dependencies JSON.";
                    }
                } else if (!inst_resp.cancelled) {
                    refreshed_installed_err = !inst_resp.error.empty()
                        ? inst_resp.error
                        : ("Backend /installed-dependencies returned HTTP "
                           + std::to_string(inst_resp.status_code) + ".");
                }
            }
        }

        if (!dep_cancel_.is_cancelled() && is_owned_process_alive()) {
            const HttpResponse feat_resp = loopback_http_request(
                session.port, "GET", "/features", "", 2000, 15000, &dep_cancel_
            );
            if (!dep_cancel_.is_cancelled()) {
                if (feat_resp.ok && feat_resp.status_code == 200) {
                    const JsonParseResult fj = parse_json(feat_resp.body);
                    FeatureStateMap fmap;
                    if (fj.ok && parse_features_response(fj.value, fmap)) {
                        refreshed_features = std::make_shared<FeatureStateMap>(std::move(fmap));
                    } else {
                        refreshed_features_err = "Backend returned unreadable /features JSON.";
                    }
                } else if (!feat_resp.cancelled) {
                    refreshed_features_err = !feat_resp.error.empty()
                        ? feat_resp.error
                        : ("Backend /features returned HTTP " + std::to_string(feat_resp.status_code) + ".");
                }
            }
        }

        const OwnedSessionInfo current = owned_session_info();
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (dep_mutation_generation_ == task_mut_gen) {
                if (current.valid && current.session_id == session.session_id) {
                    if (refreshed_catalog) {
                        install_live_catalog_locked(std::move(refreshed_catalog), std::move(refreshed_nodes_reply));
                    }
                    if (refreshed_py_ok) {
                        dep_state_.python_info = std::move(refreshed_py);
                        dep_state_.python_error.clear();
                    } else if (!refreshed_py_err.empty()) {
                        dep_state_.python_error = std::move(refreshed_py_err);
                    }
                    if (refreshed_settings_pkgs) {
                        live_packages_ = std::move(refreshed_settings_pkgs);
                        packages_revision_.fetch_add(1, std::memory_order_release);
                    }
                    if (refreshed_dep_pkgs) {
                        dep_state_.packages = std::move(refreshed_dep_pkgs);
                        dep_state_.packages_loaded = true;
                        dep_state_.packages_error.clear();
                    } else if (!refreshed_pkgs_err.empty()) {
                        dep_state_.packages_error = std::move(refreshed_pkgs_err);
                    }
                    if (refreshed_installed) {
                        dep_state_.installed_pypi = std::move(refreshed_installed);
                        dep_state_.installed_loaded = true;
                        dep_state_.installed_error.clear();
                    } else if (!refreshed_installed_err.empty()) {
                        dep_state_.installed_error = std::move(refreshed_installed_err);
                    }
                    if (refreshed_features) {
                        dep_state_.feature_states = std::move(refreshed_features);
                        dep_state_.features_loaded = true;
                        dep_state_.features_error.clear();
                    } else if (!refreshed_features_err.empty()) {
                        dep_state_.features_error = std::move(refreshed_features_err);
                    }
                }

                dep_state_.mutation_in_progress = false;
                dep_state_.mutation_kind = DependencyMutationKind::None;
                dep_state_.modifying_packages.clear();
                dep_state_.overall_progress = 0.0;
                dep_state_.individual_progress = 0.0;
                dep_state_.last_mutation_succeeded = succeeded;
                if (succeeded) {
                    dep_state_.last_mutation_error.clear();
                    dep_state_.last_mutation_error_title.clear();
                } else {
                    dep_state_.last_mutation_error_title = failure_title;
                    dep_state_.last_mutation_error = mutation_error;
                }
                ++dep_state_.mutation_seq;
                bump_dep_revision_locked();
                dep_mutation_in_flight_.store(false, std::memory_order_release);
                should_notify = true;
            }
        }
        if (should_notify) {
            notify();
        }
    });
}

void BackendManager::install_live_catalog_locked(std::shared_ptr<SchemaCatalog> catalog, std::string nodes_reply) {
    const size_t ncount = catalog->node_count();
    live_catalog_ = std::move(catalog);
    live_nodes_reply_ = std::move(nodes_reply);
    catalog_revision_.fetch_add(1, std::memory_order_release);
    state_.registered_node_count = ncount;
    if (state_.lifecycle == BackendLifecycle::Ready && state_.exec_status == ExecutionStatus::Ready) {
        state_.status_text = "Backend: Ready (" + std::to_string(ncount) + " nodes)";
    }
    bump_state_revision_locked();
}

void BackendManager::bump_filter_revision_locked() noexcept {
    ++filter_state_.revision;
    filter_revision_.store(filter_state_.revision, std::memory_order_release);
}

void BackendManager::reset_filter_state_locked() noexcept {
    ++filter_job_generation_;
    FilterJobSnapshot next;
    next.revision = filter_state_.revision;
    next.seq = filter_state_.seq;
    next.cancel_seq = filter_state_.cancel_seq;
    filter_state_ = std::move(next);
    bump_filter_revision_locked();
}

FilterJobSnapshot BackendManager::filter_job_snapshot() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return filter_state_;
}

bool BackendManager::request_filter_job(uint64_t expected_session_id, FilterJob job) {
    const bool cancel = job.kind == FilterJobKind::Cancel;
    const OwnedSessionInfo session = owned_session_info();
    const bool alive = is_owned_process_alive();
    uint64_t generation = 0;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        std::string reject_reason;
        if (!check_owned_ready_session_locked(
                session,
                alive,
                expected_session_id,
                /*require_session_match=*/true,
                /*require_idle_execution=*/filter_job_restarts_worker(job.kind),
                /*reject_if_mutating=*/false,
                reject_reason
            )) {
            return false;
        }
        if (!cancel) {
            if (filter_in_flight_.load(std::memory_order_acquire)) {
                return false;
            }
            generation = ++filter_job_generation_;
            filter_in_flight_.store(true, std::memory_order_release);
            filter_state_.in_progress = true;
            filter_state_.kind = job.kind;
            filter_state_.progress = 0.0;
            filter_state_.status_message.clear();
            filter_state_.refresh_errors.clear();
            bump_filter_revision_locked();
        }
    }
    notify();

    bool enqueued = false;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!control_exit_) {
            ControlTask task;
            task.kind = cancel ? ControlTask::Kind::FilterCancel : ControlTask::Kind::FilterJob;
            task.dep_expected_session_id = expected_session_id;
            task.filter_job = std::move(job);
            task.filter_gen = generation;
            queue_.push_back(std::move(task));
            enqueued = true;
        }
    }
    if (enqueued) {
        queue_cv_.notify_one();
    } else if (!cancel) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (filter_job_generation_ == generation) {
                filter_state_.in_progress = false;
                filter_in_flight_.store(false, std::memory_order_release);
                bump_filter_revision_locked();
            }
        }
        notify();
    }
    return enqueued;
}

void BackendManager::finish_filter_job_locked(uint64_t generation, FilterJobReply reply) {
    if (filter_job_generation_ != generation) {
        return;
    }
    filter_state_.in_progress = false;
    filter_state_.progress = 0.0;
    filter_state_.last = std::make_shared<const FilterJobReply>(std::move(reply));
    ++filter_state_.seq;
    bump_filter_revision_locked();
    filter_in_flight_.store(false, std::memory_order_release);
}

void BackendManager::handle_filter_job(const ControlTask& task) {
    if (filter_thread_.joinable()) {
        filter_thread_.join();
    }
    const uint64_t generation = task.filter_gen;
    const FilterJob job = task.filter_job;
    const bool restarts = filter_job_restarts_worker(job.kind);
    const OwnedSessionInfo session = owned_session_info();
    const bool alive = is_owned_process_alive();
    std::string preflight_err;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        // Dropped by a newer Start/Shutdown, which reset the filter state.
        if (filter_job_generation_ != generation) {
            return;
        }
        if (!check_owned_ready_session_locked(
                session,
                alive,
                task.dep_expected_session_id,
                /*require_session_match=*/true,
                /*require_idle_execution=*/restarts,
                /*reject_if_mutating=*/false,
                preflight_err
            )) {
            finish_filter_job_locked(generation, filter_transport_failure(job.kind, preflight_err, false));
        }
    }
    if (!preflight_err.empty()) {
        notify();
        return;
    }

    if (restarts) {
        // The worker stops: its automatic preview sources end first, as for a package change.
        stop_automatic_sources();
    }
    filter_cancel_.reset();
    filter_setup_sse_cancel_.reset();

    filter_thread_ = std::thread([this, session, generation, job, restarts]() {
        FilterJobReply reply;
        {
            std::optional<SetupSseReader> setup_sse;
            if (filter_job_reports_progress(job.kind)) {
                setup_sse.emplace(session.port, filter_setup_sse_cancel_, filter_cancel_,
                    [this, generation](const SseEvent& ev) {
                        if (ev.event != "package-install-status") {
                            return;
                        }
                        const JsonParseResult parsed = parse_json(ev.data);
                        if (!parsed.ok || !parsed.value.is_object()) {
                            return;
                        }
                        {
                            std::lock_guard<std::mutex> lock(state_mutex_);
                            if (filter_job_generation_ != generation || !filter_state_.in_progress) {
                                return;
                            }
                            if (const JsonValue* p = parsed.value.find("progress");
                                p && p->is_number() && std::isfinite(p->as_number())) {
                                filter_state_.progress = std::clamp(p->as_number(), 0.0, 1.0);
                            }
                            if (const JsonValue* m = parsed.value.find("message"); m && m->is_string()) {
                                filter_state_.status_message = m->as_string();
                            }
                            bump_filter_revision_locked();
                        }
                        notify();
                    });
            }
            reply = send_filter_request(session.port, job, filter_cancel_);
        }

        // Commit, remove and the layout POST answer once the worker answers its health check, before
        // its nodes have loaded: /nodes first (it waits for them), then the layout, then the catalog.
        // A busy reply or a request that did not complete restarted nothing.
        const bool refresh = restarts
            && (reply.ok || (reply.error.code != FilterErrorCode::Busy && reply.error.code != FilterErrorCode::Transport));
        std::shared_ptr<SchemaCatalog> refreshed_catalog;
        std::string refreshed_nodes_reply;
        std::shared_ptr<const FilterLayout> refreshed_layout;
        std::shared_ptr<const FilterCatalog> refreshed_filters;
        std::vector<FilterError> refresh_errors;
        if (reply.ok && job.kind == FilterJobKind::Layout) {
            refreshed_layout = std::make_shared<const FilterLayout>(std::get<FilterLayout>(reply.value));
        } else if (reply.ok && job.kind == FilterJobKind::Catalog) {
            refreshed_filters = std::make_shared<const FilterCatalog>(std::get<FilterCatalog>(reply.value));
        }
        if (refresh && !filter_cancel_.is_cancelled() && is_owned_process_alive()) {
            refreshed_catalog = fetch_live_nodes_catalog(session.port, filter_cancel_, refreshed_nodes_reply);
            if (!refreshed_catalog) {
                FilterError error;
                error.code = FilterErrorCode::Transport;
                error.code_text = "transport";
                error.key = "/nodes";
                error.message = "The node list could not be loaded again.";
                refresh_errors.push_back(std::move(error));
            }
            FilterJobReply layout_reply = send_filter_request(session.port, make_filter_layout_job(), filter_cancel_);
            if (layout_reply.ok) {
                refreshed_layout = std::make_shared<const FilterLayout>(std::get<FilterLayout>(std::move(layout_reply.value)));
            } else {
                refresh_errors.push_back(std::move(layout_reply.error));
            }
            if (job.kind != FilterJobKind::SetLayout) {
                FilterJobReply catalog_reply = send_filter_request(session.port, make_filter_catalog_job(false), filter_cancel_);
                if (catalog_reply.ok) {
                    refreshed_filters = std::make_shared<const FilterCatalog>(
                        std::get<FilterCatalog>(std::move(catalog_reply.value)));
                } else {
                    refresh_errors.push_back(std::move(catalog_reply.error));
                }
            }
        }

        const OwnedSessionInfo current = owned_session_info();
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (filter_job_generation_ == generation) {
                if (current.valid && current.session_id == session.session_id) {
                    if (refreshed_catalog) {
                        install_live_catalog_locked(std::move(refreshed_catalog), std::move(refreshed_nodes_reply));
                    }
                    if (refreshed_layout) {
                        filter_state_.layout = std::move(refreshed_layout);
                    }
                    if (refreshed_filters) {
                        filter_state_.catalog = std::move(refreshed_filters);
                    }
                    filter_state_.refresh_errors = std::move(refresh_errors);
                }
                finish_filter_job_locked(generation, std::move(reply));
                should_notify = true;
            }
        }
        if (should_notify) {
            notify();
        }
    });
}

void BackendManager::handle_filter_cancel(const ControlTask& task) {
    if (filter_cancel_thread_.joinable()) {
        filter_cancel_thread_.join();
    }
    const OwnedSessionInfo session = owned_session_info();
    if (!session.valid || session.session_id != task.dep_expected_session_id) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            filter_state_.last_cancel = std::make_shared<const FilterJobReply>(filter_transport_failure(
                FilterJobKind::Cancel, "Backend session changed; the cancel was not sent.", false));
            ++filter_state_.cancel_seq;
            bump_filter_revision_locked();
        }
        notify();
        return;
    }
    filter_cancel_request_.reset();
    // Its own thread: the stage or update it cancels holds filter_thread_ until it has ended.
    filter_cancel_thread_ = std::thread([this, session]() {
        FilterJobReply reply = send_filter_request(session.port, make_filter_cancel_job(), filter_cancel_request_);
        const OwnedSessionInfo current = owned_session_info();
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (!current.valid || current.session_id != session.session_id) {
                return;
            }
            filter_state_.last_cancel = std::make_shared<const FilterJobReply>(std::move(reply));
            ++filter_state_.cancel_seq;
            bump_filter_revision_locked();
        }
        notify();
    });
}

void BackendManager::handle_setup_sse_event(
    const SseEvent& ev,
    uint64_t session_id,
    uint64_t mutation_gen
) {
    if (ev.event != "package-install-status") {
        return;
    }
    const JsonParseResult parsed = parse_json(ev.data);
    if (!parsed.ok || !parsed.value.is_object()) {
        return;
    }
    const JsonValue& d = parsed.value;
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (dep_state_.session_id != session_id
            || dep_mutation_generation_ != mutation_gen
            || !dep_state_.mutation_in_progress) {
            return;
        }
        if (const JsonValue* p = d.find("progress"); p && p->is_number() && std::isfinite(p->as_number())) {
            dep_state_.overall_progress = std::clamp(p->as_number(), 0.0, 1.0);
            changed = true;
        }
        double status_prog = 0.0;
        bool has_status_prog = false;
        if (const JsonValue* sp = d.find("statusProgress"); sp && sp->is_number() && std::isfinite(sp->as_number())) {
            status_prog = std::clamp(sp->as_number(), 0.0, 1.0);
            has_status_prog = (status_prog > 0.0);
        }
        dep_state_.individual_progress = status_prog;
        changed = true;

        if (const JsonValue* mv = d.find("message"); mv && mv->is_string() && !mv->as_string().empty()) {
            std::string line = mv->as_string();
            while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r' || line.back() == '\n')) {
                line.pop_back();
            }
            if (has_status_prog) {
                const int pct = static_cast<int>(std::floor(status_prog * 100.0));
                line += " (" + std::to_string(pct) + "%)";
            }
            dep_state_.last_status_message = line;
            append_dependency_console_line(dep_state_.console_output, line);
            ++dep_state_.console_revision;
            changed = true;
        }

        if (changed) {
            bump_dep_revision_locked();
        }
    }
    if (changed) {
        notify();
    }
}

bool BackendManager::handle_startup_setup_sse_event(const SseEvent& ev, uint64_t attempt_id) {
    if (ev.event == "backend-ready") {
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_.startup.attempt_id == attempt_id
                && state_.startup.stage != BackendStartupStage::Ready
                && state_.startup.stage != BackendStartupStage::Failed) {
                state_.startup.overall_progress = std::max(state_.startup.overall_progress, 0.95);
                state_.startup.status_progress.reset();
                bump_state_revision_locked();
                changed = true;
            }
        }
        if (changed) notify();
        return false;
    }
    if (ev.event == "backend-nodes-loaded") return true;

    const JsonParseResult parsed = parse_json(ev.data);
    if (!parsed.ok || !parsed.value.is_object()) {
        return false;
    }
    const JsonValue& d = parsed.value;

    if (ev.event == "backend-nodes-registered") {
        const auto* ids = d.find("schemaIds");
        if (!ids || !ids->is_array()) return false;
        auto registered = std::make_shared<std::unordered_set<std::string>>();
        registered->reserve(ids->as_array().size());
        for (const auto& id : ids->as_array()) {
            if (!id.is_string()) return false;
            registered->insert(id.as_string());
        }
        {
            std::lock_guard lock(state_mutex_);
            if (state_.startup.attempt_id != attempt_id || state_.lifecycle != BackendLifecycle::LoadingNodes) return false;
            state_.startup.registered_schemata = std::move(registered);
            bump_state_revision_locked();
        }
        notify();
        return false;
    }

    if (ev.event == "backend-status") {
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_.startup.attempt_id != attempt_id
                || state_.startup.stage == BackendStartupStage::Ready
                || state_.startup.stage == BackendStartupStage::Failed) {
                return false;
            }
            if (const JsonValue* p = d.find("progress"); p && p->is_number() && std::isfinite(p->as_number())) {
                const double frac = std::clamp(p->as_number(), 0.0, 1.0);
                // Matches stock main-window.ts: overallProgress = 0.25 + progress * 0.70
                state_.startup.overall_progress = std::clamp(0.25 + frac * 0.70, 0.0, 1.0);
                changed = true;
            }
            if (const JsonValue* sp = d.find("statusProgress")) {
                if (sp->is_number() && std::isfinite(sp->as_number())) {
                    state_.startup.status_progress = std::clamp(sp->as_number(), 0.0, 1.0);
                    changed = true;
                } else if (sp->is_null() && state_.startup.status_progress.has_value()) {
                    state_.startup.status_progress.reset();
                    changed = true;
                }
            }
            if (const JsonValue* mv = d.find("message"); mv && mv->is_string() && !mv->as_string().empty()) {
                state_.startup.stage = BackendStartupStage::LiveBackendStatus;
                state_.startup.status_i18n_key.clear();
                state_.startup.status_fallback = mv->as_string();
                state_.startup.is_live_backend_message = true;
                changed = true;
            }
            if (changed) {
                bump_state_revision_locked();
            }
        }
        if (changed) notify();
        return false;
    }

    if (ev.event == "startup-install-failed") {
        bool changed = false;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (state_.startup.attempt_id != attempt_id) {
                return false;
            }
            state_.startup.install_failed_packages.clear();
            state_.startup.install_failed_error.clear();
            if (const JsonValue* pkgs = d.find("packages"); pkgs && pkgs->is_array()) {
                for (const auto& item : pkgs->as_array()) {
                    if (item.is_string() && !item.as_string().empty()) {
                        state_.startup.install_failed_packages.push_back(item.as_string());
                    }
                }
            }
            if (const JsonValue* err = d.find("error"); err && err->is_string()) {
                state_.startup.install_failed_error = err->as_string();
            }
            bump_state_revision_locked();
            changed = true;
        }
        if (changed) notify();
        return false;
    }

    return false;
}

void BackendManager::handle_shutdown_internal() {
    stop_automatic_sources();
    start_cancel_.cancel();
    startup_setup_sse_cancel_.cancel();
    run_cancel_.cancel();
    dep_cancel_.cancel();
    dep_setup_sse_cancel_.cancel();
    filter_cancel_.cancel();
    filter_setup_sse_cancel_.cancel();
    filter_cancel_request_.cancel();
    stop_sse_thread();
    purge_queued_tasks_for_reset();
    {
        std::lock_guard<std::mutex> llock(listener_mutex_);
        broadcast_listener_.reset();
    }

    const uint16_t port = owned_active_port();
    bool running = false;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        ++run_generation_;
        ++dep_mutation_generation_;
        if (live_catalog_) {
            live_catalog_.reset();
            live_nodes_reply_.clear();
            catalog_revision_.fetch_add(1, std::memory_order_release);
        }
        if (live_packages_) {
            live_packages_.reset();
            packages_revision_.fetch_add(1, std::memory_order_release);
        }
        reset_dep_state_locked();
        reset_filter_state_locked();
        state_.registered_node_count = 0;
        active_run_ = ActiveRunBinding{};
        ended_run_tokens_.clear();
        sealed_preview_session_.reset();
        running = (state_.exec_status != ExecutionStatus::Ready);
    }
    if (shutdown_now_.load(std::memory_order_acquire)) {
        // Ending the job tree first also ends any request the run or dependency thread still waits on.
        terminate_owned_process(false);
    } else if (port != 0 && running) {
        loopback_http_request(port, "POST", "/kill", "", 1500, 2500);
    }
    join_run_thread();
    run_in_flight_.store(false, std::memory_order_release);
    join_dep_thread();
    dep_mutation_in_flight_.store(false, std::memory_order_release);
    join_filter_threads();
    filter_in_flight_.store(false, std::memory_order_release);
    terminate_owned_process(true);
}

void BackendManager::handle_clear_node_cache(const ControlTask& task) {
    {
        std::lock_guard lock(state_mutex_);
        const auto pending = pending_source_clears_.find(task.node_id);
        if (pending == pending_source_clears_.end() || pending->second != task.cache_clear_ticket) return;
    }
    if (!dep_mutation_in_flight_.load(std::memory_order_acquire)
        && task.run_port == owned_active_port() && is_owned_process_alive()) {
        JsonValue body = JsonValue::make_object();
        body.set("id", task.node_id);
        loopback_http_request(task.run_port, "POST", "/clear-cache/individual", body.stringify_js(),
            1500, 3000, &start_cancel_, 65536u);
    }
    {
        std::lock_guard lock(state_mutex_);
        const auto pending = pending_source_clears_.find(task.node_id);
        if (pending != pending_source_clears_.end() && pending->second == task.cache_clear_ticket)
            pending_source_clears_.erase(pending);
    }
    notify();
}

#ifdef _WIN32
void* open_backend_log(const std::filesystem::path& logs_dir, bool inheritable, std::filesystem::path& path) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = inheritable ? TRUE : FALSE;
    path.clear();
    DWORD error = ERROR_SUCCESS;
    for (int number = 1; number <= 9; ++number) {
        const std::filesystem::path candidate = logs_dir
            / (number == 1 ? std::wstring(L"backend-child.log") : L"backend-child-" + std::to_wstring(number) + L".log");
        // not shared for writing: a log a running backend writes cannot be opened, so it is left to that backend;
        // opened for appending only, so every write lands at the end and earlier sessions stay
        const auto open = [&] {
            return ::CreateFileW(candidate.c_str(), FILE_APPEND_DATA | SYNCHRONIZE, FILE_SHARE_READ | FILE_SHARE_DELETE,
                &sa, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        };
        HANDLE handle = open();
        LARGE_INTEGER size{};
        if (handle != INVALID_HANDLE_VALUE && ::GetFileSizeEx(handle, &size)
            && static_cast<std::uintmax_t>(size.QuadPart) > kBackendLogMaxBytes) {
            // Held here, so no backend writes it: it moves to <name>.1 and a new log begins under the name.
            std::filesystem::path older = candidate;
            older += L".1";
            if (::MoveFileExW(candidate.c_str(), older.c_str(), MOVEFILE_REPLACE_EXISTING)) {
                ::CloseHandle(handle);
                handle = open();
            } else {
                write_app_log("Cannot move the backend log " + path_to_utf8(candidate) + " aside (error "
                              + std::to_string(::GetLastError()) + "): it grows past its cap.");
            }
        }
        if (handle != INVALID_HANDLE_VALUE) {
            path = candidate;
            return handle;
        }
        error = ::GetLastError();
        if (error != ERROR_SHARING_VIOLATION) break;
    }
    write_app_log("Cannot open a backend log in " + path_to_utf8(logs_dir) + " (error "
                  + std::to_string(error) + "): the backend's output is not kept.");
    return INVALID_HANDLE_VALUE;
}
#endif

bool BackendManager::spawn_owned_process(
    const BackendResourcePaths& paths,
    const BackendLaunchOptions& launch_opts,
    uint16_t port,
    uint64_t& out_session_id,
    std::string& error
) {
#ifdef _WIN32
    std::error_code ec;
    std::filesystem::create_directories(paths.runtime_dir, ec);
    const std::filesystem::path logs_dir = resolve_isolated_logs_dir(launch_opts.exe_dir, launch_opts.explicit_storage_dir);
    std::filesystem::create_directories(logs_dir, ec);

    HANDLE job = ::CreateJobObjectW(nullptr, nullptr);
    if (!job) {
        error = "CreateJobObjectW failed (" + std::to_string(::GetLastError()) + ").";
        return false;
    }
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
    // vsview explicitly requests breakaway so the preview remains open after the editor exits.
    jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
    if (!::SetInformationJobObject(job, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli))) {
        const DWORD gle = ::GetLastError();
        ::CloseHandle(job);
        error = "SetInformationJobObject failed (" + std::to_string(gle) + ").";
        return false;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;

    std::filesystem::path log_path;
    HANDLE log_handle = open_backend_log(logs_dir, true, log_path);
    // The log keeps earlier sessions: this session's lines begin at its present end.
    LARGE_INTEGER log_start{};
    if (log_handle != INVALID_HANDLE_VALUE && !::GetFileSizeEx(log_handle, &log_start)) {
        write_app_log("Cannot read the size of the backend log " + path_to_utf8(log_path) + " (error "
                      + std::to_string(::GetLastError()) + "): its earlier sessions show in startup messages.");
        log_start.QuadPart = 0;
    }
    if (log_handle == INVALID_HANDLE_VALUE) {
        log_handle = ::CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    }

    std::wstring cmdline = quote_win32_arg(paths.python_exe.native())
        + L" "
        + quote_win32_arg(paths.run_py.native())
        + L" " + std::to_wstring(port)
        + L" --storage-dir " + quote_win32_arg(paths.runtime_dir.native());

    std::wstring env_block = build_backend_env();

    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof(si);
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = nullptr;
    si.StartupInfo.hStdOutput = log_handle;
    si.StartupInfo.hStdError = log_handle;
    // only the log is inherited: a pipe another thread is handing its own child (the update's probe, the
    // Python check) would otherwise stay open in the backend, and that child's output would never end
    const bool inherit_log = log_handle != INVALID_HANDLE_VALUE;
    SIZE_T attributes_size = 0;
    ::InitializeProcThreadAttributeList(nullptr, 1, 0, &attributes_size);
    std::vector<unsigned char> attributes(attributes_size);
    si.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    if (!::InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &attributes_size)
        || (inherit_log && !::UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                                        &log_handle, sizeof(log_handle), nullptr, nullptr))) {
        const DWORD gle = ::GetLastError();
        if (inherit_log) ::CloseHandle(log_handle);
        ::CloseHandle(job);
        error = "Failed to list the handles the backend inherits (Windows error " + std::to_string(gle) + ").";
        return false;
    }

    PROCESS_INFORMATION pi{};
    const std::wstring workdir = paths.runtime_dir.native();
    const BOOL ok = ::CreateProcessW(
        paths.python_exe.c_str(),
        cmdline.data(),
        nullptr,
        nullptr,
        inherit_log ? TRUE : FALSE,
        CREATE_SUSPENDED | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | CREATE_UNICODE_ENVIRONMENT
            | EXTENDED_STARTUPINFO_PRESENT,
        env_block.data(),
        workdir.c_str(),
        &si.StartupInfo,
        &pi
    );
    const DWORD spawn_error = ::GetLastError();
    ::DeleteProcThreadAttributeList(si.lpAttributeList);

    if (inherit_log) {
        ::CloseHandle(log_handle);
    }

    if (!ok) {
        ::CloseHandle(job);
        error = "Failed to spawn backend Python process (Windows error " + std::to_string(spawn_error) + ").";
        return false;
    }

    if (!::AssignProcessToJobObject(job, pi.hProcess)) {
        const DWORD gle = ::GetLastError();
        ::TerminateProcess(pi.hProcess, 1);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        ::CloseHandle(job);
        error = "Failed assigning backend to Job Object (Windows error " + std::to_string(gle) + ").";
        return false;
    }

    ::ResumeThread(pi.hThread);
    ::CloseHandle(pi.hThread);

    {
        std::lock_guard<std::mutex> lock(proc_mutex_);
        job_handle_ = reinterpret_cast<uintptr_t>(job);
        proc_handle_ = reinterpret_cast<uintptr_t>(pi.hProcess);
        log_file_path_ = log_path;
        log_file_start_ = static_cast<std::uintmax_t>(log_start.QuadPart);
        owned_exe_dir_ = launch_opts.exe_dir;
        owned_python_exe_ = paths.python_exe;
        owned_session_id_ = ++next_session_id_;
        out_session_id = owned_session_id_;
        active_port_ = port;
        owns_process_ = true;
    }
    return true;
#else
    (void)paths;
    (void)launch_opts;
    (void)port;
    out_session_id = 0;
    error = "Owned backend launch is implemented for Windows first.";
    return false;
#endif
}

void BackendManager::terminate_owned_process(bool ask_shutdown_first) {
    uint16_t port = 0;
    uintptr_t job_raw = 0;
    uintptr_t proc_raw = 0;
    bool owned = false;
    {
        std::lock_guard<std::mutex> lock(proc_mutex_);
        port = active_port_;
        job_raw = job_handle_;
        proc_raw = proc_handle_;
        owned = owns_process_;
        job_handle_ = 0;
        proc_handle_ = 0;
        owned_exe_dir_.clear();
        owned_python_exe_.clear();
        owned_session_id_ = 0;
        active_port_ = 0;
        owns_process_ = false;
    }

    if (!owned) return;

#ifdef _WIN32
    HANDLE proc = reinterpret_cast<HANDLE>(proc_raw);
    HANDLE job = reinterpret_cast<HANDLE>(job_raw);
    if (proc) {
        // A dead host no longer owns its listening port.
        if (ask_shutdown_first && port != 0 && ::WaitForSingleObject(proc, 0) == WAIT_TIMEOUT) {
            loopback_http_request(port, "POST", "/shutdown", "", 1000, 4000);
            ::WaitForSingleObject(proc, 3000);
        }
        ::CloseHandle(proc);
    }
    if (job) {
        // Kill entire host + worker process tree deterministically.
        ::TerminateJobObject(job, 0);
        ::CloseHandle(job);
    }
#else
    (void)ask_shutdown_first;
#endif
}

std::vector<uint32_t> BackendManager::owned_process_ids() const {
    std::vector<uint32_t> ids;
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(proc_mutex_);
    if (!owns_process_ || !job_handle_) return ids;
    // the list's header plus room for the ids; a job that grew meanwhile asks for more
    std::vector<ULONG_PTR> buffer(64u);
    for (;;) {
        auto* list = reinterpret_cast<JOBOBJECT_BASIC_PROCESS_ID_LIST*>(buffer.data());
        const DWORD bytes = static_cast<DWORD>(buffer.size() * sizeof(ULONG_PTR));
        if (::QueryInformationJobObject(reinterpret_cast<HANDLE>(job_handle_), JobObjectBasicProcessIdList, list,
                                        bytes, nullptr)) {
            ids.reserve(list->NumberOfProcessIdsInList);
            for (DWORD i = 0; i < list->NumberOfProcessIdsInList; ++i) {
                ids.push_back(static_cast<uint32_t>(list->ProcessIdList[i]));
            }
            return ids;
        }
        const DWORD gle = ::GetLastError();
        if (gle != ERROR_MORE_DATA) {
            throw std::runtime_error("The backend's processes cannot be listed (Windows error " + std::to_string(gle) + ").");
        }
        buffer.resize(buffer.size() * 2u);
    }
#else
    return ids;
#endif
}

bool BackendManager::is_owned_process_alive() const {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(proc_mutex_);
    if (!owns_process_ || !proc_handle_) return false;
    DWORD code = 0;
    if (!::GetExitCodeProcess(reinterpret_cast<HANDLE>(proc_handle_), &code)) return false;
    return code == STILL_ACTIVE;
#else
    return false;
#endif
}

std::optional<int> BackendManager::owned_process_exit_code(uint64_t session_id) const {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(proc_mutex_);
    if (!owns_process_ || !proc_handle_ || (session_id != 0u && owned_session_id_ != session_id)) {
        return std::nullopt;
    }
    const HANDLE process = reinterpret_cast<HANDLE>(proc_handle_);
    if (::WaitForSingleObject(process, 0) != WAIT_OBJECT_0) return std::nullopt;
    DWORD code = 0;
    if (!::GetExitCodeProcess(process, &code)) return std::nullopt;
    return static_cast<int>(code);
#else
    (void)session_id;
    return std::nullopt;
#endif
}

bool BackendManager::report_owned_process_exit(uint16_t port, uint64_t session_id) {
    if (session_id == 0u) return false;
    const auto exit_code = owned_process_exit_code(session_id);
    if (!exit_code) return false;
    {
        std::lock_guard lock(state_mutex_);
        if (dep_state_.session_id != session_id || sse_stop_.load(std::memory_order_acquire)
            || start_cancel_.is_cancelled()) return false;
        if (state_.lifecycle == BackendLifecycle::Error) return true;
        if (state_.lifecycle != BackendLifecycle::Ready || !state_.owned_backend || state_.port != port) return false;

        state_.lifecycle = BackendLifecycle::Error;
        state_.owned_backend = false;
        state_.port = 0;
        state_.preview_stream_connected = false;
        state_.status_text = "Backend: Error (Process exited)";
        state_.last_error = "The backend process exited (code " + std::to_string(*exit_code)
            + "). Run again to restart it.";
        write_app_log("The backend process exited unexpectedly (code " + std::to_string(*exit_code) + ").");
        sealed_preview_session_.reset();
        // Preserve the active run binding while its request or source wait unwinds.
        source_cv_.notify_all();
        bump_state_revision_locked();
        bump_dep_revision_locked();
    }
    notify();
    return true;
}

std::string BackendManager::read_backend_log_tail() const {
    std::filesystem::path log_path;
    std::uintmax_t log_start = 0;
    {
        std::lock_guard<std::mutex> lock(proc_mutex_);
        log_path = log_file_path_;
        log_start = log_file_start_;
    }
    if (log_path.empty()) return {};
    std::ifstream in(log_path, std::ios::binary);
    if (!in) return {};
    in.seekg(static_cast<std::streamoff>(log_start));
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) {
            lines.push_back(line);
            if (lines.size() > 6) lines.erase(lines.begin());
        }
    }
    std::string joined;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i > 0) joined += " | ";
        joined += lines[i];
    }
    return joined;
}

std::string BackendManager::read_backend_log_tail_lines(size_t max_lines) const {
    if (max_lines == 0u) return {};
    std::filesystem::path log_path;
    std::uintmax_t log_start = 0;
    {
        std::lock_guard<std::mutex> lock(proc_mutex_);
        log_path = log_file_path_;
        log_start = log_file_start_;
    }
    if (log_path.empty()) return {};
    std::ifstream in(log_path, std::ios::binary);
    if (!in) return {};
    in.seekg(static_cast<std::streamoff>(log_start));
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const bool has_non_ws = line.find_first_not_of(" \t") != std::string::npos;
        if (has_non_ws) {
            lines.push_back(line);
            if (lines.size() > max_lines) lines.erase(lines.begin());
        }
    }
    std::string joined;
    for (size_t i = 0; i < lines.size(); ++i) {
        if (i > 0u) joined.push_back('\n');
        joined += lines[i];
    }
    return joined;
}

void BackendManager::start_sse_thread(uint16_t port, uint64_t session_id) {
    stop_sse_thread();
    {
        std::lock_guard<std::mutex> slock(sse_ready_mutex_);
        sse_subscribed_ = false;
    }
    sse_stop_.store(false, std::memory_order_release);
    sse_cancel_.reset();
    sse_thread_ = std::thread([this, port, session_id]() { sse_loop(port, session_id); });
}

void BackendManager::stop_sse_thread() {
    sse_stop_.store(true, std::memory_order_release);
    sse_cancel_.cancel();
    {
        std::lock_guard<std::mutex> slock(sse_ready_mutex_);
    }
    sse_ready_cv_.notify_all();
    if (sse_thread_.joinable()) {
        sse_thread_.join();
    }
}

void BackendManager::set_preview_stream_connected(uint16_t port, bool connected) {
    bool changed = false;
    {
        std::scoped_lock lock(state_mutex_, sse_ready_mutex_);
        sse_subscribed_ = connected;
        if (state_.port == port && state_.preview_stream_connected != connected) {
            state_.preview_stream_connected = connected;
            bump_state_revision_locked();
            changed = true;
        }
    }
    sse_ready_cv_.notify_all();
    if (changed) notify();
}

void BackendManager::sse_loop(uint16_t port, uint64_t session_id) {
    SseParser parser;
    while (!sse_stop_.load(std::memory_order_acquire)) {
        uint64_t attempt_retry_gen = 0;
        {
            std::lock_guard<std::mutex> slock(sse_ready_mutex_);
            attempt_retry_gen = sse_retry_gen_;
        }
        parser.reset();
        std::string err;
        loopback_http_stream_sse(
            port,
            "/sse",
            3000,
            sse_cancel_,
            [&, port](std::string_view chunk) {
                parser.feed(chunk, [this, port](const SseEvent& ev) { handle_sse_event(ev, port); });
            },
            err,
            [this, port]() { set_preview_stream_connected(port, true); }
        );
        set_preview_stream_connected(port, false);
        if (report_owned_process_exit(port, session_id)) break;
        std::unique_lock<std::mutex> slock(sse_ready_mutex_);
        if (sse_stop_.load(std::memory_order_acquire)) {
            break;
        }
        if (sse_retry_gen_ != attempt_retry_gen) {
            continue;
        }
        sse_ready_cv_.wait_for(slock, std::chrono::milliseconds(500), [this, attempt_retry_gen]() {
            return sse_stop_.load(std::memory_order_acquire)
                || sse_retry_gen_ != attempt_retry_gen;
        });
    }
}

std::optional<double> BackendManager::read_execution_time(const JsonValue& data) {
    const auto* value = data.find("executionTime");
    if (!value || !value->is_number()) return std::nullopt;
    const double seconds = value->as_number();
    return std::isfinite(seconds) && seconds >= 0.0 ? std::optional{seconds} : std::nullopt;
}

void BackendManager::handle_sse_event(const SseEvent& ev, uint16_t port) {
    const JsonParseResult parsed = parse_json(ev.data);
    if (!parsed.ok || !parsed.value.is_object()) {
        return;
    }
    const JsonValue& d = parsed.value;
    if (dispatch_automatic_source_event(ev.event, d, port)) return;
    bool changed = false;
    bool deliver_broadcast = false;
    bool frame_preview = false;
    bool sized_preview = false;
    BackendPreviewMode bound_preview_mode = BackendPreviewMode::Ordinary;
    bool interim_seek = false;
    bool terminal_seek = false;
    uint64_t bound_doc_rev = 0;
    uint64_t bound_run_rev = 0;
    uint64_t input_signature = 0;
    std::string bound_token;
    std::shared_ptr<const AutomaticSourceTickets> adopted;

    {
        std::lock_guard<std::mutex> lock(state_mutex_);

        // Genuine token correlation: bind events to the owning (document_revision, run_revision)
        // established when POST /run was issued, rather than tagging late bytes with whatever
        // graph/run happens to be current. Only latch capability once the backend actually echoes
        // our active /run token so unrelated/foreign tokens never cause untokenized runs to drop.
        const JsonValue* tok_v = d.find("token");
        const bool has_token = (tok_v != nullptr && tok_v->is_string() && !tok_v->as_string().empty());
        const bool is_broadcast_or_finish = (ev.event == "node-broadcast" || ev.event == "node-finish");
        const bool token_matches = has_token && active_run_.valid && tok_v->as_string() == active_run_.token;
        const bool token_of_ended_run = has_token && std::ranges::find(ended_run_tokens_, tok_v->as_string())
            != ended_run_tokens_.end();
        if (!takes_run_event(ev.event, active_run_.valid, has_token, token_matches, token_of_ended_run,
                is_broadcast_or_finish ? backend_supports_broadcast_tokens_ : backend_supports_lifecycle_tokens_)) {
            return;
        }
        if (token_matches) {
            if (is_broadcast_or_finish) {
                backend_supports_broadcast_tokens_ = true;
            } else {
                backend_supports_lifecycle_tokens_ = true;
            }
        }

        bound_doc_rev = active_run_.document_revision;
        bound_run_rev = active_run_.run_revision;
        bound_token = active_run_.token;
        bound_preview_mode = active_run_.preview_mode;
        frame_preview = state_.frame_preview;

        if (has_token && active_run_.adopted_sources
            && (ev.event == "node-start" || is_broadcast_or_finish)) {
            if (const auto* node = d.find("nodeId"); node && node->is_string()) {
                changed = revoke_adopted_source_locked(node->as_string());
            }
        }

        if (ev.event == "chain-start") {
            if (state_.exec_status == ExecutionStatus::Ready) return;
            if (const JsonValue* nodes_v = d.find("nodes"); nodes_v && nodes_v->is_array()) {
                std::unordered_map<std::string, NodeProgressInfo> next_map;
                size_t kept_rows = 0;
                for (const auto& item : nodes_v->as_array()) {
                    if (!item.is_string()) continue;
                    const std::string& nid = item.as_string();
                    const auto [entry, inserted] = next_map.try_emplace(nid);
                    if (!inserted) continue;
                    auto& info = entry->second;
                    if (const auto prev = state_.node_progress.find(nid); prev != state_.node_progress.end()) {
                        info.weight = prev->second.weight;
                        if (prev->second.has_progress) {
                            info = prev->second;
                            info.chain_progress = 0.0;
                            info.execution_time.reset();
                            ++kept_rows;
                        }
                    }
                    info.status = NodeExecStatus::YetToRun;
                }
                if (kept_rows != node_progress_rows_) {
                    node_progress_rows_ = kept_rows;
                    ++state_.node_progress_membership_revision;
                }
                state_.node_progress = std::move(next_map);
                state_.total_run_nodes = static_cast<int>(state_.node_progress.size());
                state_.finished_nodes = 0;
                state_.total_progress = 0.0;
                changed = true;
            }
        } else if (ev.event == "node-start") {
            if (const JsonValue* nid = d.find("nodeId");
                state_.exec_status != ExecutionStatus::Ready && nid && nid->is_string()) {
                auto& info = state_.node_progress[nid->as_string()];
                info.status = NodeExecStatus::Running;
                changed = true;
            }
        } else if (ev.event == "node-progress") {
            if (state_.exec_status == ExecutionStatus::Ready) return;
            const JsonValue* nid = d.find("nodeId");
            const JsonValue* fraction = d.find("progress");
            const JsonValue* eta = d.find("eta");
            const int64_t index = progress_counter(d.find("index"));
            const int64_t total = progress_counter(d.find("total"));
            if (nid && nid->is_string() && fraction && fraction->is_number() && std::isfinite(fraction->as_number())
                && index >= 0 && total >= 0 && eta && eta->is_number() && std::isfinite(eta->as_number())) {
                auto& info = state_.node_progress[nid->as_string()];
                info.status = NodeExecStatus::Running;
                info.progress = std::clamp(fraction->as_number(), 0.0, 1.0);
                info.index = index;
                info.total = total;
                info.eta = eta->as_number();
                info.reported_at = std::chrono::steady_clock::now();
                if (!frame_preview && !info.has_progress) {
                    info.has_progress = true;
                    ++node_progress_rows_;
                    ++state_.node_progress_membership_revision;
                }
                // Match src/renderer/helpers/chainProgress.ts: own progress (total == 0) stays out of chain bar.
                if (info.total > 0) {
                    info.chain_progress = info.progress;
                    state_.total_progress = state_.compute_weighted_progress();
                    if (state_.exec_status == ExecutionStatus::Running) {
                        char pct_buf[96]{};
                        std::snprintf(
                            pct_buf,
                            sizeof(pct_buf),
                            "Running: %.0f%% (%lld/%lld)",
                            state_.total_progress * 100.0,
                            static_cast<long long>(info.index),
                            static_cast<long long>(info.total)
                        );
                        state_.status_text = pct_buf;
                    }
                }
                changed = true;
            }
        } else if (ev.event == "node-finish") {
            if (const JsonValue* nid = d.find("nodeId"); nid && nid->is_string()) {
                auto& info = state_.node_progress[nid->as_string()];
                const bool was_finished = (info.status == NodeExecStatus::Finished);
                info.status = NodeExecStatus::Finished;
                if (info.has_progress && info.total == 0) info.progress = 1.0;
                info.chain_progress = 1.0;
                if (const auto seconds = read_execution_time(d)) {
                    info.execution_time = *seconds;
                    ++state_.node_timing_revision;
                }
                if (!was_finished) {
                    ++state_.finished_nodes;
                }
                state_.total_progress = state_.compute_weighted_progress();
                if (state_.exec_status == ExecutionStatus::Running) {
                    char pct_buf[96]{};
                    std::snprintf(
                        pct_buf,
                        sizeof(pct_buf),
                        "Running: %.0f%% (%d/%d nodes)",
                        state_.total_progress * 100.0,
                        state_.finished_nodes,
                        std::max(state_.total_run_nodes, state_.finished_nodes)
                    );
                    state_.status_text = pct_buf;
                }
                changed = true;
            }
        } else if (ev.event == "node-broadcast") {
            ++state_.broadcast_count;
            adopted = active_run_.adopted_sources;
            const bool marked_sized = is_sized_preview_broadcast(d);
            sized_preview = marked_sized;
            interim_seek = bound_preview_mode == BackendPreviewMode::InterimSeek;
            terminal_seek = bound_preview_mode == BackendPreviewMode::TerminalSeek;
            if (const auto* node = d.find("nodeId"); node && node->is_string()) {
                const auto signature = active_run_.preview_input_signatures.find(node->as_string());
                if (signature != active_run_.preview_input_signatures.end()) input_signature = signature->second;
                const auto type_generation = active_run_.runtime_type_generations.find(node->as_string());
                if (has_token && type_generation != active_run_.runtime_type_generations.end()) {
                    queue_runtime_output_types_locked(type_generation->first, d, bound_doc_rev, bound_run_rev,
                        0, type_generation->second, interim_seek);
                }
                if (!interim_seek) {
                    const auto outputs = active_run_.seek_outputs.find(node->as_string());
                    if (outputs != active_run_.seek_outputs.end()) {
                        if (seek_update_document_revision_ != bound_doc_rev) {
                            seek_update_document_revision_ = bound_doc_rev;
                            seek_updates_.clear();
                        }
                        auto video = read_seek_video(d, outputs->second.count, outputs->second.fps,
                            seek_frame_times_[outputs->first]);
                        if (video) video->source_file = outputs->second.source_file;
                        seek_updates_[outputs->first] = {std::move(video), outputs->second.source_file, bound_run_rev, 0};
                    }
                }
            }
            deliver_broadcast = true;
            changed = true;
        } else if (ev.event == "execution-error") {
            // The POST reply owns the one user-visible failure. Keep a correlated
            // event only as a fallback if the reply cannot be read.
            if (state_.exec_status != ExecutionStatus::Killing && !active_run_.reply_settled
                && !active_run_.event_failure) {
                auto message = error_field(d, "exception");
                if (message.empty()) message = error_field(d, "message");
                active_run_.event_failure = read_run_failure(bound_doc_rev, bound_run_rev, state_.frame_preview,
                    message.empty() ? "An unexpected error occurred." : std::string(message), &d);
            }
        } else if (ev.event == "execution-warning") {
            if (const JsonValue* msg = d.find("message"); msg && msg->is_string()) {
                warnings_.push_back(msg->as_string());
                changed = true;
            }
        }

        if (changed) {
            bump_state_revision_locked();
        }
    }

    // Deliver broadcast outside state_mutex_ and listener_mutex_ while keeping listener alive via shared_ptr.
    if (deliver_broadcast) {
        std::shared_ptr<NodeBroadcastListener> listener;
        {
            std::lock_guard<std::mutex> llock(listener_mutex_);
            listener = broadcast_listener_.lock();
        }
        if (listener) {
            NodeBroadcastEventView view{};
            view.document_revision = bound_doc_rev;
            view.run_revision = bound_run_rev;
            view.run_token = bound_token;
            view.backend_port = port;
            view.payload = &d;
            view.frame_preview = frame_preview;
            view.input_signature = input_signature;
            view.sized_preview = sized_preview;
            view.preview_mode = bound_preview_mode;
            view.retain_preview_session = bound_preview_mode != BackendPreviewMode::Ordinary;
            view.interim_seek = interim_seek;
            view.terminal_seek = terminal_seek;
            view.adopted_sources = std::move(adopted);
            listener->on_node_broadcast(view);
        }
    }

    if (changed) {
        notify();
    }
}

} // namespace cn::app
