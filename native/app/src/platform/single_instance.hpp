#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <deque>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace cn::app {

// Resolves a CLI path against the caller's current working directory, preserving full UTF-16 Unicode.
std::filesystem::path resolve_caller_cli_path(const std::filesystem::path& raw_path);

struct SecondInstanceHandoff {
    std::vector<std::filesystem::path> file_paths;
};

enum class SingleInstanceAcquireStatus {
    ProceedAsPrimary,    // Acquired the scoped single-instance lock (or allowMultipleInstances == true).
    HandedOffToExisting, // Forwarded focus/file to the running primary instance; caller should exit 0.
    Failed,              // Synchronization or handoff error; caller must display error_message and exit nonzero.
};

struct SingleInstanceAcquireOutcome {
    SingleInstanceAcquireStatus status = SingleInstanceAcquireStatus::ProceedAsPrimary;
    std::wstring error_message;
};

// Main-UI-thread owner of the per-user, per-installation, per-storage-profile kernel mutex and
// hidden HWND_MESSAGE IPC window implementing Advanced "Allow multiple concurrent instances".
class SingleInstanceGuard {
public:
    SingleInstanceGuard() = default;
    ~SingleInstanceGuard();
    SingleInstanceGuard(const SingleInstanceGuard&) = delete;
    SingleInstanceGuard& operator=(const SingleInstanceGuard&) = delete;

    // Uses the already-loaded startup settings snapshot's allow_multiple_instances flag (no disk reread).
    // When true, bypasses locking and returns ProceedAsPrimary.
    // When false, acquires the scoped kernel mutex or performs at-most-once atomic FIFO handoff
    // (focus + zero or more resolved file paths) to the active primary instance; retries only on
    // explicit pre-enqueue closing rejection or already-destroyed receiver window, failing visibly
    // on ambiguous timeout or IPC error.
    SingleInstanceAcquireOutcome acquire_or_handoff(
        bool allow_multiple_instances,
        const std::filesystem::path& exe_dir,
        const std::optional<std::filesystem::path>& explicit_storage_dir,
        const std::vector<std::filesystem::path>& open_files
    );

    bool holds_lock() const noexcept { return owns_mutex_; }

    // Attaches the scoped HWND_MESSAGE IPC window on the primary UI thread once the main window is ready.
    // On failure, populates error_out (when non-null) and returns false.
    bool attach_ipc_window(
        HWND notify_hwnd,
        HINSTANCE hinstance,
        UINT notify_msg,
        std::wstring* error_out = nullptr
    );

    // Controls whether incoming WM_COPYDATA handoffs are accepted or rejected as closing so concurrent
    // secondaries wait for lock release and promote cleanly during teardown/restart.
    void set_accepting_handoffs(bool accepting) noexcept;

    // Destroys the hidden IPC window once the UI message pump stops, while keeping the kernel mutex
    // held until shutdown flushes finish (prevents secondaries from timing out on a non-pumping HWND).
    void detach_ipc_window() noexcept;

    // Drains all queued second-instance handoff payloads received via WM_COPYDATA in arrival order.
    std::vector<SecondInstanceHandoff> take_pending_handoffs();

    // Destroys the IPC window and releases/closes the kernel mutex on the acquiring UI thread.
    // Call strictly before spawning a restarted child process. Idempotent.
    void release() noexcept;

private:
    static LRESULT CALLBACK ipc_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);
    LRESULT ipc_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam);

    std::wstring mutex_name_;
    std::wstring ipc_window_name_;
    HANDLE mutex_ = nullptr;
    bool owns_mutex_ = false;
    HWND ipc_hwnd_ = nullptr;
    HWND notify_hwnd_ = nullptr;
    UINT notify_msg_ = 0;
    bool accepting_handoffs_ = false;
    std::deque<SecondInstanceHandoff> pending_handoffs_;
};

} // namespace cn::app
