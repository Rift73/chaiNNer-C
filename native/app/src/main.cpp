#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <ole2.h>
#include <shellapi.h>

#include "core/app_log.hpp"
#include "core/app_version.hpp"
#include "core/cli_run.hpp"
#include "core/command_line.hpp"
#include "core/file_worker.hpp"
#include "platform/single_instance.hpp"
#include "platform/update_gate.hpp"
#include "platform/win32_app.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

std::filesystem::path executable_directory() {
    wchar_t buf[32768]{};
    const DWORD len = ::GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (len == 0) return std::filesystem::current_path();
    return std::filesystem::path(std::wstring(buf, len)).parent_path();
}

// The console of the program that started this GUI-subsystem executable (chaiNNer-cli.cmd's), as
// the Electron CLI printed to it. A handle redirected to a file or pipe gets UTF-8 text. Attaching
// replaces the standard handles with the console's, so each one given at the start is kept first (a file, a
// pipe, NUL or the console itself): only a stream that was given none goes to the console. Before attaching, a
// console and NUL are both character devices that cannot be told apart, so a kept handle that turns out not to
// take a write falls back to the console.
class ParentConsole {
public:
    ParentConsole() {
        const HANDLE given_out = given(STD_OUTPUT_HANDLE);
        const HANDLE given_err = given(STD_ERROR_HANDLE);
        ::AttachConsole(ATTACH_PARENT_PROCESS);
        out_ = given_out ? given_out : handle(STD_OUTPUT_HANDLE);
        err_ = given_err ? given_err : handle(STD_ERROR_HANDLE);
    }

    void write(bool to_error, std::string_view text) const {
        const HANDLE target = to_error ? err_ : out_;
        if (!target) return;
        std::string line(text);
        line += "\r\n";
        if (write_to(target, line)) return;
        const HANDLE console = handle(to_error ? STD_ERROR_HANDLE : STD_OUTPUT_HANDLE);
        if (console && console != target) write_to(console, line);
    }

private:
    static bool write_to(HANDLE target, const std::string& line) {
        DWORD mode = 0;
        DWORD written = 0;
        if (::GetConsoleMode(target, &mode)) {
            const std::wstring wide = std::filesystem::path(std::u8string(line.begin(), line.end())).wstring();
            return ::WriteConsoleW(target, wide.data(), static_cast<DWORD>(wide.size()), &written, nullptr) != FALSE;
        }
        return ::WriteFile(target, line.data(), static_cast<DWORD>(line.size()), &written, nullptr) != FALSE;
    }

    // A standard handle this process was started with, before any console is attached.
    static HANDLE given(DWORD which) {
        const HANDLE handle = ::GetStdHandle(which);
        if (!handle || handle == INVALID_HANDLE_VALUE) return nullptr;
        return ::GetFileType(handle) == FILE_TYPE_UNKNOWN ? nullptr : handle;
    }

    static HANDLE handle(DWORD which) {
        const HANDLE inherited = ::GetStdHandle(which);
        if (inherited && inherited != INVALID_HANDLE_VALUE) return inherited;
        const HANDLE console = ::CreateFileW(L"CONOUT$", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        return console == INVALID_HANDLE_VALUE ? nullptr : console;
    }

    HANDLE out_ = nullptr;
    HANDLE err_ = nullptr;
};

std::optional<std::filesystem::path> resolved_path(const std::filesystem::path& raw) {
    if (raw.empty()) return std::nullopt;
    return cn::app::resolve_caller_cli_path(raw);
}

// The last chance of a fault nothing handled: one line in app.log with what is known, then the process ends as
// it would have (the old app showed "An error occurred" for an unhandled error in its main process).
[[noreturn]] void log_terminate() noexcept {
    const char* what = "no exception";
    if (const std::exception_ptr current = std::current_exception()) {
        try {
            std::rethrow_exception(current);
        } catch (const std::exception& error) {
            what = error.what();
        } catch (...) {
            what = "an exception that is not a std::exception";
        }
    }
    char line[1024];
    std::snprintf(line, sizeof(line), "Fatal error: std::terminate was called: %s", what);
    cn::app::write_app_log_fault(line);
    std::abort();
}

LONG WINAPI log_unhandled_exception(EXCEPTION_POINTERS* info) {
    char line[128];
    const EXCEPTION_RECORD* record = info ? info->ExceptionRecord : nullptr;
    std::snprintf(line, sizeof(line), "Fatal error: unhandled exception 0x%08lX at %p",
        record ? record->ExceptionCode : 0ul, record ? record->ExceptionAddress : nullptr);
    cn::app::write_app_log_fault(line);
    return EXCEPTION_CONTINUE_SEARCH;
}

} // namespace

int WINAPI wWinMain(HINSTANCE hinstance, HINSTANCE /*prev*/, PWSTR /*cmdline*/, int show_cmd) {
    std::set_terminate(log_terminate);
    ::SetUnhandledExceptionFilter(log_unhandled_exception);
    cn::app::AppStartupOptions opts;
    opts.backend.exe_dir = executable_directory();

    std::vector<std::wstring> args;
    int argc = 0;
    LPWSTR* argv = ::CommandLineToArgvW(::GetCommandLineW(), &argc);
    if (argv) {
        args.assign(argv + std::min(argc, 1), argv + argc);
        ::LocalFree(argv);
    }
    const cn::app::CommandLine command_line = cn::app::parse_command_line(args);
    opts.backend.explicit_storage_dir = resolved_path(command_line.storage_dir);

    if (command_line.mode == cn::app::CommandLineMode::Help && !command_line.help_for_run) {
        ::MessageBoxW(
            nullptr,
            L"chaiNNer\n\n"
            L"Usage: chaiNNer.exe [chain.chn] [options]\n"
            L"       chaiNNer.exe run <chain.chn> [--override <inputs.json>] [--storage-dir <dir>]\n\n"
            L"Options:\n"
            L"  --open <path.chn>         Open a .chn file asynchronously on startup\n"
            L"  --empty                   Start with an empty chain (default)\n"
            L"  --example                 Open built-in Synthetic CPU Example\n"
            L"  --storage-dir <dir>       Private backend runtime/storage folder\n"
            L"  --no-backend              Prevent unsolicited backend startup (explicit Run/Start still allowed)\n\n"
            L"Controls:\n"
            L"  Right-click empty / Drop wire          Add Node search\n"
            L"  Drag port handles / Del / Backspace    Wire, delete selection\n"
            L"  Ctrl+Z / Ctrl+Y / Ctrl+Shift+Z         Undo, Redo\n"
            L"  Ctrl+X/C/V / Ctrl+D / Ctrl+Shift+D     Cut, Copy, Paste, Duplicate\n"
            L"  Ctrl+A / Ctrl+Shift+F / Ctrl+P         Select All, Format Chain, Export PNG\n"
            L"  F5 / F6 / F7 / F11                     Run or Resume, Pause, Stop, Fullscreen\n\n"
            L"Expected isolated package layout beside the executable:\n"
            L"  resources\\editor\\node-catalog.json  (optional immutable offline node catalog)\n"
            L"  resources\\src\\run.py\n"
            L"  python\\python\\python.exe\n",
            L"chaiNNer",
            MB_OK | MB_ICONINFORMATION
        );
        return 0;
    }
    if (command_line.mode != cn::app::CommandLineMode::Window) {
        // A command-line run, its help or refused arguments: no window, messages to the caller's console.
        const ParentConsole console;
        if (command_line.mode == cn::app::CommandLineMode::Help) {
            console.write(false, cn::app::kRunUsage);
            return 0;
        }
        if (command_line.mode == cn::app::CommandLineMode::Version) {
            console.write(false, cn::app::kAppVersion);
            return 0;
        }
        cn::app::set_app_log_path(
            cn::app::resolve_isolated_logs_dir(opts.backend.exe_dir, opts.backend.explicit_storage_dir) / "app.log"
        );
        if (command_line.mode == cn::app::CommandLineMode::Error) {
            cn::app::write_app_log("Command-line arguments refused: " + command_line.error);
            console.write(true, command_line.error);
            if (show_cmd != SW_HIDE && !::GetConsoleWindow()) {
                ::MessageBoxW(nullptr, std::filesystem::path(std::u8string(command_line.error.begin(), command_line.error.end())).c_str(),
                    L"chaiNNer", MB_OK | MB_ICONERROR);
            }
            return 1;
        }
        // An update that did not finish keeps the run from starting on a half-swapped install: it
        // then ends with exit code 1, as a run that failed does.
        if (const std::optional<int> ended = cn::app::pass_unfinished_update_gate(opts.backend.exe_dir, /*window_session=*/false)) {
            return *ended;
        }
        cn::app::CliRunOptions run;
        run.exe_dir = opts.backend.exe_dir;
        run.storage_dir = opts.backend.explicit_storage_dir;
        run.chain_file = cn::app::resolve_caller_cli_path(command_line.chain_file);
        run.override_file = resolved_path(command_line.override_file);
        run.caller_dir = cn::app::resolve_caller_cli_path(L".");
        run.settings = cn::app::load_isolated_settings_setting_aside_damaged(
            cn::app::isolated_settings_path(run.exe_dir, run.storage_dir)
        );
        return cn::app::run_chain_in_cli(run, [&console](cn::app::CliLogLevel level, std::string_view message) {
            console.write(level != cn::app::CliLogLevel::Info, message);
        });
    }

    for (const auto& file : command_line.open_files) {
        std::filesystem::path resolved = cn::app::resolve_caller_cli_path(file);
        if (!opts.initial_file.has_value()) {
            opts.initial_file = std::move(resolved);
        } else {
            opts.additional_open_files.push_back(std::move(resolved));
        }
    }
    opts.open_empty = command_line.open_empty;
    opts.open_example = command_line.open_example;
    opts.no_autostart_backend = command_line.no_autostart_backend;
    cn::app::set_app_log_path(
        cn::app::resolve_isolated_logs_dir(opts.backend.exe_dir, opts.backend.explicit_storage_dir) / "app.log"
    );
    // An update that did not finish keeps the app from starting on a half-swapped install.
    if (const std::optional<int> ended = cn::app::pass_unfinished_update_gate(opts.backend.exe_dir, /*window_session=*/true)) {
        return *ended;
    }

    opts.startup_settings = cn::app::load_isolated_settings_setting_aside_damaged(
        cn::app::isolated_settings_path(opts.backend.exe_dir, opts.backend.explicit_storage_dir)
    );
    const bool allow_multiple_instances =
        opts.startup_settings->ok && opts.startup_settings->settings.allow_multiple_instances;
    // Enforce stock Advanced "Allow multiple concurrent instances" (false by default) at the
    // startup boundary using the already-loaded startup settings snapshot, scoped to this isolated
    // installation, user, and settings/storage profile.
    std::vector<std::filesystem::path> startup_open_files;
    if (opts.initial_file.has_value() && !opts.initial_file->empty()) {
        startup_open_files.push_back(*opts.initial_file);
    }
    for (const auto& extra_file : opts.additional_open_files) {
        if (!extra_file.empty()) {
            startup_open_files.push_back(extra_file);
        }
    }
    cn::app::SingleInstanceGuard single_instance;
    const cn::app::SingleInstanceAcquireOutcome inst_res = single_instance.acquire_or_handoff(
        allow_multiple_instances,
        opts.backend.exe_dir,
        opts.backend.explicit_storage_dir,
        startup_open_files
    );
    if (inst_res.status == cn::app::SingleInstanceAcquireStatus::HandedOffToExisting) {
        return 0;
    }
    if (inst_res.status != cn::app::SingleInstanceAcquireStatus::ProceedAsPrimary) {
        const std::wstring message = inst_res.error_message.empty()
            ? L"Failed to coordinate startup with an existing chaiNNer instance."
            : inst_res.error_message;
        ::OutputDebugStringW((message + L"\n").c_str());
        const auto u8 = std::filesystem::path(message).u8string();
        std::fprintf(stderr, "%.*s\n", static_cast<int>(u8.size()), reinterpret_cast<const char*>(u8.data()));
        if (show_cmd != SW_HIDE) {
            ::MessageBoxW(nullptr, message.c_str(), L"chaiNNer", MB_OK | MB_ICONERROR);
        }
        return 1;
    }

    // OLE STA initialization is required for RegisterDragDrop (IDropTarget) while also initializing COM STA.
    const HRESULT ole = ::OleInitialize(nullptr);
    int result = 0;
    {
        cn::app::Win32App app;
        result = app.run(hinstance, show_cmd, std::move(opts), &single_instance);
    }
    if (SUCCEEDED(ole)) ::OleUninitialize();
    return result;
}
