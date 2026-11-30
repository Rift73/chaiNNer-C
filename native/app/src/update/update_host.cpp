#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "update/update_host.hpp"

#include "update/install_files.hpp"
#include "update/installer_scripts.hpp"

#include <array>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

// 0001-01-01 to 1601-01-01 in 100 ns ticks: a FILETIME as .NET's DateTime ticks.
constexpr uint64_t kFileTimeToTicks = 504911232000000000ull;

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

std::wstring powershell_program() {
    std::array<wchar_t, MAX_PATH> system{};
    const UINT length = ::GetSystemDirectoryW(system.data(), static_cast<UINT>(system.size()));
    if (length == 0 || length >= system.size()) {
        throw std::runtime_error("The Windows system folder cannot be found (Windows error "
                                 + std::to_string(::GetLastError()) + ").");
    }
    return std::wstring(system.data(), length) + L"\\WindowsPowerShell\\v1.0\\powershell.exe";
}

// One argument as CommandLineToArgvW reads it back.
std::wstring quote_argument(const std::wstring& argument) {
    std::wstring quoted = L"\"";
    size_t backslashes = 0;
    for (const wchar_t c : argument) {
        if (c == L'\\') {
            ++backslashes;
            continue;
        }
        quoted.append(c == L'"' ? backslashes * 2u + 1u : backslashes, L'\\');
        backslashes = 0;
        quoted += c;
    }
    quoted.append(backslashes * 2u, L'\\');
    return quoted + L"\"";
}

// The installer's command line as updater.ts starts it (installerCommand).
std::wstring installer_command_line(const fs::path& script, const std::optional<uint64_t>& wait_for) {
    std::wstring line = quote_argument(powershell_program())
        + L" -NoProfile -NonInteractive -ExecutionPolicy Bypass -WindowStyle Hidden -File " + quote_argument(script.native());
    if (wait_for) line += L" -ProcessId " + std::to_wstring(*wait_for);
    return line;
}

std::string error_text(DWORD code) {
    return "Windows error " + std::to_string(code);
}

void spawn_detached(const fs::path& script, uint64_t wait_for) {
    std::wstring line = installer_command_line(script, wait_for);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    startup.dwFlags = STARTF_USESHOWWINDOW;
    startup.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION process{};
    const fs::path folder = script.parent_path();
    // the installer outlives this process: a console of its own with no window (a PowerShell started
    // with DETACHED_PROCESS, as Node's detached spawn does, ends at once here without running its
    // script), its own process group, and out of this process's job where the job lets it go
    const DWORD flags = CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP;
    BOOL started = ::CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, flags | CREATE_BREAKAWAY_FROM_JOB,
                                    nullptr, folder.c_str(), &startup, &process);
    if (!started && ::GetLastError() == ERROR_ACCESS_DENIED) {
        started = ::CreateProcessW(nullptr, line.data(), nullptr, nullptr, FALSE, flags, nullptr, folder.c_str(),
                                   &startup, &process);
    }
    if (!started) {
        throw std::runtime_error("The update's installer (powershell.exe) cannot be started: "
                                 + error_text(::GetLastError()) + ".");
    }
    ::CloseHandle(process.hThread);
    ::CloseHandle(process.hProcess);
}

// Runs the probe as updater.ts does (execFile, 60 s): its output, or why it failed.
void run_probe(const fs::path& install) {
    const fs::path script = install / utf8_path(kProbeScript);
    write_text_file(script, kWindowsProbe);
    std::string failure;
    std::string output;
    try {
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        HANDLE read_raw = nullptr;
        HANDLE write_raw = nullptr;
        if (!::CreatePipe(&read_raw, &write_raw, &inherit, 0)) {
            throw std::runtime_error("no pipe for the probe: " + error_text(::GetLastError()));
        }
        Handle read_end(read_raw);
        Handle write_end(write_raw);
        if (!::SetHandleInformation(read_raw, HANDLE_FLAG_INHERIT, 0)) {
            throw std::runtime_error("no pipe for the probe: " + error_text(::GetLastError()));
        }
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.StartupInfo.wShowWindow = SW_HIDE;
        startup.StartupInfo.hStdInput = nullptr;
        startup.StartupInfo.hStdOutput = write_raw;
        startup.StartupInfo.hStdError = write_raw;
        // only the pipe is inherited, never another handle of this process
        SIZE_T size = 0;
        ::InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        std::vector<unsigned char> attributes(size);
        startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
        if (!::InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size)
            || !::UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &write_raw,
                                            sizeof(write_raw), nullptr, nullptr)) {
            throw std::runtime_error("no handle list for the probe: " + error_text(::GetLastError()));
        }
        std::wstring line = installer_command_line(script, std::nullopt);
        PROCESS_INFORMATION process{};
        const BOOL started = ::CreateProcessW(nullptr, line.data(), nullptr, nullptr, TRUE,
                                              CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr,
                                              install.c_str(), &startup.StartupInfo, &process);
        const DWORD start_error = ::GetLastError();
        ::DeleteProcThreadAttributeList(startup.lpAttributeList);
        if (!started) throw std::runtime_error("spawn powershell.exe: " + error_text(start_error));
        Handle child(process.hProcess);
        ::CloseHandle(process.hThread);
        write_end.reset();
        std::thread reader([&] {
            std::array<char, 4096> buffer{};
            DWORD read = 0;
            while (::ReadFile(read_end.get(), buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr) && read > 0) {
                output.append(buffer.data(), read);
            }
        });
        if (::WaitForSingleObject(child.get(), 60'000) != WAIT_OBJECT_0) {
            ::TerminateProcess(child.get(), 1);
            ::WaitForSingleObject(child.get(), INFINITE);
            failure = "it did not answer within 60 seconds";
        }
        reader.join();
        DWORD code = 0;
        if (failure.empty() && ::GetExitCodeProcess(child.get(), &code) && code != 0) {
            failure = "Command failed: exit code " + std::to_string(code);
        }
    } catch (const std::exception& error) {
        failure = error.what();
    }
    const size_t first = output.find_first_not_of(" \t\r\n");
    const std::string trimmed = first == std::string::npos
        ? std::string{}
        : output.substr(first, output.find_last_not_of(" \t\r\n") - first + 1u);
    remove_entry(script);
    remove_entry(install / utf8_path(kProbe));
    if (!failure.empty() || trimmed != "ready") {
        throw std::runtime_error("chaiNNer-C cannot update itself on this PC: its installer (powershell.exe) cannot run here ("
                                 + (failure.empty() ? trimmed : failure) + "). Install the new release by hand.");
    }
}

} // namespace

std::string process_start_time(uint64_t pid) {
    if (pid == 0 || pid > 0xffffffffull) return {};
    const Handle process(::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid)));
    if (!process) return {};
    DWORD code = 0;
    if (!::GetExitCodeProcess(process.get(), &code) || code != STILL_ACTIVE) return {};
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!::GetProcessTimes(process.get(), &created, &exited, &kernel, &user)) return {};
    const uint64_t filetime = (static_cast<uint64_t>(created.dwHighDateTime) << 32u) | created.dwLowDateTime;
    return std::to_string(filetime + kFileTimeToTicks);
}

ProcessMark own_process_mark() {
    const uint64_t pid = ::GetCurrentProcessId();
    return {pid, process_start_time(pid)};
}

UpdateHost system_update_host(std::function<void(std::string_view)> warn) {
    UpdateHost host;
    host.own = own_process_mark();
    host.is_running = [](const ProcessMark& mark) { return !mark.start.empty() && process_start_time(mark.pid) == mark.start; };
    host.probe_installer = run_probe;
    host.spawn_installer = spawn_detached;
    host.warn = std::move(warn);
    return host;
}

} // namespace cn::app::update
