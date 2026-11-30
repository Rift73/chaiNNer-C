#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>

#include "update/open_programs.hpp"

#include "update/install_files.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

std::wstring backslashed(const fs::path& path) {
    std::wstring text = path.native();
    std::replace(text.begin(), text.end(), L'/', L'\\');
    return text;
}

// `<install>\`, as the installer's `$install.TrimEnd('\') + '\'`.
std::wstring install_prefix(const fs::path& install) {
    std::wstring prefix = backslashed(install);
    while (!prefix.empty() && prefix.back() == L'\\') prefix.pop_back();
    return prefix + L'\\';
}

// The installer's `StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)`.
bool starts_with_ignoring_case(const std::wstring& text, const std::wstring& prefix) {
    return text.size() >= prefix.size()
        && ::CompareStringOrdinal(text.data(), static_cast<int>(prefix.size()), prefix.data(),
                                  static_cast<int>(prefix.size()), TRUE) == CSTR_EQUAL;
}

std::string utf8_of(const std::wstring& text) {
    if (text.empty()) return {};
    const int size = ::WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0,
                                           nullptr, nullptr);
    std::string out(static_cast<size_t>(size), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), size, nullptr, nullptr);
    return out;
}

std::vector<RunningProcess> running_processes() {
    HANDLE raw = ::CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (raw == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("The running programs cannot be listed (Windows error "
                                 + std::to_string(::GetLastError()) + ").");
    }
    const Handle snapshot(raw);
    std::vector<RunningProcess> running;
    PROCESSENTRY32W entry{};
    entry.dwSize = sizeof(entry);
    for (BOOL more = ::Process32FirstW(snapshot.get(), &entry); more; more = ::Process32NextW(snapshot.get(), &entry)) {
        // a process whose file name cannot be read (one of Windows', or another user's) is not
        // a program the user started from this install
        const Handle process(::OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ProcessID));
        if (!process) continue;
        std::wstring path(32768u, L'\0');
        DWORD length = static_cast<DWORD>(path.size());
        if (!::QueryFullProcessImageNameW(process.get(), 0, path.data(), &length)) continue;
        path.resize(length);
        running.push_back({entry.th32ProcessID, fs::path(std::move(path))});
    }
    const DWORD end = ::GetLastError();
    if (end != ERROR_NO_MORE_FILES) {
        throw std::runtime_error("The running programs cannot be listed (Windows error " + std::to_string(end) + ").");
    }
    return running;
}

struct TitleSearch {
    DWORD pid = 0;
    std::wstring title;
};

BOOL CALLBACK find_window_title(HWND window, LPARAM data) {
    auto& search = *reinterpret_cast<TitleSearch*>(data);
    DWORD owner = 0;
    ::GetWindowThreadProcessId(window, &owner);
    if (owner != search.pid || !::IsWindowVisible(window)) return TRUE;
    std::wstring title(static_cast<size_t>(::GetWindowTextLengthW(window)) + 1u, L'\0');
    title.resize(static_cast<size_t>(::GetWindowTextW(window, title.data(), static_cast<int>(title.size()))));
    if (title.empty()) return TRUE;
    search.title = std::move(title);
    return FALSE;
}

std::string window_title_of(uint32_t pid) {
    TitleSearch search{pid, {}};
    // EnumWindows reports a stop by the callback as a failure: only the title says whether one was found
    ::EnumWindows(find_window_title, reinterpret_cast<LPARAM>(&search));
    return utf8_of(search.title);
}

} // namespace

std::vector<RunningProcess> programs_blocking_update(const std::vector<RunningProcess>& running,
                                                     const fs::path& install, uint32_t own_pid,
                                                     const std::vector<uint32_t>& backend_processes) {
    const std::wstring prefix = install_prefix(install);
    std::vector<RunningProcess> blocking;
    for (const RunningProcess& process : running) {
        if (process.pid == own_pid
            || std::find(backend_processes.begin(), backend_processes.end(), process.pid) != backend_processes.end()) {
            continue;
        }
        if (starts_with_ignoring_case(backslashed(process.executable), prefix)) blocking.push_back(process);
    }
    return blocking;
}

std::string open_programs_message(const std::vector<OpenProgram>& programs) {
    std::string listed;
    for (const OpenProgram& program : programs) {
        if (!listed.empty()) listed += ", ";
        listed += program.name;
        if (!program.window_title.empty()) listed += " (\"" + program.window_title + "\")";
    }
    return (programs.size() == 1u ? "A program started from chaiNNer-C's folder is still open: "
                                  : "Programs started from chaiNNer-C's folder are still open: ")
        + listed + ". The update cannot replace chaiNNer-C's files while they run. Close "
        + (programs.size() == 1u ? "it" : "them") + ", then choose Update now again.";
}

void refuse_update_while_programs_open(const fs::path& install, const std::vector<uint32_t>& backend_processes) {
    const std::vector<RunningProcess> blocking = programs_blocking_update(running_processes(), install,
        ::GetCurrentProcessId(), backend_processes);
    if (blocking.empty()) return;
    std::vector<OpenProgram> programs;
    for (const RunningProcess& process : blocking) {
        programs.push_back({path_utf8(process.executable.filename()), window_title_of(process.pid)});
    }
    throw std::runtime_error(open_programs_message(programs));
}

} // namespace cn::app::update
