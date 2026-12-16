#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/app_log.hpp"
#include "core/app_version.hpp"

#include <cstdio>
#include <iterator>
#include <mutex>
#include <string>
#include <system_error>
#include <utility>

namespace cn::app {
namespace {

std::mutex g_log_mutex;
std::filesystem::path g_log_path;
// write_app_log_fault's copy of the path, kept so that a fault needs neither the lock nor an allocation
wchar_t g_fault_path[32768]{};

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty()) return {};
    const int len = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    std::wstring out(static_cast<size_t>(len > 0 ? len : 0), L'\0');
    if (len > 0) {
        ::MultiByteToWideChar(CP_UTF8, 0, text.data(), static_cast<int>(text.size()), out.data(), len);
    }
    return out;
}

// Appends `line` to `path`; on failure returns the Windows error code.
DWORD append_line(const std::filesystem::path& path, const std::string& line) {
    const HANDLE file = ::CreateFileW(path.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) return ::GetLastError();
    DWORD written = 0;
    DWORD err = ERROR_SUCCESS;
    if (!::WriteFile(file, line.data(), static_cast<DWORD>(line.size()), &written, nullptr)) {
        err = ::GetLastError();
    } else if (written != line.size()) {
        err = ERROR_WRITE_FAULT;
    }
    ::CloseHandle(file);
    return err;
}

// The log itself is unwritable: the debugger output is the only place left for the line.
void report_log_failure(std::string_view what, DWORD err, const std::string& line) {
    ::OutputDebugStringW(utf8_to_wide("app.log: " + std::string(what) + " failed (Windows error "
        + std::to_string(err) + "): " + line).c_str());
}

} // namespace

std::filesystem::path resolve_isolated_logs_dir(
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir
) {
    if (explicit_storage_dir.has_value() && !explicit_storage_dir->empty()) return *explicit_storage_dir / "logs";
    if (!exe_dir.empty()) return exe_dir / "logs";
    return {};
}

void set_app_log_path(std::filesystem::path path) {
    std::lock_guard lock(g_log_mutex);
    g_log_path = std::move(path);
    // The fault writer's copy: a path too long for it leaves it unset.
    const std::wstring& native = g_log_path.native();
    const size_t length = native.size() < std::size(g_fault_path) ? native.size() : 0u;
    native.copy(g_fault_path, length);
    g_fault_path[length] = L'\0';
}

void write_app_log_fault(std::string_view message) noexcept {
    if (g_fault_path[0] == L'\0') return;
    SYSTEMTIME now{};
    ::GetLocalTime(&now);
    char line[1024];
    int length = std::snprintf(line, sizeof(line), "%04u-%02u-%02u %02u:%02u:%02u.%03u ", now.wYear, now.wMonth,
        now.wDay, now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
    if (length < 0) return;
    for (const char ch : message) {
        if (length >= static_cast<int>(sizeof(line)) - 2) break;
        line[length++] = ch == '\r' || ch == '\n' ? ' ' : ch;
    }
    line[length++] = '\r';
    line[length++] = '\n';
    const HANDLE file = ::CreateFileW(g_fault_path, FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        ::OutputDebugStringA(line);
        return;
    }
    DWORD written = 0;
    if (!::WriteFile(file, line, static_cast<DWORD>(length), &written, nullptr)) ::OutputDebugStringA(line);
    ::CloseHandle(file);
}

void write_app_log(std::string_view message) {
    SYSTEMTIME now{};
    ::GetLocalTime(&now);
    char stamp[32]{};
    std::snprintf(stamp, sizeof(stamp), "%04u-%02u-%02u %02u:%02u:%02u.%03u ", now.wYear, now.wMonth, now.wDay,
        now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
    std::string line(stamp);
    for (const char ch : message) line.push_back(ch == '\r' || ch == '\n' ? ' ' : ch);
    line += "\r\n";

    std::lock_guard lock(g_log_mutex);
    if (g_log_path.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(g_log_path.parent_path(), ec);
    const std::uintmax_t size = std::filesystem::file_size(g_log_path, ec);
    if (!ec && size + line.size() > kAppLogMaxBytes) {
        std::filesystem::path older = g_log_path;
        older += L".1";
        if (!::MoveFileExW(g_log_path.c_str(), older.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            report_log_failure("rotation", ::GetLastError(), line);
        }
    }
    if (const DWORD err = append_line(g_log_path, line); err != ERROR_SUCCESS) {
        report_log_failure("write", err, line);
    }
}

void write_app_log_start(std::string_view build) {
    write_app_log(std::string("chaiNNer-C v") + kAppVersion + " started, " + std::string(build));
}

} // namespace cn::app
