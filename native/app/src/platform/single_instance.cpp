#include "platform/single_instance.hpp"

#include "core/hash_base64.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr wchar_t kIpcWindowClassName[] = L"ChaiNNerCExpSingleInstIpc";
constexpr ULONG_PTR kCopyDataMagic = 0x434E4931u; // 'CNI1'
constexpr LRESULT kHandoffAccepted = 0x434E4F4Bu; // 'CNOK'
constexpr LRESULT kHandoffClosing = 0x434E434Cu;  // 'CNCL'
constexpr uint32_t kProtocolVersion = 2u;
constexpr uint32_t kFlagHasFiles = 1u << 0;
constexpr size_t kMaxPathWchars = 32768u;
constexpr size_t kMaxHandoffFiles = 256u;
constexpr size_t kMaxTotalPayloadBytes = 4u * 1024u * 1024u;
constexpr ULONGLONG kSecondaryWaitBudgetMs = 10000ull;
constexpr ULONGLONG kSendTimeoutSliceMs = 5000ull;
constexpr ULONGLONG kWaitPollStepMs = 25ull;

struct IpcPayloadHeader {
    uint32_t version = kProtocolVersion;
    uint32_t flags = 0;
    uint32_t file_count = 0;
    uint32_t reserved = 0;
};

static_assert(sizeof(IpcPayloadHeader) == 16u, "Unexpected IpcPayloadHeader layout");

std::wstring format_win32_error_wide(DWORD err) {
    if (err == ERROR_SUCCESS) {
        return L"Unknown Windows error";
    }
    wchar_t* buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD len = ::FormatMessageW(
        flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&buf), 0, nullptr
    );
    if (len == 0 || !buf) {
        return L"Windows error " + std::to_wstring(err);
    }
    std::wstring text(buf, len);
    ::LocalFree(buf);
    while (!text.empty() && (text.back() == L'\r' || text.back() == L'\n' || text.back() == L' ')) {
        text.pop_back();
    }
    return text + L" (error " + std::to_wstring(err) + L")";
}

std::wstring ascii_to_wide(std::string_view sv) {
    std::wstring out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<wchar_t>(c));
    }
    return out;
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::wstring strip_extended_device_prefix(std::wstring_view path) {
    if (path.size() >= 8u
        && ::CompareStringOrdinal(path.data(), 8, L"\\\\?\\UNC\\", 8, TRUE) == CSTR_EQUAL) {
        std::wstring out(L"\\\\");
        out.append(path.substr(8u));
        return out;
    }
    if (path.starts_with(L"\\\\?\\")) {
        return std::wstring(path.substr(4u));
    }
    return std::wstring(path);
}

std::wstring invariant_lowercase_wide(std::wstring_view ws) {
    if (ws.empty()) return {};
    const int needed = ::LCMapStringEx(
        LOCALE_NAME_INVARIANT,
        LCMAP_LOWERCASE,
        ws.data(),
        static_cast<int>(ws.size()),
        nullptr,
        0,
        nullptr,
        nullptr,
        0
    );
    if (needed > 0) {
        std::wstring out(static_cast<size_t>(needed), L'\0');
        const int written = ::LCMapStringEx(
            LOCALE_NAME_INVARIANT,
            LCMAP_LOWERCASE,
            ws.data(),
            static_cast<int>(ws.size()),
            out.data(),
            needed,
            nullptr,
            nullptr,
            0
        );
        if (written > 0) {
            out.resize(static_cast<size_t>(written));
            return out;
        }
    }
    std::wstring fallback(ws);
    for (wchar_t& ch : fallback) {
        if (ch >= L'A' && ch <= L'Z') {
            ch = static_cast<wchar_t>(ch - L'A' + L'a');
        }
    }
    return fallback;
}

std::optional<std::wstring> query_final_existing_path(const std::filesystem::path& existing_dir) {
    HANDLE handle = ::CreateFileW(
        existing_dir.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_BACKUP_SEMANTICS,
        nullptr
    );
    if (handle == INVALID_HANDLE_VALUE) {
        return std::nullopt;
    }
    const DWORD needed = ::GetFinalPathNameByHandleW(
        handle, nullptr, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS
    );
    if (needed == 0) {
        ::CloseHandle(handle);
        return std::nullopt;
    }
    std::wstring buf(static_cast<size_t>(needed), L'\0');
    const DWORD written = ::GetFinalPathNameByHandleW(
        handle, buf.data(), needed, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS
    );
    ::CloseHandle(handle);
    if (written == 0 || written >= needed) {
        return std::nullopt;
    }
    buf.resize(static_cast<size_t>(written));
    return strip_extended_device_prefix(buf);
}

void trim_trailing_separators(std::wstring& path) {
    while (path.size() > 1u && (path.back() == L'\\' || path.back() == L'/')) {
        // Keep drive root like "C:\".
        if (path.size() == 3u && path[1] == L':') {
            break;
        }
        path.pop_back();
    }
}

std::string canonical_scope_dir_utf8(const std::filesystem::path& raw_dir) {
    if (raw_dir.empty()) return {};
    const std::filesystem::path full = resolve_caller_cli_path(raw_dir).lexically_normal();

    // Resolve the longest existing ancestor via GetFinalPathNameByHandleW so junctions, 8.3 names,
    // and casing match identically before and after a fresh --storage-dir is created on disk.
    std::filesystem::path probe = full;
    std::vector<std::wstring> missing_tail;
    std::optional<std::wstring> resolved_base;
    while (!probe.empty()) {
        resolved_base = query_final_existing_path(probe);
        if (resolved_base.has_value()) {
            break;
        }
        const std::filesystem::path parent = probe.parent_path();
        if (parent == probe) {
            break;
        }
        const std::wstring leaf = probe.filename().native();
        if (!leaf.empty() && leaf != L".") {
            missing_tail.push_back(leaf);
        }
        probe = parent;
    }

    std::wstring canonical;
    if (resolved_base.has_value()) {
        canonical = std::move(*resolved_base);
        for (auto it = missing_tail.rbegin(); it != missing_tail.rend(); ++it) {
            if (!canonical.empty() && canonical.back() != L'\\') {
                canonical.push_back(L'\\');
            }
            canonical.append(*it);
        }
    } else {
        canonical = strip_extended_device_prefix(full.native());
    }

    std::replace(canonical.begin(), canonical.end(), L'/', L'\\');
    trim_trailing_separators(canonical);
    return path_to_utf8(std::filesystem::path(invariant_lowercase_wide(canonical)));
}

// Queries the current process user SID dynamically from advapi32.dll so identity stays isolated
// per Windows user even under RunAs within the same interactive desktop session.
std::string current_user_sid_hex() {
    using OpenProcessTokenFn = BOOL(WINAPI*)(HANDLE, DWORD, PHANDLE);
    using GetTokenInformationFn = BOOL(WINAPI*)(HANDLE, TOKEN_INFORMATION_CLASS, LPVOID, DWORD, PDWORD);
    using IsValidSidFn = BOOL(WINAPI*)(PSID);
    using GetLengthSidFn = DWORD(WINAPI*)(PSID);

    bool loaded_here = false;
    HMODULE advapi = ::GetModuleHandleW(L"advapi32.dll");
    if (!advapi) {
        advapi = ::LoadLibraryW(L"advapi32.dll");
        loaded_here = (advapi != nullptr);
    }
    if (!advapi) {
        return {};
    }

    const auto open_token = reinterpret_cast<OpenProcessTokenFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(advapi, "OpenProcessToken"))
    );
    const auto get_token_info = reinterpret_cast<GetTokenInformationFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(advapi, "GetTokenInformation"))
    );
    const auto is_valid_sid = reinterpret_cast<IsValidSidFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(advapi, "IsValidSid"))
    );
    const auto get_length_sid = reinterpret_cast<GetLengthSidFn>(
        reinterpret_cast<uintptr_t>(::GetProcAddress(advapi, "GetLengthSid"))
    );

    std::string hex;
    if (open_token && get_token_info && is_valid_sid && get_length_sid) {
        HANDLE token = nullptr;
        if (open_token(::GetCurrentProcess(), TOKEN_QUERY, &token) && token) {
            DWORD needed = 0;
            (void)get_token_info(token, TokenUser, nullptr, 0, &needed);
            if (needed > 0 && needed <= 4096u) {
                std::vector<uint8_t> buf(static_cast<size_t>(needed), 0u);
                if (get_token_info(token, TokenUser, buf.data(), needed, &needed)) {
                    const auto* user = reinterpret_cast<const TOKEN_USER*>(buf.data());
                    if (user && user->User.Sid && is_valid_sid(user->User.Sid)) {
                        const DWORD sid_len = get_length_sid(user->User.Sid);
                        const auto* bytes = reinterpret_cast<const uint8_t*>(user->User.Sid);
                        static constexpr char kHex[] = "0123456789abcdef";
                        hex.reserve(static_cast<size_t>(sid_len) * 2u);
                        for (DWORD i = 0; i < sid_len; ++i) {
                            hex.push_back(kHex[(bytes[i] >> 4) & 0xFu]);
                            hex.push_back(kHex[bytes[i] & 0xFu]);
                        }
                    }
                }
            }
            ::CloseHandle(token);
        }
    }

    if (loaded_here) {
        ::FreeLibrary(advapi);
    }
    return hex;
}

struct InstanceScopeNames {
    std::wstring mutex_name;
    std::wstring ipc_window_name;
};

InstanceScopeNames build_instance_scope_names(
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir
) {
    const std::filesystem::path effective_storage =
        (explicit_storage_dir.has_value() && !explicit_storage_dir->empty())
            ? *explicit_storage_dir
            : exe_dir;

    const std::string user_sid = current_user_sid_hex();
    const std::string canon_exe = canonical_scope_dir_utf8(exe_dir);
    const std::string canon_storage = canonical_scope_dir_utf8(effective_storage);

    std::string material;
    material.reserve(64u + user_sid.size() + canon_exe.size() + canon_storage.size());
    material += "chaiNNer-C|single-instance|v1|user=";
    material += user_sid;
    material += "|exe=";
    material += canon_exe;
    material += "|storage=";
    material += canon_storage;

    const std::wstring wide_digest = ascii_to_wide(md5_hex(material));

    InstanceScopeNames out;
    out.mutex_name = L"Local\\ChaiNNerCExp_SingleInst_v1_" + wide_digest;
    out.ipc_window_name = L"ChaiNNerCExp_Ipc_v1_" + wide_digest;
    return out;
}

enum class SendHandoffKind {
    Accepted,
    RetryBeforeDelivery,
    Failed,
};

struct SendHandoffResult {
    SendHandoffKind kind = SendHandoffKind::Failed;
    std::wstring detail;
};

SendHandoffResult send_handoff_to_ipc_window(
    HWND target_hwnd,
    const std::vector<std::filesystem::path>& resolved_files,
    UINT timeout_ms
) {
    if (resolved_files.size() > kMaxHandoffFiles) {
        return {SendHandoffKind::Failed, L"Too many files were queued for a single-instance handoff."};
    }

    std::vector<std::wstring> wide_paths;
    wide_paths.reserve(resolved_files.size());
    size_t total_bytes = sizeof(IpcPayloadHeader);
    for (const auto& file : resolved_files) {
        if (file.empty()) {
            continue;
        }
        std::wstring wide_path = file.native();
        if (wide_path.size() > kMaxPathWchars || wide_path.find(L'\0') != std::wstring::npos) {
            return {SendHandoffKind::Failed, L"The file path is invalid or exceeds Windows path limits."};
        }
        const size_t entry_bytes = sizeof(uint32_t) + wide_path.size() * sizeof(wchar_t);
        if (entry_bytes > kMaxTotalPayloadBytes - total_bytes) {
            return {SendHandoffKind::Failed, L"The queued handoff file paths exceed IPC payload limits."};
        }
        total_bytes += entry_bytes;
        wide_paths.push_back(std::move(wide_path));
    }

    IpcPayloadHeader hdr{};
    hdr.version = kProtocolVersion;
    hdr.flags = wide_paths.empty() ? 0u : kFlagHasFiles;
    hdr.file_count = static_cast<uint32_t>(wide_paths.size());
    hdr.reserved = 0u;

    std::vector<uint8_t> bytes(total_bytes, 0u);
    std::memcpy(bytes.data(), &hdr, sizeof(IpcPayloadHeader));
    size_t offset = sizeof(IpcPayloadHeader);
    for (const auto& wide_path : wide_paths) {
        const uint32_t len = static_cast<uint32_t>(wide_path.size());
        std::memcpy(bytes.data() + offset, &len, sizeof(uint32_t));
        offset += sizeof(uint32_t);
        const size_t byte_len = wide_path.size() * sizeof(wchar_t);
        std::memcpy(bytes.data() + offset, wide_path.data(), byte_len);
        offset += byte_len;
    }

    DWORD target_pid = 0;
    (void)::GetWindowThreadProcessId(target_hwnd, &target_pid);
    if (target_pid != 0) {
        (void)::AllowSetForegroundWindow(target_pid);
    }

    COPYDATASTRUCT cds{};
    cds.dwData = kCopyDataMagic;
    cds.cbData = static_cast<DWORD>(bytes.size());
    cds.lpData = bytes.data();

    DWORD_PTR reply = 0;
    ::SetLastError(ERROR_SUCCESS);
    const LRESULT sent = ::SendMessageTimeoutW(
        target_hwnd,
        WM_COPYDATA,
        0,
        reinterpret_cast<LPARAM>(&cds),
        SMTO_ABORTIFHUNG | SMTO_NORMAL,
        timeout_ms,
        &reply
    );
    if (sent == 0) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_INVALID_WINDOW_HANDLE) {
            // Receiver HWND was already destroyed before delivery could occur; safe to wait/promote.
            return {SendHandoffKind::RetryBeforeDelivery, L"The existing instance window closed during handoff."};
        }
        if (err == ERROR_TIMEOUT || err == ERROR_SUCCESS) {
            // Ambiguous timeout or hung-window abort: the receiver may have already begun processing
            // the message, so fail visibly without resending to preserve at-most-once delivery.
            return {
                SendHandoffKind::Failed,
                L"Timed out waiting for confirmation from the running chaiNNer instance "
                L"(the window may be unresponsive, or the request may still be pending)."
            };
        }
        return {SendHandoffKind::Failed, L"IPC delivery failed: " + format_win32_error_wide(err)};
    }
    if (static_cast<LRESULT>(reply) == kHandoffAccepted) {
        return {SendHandoffKind::Accepted, {}};
    }
    if (static_cast<LRESULT>(reply) == kHandoffClosing) {
        // Receiver explicitly rejected before enqueueing; safe to wait for lock release or retry.
        return {SendHandoffKind::RetryBeforeDelivery, L"The running chaiNNer instance is closing."};
    }
    return {SendHandoffKind::Failed, L"The running chaiNNer instance rejected the handoff request."};
}

std::wstring build_handoff_failure_message(
    const std::vector<std::filesystem::path>& resolved_files,
    const std::wstring& detail
) {
    const std::wstring reason = detail.empty()
        ? L"The running chaiNNer instance did not respond in time."
        : detail;
    if (resolved_files.size() == 1u && !resolved_files.front().empty()) {
        std::wstring msg = L"Could not open \"";
        msg += resolved_files.front().filename().native();
        msg += L"\" in the running chaiNNer instance.\n\n";
        msg += reason;
        msg += L"\n\nFile: ";
        msg += resolved_files.front().native();
        return msg;
    }
    if (resolved_files.size() > 1u) {
        std::wstring msg = L"Could not open ";
        msg += std::to_wstring(resolved_files.size());
        msg += L" files in the running chaiNNer instance.\n\n";
        msg += reason;
        if (!resolved_files.front().empty()) {
            msg += L"\n\nFirst file: ";
            msg += resolved_files.front().native();
        }
        return msg;
    }
    return L"Could not switch to the running chaiNNer instance.\n\n" + reason;
}

} // namespace

std::filesystem::path resolve_caller_cli_path(const std::filesystem::path& raw_path) {
    if (raw_path.empty()) {
        return {};
    }
    const std::wstring& raw = raw_path.native();
    const DWORD needed = ::GetFullPathNameW(raw.c_str(), 0, nullptr, nullptr);
    if (needed > 0 && needed <= kMaxPathWchars) {
        std::wstring buf(static_cast<size_t>(needed), L'\0');
        const DWORD written = ::GetFullPathNameW(raw.c_str(), needed, buf.data(), nullptr);
        if (written > 0 && written < needed) {
            buf.resize(static_cast<size_t>(written));
            return std::filesystem::path(std::move(buf));
        }
    }
    std::error_code ec;
    const std::filesystem::path abs = std::filesystem::absolute(raw_path, ec);
    if (!ec && !abs.empty()) {
        return abs.lexically_normal();
    }
    return raw_path;
}

SingleInstanceGuard::~SingleInstanceGuard() {
    release();
}

SingleInstanceAcquireOutcome SingleInstanceGuard::acquire_or_handoff(
    bool allow_multiple_instances,
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir,
    const std::vector<std::filesystem::path>& open_files
) {
    release();

    if (allow_multiple_instances) {
        return {SingleInstanceAcquireStatus::ProceedAsPrimary, {}};
    }

    const InstanceScopeNames scope = build_instance_scope_names(exe_dir, explicit_storage_dir);
    mutex_name_ = scope.mutex_name;
    ipc_window_name_ = scope.ipc_window_name;

    mutex_ = ::CreateMutexW(nullptr, FALSE, mutex_name_.c_str());
    if (!mutex_) {
        const DWORD err = ::GetLastError();
        return {
            SingleInstanceAcquireStatus::Failed,
            L"Could not create the single-instance startup lock for this chaiNNer profile.\n\n"
                + format_win32_error_wide(err)
        };
    }

    const DWORD initial_wait = ::WaitForSingleObject(mutex_, 0);
    if (initial_wait == WAIT_OBJECT_0 || initial_wait == WAIT_ABANDONED) {
        owns_mutex_ = true;
        return {SingleInstanceAcquireStatus::ProceedAsPrimary, {}};
    }
    if (initial_wait != WAIT_TIMEOUT) {
        const DWORD err = ::GetLastError();
        release();
        return {
            SingleInstanceAcquireStatus::Failed,
            L"Could not acquire the single-instance startup lock for this chaiNNer profile.\n\n"
                + format_win32_error_wide(err)
        };
    }

    std::vector<std::filesystem::path> resolved_files;
    resolved_files.reserve(open_files.size());
    for (const auto& raw_file : open_files) {
        if (!raw_file.empty()) {
            resolved_files.push_back(resolve_caller_cli_path(raw_file));
        }
    }

    std::wstring last_detail =
        L"Another chaiNNer instance holds this profile's startup lock and did not become ready in time.";
    const ULONGLONG deadline = ::GetTickCount64() + kSecondaryWaitBudgetMs;
    for (;;) {
        if (HWND target = ::FindWindowExW(
                HWND_MESSAGE, nullptr, kIpcWindowClassName, ipc_window_name_.c_str());
            target != nullptr) {
            const ULONGLONG now_before_send = ::GetTickCount64();
            const ULONGLONG rem = (now_before_send < deadline) ? (deadline - now_before_send) : 0ull;
            const UINT send_timeout = static_cast<UINT>(
                std::max<ULONGLONG>(250ull, std::min<ULONGLONG>(kSendTimeoutSliceMs, rem))
            );
            const SendHandoffResult outcome = send_handoff_to_ipc_window(target, resolved_files, send_timeout);
            if (outcome.kind == SendHandoffKind::Accepted) {
                release();
                return {SingleInstanceAcquireStatus::HandedOffToExisting, {}};
            }
            if (!outcome.detail.empty()) {
                last_detail = outcome.detail;
            }
            if (outcome.kind == SendHandoffKind::Failed) {
                release();
                return {
                    SingleInstanceAcquireStatus::Failed,
                    build_handoff_failure_message(resolved_files, last_detail)
                };
            }
            // RetryBeforeDelivery: receiver explicitly rejected before enqueue (kHandoffClosing) or
            // closed before delivery (ERROR_INVALID_WINDOW_HANDLE); wait on mutex for promotion/relaunch.
        }

        const ULONGLONG now = ::GetTickCount64();
        if (now >= deadline) {
            break;
        }
        const DWORD wait_ms = static_cast<DWORD>(std::min<ULONGLONG>(kWaitPollStepMs, deadline - now));
        const DWORD waited = ::WaitForSingleObject(mutex_, wait_ms);
        if (waited == WAIT_OBJECT_0 || waited == WAIT_ABANDONED) {
            owns_mutex_ = true;
            return {SingleInstanceAcquireStatus::ProceedAsPrimary, {}};
        }
        if (waited != WAIT_TIMEOUT) {
            const DWORD err = ::GetLastError();
            release();
            return {
                SingleInstanceAcquireStatus::Failed,
                build_handoff_failure_message(
                    resolved_files,
                    L"Waiting on the single-instance startup lock failed: " + format_win32_error_wide(err)
                )
            };
        }
    }

    release();
    return {
        SingleInstanceAcquireStatus::Failed,
        build_handoff_failure_message(resolved_files, last_detail)
    };
}

bool SingleInstanceGuard::attach_ipc_window(
    HWND notify_hwnd,
    HINSTANCE hinstance,
    UINT notify_msg,
    std::wstring* error_out
) {
    if (!owns_mutex_ || !notify_hwnd || ipc_window_name_.empty()) {
        if (error_out) {
            *error_out = L"Single-instance IPC receiver cannot attach without an active startup lock and window.";
        }
        return false;
    }
    if (ipc_hwnd_) {
        notify_hwnd_ = notify_hwnd;
        notify_msg_ = notify_msg;
        accepting_handoffs_ = true;
        return true;
    }

    HINSTANCE inst = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = &SingleInstanceGuard::ipc_wnd_proc_static;
    wc.hInstance = inst;
    wc.lpszClassName = kIpcWindowClassName;
    if (!::RegisterClassExW(&wc)) {
        const DWORD err = ::GetLastError();
        if (err != ERROR_CLASS_ALREADY_EXISTS) {
            if (error_out) {
                *error_out = L"Failed to register single-instance IPC window class: " + format_win32_error_wide(err);
            }
            return false;
        }
    }

    notify_hwnd_ = notify_hwnd;
    notify_msg_ = notify_msg;
    accepting_handoffs_ = true;

    ipc_hwnd_ = ::CreateWindowExW(
        0,
        kIpcWindowClassName,
        ipc_window_name_.c_str(),
        0,
        0,
        0,
        0,
        0,
        HWND_MESSAGE,
        nullptr,
        inst,
        this
    );
    if (!ipc_hwnd_) {
        const DWORD err = ::GetLastError();
        accepting_handoffs_ = false;
        notify_hwnd_ = nullptr;
        notify_msg_ = 0;
        if (error_out) {
            *error_out = L"Failed to create single-instance IPC receiver window: " + format_win32_error_wide(err);
        }
        return false;
    }
    return true;
}

void SingleInstanceGuard::set_accepting_handoffs(bool accepting) noexcept {
    accepting_handoffs_ = accepting && (ipc_hwnd_ != nullptr);
}

void SingleInstanceGuard::detach_ipc_window() noexcept {
    accepting_handoffs_ = false;
    if (ipc_hwnd_) {
        HWND doomed = ipc_hwnd_;
        ipc_hwnd_ = nullptr;
        ::DestroyWindow(doomed);
    }
    notify_hwnd_ = nullptr;
    notify_msg_ = 0;
}

std::vector<SecondInstanceHandoff> SingleInstanceGuard::take_pending_handoffs() {
    std::vector<SecondInstanceHandoff> out;
    out.reserve(pending_handoffs_.size());
    while (!pending_handoffs_.empty()) {
        out.push_back(std::move(pending_handoffs_.front()));
        pending_handoffs_.pop_front();
    }
    return out;
}

void SingleInstanceGuard::release() noexcept {
    detach_ipc_window();
    if (mutex_) {
        if (owns_mutex_) {
            ::ReleaseMutex(mutex_);
            owns_mutex_ = false;
        }
        ::CloseHandle(mutex_);
        mutex_ = nullptr;
    }
}

LRESULT CALLBACK SingleInstanceGuard::ipc_wnd_proc_static(
    HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam
) {
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        if (cs && cs->lpCreateParams) {
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        }
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    auto* self = reinterpret_cast<SingleInstanceGuard*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    if (!self) {
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    if (msg == WM_NCDESTROY) {
        self->ipc_hwnd_ = nullptr;
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        return 0;
    }
    return self->ipc_wnd_proc(hwnd, msg, wparam, lparam);
}

LRESULT SingleInstanceGuard::ipc_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg != WM_COPYDATA) {
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    const auto* cds = reinterpret_cast<const COPYDATASTRUCT*>(lparam);
    if (!cds || cds->dwData != kCopyDataMagic || !cds->lpData
        || cds->cbData < sizeof(IpcPayloadHeader) || cds->cbData > kMaxTotalPayloadBytes) {
        return 0;
    }

    IpcPayloadHeader hdr{};
    std::memcpy(&hdr, cds->lpData, sizeof(IpcPayloadHeader));
    const bool has_files_flag = (hdr.flags & kFlagHasFiles) != 0u;
    if (hdr.version != kProtocolVersion
        || hdr.reserved != 0u
        || (hdr.flags & ~kFlagHasFiles) != 0u
        || hdr.file_count > kMaxHandoffFiles
        || (has_files_flag != (hdr.file_count > 0u))) {
        return 0;
    }

    const auto* base = static_cast<const uint8_t*>(cds->lpData);
    const size_t total_bytes = static_cast<size_t>(cds->cbData);
    size_t offset = sizeof(IpcPayloadHeader);
    for (uint32_t i = 0; i < hdr.file_count; ++i) {
        if (total_bytes - offset < sizeof(uint32_t)) {
            return 0;
        }
        uint32_t wchar_len = 0;
        std::memcpy(&wchar_len, base + offset, sizeof(uint32_t));
        offset += sizeof(uint32_t);
        if (wchar_len == 0u || wchar_len > kMaxPathWchars) {
            return 0;
        }
        const size_t byte_len = static_cast<size_t>(wchar_len) * sizeof(wchar_t);
        if (total_bytes - offset < byte_len) {
            return 0;
        }
        offset += byte_len;
    }
    if (offset != total_bytes) {
        return 0;
    }

    if (!accepting_handoffs_ || !notify_hwnd_ || notify_msg_ == 0u) {
        return kHandoffClosing;
    }

    SecondInstanceHandoff handoff{};
    handoff.file_paths.reserve(hdr.file_count);
    offset = sizeof(IpcPayloadHeader);
    for (uint32_t i = 0; i < hdr.file_count; ++i) {
        uint32_t wchar_len = 0;
        std::memcpy(&wchar_len, base + offset, sizeof(uint32_t));
        offset += sizeof(uint32_t);
        std::wstring path_w(static_cast<size_t>(wchar_len), L'\0');
        const size_t byte_len = static_cast<size_t>(wchar_len) * sizeof(wchar_t);
        std::memcpy(path_w.data(), base + offset, byte_len);
        offset += byte_len;
        if (path_w.find(L'\0') != std::wstring::npos) {
            return 0;
        }
        handoff.file_paths.emplace_back(std::move(path_w));
    }

    pending_handoffs_.push_back(std::move(handoff));
    if (!::PostMessageW(notify_hwnd_, notify_msg_, 0, 0)) {
        pending_handoffs_.pop_back();
        return 0;
    }
    return kHandoffAccepted;
}

} // namespace cn::app
