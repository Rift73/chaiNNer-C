#include "platform/source_file_watcher.hpp"
#include "platform/editor_window_messages.hpp"

#include "atomic_file.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <system_error>
#include <thread>
#include <utility>

namespace cn::app {

bool WindowsPathLess::operator()(std::wstring_view a, std::wstring_view b) const {
    return ::CompareStringOrdinal(a.data(), static_cast<int>(a.size()),
        b.data(), static_cast<int>(b.size()), TRUE) == CSTR_LESS_THAN;
}

namespace {

// Match chokidar's atomic-write grace period and awaitWriteFinish defaults.
constexpr uint64_t kPollMs = 100;
constexpr uint64_t kWriteStabilityMs = 2000;
constexpr ULONG_PTR kConfigure = 0;

void log_watch_error(DWORD error) {
    const auto message = L"Source file watcher: Windows error " + std::to_wstring(error) + L"\n";
    ::OutputDebugStringW(message.c_str());
}

struct ObservedFile {
    DWORD size_high;
    DWORD size_low;
    DWORD write_high;
    DWORD write_low;
    bool operator==(const ObservedFile&) const = default;
};

struct FileWatch {
    WatchedSourceFile file;
    uint64_t next_check = 0;
    uint64_t stable_since = 0;
    std::optional<ObservedFile> observed{};
};

using DirectoryPaths = std::map<std::wstring, FileWatch, WindowsPathLess>;

struct DirectoryWatch {
    explicit DirectoryWatch(HANDLE handle) : handle(handle) {}
    ~DirectoryWatch() { ::CloseHandle(handle); }

    bool arm() {
        io = {};
        constexpr DWORD flags = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_SIZE
            | FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_CREATION;
        if (::ReadDirectoryChangesW(handle, buffer.data(), static_cast<DWORD>(buffer.size()),
                FALSE, flags, nullptr, &io, nullptr)) return true;
        return ::GetLastError() == ERROR_IO_PENDING;
    }

    HANDLE handle;
    DirectoryPaths files;
    OVERLAPPED io{};
    // The API requires DWORD alignment and supports at most 64 KiB on network shares.
    alignas(DWORD) std::array<std::byte, 64 * 1024> buffer{};
    bool cancelled = false;
};

} // namespace

struct SourceFileWatcher::Impl {
    explicit Impl(HWND target) : window(target) {}
    ~Impl() {
        stop();
        if (port) ::CloseHandle(port);
    }

    bool start() {
        port = ::CreateIoCompletionPort(INVALID_HANDLE_VALUE, nullptr, 0, 1);
        if (!port) {
            log_watch_error(::GetLastError());
            return false;
        }
        try {
            worker = std::thread([this] { run(); });
        } catch (const std::system_error&) {
            ::OutputDebugStringW(L"Unable to start the source file watcher thread.\n");
            return false;
        }
        return true;
    }

    void configure(std::vector<WatchedSourceFile> files) {
        std::lock_guard lock(mailbox);
        desired = std::move(files);
        if (!config_posted) config_posted = ::PostQueuedCompletionStatus(port, 0, kConfigure, nullptr) != FALSE;
    }

    void stop() {
        if (!worker.joinable()) return;
        stopping.store(true);
        ::PostQueuedCompletionStatus(port, 0, kConfigure, nullptr);
        ::CancelSynchronousIo(worker.native_handle());
        worker.join();
    }

    std::unordered_map<uint64_t, SourceFileChange> take_changes() {
        std::lock_guard lock(mailbox);
        changes_posted = false;
        return std::exchange(changes, {});
    }

    void publish(uint64_t id, bool settling) {
        std::lock_guard lock(mailbox);
        if (stopping.load()) return;
        auto& change = changes[id];
        // Keep the start even if the UI receives it together with the settled event.
        change.started |= settling;
        change.settling = settling;
        if (!changes_posted) changes_posted = ::PostMessageW(window, kSourceFileChangedMessage, 0, 0) != FALSE;
    }

    void mark_changed(FileWatch& file, uint64_t now) {
        if (file.next_check == 0) {
            pending.emplace(file.file.id, &file);
            publish(file.file.id, true);
        }
        file.stable_since = now;
        file.next_check = now + kPollMs;
    }

    void settle(uint64_t now) {
        for (auto it = pending.begin(); it != pending.end() && !stopping.load();) {
            auto& file = *it->second;
            if (file.next_check > now) {
                ++it;
                continue;
            }
            WIN32_FILE_ATTRIBUTE_DATA attrs{};
            const bool exists = ::GetFileAttributesExW(file.file.path.c_str(), GetFileExInfoStandard, &attrs) != FALSE;
            const DWORD error = exists ? ERROR_SUCCESS : ::GetLastError();
            const bool removed = (exists && (attrs.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0)
                || error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND;
            if (exists && !removed) {
                const ObservedFile current{attrs.nFileSizeHigh, attrs.nFileSizeLow,
                    attrs.ftLastWriteTime.dwHighDateTime, attrs.ftLastWriteTime.dwLowDateTime};
                if (file.observed && *file.observed != current) file.stable_since = now;
                file.observed = current;
            }
            if (!removed && now - file.stable_since < kWriteStabilityMs) {
                file.next_check = now + kPollMs;
                ++it;
                continue;
            }
            file.next_check = 0;
            file.observed.reset();
            publish(file.file.id, false);
            it = pending.erase(it);
        }
    }

    DWORD wait_timeout() const {
        uint64_t earliest = 0;
        for (const auto& [_, file] : pending) {
            if (earliest == 0 || file->next_check < earliest) earliest = file->next_check;
        }
        if (earliest == 0) return INFINITE;
        const uint64_t now = ::GetTickCount64();
        return earliest > now ? static_cast<DWORD>(earliest - now) : 0;
    }

    void retire(DirectoryWatch& directory) {
        for (const auto& [_, file] : directory.files) pending.erase(file.file.id);
        directory.cancelled = true;
        // The completion still owns the OVERLAPPED, buffer and completion key.
        ::CancelIoEx(directory.handle, &directory.io);
    }

    void update_directories() {
        std::vector<WatchedSourceFile> files;
        {
            std::lock_guard lock(mailbox);
            config_posted = false;
            files = std::move(desired);
        }
        std::map<std::wstring, DirectoryPaths, WindowsPathLess> grouped;
        for (auto& file : files) {
            const std::filesystem::path path(file.path);
            file.path = cn::files::write_path(path).native();
            grouped[path.parent_path().native()].try_emplace(path.filename().native(), FileWatch{std::move(file)});
        }
        for (auto it = active.begin(); it != active.end();) {
            auto& directory = *it->second;
            const auto next = grouped.find(it->first);
            if (next == grouped.end()) {
                retire(directory);
                it = active.erase(it);
                continue;
            }
            auto& desired_files = next->second;
            for (auto current = directory.files.begin(); current != directory.files.end();) {
                const auto desired_file = desired_files.find(current->first);
                if (desired_file != desired_files.end() && desired_file->second.file.id == current->second.file.id) {
                    desired_files.erase(desired_file);
                    ++current;
                } else {
                    pending.erase(current->second.file.id);
                    current = directory.files.erase(current);
                }
            }
            directory.files.merge(desired_files);
            grouped.erase(next);
            ++it;
        }
        for (auto& [path, files_in_directory] : grouped) {
            if (stopping.load()) break;
            const auto native_dir = cn::files::write_path(std::filesystem::path(path));
            const HANDLE handle = ::CreateFileW(native_dir.c_str(), FILE_LIST_DIRECTORY,
                FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OVERLAPPED, nullptr);
            if (handle == INVALID_HANDLE_VALUE) {
                if (!stopping.load()) log_watch_error(::GetLastError());
                continue;
            }
            auto directory = std::make_unique<DirectoryWatch>(handle);
            auto* key = directory.get();
            if (!::CreateIoCompletionPort(handle, port, reinterpret_cast<ULONG_PTR>(key), 0) || !directory->arm()) {
                if (!stopping.load()) log_watch_error(::GetLastError());
                continue;
            }
            directory->files = std::move(files_in_directory);
            outstanding.emplace(key, std::move(directory));
            active.emplace(path, key);
        }
    }

    void complete(DirectoryWatch& directory, DWORD bytes, DWORD error) {
        if (directory.cancelled) {
            outstanding.erase(&directory);
            return;
        }
        const uint64_t now = ::GetTickCount64();
        if (error == ERROR_SUCCESS && bytes != 0) {
            constexpr DWORD name_offset = offsetof(FILE_NOTIFY_INFORMATION, FileName);
            for (DWORD offset = 0; bytes - offset >= name_offset;) {
                const auto& entry = *reinterpret_cast<const FILE_NOTIFY_INFORMATION*>(directory.buffer.data() + offset);
                if (entry.FileNameLength > bytes - offset - name_offset) break;
                const std::wstring_view name(entry.FileName, entry.FileNameLength / sizeof(wchar_t));
                if (const auto file = directory.files.find(name); file != directory.files.end()) {
                    mark_changed(file->second, now);
                }
                if (entry.NextEntryOffset < name_offset || entry.NextEntryOffset > bytes - offset) break;
                offset += entry.NextEntryOffset;
            }
        } else {
            // After a lost batch, revalidate only the registered source paths.
            for (auto& [_, file] : directory.files) mark_changed(file, now);
        }
        if (directory.arm()) return;
        log_watch_error(::GetLastError());
        for (const auto& [_, file] : directory.files) {
            if (pending.erase(file.file.id)) publish(file.file.id, false);
        }
        std::erase_if(active, [&directory](const auto& pair) { return pair.second == &directory; });
        outstanding.erase(&directory);
    }

    void run() {
        for (;;) {
            if (stopping.load()) {
                for (const auto& [_, directory] : active) retire(*directory);
                active.clear();
                if (outstanding.empty()) return;
            }
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            OVERLAPPED* io = nullptr;
            const BOOL ok = ::GetQueuedCompletionStatus(port, &bytes, &key, &io, wait_timeout());
            const DWORD error = ok ? ERROR_SUCCESS : ::GetLastError();
            if (io) {
                auto& directory = *reinterpret_cast<DirectoryWatch*>(key);
                // Shutdown may have been requested while the worker waited for this completion.
                if (stopping.load() && !directory.cancelled) {
                    for (const auto& [_, file] : directory.files) pending.erase(file.file.id);
                    std::erase_if(active, [&directory](const auto& pair) { return pair.second == &directory; });
                    outstanding.erase(&directory);
                } else {
                    complete(directory, bytes, error);
                }
            } else if (ok && key == kConfigure && !stopping.load()) {
                update_directories();
            }
            settle(::GetTickCount64());
        }
    }

    HWND window;
    HANDLE port = nullptr;
    std::thread worker;
    std::atomic<bool> stopping{false};
    std::mutex mailbox;
    std::vector<WatchedSourceFile> desired;
    std::unordered_map<uint64_t, SourceFileChange> changes;
    bool config_posted = false;
    bool changes_posted = false;

    // Worker-owned. Retired watches remain here until their cancellations complete.
    std::map<DirectoryWatch*, std::unique_ptr<DirectoryWatch>> outstanding;
    std::map<std::wstring, DirectoryWatch*, WindowsPathLess> active;
    std::unordered_map<uint64_t, FileWatch*> pending;
};

SourceFileWatcher::SourceFileWatcher() = default;
SourceFileWatcher::~SourceFileWatcher() = default;

void SourceFileWatcher::set_files(HWND window, std::vector<WatchedSourceFile> files) {
    if (!impl_) {
        if (files.empty() || !window) return;
        auto impl = std::make_unique<Impl>(window);
        if (!impl->start()) return;
        impl_ = std::move(impl);
    }
    impl_->configure(std::move(files));
}

std::unordered_map<uint64_t, SourceFileChange> SourceFileWatcher::take_changes() {
    return impl_ ? impl_->take_changes() : std::unordered_map<uint64_t, SourceFileChange>{};
}

void SourceFileWatcher::stop() {
    impl_.reset();
}

} // namespace cn::app
