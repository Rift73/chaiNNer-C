/* Atomic file writes (GPL-3.0); see native/include/atomic_file.hpp. */
#include "atomic_file.hpp"

#include "file_handle.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <chrono>
#include <cstring>
#include <cwchar>
#include <string>
#include <vector>

#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <share.h>
#endif
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace cn::files {
namespace {

constexpr size_t block = size_t(1) << 20;

std::atomic<uint64_t> sequence{0};

#ifdef _WIN32
// Whether Windows takes paths past MAX_PATH in this process (the LongPathsEnabled setting and a long-path-aware
// manifest), as the libraries handed a temporary file's name see it.
bool long_paths() {
    using Query = BOOLEAN(NTAPI *)();
    static const bool enabled = [] {
        const auto query =
            reinterpret_cast<Query>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlAreLongPathsEnabled"));
        return query && query();
    }();
    return enabled;
}

// path made absolute as Windows does (GetFullPathNameW); as given when that fails.
std::wstring full(const std::filesystem::path &path) {
    const DWORD size = GetFullPathNameW(path.c_str(), 0, nullptr, nullptr);
    std::wstring text(size, L'\0');
    const DWORD written = size ? GetFullPathNameW(path.c_str(), size, text.data(), nullptr) : 0;
    if (!written || written >= size) return path.native();
    text.resize(written);
    return text;
}

// path in the \\?\ form (\\?\UNC\ for a share) once its full path reaches MAX_PATH, which every Windows call takes
// whatever the long-path setting; as given when shorter or already in a device form.
std::filesystem::path extended(const std::filesystem::path &path) {
    const std::wstring &text = path.native();
    if (text.starts_with(L"\\\\?\\") || text.starts_with(L"\\\\.\\")) return path;
    const std::wstring absolute = full(path);
    if (absolute.size() < MAX_PATH) return path;
    if (absolute.starts_with(L"\\\\")) return std::filesystem::path(L"\\\\?\\UNC\\" + absolute.substr(2));
    return std::filesystem::path(L"\\\\?\\" + absolute);
}

// A file opened for reading with the sharing Python's open(path, "rb") grants; invalid when it cannot be opened (a
// missing file or a folder).
class Reader {
public:
    explicit Reader(const std::filesystem::path &path)
        : handle_(CreateFileW(extended(path).c_str(), GENERIC_READ,
                              FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr)) {}
    Reader(const Reader &) = delete;
    Reader &operator=(const Reader &) = delete;
    ~Reader() {
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
    }
    // The file's size, or -1 when it cannot be read.
    int64_t size() const {
        LARGE_INTEGER size;
        return handle_ != INVALID_HANDLE_VALUE && GetFileSizeEx(handle_, &size) ? size.QuadPart : -1;
    }
    // The next n bytes; false at a read error or an early end.
    bool read(uint8_t *out, size_t n) const {
        while (n) {
            DWORD got = 0;
            if (!ReadFile(handle_, out, DWORD(std::min(n, block)), &got, nullptr) || !got) return false;
            out += got;
            n -= got;
        }
        return true;
    }

private:
    HANDLE handle_;
};
#else
// A file opened for reading as Python's open(path, "rb") opens it, without blocking on a FIFO; only a regular file has
// a size, so a folder or a device reads as one that cannot be read.
class Reader {
public:
    explicit Reader(const std::filesystem::path &path) : file_(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)) {}
    // The file's size, or -1 when it cannot be read.
    int64_t size() const {
        struct stat status;
        return file_.valid() && fstat(file_.handle, &status) == 0 && S_ISREG(status.st_mode) ? int64_t(status.st_size)
                                                                                              : -1;
    }
    // The next n bytes; false at a read error or an early end.
    bool read(uint8_t *out, size_t n) const {
        while (n) {
            const ssize_t got = ::read(file_.handle, out, std::min(n, block));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            out += got;
            n -= size_t(got);
        }
        return true;
    }

private:
    Handle file_;
};
#endif

// Whether `final` holds exactly `data`: the size first, then 1 MiB blocks; false when it cannot be read.
bool holds(const std::filesystem::path &final, std::span<const uint8_t> data) {
    const Reader file(final);
    if (file.size() != int64_t(data.size())) return false;
    std::vector<uint8_t> buffer(std::min(data.size(), block));
    for (size_t done = 0; done < data.size();) {
        const size_t n = std::min(data.size() - done, block);
        if (!file.read(buffer.data(), n) || std::memcmp(buffer.data(), data.data() + done, n) != 0) return false;
        done += n;
    }
    return true;
}

// Whether two files hold the same bytes, compared as holds() compares; false when either cannot be read.
bool same_bytes(const std::filesystem::path &a, const std::filesystem::path &b) {
    const Reader first(a), second(b);
    const int64_t size = first.size();
    if (size < 0 || second.size() != size) return false;
    std::vector<uint8_t> x(size_t(std::min<int64_t>(size, int64_t(block)))), y(x.size());
    for (int64_t done = 0; done < size;) {
        const size_t n = size_t(std::min<int64_t>(size - done, int64_t(block)));
        if (!first.read(x.data(), n) || !second.read(y.data(), n) || std::memcmp(x.data(), y.data(), n) != 0)
            return false;
        done += int64_t(n);
    }
    return true;
}

#ifdef _WIN32
// Whether Windows can create a file of this name: 1 to 255 UTF-16 units, no control character and none of
// <>:"/\|?* (wildcards to a search, so the name must never reach one).
bool valid_name(const std::wstring &name) {
    return !name.empty() && name.size() <= 255 && std::none_of(name.begin(), name.end(), [](wchar_t c) {
               return c < 32 || std::wcschr(L"<>:\"/\\|?*", c) != nullptr;
           });
}

// The temporary name for sequence number `seq`:
// `<final>.chainner-c-<pid>-<seq>.tmp`; `.cnc-<pid>-<seq>.tmp` in final's folder where that name would pass the
// 255-unit name limit or, with long paths off, MAX_PATH. In the \\?\ form once its full path reaches MAX_PATH.
// The short name only for a valid final name (valid_name()): an invalid one keeps the long name, whose creation then
// fails as open(final, "wb") fails, before anything is written.
std::filesystem::path temporary_candidate(const std::filesystem::path &final, uint64_t seq) {
    const std::wstring tail = std::to_wstring(GetCurrentProcessId()) + L"-" + std::to_wstring(seq) + L".tmp";
    const std::filesystem::path named(final.native() + L".chainner-c-" + tail);
    if (!valid_name(final.filename().native()) ||
        (named.filename().native().size() <= 255 && (long_paths() || full(named).size() < MAX_PATH)))
        return extended(named);
    return extended(final.parent_path() / (L".cnc-" + tail));
}

// temporary_candidate(), skipping a name some file already has (another process's leftover with this process's id):
// this process never overwrites or deletes a file it did not create.
std::filesystem::path temporary_name(const std::filesystem::path &final) {
    for (;;) {
        std::filesystem::path name = temporary_candidate(final, sequence.fetch_add(1));
        if (GetFileAttributesW(name.c_str()) == INVALID_FILE_ATTRIBUTES) return name;
    }
}
#else
// Whether Linux can create a file of this name: 1 to 255 bytes (NAME_MAX), no slash and no NUL.
bool valid_name(const std::string &name) {
    return !name.empty() && name.size() <= 255 && name.find('/') == std::string::npos &&
           name.find('\0') == std::string::npos;
}

// The temporary name for sequence number `seq`:
// `<final>.chainner-c-<pid>-<seq>.tmp`; `.cnc-<pid>-<seq>.tmp` in final's folder where that name would pass the
// 255-byte name limit. Linux has no long-path switch or \\?\ form: a path past PATH_MAX fails as open(final, "wb")
// fails. The short name only for a valid final name (valid_name()), as on Windows.
std::filesystem::path temporary_candidate(const std::filesystem::path &final, uint64_t seq) {
    const std::string tail = std::to_string(getpid()) + "-" + std::to_string(seq) + ".tmp";
    const std::filesystem::path named(final.native() + ".chainner-c-" + tail);
    if (!valid_name(final.filename().native()) || named.filename().native().size() <= 255) return named;
    return final.parent_path() / (".cnc-" + tail);
}

// temporary_candidate(), skipping a name some file already has (another process's leftover with this process's id):
// this process never overwrites or deletes a file it did not create.
std::filesystem::path temporary_name(const std::filesystem::path &final) {
    for (;;) {
        std::filesystem::path name = temporary_candidate(final, sequence.fetch_add(1));
        struct stat status;
        if (lstat(name.c_str(), &status) != 0) return name;
    }
}
#endif

std::string describe(int error, bool windows) {
    return (windows ? "Windows error " : "errno ") + std::to_string(error) + " writing a file";
}

#ifdef _WIN32
// The errno the CRT gives a Windows error (the UCRT's _dosmaperr table, errno.cpp), as open() reports a failed
// CreateFileW; 0 for one the table lacks, where the CRT falls back to EINVAL.
int errno_of(DWORD error) {
    struct Entry {
        DWORD error;
        int errno_value;
    };
    static constexpr Entry table[] = {
        {ERROR_INVALID_FUNCTION, EINVAL},  {ERROR_FILE_NOT_FOUND, ENOENT},      {ERROR_PATH_NOT_FOUND, ENOENT},
        {ERROR_TOO_MANY_OPEN_FILES, EMFILE}, {ERROR_ACCESS_DENIED, EACCES},     {ERROR_INVALID_HANDLE, EBADF},
        {ERROR_ARENA_TRASHED, ENOMEM},     {ERROR_NOT_ENOUGH_MEMORY, ENOMEM},   {ERROR_INVALID_BLOCK, ENOMEM},
        {ERROR_BAD_ENVIRONMENT, E2BIG},    {ERROR_BAD_FORMAT, ENOEXEC},         {ERROR_INVALID_ACCESS, EINVAL},
        {ERROR_INVALID_DATA, EINVAL},      {ERROR_INVALID_DRIVE, ENOENT},       {ERROR_CURRENT_DIRECTORY, EACCES},
        {ERROR_NOT_SAME_DEVICE, EXDEV},    {ERROR_NO_MORE_FILES, ENOENT},       {ERROR_LOCK_VIOLATION, EACCES},
        {ERROR_BAD_NETPATH, ENOENT},       {ERROR_NETWORK_ACCESS_DENIED, EACCES}, {ERROR_BAD_NET_NAME, ENOENT},
        {ERROR_FILE_EXISTS, EEXIST},       {ERROR_CANNOT_MAKE, EACCES},         {ERROR_FAIL_I24, EACCES},
        {ERROR_INVALID_PARAMETER, EINVAL}, {ERROR_NO_PROC_SLOTS, EAGAIN},       {ERROR_DRIVE_LOCKED, EACCES},
        {ERROR_BROKEN_PIPE, EPIPE},        {ERROR_DISK_FULL, ENOSPC},           {ERROR_INVALID_TARGET_HANDLE, EBADF},
        {ERROR_WAIT_NO_CHILDREN, ECHILD},  {ERROR_CHILD_NOT_COMPLETE, ECHILD},  {ERROR_DIRECT_ACCESS_HANDLE, EBADF},
        {ERROR_NEGATIVE_SEEK, EINVAL},     {ERROR_SEEK_ON_DEVICE, EACCES},      {ERROR_DIR_NOT_EMPTY, ENOTEMPTY},
        {ERROR_NOT_LOCKED, EACCES},        {ERROR_BAD_PATHNAME, ENOENT},        {ERROR_MAX_THRDS_REACHED, EAGAIN},
        {ERROR_LOCK_FAILED, EACCES},       {ERROR_ALREADY_EXISTS, EEXIST},      {ERROR_FILENAME_EXCED_RANGE, ENOENT},
        {ERROR_NESTING_NOT_ALLOWED, EAGAIN}, {ERROR_NOT_ENOUGH_QUOTA, ENOMEM},
        {ERROR_INVALID_NAME, EINVAL}, // not in the table: the CRT's EINVAL fallback, as open() reports it
    };
    for (const Entry &entry : table)
        if (entry.error == error) return entry.errno_value;
    if (error >= ERROR_WRITE_PROTECT && error <= ERROR_SHARING_BUFFER_EXCEEDED) return EACCES;
    if (error >= ERROR_INVALID_STARTING_CODESEG && error <= ERROR_INFLOOP_IN_RELOC_CHAIN) return ENOEXEC;
    return 0;
}

// A failed Windows call on the final path: open()'s errno where the CRT maps the error, else the Windows error.
FileError os_error(DWORD error, const std::filesystem::path &final) {
    const int mapped = errno_of(error);
    return mapped ? FileError(mapped, false, final) : FileError(int(error), true, final);
}

// Renames `from` onto `to` by a DELETE handle on `from` with POSIX semantics: the name moves at once, also over a file
// other programs hold open sharing delete (an antivirus, the indexer, a thumbnailer, cloud sync; they keep reading the
// old bytes), while a holder that does not share delete still keeps the file. Both names in the \\?\ form past
// MAX_PATH. 0, or the Windows error.
DWORD rename_by_handle(const std::filesystem::path &from, const std::filesystem::path &to) {
    const std::wstring name = extended(to).native();
    std::vector<uint8_t> buffer(offsetof(FILE_RENAME_INFO, FileName) + (name.size() + 1) * sizeof(wchar_t));
    auto *info = reinterpret_cast<FILE_RENAME_INFO *>(buffer.data());
    info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
    info->RootDirectory = nullptr;
    info->FileNameLength = DWORD(name.size() * sizeof(wchar_t));
    std::memcpy(info->FileName, name.c_str(), name.size() * sizeof(wchar_t));
    const Handle file(CreateFileW(extended(from).c_str(), DELETE | SYNCHRONIZE,
                                  FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0,
                                  nullptr));
    if (!file.valid()) return GetLastError();
    return SetFileInformationByHandle(file.handle, FileRenameInfoEx, info, DWORD(buffer.size())) ? 0 : GetLastError();
}

// attempt() (0, or a Windows error) again while it fails with access denied or a sharing violation (a scanner holding a
// file a moment, a rename racing another), for up to 250 ms. 0, or the last Windows error.
template <class Attempt> DWORD retrying(Attempt attempt) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    for (;;) {
        const DWORD error = attempt();
        if ((error != ERROR_ACCESS_DENIED && error != ERROR_SHARING_VIOLATION) ||
            std::chrono::steady_clock::now() >= deadline)
            return error;
        Sleep(10);
    }
}

// rename_by_handle(), or MoveFileExW(MOVEFILE_REPLACE_EXISTING) where the volume or Windows lacks POSIX renames (FAT,
// exFAT, some network shares, Windows before 10 1607), retrying(). 0, or the last Windows error.
DWORD replace(const std::filesystem::path &from, const std::filesystem::path &to) {
    return retrying([&] {
        const DWORD error = rename_by_handle(from, to);
        if (error != ERROR_INVALID_PARAMETER && error != ERROR_NOT_SUPPORTED) return error;
        return MoveFileExW(extended(from).c_str(), extended(to).c_str(), MOVEFILE_REPLACE_EXISTING) ? DWORD(0)
                                                                                                   : GetLastError();
    });
}

// open(final, "wb") refuses a folder and a read-only, hidden or system file (CREATE_ALWAYS names neither attribute)
// with EACCES before it writes anything; so does this, before any temporary file and again before the rename (which
// would replace a hidden or system file and drop its attributes).
void refuse_unwritable(const std::filesystem::path &final) {
    const DWORD attributes = GetFileAttributesW(extended(final).c_str());
    constexpr DWORD refused =
        FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM;
    if (attributes != INVALID_FILE_ATTRIBUTES && attributes & refused) throw FileError(EACCES, false, final);
}

// Whether given is the 8.3 short name of the file at path (the long, normalized path a handle on it gave), which a
// rename to given would make the file's long name. Never a search with given: the short form of path is built from
// the file's own names.
bool short_name_of(const std::wstring &given, const std::wstring &path) {
    const DWORD size = GetShortPathNameW(path.c_str(), nullptr, 0);
    std::wstring text(size, L'\0');
    const DWORD written = size ? GetShortPathNameW(path.c_str(), text.data(), size) : 0;
    if (!written || written >= size) return false;
    text.resize(written);
    const std::wstring short_name = std::filesystem::path(text).filename().native();
    return CompareStringOrdinal(given.c_str(), int(given.size()), short_name.c_str(), int(short_name.size()), TRUE) ==
           CSTR_EQUAL;
}

// final with the name its existing file has on disk, which open(final, "wb") keeps: the case, and the long name for
// an 8.3 short one; read from a handle on that very file (never a search, to which ? * < > are wildcards). As given
// when no file has it, or when the handle's name is neither the given one in another case nor the long name of a
// given short one (a file another writer replaced meanwhile lives on under its file id in \$Extend\$Deleted).
std::filesystem::path on_disk(const std::filesystem::path &final) {
    std::wstring name(MAX_PATH, L'\0');
    const Handle file(CreateFileW(extended(final).c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                                  nullptr));
    if (!file.valid()) return final;
    DWORD size = GetFinalPathNameByHandleW(file.handle, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED);
    if (size >= name.size()) {
        name.resize(size);
        size = GetFinalPathNameByHandleW(file.handle, name.data(), DWORD(name.size()), FILE_NAME_NORMALIZED);
    }
    if (!size || size >= name.size()) return final;
    name.resize(size);
    const std::wstring given = final.filename().native(), found = std::filesystem::path(name).filename().native();
    if (CompareStringOrdinal(given.c_str(), int(given.size()), found.c_str(), int(found.size()), TRUE) != CSTR_EQUAL &&
        !short_name_of(given, name))
        return final;
    std::filesystem::path spelled = final;
    spelled.replace_filename(found);
    return spelled;
}
#else
// open(final, "wb") refuses a folder (EISDIR) and a file this process may not write (EACCES, or EROFS or ETXTBSY)
// before it writes anything; so does this, before any temporary file and again before the rename, which would replace
// such a file. Both follow a link, as open() does. Linux has no hidden or system attribute and no case to keep.
void refuse_unwritable(const std::filesystem::path &final) {
    struct stat status;
    if (stat(final.c_str(), &status) != 0) return;
    if (S_ISDIR(status.st_mode)) throw FileError(EISDIR, false, final);
    if (faccessat(AT_FDCWD, final.c_str(), W_OK, AT_EACCESS) != 0 && errno != ENOENT) throw FileError(errno, false, final);
}
#endif

} // namespace

std::filesystem::path write_path(const std::filesystem::path &path) {
#ifdef _WIN32
    return extended(path);
#else
    return path;
#endif
}

FileError::FileError(int error, bool windows, std::filesystem::path path)
    : std::runtime_error(describe(error, windows)), error_(error), windows_(windows), path_(std::move(path)) {}

AtomicTarget::AtomicTarget(std::filesystem::path final) : final_(std::move(final)), temp_(temporary_name(final_)) {}

AtomicTarget::~AtomicTarget() { abandon(); }

bool AtomicTarget::commit() {
    if (state_ != State::open) throw std::logic_error("The temporary file was already committed or abandoned");
    if (same_bytes(temp_, final_)) {
        // A temporary file another program still holds stays abandoned: a later abandon() or the destructor deletes it.
#ifdef _WIN32
        state_ = DeleteFileW(temp_.c_str()) ? State::committed : State::abandoned;
#else
        state_ = unlink(temp_.c_str()) == 0 ? State::committed : State::abandoned;
#endif
        return false;
    }
    rename();
    return true;
}

bool AtomicTarget::commit_or_keep() {
    keep_failed_ = true;
    return commit();
}

#ifdef _WIN32
void AtomicTarget::check() const {
    refuse_unwritable(final_);
    // The DELETE access the rename needs, of the file itself (a link, not its target), as the rename replaces it.
    const DWORD error = retrying([&] {
        const HANDLE handle =
            CreateFileW(extended(final_).c_str(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                        nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (handle == INVALID_HANDLE_VALUE) return GetLastError();
        CloseHandle(handle);
        return DWORD(0);
    });
    if (error && error != ERROR_FILE_NOT_FOUND) throw os_error(error, final_);
}
#else
void AtomicTarget::check() const {
    refuse_unwritable(final_);
    // The rename replaces the file itself (a link, not its target), which needs write and search access to its folder;
    // a final name in a missing folder fails as ENOENT, as on Windows, and one not there yet passes.
    struct stat status;
    const std::filesystem::path folder = final_.has_parent_path() ? final_.parent_path() : std::filesystem::path(".");
    if (lstat(final_.c_str(), &status) != 0) {
        const int error = errno;
        if (error == ENOENT && stat(folder.c_str(), &status) == 0) return;
        throw FileError(error, false, final_);
    }
    if (faccessat(AT_FDCWD, folder.c_str(), W_OK | X_OK, AT_EACCESS) != 0) throw FileError(errno, false, final_);
}
#endif

void AtomicTarget::abandon() noexcept {
    if (state_ == State::committed || state_ == State::kept) return;
#ifdef _WIN32
    DeleteFileW(temp_.c_str());
#else
    unlink(temp_.c_str());
#endif
    state_ = State::abandoned;
}

// A failed rename: the temporary file is deleted (kept for commit_or_keep), or for a move it goes back to `source`;
// where that fails too it stays as the temporary file (kept), so a failed move never loses the file.
void AtomicTarget::undo(const std::filesystem::path *source) noexcept {
    if (!source) {
        if (keep_failed_) state_ = State::kept;
        else abandon();
        return;
    }
#ifdef _WIN32
    const bool restored = MoveFileExW(temp_.c_str(), extended(*source).c_str(), MOVEFILE_COPY_ALLOWED) != 0;
#else
    bool restored = ::rename(temp_.c_str(), source->c_str()) == 0;
    if (!restored && errno == EXDEV) {
        std::error_code error;
        restored = std::filesystem::copy_file(temp_, *source, error) && unlink(temp_.c_str()) == 0;
    }
#endif
    state_ = restored ? State::abandoned : State::kept;
}

#ifdef _WIN32
void AtomicTarget::rename(const std::filesystem::path *source) {
    try {
        refuse_unwritable(final_);
    } catch (const FileError &) {
        undo(source);
        throw;
    }
    if (const DWORD error = replace(temp_, on_disk(final_))) {
        undo(source);
        throw os_error(error, final_);
    }
    state_ = State::committed;
}

bool write_atomic(const std::filesystem::path &final, std::span<const uint8_t> data, bool durable) {
    if (holds(final, data)) return false;
    refuse_unwritable(final);
    AtomicTarget target(final);
    // The CRT's low-level I/O as Python's open(final, "wb") uses it, so its errno is the one Python reports; never
    // over an existing file.
    int fd = -1;
    if (const errno_t error = _wsopen_s(&fd, target.temp().c_str(),
                                        _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY | _O_NOINHERIT, _SH_DENYNO,
                                        _S_IREAD | _S_IWRITE))
        throw FileError(error, false, final);
    for (size_t done = 0; done < data.size();) {
        const int written = _write(fd, data.data() + done, unsigned(std::min(data.size() - done, size_t(1) << 30)));
        if (written <= 0) {
            const int error = errno;
            _close(fd);
            throw FileError(error, false, final);
        }
        done += size_t(written);
    }
    if (durable && _commit(fd) != 0) {
        const int error = errno;
        _close(fd);
        throw FileError(error, false, final);
    }
    if (_close(fd) != 0) throw FileError(errno, false, final);
    target.rename();
    return true;
}

bool move_atomic(const std::filesystem::path &source, const std::filesystem::path &final) {
    if (same_bytes(source, final)) return false;
    refuse_unwritable(final);
    AtomicTarget target(final);
    // A rename on one volume; across volumes MoveFileExW copies the file and deletes the source.
    if (!MoveFileExW(extended(source).c_str(), target.temp().c_str(), MOVEFILE_COPY_ALLOWED))
        throw os_error(GetLastError(), final);
    target.rename(&source);
    return true;
}
#else
void AtomicTarget::rename(const std::filesystem::path *source) {
    try {
        refuse_unwritable(final_);
    } catch (const FileError &) {
        undo(source);
        throw;
    }
    // The file replaced keeps its permission bits, as open(final, "wb") keeps them (a new file takes the umask's).
    struct stat status;
    const bool replaced = stat(final_.c_str(), &status) == 0 && S_ISREG(status.st_mode);
    if ((replaced && chmod(temp_.c_str(), status.st_mode & 07777) != 0) || ::rename(temp_.c_str(), final_.c_str()) != 0) {
        const int error = errno;
        undo(source);
        throw FileError(error, false, final_);
    }
    state_ = State::committed;
}

bool write_atomic(const std::filesystem::path &final, std::span<const uint8_t> data, bool durable) {
    if (holds(final, data)) return false;
    refuse_unwritable(final);
    AtomicTarget target(final);
    // open() and write() as Python's open(final, "wb") uses them, so their errno is the one Python reports; never over
    // an existing file.
    const int fd = open(target.temp().c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) throw FileError(errno, false, final);
    for (size_t done = 0; done < data.size();) {
        const ssize_t written = write(fd, data.data() + done, std::min(data.size() - done, size_t(1) << 30));
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) {
            const int error = written < 0 ? errno : EIO;
            close(fd);
            throw FileError(error, false, final);
        }
        done += size_t(written);
    }
    if (durable && fsync(fd) != 0) {
        const int error = errno;
        close(fd);
        throw FileError(error, false, final);
    }
    if (close(fd) != 0) throw FileError(errno, false, final);
    target.rename();
    return true;
}

bool move_atomic(const std::filesystem::path &source, const std::filesystem::path &final) {
    if (same_bytes(source, final)) return false;
    refuse_unwritable(final);
    AtomicTarget target(final);
    // A rename on one file system; across file systems a copy, then the source is deleted. As MoveFileExW with
    // MOVEFILE_COPY_ALLOWED, a source that cannot be deleted after its copy stays for its owner.
    if (::rename(source.c_str(), target.temp().c_str()) != 0) {
        if (errno != EXDEV) throw FileError(errno, false, final);
        std::error_code error;
        if (!std::filesystem::copy_file(source, target.temp(), error)) throw FileError(error.value(), false, final);
        unlink(source.c_str());
    }
    target.rename(&source);
    return true;
}
#endif

} // namespace cn::files
