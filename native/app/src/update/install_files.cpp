#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>

#include "update/install_files.hpp"

#include "atomic_file.hpp"
#include "authoring/uuid.hpp"

#include <algorithm>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

std::string windows_error(DWORD code) {
    wchar_t* buffer = nullptr;
    const DWORD length = ::FormatMessageW(
        FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0,
        reinterpret_cast<wchar_t*>(&buffer), 0, nullptr
    );
    std::wstring text = length > 0 ? std::wstring(buffer, length) : L"Windows error " + std::to_wstring(code);
    ::LocalFree(buffer);
    while (!text.empty() && (text.back() == L'\n' || text.back() == L'\r' || text.back() == L' ')) text.pop_back();
    return path_utf8(fs::path(text));
}

[[noreturn]] void fail(std::string_view what, const fs::path& path, DWORD code = ::GetLastError()) {
    throw std::runtime_error(std::string(what) + " " + path_utf8(path) + ": " + windows_error(code));
}

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

Handle open_file(const fs::path& path, DWORD access, DWORD share, DWORD disposition) {
    const HANDLE handle = ::CreateFileW(cn::files::write_path(path).c_str(), access, share, nullptr, disposition,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) fail("Cannot open", path);
    return Handle(handle);
}

void write_all(HANDLE file, std::string_view text, const fs::path& path) {
    size_t written = 0;
    while (written < text.size()) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(text.size() - written, 1u << 30));
        DWORD done = 0;
        if (!::WriteFile(file, text.data() + written, chunk, &done, nullptr)) fail("Cannot write", path);
        written += done;
    }
}

DWORD attributes_of(const fs::path& path) {
    return ::GetFileAttributesW(cn::files::write_path(path).c_str());
}

void walk_files(const fs::path& folder, std::vector<fs::path>& files) {
    for (const std::string& name : folder_entries(folder)) {
        const fs::path full = folder / utf8_path(name);
        const DWORD attributes = attributes_of(full);
        if (attributes == INVALID_FILE_ATTRIBUTES) fail("Cannot read", full);
        // a link is neither a file nor a folder of the release (readdir's isFile and isDirectory)
        if ((attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) continue;
        if ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            walk_files(full, files);
        } else {
            files.push_back(full);
        }
    }
}

uint64_t file_size_of(const fs::path& file) {
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (!::GetFileAttributesExW(cn::files::write_path(file).c_str(), GetFileExInfoStandard, &data)) {
        fail("Cannot read", file);
    }
    return (static_cast<uint64_t>(data.nFileSizeHigh) << 32u) | data.nFileSizeLow;
}

bool is_reserved_device(std::string_view part) {
    std::string base(part.substr(0, part.find('.')));
    for (char& c : base) c = static_cast<char>(c >= 'a' && c <= 'z' ? c - 'a' + 'A' : c);
    if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL") return true;
    return base.size() == 4u && (base.starts_with("COM") || base.starts_with("LPT")) && base[3] >= '1' && base[3] <= '9';
}

} // namespace

std::string path_utf8(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

fs::path utf8_path(std::string_view text) {
    return fs::path(std::u8string(reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

bool is_plain_relative_name(std::string_view name) {
    bool inside = !name.empty();
    size_t from = 0;
    while (inside) {
        const size_t slash = name.find('/', from);
        const std::string_view part = name.substr(from, slash == std::string_view::npos ? name.npos : slash - from);
        inside = !part.empty() && part != "." && part != ".." && !part.ends_with('.') && !part.ends_with(' ')
            && !is_reserved_device(part)
            && std::none_of(part.begin(), part.end(), [](char c) {
                   return static_cast<unsigned char>(c) < 0x20u || std::string_view("<>:\"|?*\\").find(c) != std::string_view::npos;
               });
        if (slash == std::string_view::npos) break;
        from = slash + 1u;
    }
    return inside;
}

bool entry_exists(const fs::path& path) {
    return attributes_of(path) != INVALID_FILE_ATTRIBUTES;
}

std::string read_text_file(const fs::path& file) {
    const Handle handle = open_file(file, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                    OPEN_EXISTING);
    std::string text;
    std::array<char, 65536> buffer{};
    while (true) {
        DWORD read = 0;
        if (!::ReadFile(handle.get(), buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr)) {
            fail("Cannot read", file);
        }
        if (read == 0) break;
        text.append(buffer.data(), read);
    }
    if (text.starts_with("\xEF\xBB\xBF")) text.erase(0, 3);
    return text;
}

void write_text_file(const fs::path& file, std::string_view text) {
    const Handle handle = open_file(file, GENERIC_WRITE, 0, CREATE_ALWAYS);
    write_all(handle.get(), text, file);
}

void append_text_file(const fs::path& file, std::string_view text) {
    const Handle handle = open_file(file, FILE_APPEND_DATA, FILE_SHARE_READ, OPEN_ALWAYS);
    write_all(handle.get(), text, file);
}

void write_durably(const fs::path& file, std::string_view text) {
    fs::path temporary = file;
    temporary += L".tmp";
    {
        const Handle handle = open_file(temporary, GENERIC_WRITE, 0, CREATE_ALWAYS);
        write_all(handle.get(), text, temporary);
        if (!::FlushFileBuffers(handle.get())) fail("Cannot flush", temporary);
    }
    if (!::MoveFileExW(cn::files::write_path(temporary).c_str(), cn::files::write_path(file).c_str(),
                       MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD code = ::GetLastError();
        fail("Cannot rename " + path_utf8(temporary) + " to", file, code);
    }
}

void remove_entry(const fs::path& path) {
    const DWORD attributes = attributes_of(path);
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        const DWORD code = ::GetLastError();
        if (code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND) return;
        fail("Cannot remove", path, code);
    }
    const std::wstring target = cn::files::write_path(path).native();
    if ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        // a junction or a folder link goes by itself, never what it points to
        if ((attributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0) {
            for (const std::string& name : folder_entries(path)) remove_entry(path / utf8_path(name));
        }
        if (!::RemoveDirectoryW(target.c_str())) {
            ::SetFileAttributesW(target.c_str(), FILE_ATTRIBUTE_DIRECTORY);
            if (!::RemoveDirectoryW(target.c_str())) fail("Cannot remove", path);
        }
        return;
    }
    if (!::DeleteFileW(target.c_str())) {
        // a read-only file (rmSync's force)
        if (!::SetFileAttributesW(target.c_str(), FILE_ATTRIBUTE_NORMAL) || !::DeleteFileW(target.c_str())) {
            fail("Cannot remove", path);
        }
    }
}

std::string file_sha256(const fs::path& file) {
    BCRYPT_HASH_HANDLE hash = nullptr;
    if (::BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0) < 0) {
        throw std::runtime_error("SHA-256 is not available on this PC.");
    }
    struct HashCloser {
        BCRYPT_HASH_HANDLE hash;
        ~HashCloser() { ::BCryptDestroyHash(hash); }
    } closer{hash};
    const Handle handle = open_file(file, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, OPEN_EXISTING);
    std::vector<unsigned char> buffer(1u << 20);
    while (true) {
        DWORD read = 0;
        if (!::ReadFile(handle.get(), buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr)) {
            fail("Cannot read", file);
        }
        if (read == 0) break;
        if (::BCryptHashData(hash, buffer.data(), read, 0) < 0) throw std::runtime_error("SHA-256 failed.");
    }
    std::array<unsigned char, 32> digest{};
    if (::BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0) < 0) {
        throw std::runtime_error("SHA-256 failed.");
    }
    constexpr char kHex[] = "0123456789abcdef";
    std::string hex;
    for (const unsigned char byte : digest) {
        hex += kHex[byte >> 4u];
        hex += kHex[byte & 0x0fu];
    }
    return hex;
}

void check_install_writable(const fs::path& install) {
    const fs::path probe = install / utf8_path("chaiNNer-C-update-check-" + generate_uuid_v4());
    const HANDLE handle = ::CreateFileW(cn::files::write_path(probe).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error(
            "chaiNNer-C cannot write to " + path_utf8(install) + ", so it cannot update itself there ("
            + windows_error(::GetLastError())
            + "). Install the new release by hand, or move chaiNNer-C to a folder you can write to."
        );
    }
    ::CloseHandle(handle);
    remove_entry(probe);
}

std::vector<StagedFile> list_files(const fs::path& root) {
    std::vector<fs::path> files;
    walk_files(root, files);
    std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) { return a.native() < b.native(); });
    const size_t prefix = root.native().size() + (root.native().ends_with(L'\\') ? 0u : 1u);
    std::vector<StagedFile> listed;
    listed.reserve(files.size());
    for (const fs::path& full : files) {
        std::string relative = path_utf8(fs::path(full.native().substr(prefix)));
        std::replace(relative.begin(), relative.end(), '\\', '/');
        listed.push_back({std::move(relative), file_size_of(full), file_sha256(full)});
    }
    return listed;
}

std::vector<StagedFile> list_entry(const fs::path& base, std::string_view name) {
    const fs::path full = base / utf8_path(name);
    const DWORD attributes = attributes_of(full);
    if (attributes == INVALID_FILE_ATTRIBUTES) fail("Cannot read", full);
    if ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        std::vector<StagedFile> files = list_files(full);
        for (StagedFile& file : files) file.path = std::string(name) + "/" + file.path;
        return files;
    }
    return {{std::string(name), file_size_of(full), file_sha256(full)}};
}

std::vector<std::string> folder_entries(const fs::path& folder) {
    std::vector<std::string> names;
    std::error_code error;
    for (fs::directory_iterator it(cn::files::write_path(folder), error), end; !error && it != end; it.increment(error)) {
        names.push_back(path_utf8(it->path().filename()));
    }
    if (error) {
        throw std::runtime_error("Cannot read the folder " + path_utf8(folder) + ": " + error.message());
    }
    return names;
}

fs::path find_release_root(const fs::path& unpacked, std::string_view executable) {
    const std::vector<std::string> entries = folder_entries(unpacked);
    const DWORD single = entries.size() == 1u ? attributes_of(unpacked / utf8_path(entries[0])) : INVALID_FILE_ATTRIBUTES;
    const fs::path root = single != INVALID_FILE_ATTRIBUTES && (single & FILE_ATTRIBUTE_DIRECTORY) != 0
        ? unpacked / utf8_path(entries[0])
        : unpacked;
    for (const std::string_view required : {std::string_view("resources"), executable}) {
        if (!entry_exists(root / utf8_path(required))) {
            throw std::runtime_error("The release has no " + std::string(required) + ": it is not a chaiNNer-C build.");
        }
    }
    return root;
}

} // namespace cn::app::update
