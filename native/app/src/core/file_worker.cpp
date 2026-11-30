#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/file_worker.hpp"
#include "core/clipboard_image.hpp"
#include "atomic_file.hpp"
#include "file_handle.hpp"
#include "preview/wic_decoder.hpp"

#include <algorithm>
#include <span>
#include <limits>
#include <cstring>
#include <cwchar>
#include <iterator>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string_view>

namespace cn::app {
namespace {

constexpr std::uintmax_t kMaxIsolatedSettingsBytes = 32u * 1024u * 1024u;
constexpr int kMaxCacheClearDepth = 64;

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string wide_to_utf8(std::wstring_view ws) {
    if (ws.empty()) return {};
    const int n = ::WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr
    );
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr
    );
    return out;
}

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string win32_error_text(DWORD err) {
    wchar_t* msg_buf = nullptr;
    const DWORD flags = FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS;
    const DWORD len = ::FormatMessageW(
        flags, nullptr, err, MAKELANGID(LANG_NEUTRAL, SUBLANG_DEFAULT),
        reinterpret_cast<LPWSTR>(&msg_buf), 0, nullptr
    );
    if (len == 0 || !msg_buf) {
        return "Win32 error " + std::to_string(err);
    }
    std::wstring ws(msg_buf, len);
    ::LocalFree(msg_buf);
    while (!ws.empty() && (ws.back() == L'\r' || ws.back() == L'\n' || ws.back() == L' ')) {
        ws.pop_back();
    }
    return wide_to_utf8(ws);
}

std::wstring strip_win32_extended_prefix(std::wstring_view path) {
    if (path.starts_with(L"\\\\?\\UNC\\")) {
        std::wstring out = L"\\\\";
        out.append(path.substr(8));
        return out;
    }
    if (path.starts_with(L"\\\\?\\")) {
        return std::wstring(path.substr(4));
    }
    return std::wstring(path);
}

std::wstring normalize_final_win_path(std::wstring p) {
    while (p.size() > 3u && (p.back() == L'\\' || p.back() == L'/')) {
        // Keep drive roots such as "\\?\C:\" intact.
        if (p.size() == 7u && p.starts_with(L"\\\\?\\") && p[5] == L':') {
            break;
        }
        p.pop_back();
    }
    return p;
}

bool same_win_path_ci(std::wstring_view a, std::wstring_view b) noexcept {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    return ::CompareStringOrdinal(
        a.data(), static_cast<int>(a.size()),
        b.data(), static_cast<int>(b.size()),
        TRUE
    ) == CSTR_EQUAL;
}

bool is_same_or_descendant_win_path_ci(std::wstring_view candidate, std::wstring_view root) noexcept {
    if (same_win_path_ci(candidate, root)) {
        return true;
    }
    if (root.empty() || candidate.size() <= root.size() + 1u) {
        return false;
    }
    const bool prefix_match = ::CompareStringOrdinal(
        candidate.data(), static_cast<int>(root.size()),
        root.data(), static_cast<int>(root.size()),
        TRUE
    ) == CSTR_EQUAL;
    if (!prefix_match) {
        return false;
    }
    return root.back() == L'\\' || candidate[root.size()] == L'\\';
}

// Resolves final path for an existing filesystem entry using metadata-only dwDesiredAccess == 0.
// Never enumerates directory contents.
std::wstring query_final_path_metadata_only(
    const std::filesystem::path& p,
    bool follow_reparse,
    DWORD* out_file_attributes = nullptr,
    DWORD* out_last_error = nullptr
) {
    if (out_file_attributes) {
        *out_file_attributes = INVALID_FILE_ATTRIBUTES;
    }
    if (out_last_error) {
        *out_last_error = ERROR_SUCCESS;
    }
    const DWORD flags = FILE_FLAG_BACKUP_SEMANTICS | (follow_reparse ? 0u : FILE_FLAG_OPEN_REPARSE_POINT);
    HANDLE h = ::CreateFileW(
        p.c_str(),
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        flags,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE) {
        if (out_last_error) {
            *out_last_error = ::GetLastError();
        }
        return {};
    }

    DWORD last_err = ERROR_SUCCESS;
    if (out_file_attributes) {
        BY_HANDLE_FILE_INFORMATION bhfi{};
        if (::GetFileInformationByHandle(h, &bhfi)) {
            *out_file_attributes = bhfi.dwFileAttributes;
        } else {
            last_err = ::GetLastError();
            *out_file_attributes = INVALID_FILE_ATTRIBUTES;
        }
    }

    std::wstring out;
    const DWORD req = ::GetFinalPathNameByHandleW(h, nullptr, 0, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
    if (req > 0u) {
        std::wstring buf(static_cast<size_t>(req) + 1u, L'\0');
        const DWORD got = ::GetFinalPathNameByHandleW(
            h, buf.data(), req + 1u, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS
        );
        if (got > 0u && got < buf.size()) {
            buf.resize(static_cast<size_t>(got));
            out = normalize_final_win_path(std::move(buf));
        } else if (last_err == ERROR_SUCCESS) {
            last_err = ::GetLastError();
        }
    } else if (last_err == ERROR_SUCCESS) {
        last_err = ::GetLastError();
    }

    ::CloseHandle(h);
    if (out_last_error) {
        *out_last_error = last_err;
    }
    return out;
}

std::string format_reparse_refusal(const std::filesystem::path& link_path) {
    const std::wstring target = query_final_path_metadata_only(link_path, /*follow_reparse=*/true);
    std::string msg = "Refused cache operation: '" + path_to_utf8(link_path)
        + "' is a Windows reparse point/junction";
    if (!target.empty()) {
        msg += " targeting '" + wide_to_utf8(strip_win32_extended_prefix(target)) + "'";
    }
    msg += ".";
    return msg;
}

// Verifies that an individual path component, if it exists, is NOT a reparse point/junction/symlink.
bool validate_component_no_reparse(
    const std::filesystem::path& p,
    bool& out_exists,
    bool& out_is_dir,
    std::string& out_error
) {
    out_exists = false;
    out_is_dir = false;
    const DWORD attrs = ::GetFileAttributesW(p.c_str());
    if (attrs == INVALID_FILE_ATTRIBUTES) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return true;
        }
        out_error = "Unable to inspect path '" + path_to_utf8(p) + "': " + win32_error_text(err);
        return false;
    }
    out_exists = true;
    if ((attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        out_error = format_reparse_refusal(p);
        return false;
    }
    out_is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0u;
    return true;
}

// Walks every ancestor component of `dir` down to `dir` itself, rejecting any existing reparse
// point or non-directory component BEFORE any creation or enumeration occurs.
bool validate_ancestor_chain_no_reparse(
    const std::filesystem::path& dir,
    std::string& out_error
) {
    const std::filesystem::path abs_dir = dir.lexically_normal();
    const std::filesystem::path root_name = abs_dir.root_name();
    const std::filesystem::path root_p = abs_dir.root_path();
    std::filesystem::path acc;
    for (const auto& part : abs_dir) {
        acc /= part;
        if (acc.empty() || acc == root_name || acc == root_p) {
            continue;
        }
        bool exists = false;
        bool is_dir = false;
        if (!validate_component_no_reparse(acc, exists, is_dir, out_error)) {
            return false;
        }
        if (exists && !is_dir) {
            out_error = "Cache ancestor path is not a directory: '" + path_to_utf8(acc) + "'.";
            return false;
        }
    }
    return true;
}

// Verifies an existing directory via an open non-following handle:
//   - must NOT have FILE_ATTRIBUTE_REPARSE_POINT
//   - must have FILE_ATTRIBUTE_DIRECTORY
//   - returns its normalized DOS final path for strict containment checks
bool verify_existing_dir_no_reparse_and_final_path(
    const std::filesystem::path& dir,
    std::wstring& out_final_path,
    std::string& out_error
) {
    out_final_path.clear();
    DWORD attrs = INVALID_FILE_ATTRIBUTES;
    DWORD last_err = ERROR_SUCCESS;
    std::wstring final_p = query_final_path_metadata_only(dir, /*follow_reparse=*/false, &attrs, &last_err);
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0u) {
        out_error = format_reparse_refusal(dir);
        return false;
    }
    if (attrs == INVALID_FILE_ATTRIBUTES || final_p.empty()) {
        out_error = "Unable to verify cache directory '" + path_to_utf8(dir) + "': " + win32_error_text(last_err);
        return false;
    }
    if ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0u) {
        out_error = "Cache path is not a directory: '" + path_to_utf8(dir) + "'.";
        return false;
    }
    out_final_path = std::move(final_p);
    return true;
}

bool create_dir_component_safe(
    const std::filesystem::path& dir,
    std::string& out_error
) {
    bool exists = false;
    bool is_dir = false;
    if (!validate_component_no_reparse(dir, exists, is_dir, out_error)) {
        return false;
    }
    if (exists) {
        if (!is_dir) {
            out_error = "Cache path is not a directory: '" + path_to_utf8(dir) + "'.";
            return false;
        }
        return true;
    }
    if (!::CreateDirectoryW(dir.c_str(), nullptr)) {
        const DWORD err = ::GetLastError();
        if (err != ERROR_ALREADY_EXISTS) {
            out_error = "Unable to create cache folder '" + path_to_utf8(dir) + "': " + win32_error_text(err);
            return false;
        }
    }
    // Re-verify after creation in case of a race with a junction/symlink.
    if (!validate_component_no_reparse(dir, exists, is_dir, out_error)) {
        return false;
    }
    if (!exists || !is_dir) {
        out_error = "Created cache path is not a regular directory: '" + path_to_utf8(dir) + "'.";
        return false;
    }
    return true;
}

// Clears ONLY entries inside a handle-verified non-reparse directory strictly beneath
// `verified_leaf_final`. NEVER enumerates or descends into any Windows junction/symlink:
// nested child reparse points are removed link-only (RemoveDirectoryW / DeleteFileW) without
// traversing or modifying their external targets.
bool clear_verified_dir_contents_safe(
    const std::filesystem::path& dir,
    std::wstring_view verified_leaf_final,
    int depth,
    std::string& out_error
) {
    if (depth > kMaxCacheClearDepth) {
        out_error = "Cache directory nesting exceeded safety limit at '" + path_to_utf8(dir) + "'.";
        return false;
    }

    std::wstring cur_final;
    if (!verify_existing_dir_no_reparse_and_final_path(dir, cur_final, out_error)) {
        return false;
    }
    if (!is_same_or_descendant_win_path_ci(cur_final, verified_leaf_final)) {
        out_error = "Refused cache clear: directory '" + path_to_utf8(dir)
            + "' resolved outside isolated cache ('" + wide_to_utf8(strip_win32_extended_prefix(cur_final)) + "').";
        return false;
    }

    std::wstring pattern = cur_final;
    if (!pattern.empty() && pattern.back() != L'\\') {
        pattern.push_back(L'\\');
    }
    pattern.push_back(L'*');

    WIN32_FIND_DATAW ffd{};
    HANDLE find = ::FindFirstFileExW(
        pattern.c_str(),
        FindExInfoBasic,
        &ffd,
        FindExSearchNameMatch,
        nullptr,
        0
    );
    if (find == INVALID_HANDLE_VALUE) {
        const DWORD err = ::GetLastError();
        if (err == ERROR_FILE_NOT_FOUND) {
            return true;
        }
        out_error = "Unable to enumerate cache folder '" + path_to_utf8(dir) + "': " + win32_error_text(err);
        return false;
    }

    bool all_ok = true;
    do {
        const std::wstring_view name(ffd.cFileName);
        if (name == L"." || name == L"..") {
            continue;
        }

        const std::filesystem::path child = dir / std::filesystem::path(name);
        const bool is_reparse = (ffd.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0u;
        const bool is_dir = (ffd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0u;

        if (is_reparse) {
            // Link-only removal: NEVER enumerate or recurse into the junction/symlink target.
            const BOOL removed = is_dir
                ? ::RemoveDirectoryW(child.c_str())
                : ::DeleteFileW(child.c_str());
            if (!removed) {
                const DWORD err = ::GetLastError();
                if (all_ok) {
                    const std::wstring ext_target = query_final_path_metadata_only(child, /*follow_reparse=*/true);
                    out_error = "Unable to unlink cache reparse point '" + path_to_utf8(child) + "'";
                    if (!ext_target.empty()) {
                        out_error += " (target '" + wide_to_utf8(strip_win32_extended_prefix(ext_target)) + "')";
                    }
                    out_error += ": " + win32_error_text(err);
                    all_ok = false;
                }
            }
            continue;
        }

        if (is_dir) {
            std::string child_err;
            if (!clear_verified_dir_contents_safe(child, verified_leaf_final, depth + 1, child_err)) {
                if (all_ok) {
                    out_error = std::move(child_err);
                    all_ok = false;
                }
                continue;
            }
            // Confirm child was not swapped for a reparse point before removing the empty dir.
            bool exists = false;
            bool still_dir = false;
            std::string chk_err;
            if (!validate_component_no_reparse(child, exists, still_dir, chk_err)) {
                if (all_ok) {
                    out_error = std::move(chk_err);
                    all_ok = false;
                }
                continue;
            }
            if (exists && still_dir) {
                if (!::RemoveDirectoryW(child.c_str())) {
                    DWORD err = ::GetLastError();
                    if (err == ERROR_ACCESS_DENIED && (ffd.dwFileAttributes & FILE_ATTRIBUTE_READONLY) != 0u) {
                        const DWORD cur_attr = ::GetFileAttributesW(child.c_str());
                        if (cur_attr != INVALID_FILE_ATTRIBUTES
                            && (cur_attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0u) {
                            ::SetFileAttributesW(child.c_str(), cur_attr & ~FILE_ATTRIBUTE_READONLY);
                            if (::RemoveDirectoryW(child.c_str())) {
                                err = ERROR_SUCCESS;
                            } else {
                                err = ::GetLastError();
                            }
                        }
                    }
                    if (err != ERROR_SUCCESS && all_ok) {
                        out_error = "Unable to remove cache folder '" + path_to_utf8(child) + "': " + win32_error_text(err);
                        all_ok = false;
                    }
                }
            }
        } else {
            if (!::DeleteFileW(child.c_str())) {
                DWORD err = ::GetLastError();
                if (err == ERROR_ACCESS_DENIED) {
                    const DWORD cur_attr = ::GetFileAttributesW(child.c_str());
                    if (cur_attr != INVALID_FILE_ATTRIBUTES
                        && (cur_attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0u
                        && (cur_attr & FILE_ATTRIBUTE_READONLY) != 0u) {
                        ::SetFileAttributesW(child.c_str(), cur_attr & ~FILE_ATTRIBUTE_READONLY);
                        if (::DeleteFileW(child.c_str())) {
                            err = ERROR_SUCCESS;
                        } else {
                            err = ::GetLastError();
                        }
                    }
                }
                if (err != ERROR_SUCCESS && all_ok) {
                    out_error = "Unable to remove cache file '" + path_to_utf8(child) + "': " + win32_error_text(err);
                    all_ok = false;
                }
            }
        }
    } while (::FindNextFileW(find, &ffd));

    const DWORD find_err = ::GetLastError();
    ::FindClose(find);
    if (find_err != ERROR_NO_MORE_FILES && all_ok) {
        out_error = "Unable to finish enumerating cache folder '" + path_to_utf8(dir) + "': " + win32_error_text(find_err);
        return false;
    }
    return all_ok;
}

// Performs strictly isolated cache ensure or clear inside `<isolated_root_dir>/cache/<cache_key>`.
// Validates every ancestor component + `cache` + leaf against Windows reparse points/junctions
// AND canonical final-path containment BEFORE creating or enumerating anything.
bool manage_isolated_cache_dir_safe(
    const std::filesystem::path& isolated_root_dir,
    std::string_view cache_directory_key,
    bool clear_contents,
    std::filesystem::path& out_target_dir,
    std::string& out_error
) {
    out_target_dir.clear();
    out_error.clear();

    if (isolated_root_dir.empty()) {
        out_error = "Isolated root directory is not configured.";
        return false;
    }

    const std::filesystem::path leaf_dir = isolated_package_cache_dir(isolated_root_dir, cache_directory_key);
    if (leaf_dir.empty()) {
        out_error = "Invalid isolated cache directory key.";
        return false;
    }
    out_target_dir = leaf_dir;

    std::error_code abs_ec;
    const std::filesystem::path abs_root = std::filesystem::absolute(isolated_root_dir, abs_ec).lexically_normal();
    if (abs_ec || abs_root.empty()) {
        out_error = "Unable to resolve isolated root directory: '" + path_to_utf8(isolated_root_dir) + "'.";
        return false;
    }
    const std::filesystem::path cache_root = abs_root / "cache";
    const std::filesystem::path abs_leaf = isolated_package_cache_dir(abs_root, cache_directory_key);
    if (abs_leaf.empty()) {
        out_error = "Invalid isolated cache directory path.";
        return false;
    }
    out_target_dir = abs_leaf;

    // 1. Validate EVERY existing parent component of isolated_root_dir, cache_root, and leaf
    //    for Windows reparse points BEFORE any directory creation or enumeration.
    if (!validate_ancestor_chain_no_reparse(abs_root, out_error)) {
        return false;
    }

    bool cache_exists = false;
    bool cache_is_dir = false;
    if (!validate_component_no_reparse(cache_root, cache_exists, cache_is_dir, out_error)) {
        return false;
    }
    if (cache_exists && !cache_is_dir) {
        out_error = "Isolated cache root is not a directory: '" + path_to_utf8(cache_root) + "'.";
        return false;
    }

    bool leaf_exists = false;
    bool leaf_is_dir = false;
    if (!validate_component_no_reparse(abs_leaf, leaf_exists, leaf_is_dir, out_error)) {
        return false;
    }
    if (leaf_exists && !leaf_is_dir) {
        out_error = "Isolated cache path is not a directory: '" + path_to_utf8(abs_leaf) + "'.";
        return false;
    }

    if (!clear_contents) {
        // Ensure isolated root (component-by-component without following reparse points), then cache, then leaf.
        const std::filesystem::path root_name = abs_root.root_name();
        const std::filesystem::path root_p = abs_root.root_path();
        std::filesystem::path acc;
        for (const auto& part : abs_root) {
            acc /= part;
            if (acc.empty() || acc == root_name || acc == root_p) continue;
            if (!create_dir_component_safe(acc, out_error)) {
                return false;
            }
        }
        if (!create_dir_component_safe(cache_root, out_error)) {
            return false;
        }
        if (!create_dir_component_safe(abs_leaf, out_error)) {
            return false;
        }

        // Verify handle-level non-reparse and exact containment inside abs_root.
        std::wstring root_final;
        std::wstring leaf_final;
        if (!verify_existing_dir_no_reparse_and_final_path(abs_root, root_final, out_error)) {
            return false;
        }
        if (!verify_existing_dir_no_reparse_and_final_path(abs_leaf, leaf_final, out_error)) {
            return false;
        }
        const std::wstring expected_leaf_final = normalize_final_win_path(
            root_final + L"\\cache\\" + utf8_to_wide(cache_directory_key)
        );
        if (!same_win_path_ci(leaf_final, expected_leaf_final)) {
            out_error = "Refused cache setup: '" + path_to_utf8(abs_leaf)
                + "' resolved outside isolated root ('" + wide_to_utf8(strip_win32_extended_prefix(leaf_final)) + "').";
            return false;
        }
        return true;
    }

    // clear_contents == true:
    if (!cache_exists || !leaf_exists) {
        // Nothing to clear and zero reparse points detected along existing parents.
        return true;
    }

    std::wstring root_final;
    std::wstring cache_final;
    std::wstring leaf_final;
    if (!verify_existing_dir_no_reparse_and_final_path(abs_root, root_final, out_error)) {
        return false;
    }
    if (!verify_existing_dir_no_reparse_and_final_path(cache_root, cache_final, out_error)) {
        return false;
    }
    if (!verify_existing_dir_no_reparse_and_final_path(abs_leaf, leaf_final, out_error)) {
        return false;
    }

    const std::wstring expected_cache_final = normalize_final_win_path(root_final + L"\\cache");
    const std::wstring expected_leaf_final = normalize_final_win_path(
        expected_cache_final + L"\\" + utf8_to_wide(cache_directory_key)
    );
    if (!same_win_path_ci(cache_final, expected_cache_final)) {
        out_error = "Refused cache clear: '" + path_to_utf8(cache_root)
            + "' resolved outside isolated root ('" + wide_to_utf8(strip_win32_extended_prefix(cache_final)) + "').";
        return false;
    }
    if (!same_win_path_ci(leaf_final, expected_leaf_final)) {
        out_error = "Refused cache clear: '" + path_to_utf8(abs_leaf)
            + "' resolved outside isolated cache ('" + wide_to_utf8(strip_win32_extended_prefix(leaf_final)) + "').";
        return false;
    }

    return clear_verified_dir_contents_safe(abs_leaf, leaf_final, 0, out_error);
}

void maybe_restore_legacy_isolated_favorites(
    const std::filesystem::path& settings_path,
    IsolatedSettingsLoadResult& res
) {
    if (res.favorite_nodes_present || settings_path.empty()) {
        return;
    }
    const std::filesystem::path legacy_path = isolated_legacy_favorites_path(settings_path.parent_path());
    if (auto legacy = load_legacy_favorites_file(legacy_path); legacy.has_value() && !legacy->empty()) {
        res.settings.favorite_nodes = std::move(*legacy);
        res.restored_legacy_favorites = true;
    }
}

// Builds a standard bottom-up 32bpp BI_RGB CF_DIB payload from top-down BGRA8 pixels.
bool build_dib_from_bgra8(
    const uint8_t* bgra_pixels,
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t>& out_dib,
    std::string& out_error
) {
    out_dib.clear();
    if (!bgra_pixels || width == 0u || height == 0u) {
        out_error = "Cannot build clipboard DIB from empty image.";
        return false;
    }
    if (width > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())
        || height > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
        out_error = "Exported image dimensions exceed Windows DIB limits.";
        return false;
    }

    struct DibHeader40 {
        uint32_t biSize;
        int32_t biWidth;
        int32_t biHeight;
        uint16_t biPlanes;
        uint16_t biBitCount;
        uint32_t biCompression;
        uint32_t biSizeImage;
        int32_t biXPelsPerMeter;
        int32_t biYPelsPerMeter;
        uint32_t biClrUsed;
        uint32_t biClrImportant;
    };
    static_assert(sizeof(DibHeader40) == 40u, "BITMAPINFOHEADER must be 40 bytes");

    const uint64_t row_bytes64 = static_cast<uint64_t>(width) * 4ULL;
    const uint64_t img_bytes64 = row_bytes64 * static_cast<uint64_t>(height);
    if (img_bytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())
        || img_bytes64 + sizeof(DibHeader40) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        out_error = "Exported image exceeds Windows DIB size limit.";
        return false;
    }

    DibHeader40 hdr{};
    hdr.biSize = static_cast<uint32_t>(sizeof(DibHeader40));
    hdr.biWidth = static_cast<int32_t>(width);
    hdr.biHeight = static_cast<int32_t>(height); // positive height => standard bottom-up DIB
    hdr.biPlanes = 1u;
    hdr.biBitCount = 32u;
    hdr.biCompression = 0u; // BI_RGB
    hdr.biSizeImage = static_cast<uint32_t>(img_bytes64);

    out_dib.resize(sizeof(DibHeader40) + static_cast<size_t>(img_bytes64));
    std::memcpy(out_dib.data(), &hdr, sizeof(DibHeader40));

    const size_t row_bytes = static_cast<size_t>(row_bytes64);
    uint8_t* dst_base = out_dib.data() + sizeof(DibHeader40);
    for (uint32_t y = 0u; y < height; ++y) {
        const uint8_t* src_row = bgra_pixels + static_cast<size_t>(height - 1u - y) * row_bytes;
        uint8_t* dst_row = dst_base + static_cast<size_t>(y) * row_bytes;
        std::memcpy(dst_row, src_row, row_bytes);
    }
    return true;
}

} // namespace

std::filesystem::path isolated_settings_path(
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir
) {
    if (explicit_storage_dir.has_value() && !explicit_storage_dir->empty()) {
        return *explicit_storage_dir / "settings.json";
    }
    if (!exe_dir.empty()) {
        return exe_dir / "settings.json";
    }
    return {};
}

IsolatedSettingsLoadResult load_isolated_settings_file(const std::filesystem::path& path) {
    IsolatedSettingsLoadResult res;
    res.path = path;

    if (path.empty()) {
        res.ok = true;
        res.missing = true;
        return res;
    }

    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    if (ec) {
        res.ok = false;
        res.missing = false;
        res.error = "Unable to access isolated settings '" + path_to_utf8(path) + "': " + ec.message();
        return res;
    }
    if (!exists) {
        res.ok = true;
        res.missing = true;
        maybe_restore_legacy_isolated_favorites(path, res);
        return res;
    }

    const bool is_file = std::filesystem::is_regular_file(path, ec);
    if (ec || !is_file) {
        res.ok = false;
        res.missing = false;
        res.error = "Isolated settings path is not a regular file: " + path_to_utf8(path);
        return res;
    }

    const std::uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (!ec && file_size > kMaxIsolatedSettingsBytes) {
        res.ok = false;
        res.content_invalid = true;
        res.error = "Isolated settings file exceeds size limit (" + path_to_utf8(path) + ").";
        return res;
    }

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        res.ok = false;
        res.error = "Unable to open isolated settings file: " + path_to_utf8(path);
        return res;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad()) {
        res.ok = false;
        res.error = "Failed reading isolated settings file: " + path_to_utf8(path);
        return res;
    }

    std::string raw = ss.str();
    SettingsParseResult parsed = parse_settings_json(raw, path);
    if (!parsed.ok) {
        res.ok = false;
        res.content_invalid = true;
        res.error = std::move(parsed.error);
        return res;
    }

    res.ok = true;
    res.missing = false;
    res.migrated = parsed.migrated;
    res.favorite_nodes_present = parsed.favorite_nodes_present;
    res.settings = std::move(parsed.settings);
    res.package_settings = res.settings.package_settings;
    maybe_restore_legacy_isolated_favorites(path, res);
    return res;
}

namespace {

// The named mutex every editor instance holds while it reads and then writes or moves one settings file.
class SettingsFileLock {
public:
    explicit SettingsFileLock(const std::filesystem::path& path) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(path, error);
        if (error) {
            error_ = "Unable to resolve the isolated settings path: " + error.message();
            return;
        }
        auto canonical = std::filesystem::weakly_canonical(absolute, error);
        if (error) {
            error_ = "Unable to resolve the isolated settings path: " + error.message();
            return;
        }
        auto key = canonical.make_preferred().native();
        ::CharLowerBuffW(key.data(), static_cast<DWORD>(key.size()));
        uint64_t hash = 14695981039346656037ull;
        for (const wchar_t ch : key) {
            hash = (hash ^ static_cast<uint64_t>(ch)) * 1099511628211ull;
        }
        const auto name = L"Local\\chaiNNer-C.Settings." + std::to_wstring(hash);
        mutex_ = ::CreateMutexW(nullptr, FALSE, name.c_str());
        if (!mutex_) {
            error_ = "Unable to open the isolated settings writer lock.";
            return;
        }
        const DWORD wait = ::WaitForSingleObject(mutex_, 5000);
        if (wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED) {
            error_ = "Unable to acquire the isolated settings writer lock.";
            return;
        }
        held_ = true;
    }
    SettingsFileLock(const SettingsFileLock&) = delete;
    SettingsFileLock& operator=(const SettingsFileLock&) = delete;
    ~SettingsFileLock() {
        if (held_) ::ReleaseMutex(mutex_);
        if (mutex_) ::CloseHandle(mutex_);
    }

    // Empty once the lock is held.
    const std::string& error() const noexcept { return error_; }

private:
    HANDLE mutex_ = nullptr;
    bool held_ = false;
    std::string error_;
};

SettingsWriteResult write_settings_snapshot(
    const std::filesystem::path& path, ChainnerSettings& settings, SettingsSaveScope scope, bool& refused_damaged
) {
    if (path.empty()) return write_isolated_settings_file(path, settings);
    const SettingsFileLock lock(path);
    if (!lock.error().empty()) return {false, false, lock.error()};

    // Read under the same lock as ordinary saves from other editor instances. A file that does not
    // load and could not be moved aside on load holds the user's settings, so no save replaces it. A file that
    // cannot be read right now (held by another program) does not stop a save of the other settings.
    auto current = load_isolated_settings_file(path);
    if (!current.ok && current.content_invalid) {
        refused_damaged = true;
        return {false, false, "Settings were not saved, so the settings file that could not be loaded is kept: "
            + current.error};
    }
    if (scope == SettingsSaveScope::WindowSize) {
        // the window size alone is written into the settings read
        if (!current.ok) return {false, false, std::move(current.error)};
        current.settings.last_window_size = settings.last_window_size;
        return write_isolated_settings_file(path, current.settings);
    }
    if (current.ok && !current.missing) {
        // the file on disk holds the packageSettings entries no instance could read
        settings.package_settings_unread = current.settings.package_settings_unread;
        if (scope == SettingsSaveScope::OtherSettings) settings.last_window_size = current.settings.last_window_size;
    }
    return write_isolated_settings_file(path, settings);
}

} // namespace

IsolatedSettingsLoadResult load_isolated_settings_setting_aside_damaged(const std::filesystem::path& path) {
    IsolatedSettingsLoadResult loaded = load_isolated_settings_file(path);
    if (loaded.ok || !loaded.content_invalid) return loaded;
    const SettingsFileLock lock(path);
    if (!lock.error().empty()) {
        loaded.error += " It was not moved aside: " + lock.error();
        return loaded;
    }
    // Another instance may have replaced the file before the lock was held.
    loaded = load_isolated_settings_file(path);
    if (loaded.ok || !loaded.content_invalid) return loaded;

    // Stock: `${settingsJson}.invalid-${new Date().toISOString().replace(/[:.]/g, '-')}`.
    SYSTEMTIME now{};
    ::GetSystemTime(&now);
    wchar_t stamp[32]{};
    std::swprintf(stamp, std::size(stamp), L"%04u-%02u-%02uT%02u-%02u-%02u-%03uZ", now.wYear, now.wMonth, now.wDay,
        now.wHour, now.wMinute, now.wSecond, now.wMilliseconds);
    std::filesystem::path set_aside = path;
    set_aside += L".invalid-";
    set_aside += stamp;
    if (!::MoveFileExW(path.c_str(), set_aside.c_str(), MOVEFILE_WRITE_THROUGH)) {
        const DWORD err = ::GetLastError();
        loaded.error += " It could not be moved aside as '" + path_to_utf8(set_aside) + "': " + win32_error_text(err);
        return loaded;
    }
    IsolatedSettingsLoadResult defaults = load_isolated_settings_file(path);
    defaults.set_aside_path = std::move(set_aside);
    defaults.set_aside_reason = std::move(loaded.error);
    return defaults;
}

FileWorkResult FileWorkResult::from_isolated_settings(IsolatedSettingsLoadResult loaded, uint64_t request_id) {
    FileWorkResult res;
    res.kind = Kind::LoadIsolatedSettings;
    res.request_id = request_id;
    res.path = std::move(loaded.path);
    res.ok = loaded.ok;
    res.settings_missing = loaded.missing;
    res.settings_migrated = loaded.migrated;
    res.settings_favorite_nodes_present = loaded.favorite_nodes_present;
    res.settings_restored_legacy_favorites = loaded.restored_legacy_favorites;
    res.settings = std::move(loaded.settings);
    res.package_settings = std::move(loaded.package_settings);
    res.error = std::move(loaded.error);
    res.settings_set_aside_path = std::move(loaded.set_aside_path);
    res.settings_set_aside_reason = std::move(loaded.set_aside_reason);
    return res;
}

FileWorker::FileWorker() {
    worker_thread_ = std::thread([this]() { worker_loop(); });
}

FileWorker::~FileWorker() {
    shutdown();
}

void FileWorker::set_notify_callback(NotifyCallback cb) {
    std::lock_guard<std::mutex> lock(notify_mutex_);
    notify_cb_ = std::move(cb);
}

uint64_t FileWorker::enqueue_load_offline_catalog(std::filesystem::path path) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::LoadOfflineCatalog;
        t.request_id = req_id;
        t.path = std::move(path);
        queue_.push_back(std::move(t));
        pending_catalog_loads_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_load_isolated_settings(std::filesystem::path path) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::LoadIsolatedSettings;
        t.request_id = req_id;
        t.path = std::move(path);
        queue_.push_back(std::move(t));
        pending_settings_loads_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_save_isolated_settings(
    std::filesystem::path path,
    ChainnerSettings settings,
    SettingsSaveScope scope
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::SaveIsolatedSettings;
        t.request_id = req_id;
        t.path = std::move(path);
        t.settings = std::move(settings);
        t.settings_scope = scope;
        queue_.push_back(std::move(t));
        pending_settings_saves_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_manage_cache_dir(
    std::filesystem::path isolated_root_dir,
    std::string cache_directory_key,
    bool clear_contents,
    std::string package_id,
    std::string setting_key
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::ManageCacheDir;
        t.request_id = req_id;
        t.path = std::move(isolated_root_dir);
        t.cache_directory_key = std::move(cache_directory_key);
        t.cache_clear_contents = clear_contents;
        t.cache_package_id = std::move(package_id);
        t.cache_setting_key = std::move(setting_key);
        queue_.push_back(std::move(t));
        pending_cache_ops_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_load_locale(
    std::filesystem::path exe_dir,
    std::string language_code,
    bool also_load_english_fallback
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        latest_locale_req_id_.store(req_id, std::memory_order_release);

        Task t;
        t.kind = FileWorkResult::Kind::LoadLocale;
        t.request_id = req_id;
        t.path = std::move(exe_dir);
        t.locale_language = normalize_language_code(language_code);
        t.locale_load_english_fallback = also_load_english_fallback;
        queue_.push_back(std::move(t));
        pending_locale_loads_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_save_viewport_png(
    std::filesystem::path path,
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t> bgra_pixels
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::SaveViewportPng;
        t.request_id = req_id;
        t.path = std::move(path);
        t.export_width = width;
        t.export_height = height;
        t.export_bgra_pixels = std::move(bgra_pixels);
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_encode_viewport_clipboard(
    uint32_t width,
    uint32_t height,
    std::vector<uint8_t> bgra_pixels
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::EncodeViewportClipboard;
        t.request_id = req_id;
        t.export_width = width;
        t.export_height = height;
        t.export_bgra_pixels = std::move(bgra_pixels);
        queue_.push_back(std::move(t));
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_paste_clipboard_image(
    uint32_t clipboard_sequence, uint32_t chain_format, uint64_t doc_id
) {
    uint64_t request_id = 0;
    {
        std::lock_guard lock(queue_mutex_);
        if (stopping_) return 0;
        request_id = next_request_id_++;
        Task task;
        task.kind = FileWorkResult::Kind::PasteClipboardImage;
        task.request_id = request_id;
        task.doc_id = doc_id;
        task.clipboard_sequence = clipboard_sequence;
        task.chain_clipboard_format = chain_format;
        queue_.push_back(std::move(task));
    }
    queue_cv_.notify_one();
    return request_id;
}

uint64_t FileWorker::enqueue_open(
    std::filesystem::path path,
    uint64_t origin_doc_id,
    uint64_t origin_state_token,
    bool is_startup_open
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        req_id = next_request_id_++;
        latest_open_req_id_.store(req_id, std::memory_order_release);

        Task t;
        t.kind = FileWorkResult::Kind::Open;
        t.request_id = req_id;
        t.path = std::move(path);
        t.origin_doc_id = origin_doc_id;
        t.origin_state_token = origin_state_token;
        t.is_startup_open = is_startup_open;
        queue_.push_back(std::move(t));
        pending_opens_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

uint64_t FileWorker::enqueue_probe_path(std::filesystem::path path) {
    uint64_t request_id = 0u;
    {
        std::lock_guard lock(queue_mutex_);
        if (stopping_) return 0u;
        request_id = next_request_id_++;
        Task task;
        task.kind = FileWorkResult::Kind::ProbePath;
        task.request_id = request_id;
        task.path = std::move(path);
        queue_.push_back(std::move(task));
    }
    queue_cv_.notify_one();
    return request_id;
}

uint64_t FileWorker::enqueue_save(
    std::filesystem::path path,
    uint64_t doc_id,
    uint64_t state_token,
    bool update_path,
    ChnSaveSnapshot snapshot,
    std::shared_ptr<const CanonicalChainSnapshot> canonical_snapshot
) {
    uint64_t req_id = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (stopping_) return 0;

        // Strictly serial FIFO commit order across all paths and real-path aliases:
        // never replace a task in the middle of the queue, so an older save can never
        // execute or commit after a newer request.
        req_id = next_request_id_++;
        Task t;
        t.kind = FileWorkResult::Kind::Save;
        t.request_id = req_id;
        t.path = std::move(path);
        t.doc_id = doc_id;
        t.state_token = state_token;
        t.update_path = update_path;
        t.snapshot = std::move(snapshot);
        t.canonical_snapshot = std::move(canonical_snapshot);
        queue_.push_back(std::move(t));
        pending_saves_.fetch_add(1, std::memory_order_acq_rel);
    }
    queue_cv_.notify_one();
    return req_id;
}

std::vector<FileWorkResult> FileWorker::take_completed() {
    std::vector<FileWorkResult> out;
    std::lock_guard<std::mutex> lock(completed_mutex_);
    out.swap(completed_);
    return out;
}

void FileWorker::shutdown() {
    std::lock_guard<std::mutex> sd_lock(shutdown_mutex_);
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!stopping_) {
            stopping_ = true;
            // Drop unstarted read-only Opens, offline catalog loads, settings loads, locale loads,
            // and cache ops on shutdown, while preserving every already-queued durable Save and
            // SaveIsolatedSettings in exact FIFO order.
            for (auto it = queue_.begin(); it != queue_.end(); ) {
                if (it->kind == FileWorkResult::Kind::Open) {
                    it = queue_.erase(it);
                    pending_opens_.fetch_sub(1, std::memory_order_acq_rel);
                } else if (it->kind == FileWorkResult::Kind::LoadOfflineCatalog) {
                    it = queue_.erase(it);
                    pending_catalog_loads_.fetch_sub(1, std::memory_order_acq_rel);
                } else if (it->kind == FileWorkResult::Kind::LoadIsolatedSettings) {
                    it = queue_.erase(it);
                    pending_settings_loads_.fetch_sub(1, std::memory_order_acq_rel);
                } else if (it->kind == FileWorkResult::Kind::EncodeViewportClipboard
                           || it->kind == FileWorkResult::Kind::PasteClipboardImage
                           || it->kind == FileWorkResult::Kind::ProbePath) {
                    it = queue_.erase(it);
                } else if (it->kind == FileWorkResult::Kind::ManageCacheDir) {
                    it = queue_.erase(it);
                    pending_cache_ops_.fetch_sub(1, std::memory_order_acq_rel);
                } else if (it->kind == FileWorkResult::Kind::LoadLocale) {
                    it = queue_.erase(it);
                    pending_locale_loads_.fetch_sub(1, std::memory_order_acq_rel);
                } else {
                    ++it;
                }
            }
        }
    }
    queue_cv_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void FileWorker::push_result_and_notify(FileWorkResult res, std::atomic<uint32_t>* pending_counter) {
    {
        std::lock_guard<std::mutex> lock(completed_mutex_);
        completed_.push_back(std::move(res));
    }
    if (pending_counter) {
        pending_counter->fetch_sub(1, std::memory_order_acq_rel);
    }
    NotifyCallback cb;
    {
        std::lock_guard<std::mutex> lock(notify_mutex_);
        cb = notify_cb_;
    }
    if (cb) {
        cb();
    }
}

void FileWorker::worker_loop() {
    for (;;) {
        Task task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() { return !queue_.empty() || stopping_; });
            if (queue_.empty() && stopping_) {
                return;
            }
            task = std::move(queue_.front());
            queue_.pop_front();
        }

        if (task.kind == FileWorkResult::Kind::LoadOfflineCatalog) {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::LoadOfflineCatalog;
            res.request_id = task.request_id;
            res.path = task.path;

            OfflineCatalogLoadResult loaded = load_offline_catalog_file(task.path);
            res.ok = loaded.ok;
            res.catalog_missing = loaded.missing;
            res.complete_editor_catalog = loaded.complete_editor_catalog;
            res.run_semantics_status = loaded.run_semantics_status;
            res.run_semantics_error = std::move(loaded.run_semantics_error);
            res.error = std::move(loaded.error);
            if (loaded.ok) {
                res.offline_catalog = std::move(loaded.catalog);
            }

            push_result_and_notify(std::move(res), &pending_catalog_loads_);
        } else if (task.kind == FileWorkResult::Kind::LoadIsolatedSettings) {
            push_result_and_notify(
                FileWorkResult::from_isolated_settings(load_isolated_settings_setting_aside_damaged(task.path),
                    task.request_id),
                &pending_settings_loads_
            );
        } else if (task.kind == FileWorkResult::Kind::SaveIsolatedSettings) {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::SaveIsolatedSettings;
            res.request_id = task.request_id;
            res.path = task.path;

            SettingsWriteResult written = write_settings_snapshot(
                task.path, task.settings, task.settings_scope, res.settings_refused_damaged
            );
            res.ok = written.ok;
            res.settings_wrote_bytes = written.wrote_bytes;
            res.error = std::move(written.error);

            push_result_and_notify(std::move(res), &pending_settings_saves_);
        } else if (task.kind == FileWorkResult::Kind::ManageCacheDir) {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::ManageCacheDir;
            res.request_id = task.request_id;
            res.cache_clear_contents = task.cache_clear_contents;
            res.cache_package_id = std::move(task.cache_package_id);
            res.cache_setting_key = std::move(task.cache_setting_key);

            std::filesystem::path target_dir;
            std::string err;
            res.ok = manage_isolated_cache_dir_safe(
                task.path,
                task.cache_directory_key,
                task.cache_clear_contents,
                target_dir,
                err
            );
            res.path = std::move(target_dir);
            res.error = std::move(err);

            push_result_and_notify(std::move(res), &pending_cache_ops_);
        } else if (task.kind == FileWorkResult::Kind::LoadLocale) {
            // Skip superseded locale loads unless English fallback was still requested.
            const bool superseded = (task.request_id != latest_locale_req_id_.load(std::memory_order_acquire));
            if (superseded && !task.locale_load_english_fallback) {
                pending_locale_loads_.fetch_sub(1, std::memory_order_acq_rel);
                continue;
            }

            // Lazily resolve the isolated locales root off the UI thread once per exe_dir.
            if (!cached_locales_resolved_ || cached_locales_exe_dir_ != task.path) {
                cached_locales_exe_dir_ = task.path;
                cached_locales_root_ = resolve_locales_root_dir(task.path);
                cached_locales_resolved_ = true;
            }
            const std::filesystem::path& locales_root = cached_locales_root_;

            FileWorkResult res;
            res.kind = FileWorkResult::Kind::LoadLocale;
            res.request_id = task.request_id;
            res.locale_language = task.locale_language;

            if (task.locale_load_english_fallback) {
                LocaleLoadResult en_res = load_locale_bundle_file(locales_root, "en");
                if (en_res.ok) {
                    res.locale_english_bundle = std::move(en_res.bundle);
                }
                if (task.locale_language == "en") {
                    res.ok = en_res.ok;
                    res.locale_missing = en_res.missing;
                    res.path = std::move(en_res.path);
                    res.error = std::move(en_res.error);
                    res.locale_bundle = res.locale_english_bundle;
                    push_result_and_notify(std::move(res), &pending_locale_loads_);
                    continue;
                }
            }

            if (superseded) {
                // Only deliver the English fallback bundle if loaded; skip obsolete non-English JSON read.
                res.ok = (res.locale_english_bundle != nullptr);
                res.locale_language = "en";
                push_result_and_notify(std::move(res), &pending_locale_loads_);
                continue;
            }

            LocaleLoadResult loaded = load_locale_bundle_file(locales_root, task.locale_language);
            res.ok = loaded.ok;
            res.locale_missing = loaded.missing;
            res.path = std::move(loaded.path);
            res.error = std::move(loaded.error);
            res.locale_bundle = std::move(loaded.bundle);

            push_result_and_notify(std::move(res), &pending_locale_loads_);
        } else if (task.kind == FileWorkResult::Kind::SaveViewportPng) {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::SaveViewportPng;
            res.request_id = task.request_id;
            res.path = task.path;
            res.export_width = task.export_width;
            res.export_height = task.export_height;

            std::vector<uint8_t> png_bytes;
            std::string encode_err;
            const uint64_t expected_bytes =
                static_cast<uint64_t>(task.export_width) * static_cast<uint64_t>(task.export_height) * 4ULL;
            if (expected_bytes == 0u || task.export_bgra_pixels.size() != expected_bytes) {
                res.error = "Captured viewport pixel buffer size mismatch.";
            } else if (!preview::encode_bgra8_to_png_wic(
                    task.export_bgra_pixels.data(),
                    task.export_width,
                    task.export_height,
                    png_bytes,
                    encode_err)) {
                res.error = encode_err.empty() ? "Could not encode viewport PNG." : std::move(encode_err);
            } else {
                try {
                    if (task.path.has_parent_path()) {
                        std::error_code ec;
                        std::filesystem::create_directories(cn::files::write_path(task.path.parent_path()), ec);
                        if (ec) {
                            res.error = "Could not create export directory: " + ec.message();
                        }
                    }
                    if (res.error.empty()) {
                        cn::files::write_atomic(task.path, std::span<const uint8_t>(png_bytes.data(), png_bytes.size()));
                        res.ok = true;
                    }
                } catch (const std::exception& err) {
                    res.error = std::string("Could not write viewport PNG: ") + err.what();
                }
            }

            push_result_and_notify(std::move(res), nullptr);
        } else if (task.kind == FileWorkResult::Kind::EncodeViewportClipboard) {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::EncodeViewportClipboard;
            res.request_id = task.request_id;
            res.export_width = task.export_width;
            res.export_height = task.export_height;

            std::string enc_err;
            const uint64_t expected_bytes =
                static_cast<uint64_t>(task.export_width) * static_cast<uint64_t>(task.export_height) * 4ULL;
            if (expected_bytes == 0u || task.export_bgra_pixels.size() != expected_bytes) {
                res.error = "Captured viewport pixel buffer size mismatch.";
            } else {
                const bool png_ok = preview::encode_bgra8_to_png_wic(
                    task.export_bgra_pixels.data(),
                    task.export_width,
                    task.export_height,
                    res.encoded_png_bytes,
                    enc_err
                );
                if (!png_ok) {
                    res.error = enc_err.empty() ? "Could not encode viewport PNG for clipboard." : std::move(enc_err);
                } else {
                    std::string dib_err;
                    (void)build_dib_from_bgra8(
                        task.export_bgra_pixels.data(),
                        task.export_width,
                        task.export_height,
                        res.encoded_dib_bytes,
                        dib_err
                    );
                    res.ok = true;
                }
            }

            push_result_and_notify(std::move(res), nullptr);
        } else if (task.kind == FileWorkResult::Kind::PasteClipboardImage) {
            FileWorkResult res;
            res.kind = task.kind;
            res.request_id = task.request_id;
            res.doc_id = task.doc_id;
            try {
                res.path = store_clipboard_image(task.clipboard_sequence, task.chain_clipboard_format, res.error);
                res.ok = !res.path.empty();
            } catch (const std::exception& error) {
                res.error = std::string("Could not store the clipboard image: ") + error.what();
            }
            push_result_and_notify(std::move(res), nullptr);
        } else if (task.kind == FileWorkResult::Kind::ProbePath) {
            FileWorkResult res;
            res.kind = task.kind;
            res.request_id = task.request_id;
            std::error_code error;
            res.ok = std::filesystem::exists(task.path, error);
            push_result_and_notify(std::move(res), nullptr);
        } else if (task.kind == FileWorkResult::Kind::Open) {
            // Skip disk read/parse if a newer Open has already superseded this request.
            if (task.request_id != latest_open_req_id_.load(std::memory_order_acquire)) {
                pending_opens_.fetch_sub(1, std::memory_order_acq_rel);
                continue;
            }

            FileWorkResult res;
            res.kind = FileWorkResult::Kind::Open;
            res.request_id = task.request_id;
            res.path = task.path;
            res.origin_doc_id = task.origin_doc_id;
            res.origin_state_token = task.origin_state_token;
            res.is_startup_open = task.is_startup_open;

            ChnLoadResult loaded = read_chn_file(task.path);
            res.ok = loaded.ok;
            res.error = std::move(loaded.error);
            if (loaded.ok) {
                res.document = std::move(loaded.document);
            }

            push_result_and_notify(std::move(res), &pending_opens_);
        } else {
            FileWorkResult res;
            res.kind = FileWorkResult::Kind::Save;
            res.request_id = task.request_id;
            res.path = task.path;
            res.doc_id = task.doc_id;
            res.state_token = task.state_token;
            res.update_path = task.update_path;
            res.saved_canonical_snapshot = std::move(task.canonical_snapshot);

            ChnSaveResult saved = write_chn_snapshot_file(task.path, task.snapshot);
            res.ok = saved.ok;
            res.resolved_path = std::move(saved.resolved_path);
            res.error = std::move(saved.error);

            push_result_and_notify(std::move(res), &pending_saves_);
        }
    }
}

} // namespace cn::app
