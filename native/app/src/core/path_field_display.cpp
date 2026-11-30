#include "core/path_field_display.hpp"

#include "authoring/input_values.hpp"
#include "core/node_card_state.hpp"

#include <algorithm>

namespace cn::app {
namespace {

constexpr std::string_view separators = "/\\";

constexpr bool is_separator(char ch) noexcept {
    return ch == '/' || ch == '\\';
}

// The root occupies the drive prefix or UNC server/share, including its first separator.
size_t win32_root_length(std::string_view path) noexcept {
    if (path.empty()) return 0;
    if (!is_separator(path.front())) {
        const char letter = path.front();
        const bool drive = ('A' <= letter && letter <= 'Z') || ('a' <= letter && letter <= 'z');
        if (!drive || path.size() < 2u || path[1] != ':') return 0;
        return path.size() > 2u && is_separator(path[2]) ? 3u : 2u;
    }
    if (path.size() >= 3u && is_separator(path[1]) && !is_separator(path[2])) {
        const auto server_end = path.find_first_of(separators, 2);
        const auto share = path.find_first_not_of(separators, server_end);
        if (share != std::string_view::npos) {
            const auto share_end = path.find_first_of(separators, share);
            return share_end == std::string_view::npos ? path.size() : share_end + 1u;
        }
    }
    return 1;
}

size_t trim_trailing_separators(std::string_view path, size_t root) noexcept {
    const auto last = path.find_last_not_of(separators);
    return last == std::string_view::npos ? root : std::max(root, last + 1u);
}

std::string_view win32_dirname(std::string_view path, size_t root, size_t end) noexcept {
    if (end > root) {
        const auto slash = path.find_last_of(separators, end - 1);
        if (slash != std::string_view::npos && slash >= root) return path.substr(0, slash);
    }
    return root != 0u ? path.substr(0, root) : std::string_view(".");
}

} // namespace

std::string_view file_input_display_basename(std::string_view path) noexcept {
    const size_t root = win32_root_length(path);
    const size_t end = trim_trailing_separators(path, root);
    if (end <= root) return {};
    const auto slash = path.find_last_of(separators, end - 1);
    const size_t start = slash == std::string_view::npos ? root : std::max(root, slash + 1u);
    return path.substr(start, end - start);
}

std::string_view split_file_path_dir(std::string_view path) noexcept {
    const size_t root = win32_root_length(path);
    const size_t end = trim_trailing_separators(path, root);
    // Stock's splitFilePath treats a trailing separator as an empty filename.
    return !path.empty() && is_separator(path.back())
        ? path.substr(0, end) : win32_dirname(path, root, end);
}

std::string_view split_file_path_basename(std::string_view path) noexcept {
    // The stock intrinsic splits off the last extension and treats a trailing separator as an empty name.
    const auto slash = path.find_last_of(separators);
    const auto filename = path.substr(slash == std::string_view::npos ? win32_root_length(path) : slash + 1u);
    const auto dot = filename.find_last_of('.');
    if (dot == std::string_view::npos || dot == 0u || filename == "..") return filename;
    return filename.substr(0, dot);
}

std::string_view parent_directory_path(std::string_view path, uint64_t times) noexcept {
    for (; times != 0u; --times) {
        const size_t root = win32_root_length(path);
        const auto parent = win32_dirname(path, root, trim_trailing_separators(path, root));
        if (parent == path) break;
        path = parent;
    }
    return path;
}

std::optional<std::string> go_into_directory_path(std::string_view base, std::string_view relative) {
    const size_t root = win32_root_length(base);
    // Resolving a drive-relative or root-relative path requires the worker's working directory.
    if (root < 3u || relative.empty() || is_separator(relative.front())) return std::nullopt;
    if (std::ranges::any_of(relative, [](unsigned char ch) {
        return ch < 0x20 || std::string_view("<>:\"|?*").find(static_cast<char>(ch)) != std::string_view::npos;
    })) return std::nullopt;

    std::string result;
    result.reserve(base.size() + relative.size() + 1u);
    const bool unc = is_separator(base.front());
    if (unc) result = "\\\\";
    for (const char ch : base.substr(unc ? 2u : 0u, root - (unc ? 2u : 0u))) {
        if (!is_separator(ch)) result.push_back(ch);
        else if (result.back() != '\\') result.push_back('\\');
    }
    if (result.back() != '\\') result.push_back('\\');
    const size_t root_end = result.size();
    const auto append = [&](std::string_view tail) {
        while (!tail.empty()) {
            const auto end = tail.find_first_of(separators);
            const auto part = tail.substr(0, end);
            if (part == "..") {
                if (result.size() > root_end) result.resize(std::max(root_end, result.find_last_of('\\')));
            } else if (!part.empty() && part != ".") {
                if (result.size() > root_end) result.push_back('\\');
                result.append(part);
            }
            if (end == std::string_view::npos) break;
            tail.remove_prefix(end + 1u);
        }
    };
    append(base.substr(root));
    append(relative);
    return result;
}

PathFieldDisplay resolve_path_field_display(
    const NodeSchema& schema, const NodeRecord& node, const InputSchema& input,
    size_t schema_input_index, bool is_connected, const NodeCardState& card_state
) noexcept {
    if (input.kind == "directory" && is_connected) {
        const auto path = card_state.connected_value_display(schema_input_index);
        return {path, path};
    }
    const auto* saved = resolve_effective_input_value(schema, node.input_data, input.id);
    if (!saved || !saved->is_string()) return {};
    const std::string_view path = saved->as_string();
    return {input.kind == "file" ? file_input_display_basename(path) : path, path};
}

} // namespace cn::app
