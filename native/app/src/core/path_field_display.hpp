#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

struct InputSchema;
struct NodeCardState;
struct NodeRecord;
struct NodeSchema;

// Lexical Windows path operations used by the released path nodes.
std::string_view file_input_display_basename(std::string_view path) noexcept;
std::string_view split_file_path_dir(std::string_view path) noexcept;
std::string_view split_file_path_basename(std::string_view path) noexcept;
std::string_view parent_directory_path(std::string_view path, uint64_t times) noexcept;
std::optional<std::string> go_into_directory_path(std::string_view base, std::string_view relative);

struct PathFieldDisplay {
    std::string_view display_text;
    std::string_view full_path;
};

// Borrows the saved scalar or the concrete assigned directory in the card's projection.
PathFieldDisplay resolve_path_field_display(
    const NodeSchema& schema, const NodeRecord& node, const InputSchema& input,
    size_t schema_input_index, bool is_connected, const NodeCardState& card_state
) noexcept;

} // namespace cn::app
