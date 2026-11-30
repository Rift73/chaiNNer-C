#pragma once

#include <string>
#include <string_view>

namespace cn::app {

// Generates a standard lowercase RFC 4122 UUID string ("xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx").
// On Windows, uses rpcrt4.dll UuidCreate (with BCryptGenRandom fallback).
std::string generate_uuid_v4();

// Returns true if s is a 36-character RFC 4122 UUID string (hex digits with hyphens at 8,13,18,23).
bool is_uuid_string(std::string_view s) noexcept;

// Validates a caller-supplied node/edge identifier for deterministic replay:
// non-empty, valid UTF-8, bounded length, no ASCII control characters or leading/trailing whitespace.
bool is_valid_graph_id(std::string_view id) noexcept;

// Formats ReactFlow / chaiNNer handle strings matching src/common/util.ts:
//   stringifySourceHandle({ nodeId, outputId }) -> "<nodeId>-<outputId>"
//   stringifyTargetHandle({ nodeId, inputId })  -> "<nodeId>-<inputId>"
std::string make_source_handle(std::string_view node_id, int output_id);
std::string make_target_handle(std::string_view node_id, int input_id);

} // namespace cn::app
