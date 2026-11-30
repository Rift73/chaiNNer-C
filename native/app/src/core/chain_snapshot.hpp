#pragma once

#include "core/json.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cn::app {

struct NodeRecord;
struct EdgeRecord;

struct TransparentStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
    size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
};

// Exact canonical durable projection of a single node matching src/common/nodes/chainSnapshot.ts
// and save_file.cpp (build_node_json_from_snapshot):
//   top-level: id, type, position.{x, y}
//   data:      schemaId, inputData, inputHeight, outputHeight, nodeWidth, imageCompare,
//              isDisabled, isLocked, isCollapsed, isPassthrough, nodeName
// std::nullopt represents an omitted property (JS `undefined`), preserving the exact stock
// distinction between omitted keys vs explicit false / "" / {} / null.
// Compares structurally via core/json JsonValue::operator== (order-independent object keys
// and IEEE-754 double equality where -0.0 == +0.0) without generating serialized JSON strings.
struct CanonicalNodeState {
    std::optional<JsonValue> id;
    std::optional<JsonValue> type;
    std::optional<JsonValue> pos_x;
    std::optional<JsonValue> pos_y;

    std::optional<JsonValue> schema_id;
    std::optional<JsonValue> input_data;
    std::optional<JsonValue> input_height;
    std::optional<JsonValue> output_height;
    std::optional<JsonValue> node_width;
    std::optional<JsonValue> image_compare;
    std::optional<JsonValue> is_disabled;
    std::optional<JsonValue> is_locked;
    std::optional<JsonValue> is_collapsed;
    std::optional<JsonValue> is_passthrough;
    std::optional<JsonValue> node_name;

    bool operator==(const CanonicalNodeState& rhs) const noexcept;
};

// Exact canonical per-edge representation matching src/common/nodes/chainSnapshot.ts:
// [source, sourceHandle ?? null, target, targetHandle ?? null].
// Ignores edge id, type, animated, data, and edge ordering.
struct CanonicalEdgeEntry {
    std::string source;
    bool has_source_handle = false;
    std::string source_handle;
    std::string target;
    bool has_target_handle = false;
    std::string target_handle;

    bool operator==(const CanonicalEdgeEntry&) const noexcept = default;
};

struct CanonicalEdgeHash {
    size_t operator()(const CanonicalEdgeEntry& e) const noexcept;
};

using CanonicalEdgeMultiset = std::unordered_map<CanonicalEdgeEntry, size_t, CanonicalEdgeHash>;

// Exact structural canonical snapshot of durable chain content (captured only on load or save;
// never rebuilt or sorted on single-node edits or pointer moves).
struct CanonicalChainSnapshot {
    // Keyed by NodeRecord::id for O(1) incremental comparison on single-node edits.
    std::unordered_map<std::string, CanonicalNodeState, TransparentStringHash, std::equal_to<>> nodes;
    // Overflow list populated only if a malformed loaded file contains duplicate node IDs.
    std::vector<std::pair<std::string, CanonicalNodeState>> duplicate_nodes;
    // Exact order-independent multiset of canonical edge endpoint tuples (positive counts only).
    CanonicalEdgeMultiset edges;
    size_t total_edge_count = 0u;

    size_t total_node_count() const noexcept { return nodes.size() + duplicate_nodes.size(); }
    bool has_duplicate_node_ids() const noexcept { return !duplicate_nodes.empty(); }
    bool empty() const noexcept { return nodes.empty() && duplicate_nodes.empty() && edges.empty(); }
};

// Zero-allocation comparison between a live NodeRecord and a saved CanonicalNodeState using the
// exact same shared field projection as compute_canonical_chain_snapshot().
bool node_matches_canonical(const NodeRecord& node, const CanonicalNodeState& expected, int display_grid = 0) noexcept;

// Projects a single EdgeRecord into its canonical endpoint tuple.
CanonicalEdgeEntry canonicalize_edge_record(const EdgeRecord& edge);

// Computes a full structural canonical snapshot in O(N + E) with zero sorting or JSON serialization.
CanonicalChainSnapshot compute_canonical_chain_snapshot(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    int display_grid = 0
);

// Exact multiset node comparison used only as a fallback when duplicate node IDs are present.
bool nodes_match_canonical_snapshot_multiset(
    const std::vector<NodeRecord>& nodes,
    const CanonicalChainSnapshot& expected,
    int display_grid = 0
);

// Compares live graph nodes and edge multiset directly against a captured snapshot without
// sorting or serializing JSON (used for in-flight save matching on document transitions).
bool graph_matches_canonical_snapshot(
    const std::vector<NodeRecord>& nodes,
    bool has_duplicate_live_node_ids,
    const CanonicalEdgeMultiset& live_edges,
    size_t live_edge_total,
    const CanonicalChainSnapshot& expected,
    int display_grid = 0
);

} // namespace cn::app
