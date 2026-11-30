#pragma once

#include "core/connection_types.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string>

namespace cn::app {

class GraphSceneGeometry;

struct EdgeInsertionPorts {
    int input;
    int output;
};

// Use the same port selection for hover and for a requested pair at commit.
std::optional<EdgeInsertionPorts> resolve_edge_insertion_ports(
    std::span<const NodeRecord> nodes, const SchemaCatalog& catalog, ConnectionTypes& current,
    size_t inserted, IndexedOutput upstream, size_t target, int target_input,
    const GraphStore* live_store, std::optional<EdgeInsertionPorts> requested = std::nullopt);

// Candidate edge and compatible ports for stock Alt+Drag orphan node-on-edge insertion
// (src/renderer/components/ReactFlowBox.tsx & src/common/nodes/connectedInputs.ts).
struct EdgeInsertionCandidate {
    size_t edge_index = 0;
    std::string edge_id;
    int target_input_id = -1;
    int source_output_id = -1;
    double distance_world = 0.0;
};

// Finds the closest compatible edge intersecting the dragged single orphan ordinary node.
// Returns std::nullopt if the node is connected, locked, a breakpoint, a Note, or no edge matches.
std::optional<EdgeInsertionCandidate> find_node_on_edge_insertion(
    const GraphStore& store,
    const GraphSceneGeometry& geometry,
    const SchemaCatalog& catalog,
    size_t dragged_node_index,
    double mouse_world_x,
    double mouse_world_y
);

} // namespace cn::app
