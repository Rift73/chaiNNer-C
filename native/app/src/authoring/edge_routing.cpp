#include "authoring/edge_routing.hpp"

#include "render/edge_geometry.hpp"
#include "render/frame_builder.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace cn::app {
namespace {

bool fits_insertion_port(
    ConnectionTypes& types, const ConnectionType& source, bool source_iterated,
    const NodeSchema& schema, size_t node, const InputSchema& input
) {
    return input.has_handle && !source.unavailable
        && (is_auto_iterable(schema) || is_iterated_input(schema, input.id) == source_iterated)
        && types.assignable(source, types.expected_input(node, input), input);
}

} // namespace

std::optional<EdgeInsertionPorts> resolve_edge_insertion_ports(
    std::span<const NodeRecord> nodes, const SchemaCatalog& catalog, ConnectionTypes& current,
    size_t inserted, IndexedOutput upstream, size_t target, int target_input,
    const GraphStore* live_store, std::optional<EdgeInsertionPorts> requested
) {
    const auto* schema = catalog.find(nodes[inserted].schema_id);
    const auto* target_schema = catalog.find(nodes[target].schema_id);
    const auto* destination = target_schema ? target_schema->find_input(target_input) : nullptr;
    const bool schema_less_breakpoint = !target_schema && is_breakpoint_node(nodes[target]) && target_input == 0;
    if (!schema || (!schema_less_breakpoint && (!destination || !destination->has_handle))) return std::nullopt;

    const auto upstream_type = current.output(upstream.node, upstream.port);
    const bool upstream_iterated = current.output_is_iterated(upstream.node, upstream.port);
    int wired_input = -1;
    for (const auto& input : schema->inputs) {
        if (requested && input.id != requested->input) continue;
        if (!fits_insertion_port(current, upstream_type, upstream_iterated, *schema, inserted, input)) continue;
        wired_input = input.id;
        break;
    }
    if (wired_input < 0) return std::nullopt;

    // The orphan now sees the upstream wire. Keep genuine facts on its upstream
    // dependencies and discard facts computed for its old unconnected inputs.
    // The right-hand check asks only for the target's input expectation, so an
    // acyclic graph never evaluates outputs downstream of the changed edge here.
    ConnectionTypes projected(nodes, catalog,
        [&](size_t node, int input) -> std::optional<IndexedOutput> {
            if (node == inserted && input == wired_input) return upstream;
            return current.incoming_source(node, input);
        }, nullptr, {},
        [&](size_t node) -> const RuntimeOutputTypes* {
            if (!live_store || node == inserted || node == target) return nullptr;
            return live_store->runtime_output_types(nodes[node].id);
        });

    for (const auto& output : schema->outputs) {
        if (!output.has_handle || (requested && output.id != requested->output)) continue;
        const auto type = projected.output(inserted, output.id);
        // The offline Pass Through breakpoint still accepts every available output.
        if (schema_less_breakpoint ? !type.unavailable
            : fits_insertion_port(projected, type, projected.output_is_iterated(inserted, output.id),
                *target_schema, target, *destination)) {
            return EdgeInsertionPorts{wired_input, output.id};
        }
    }
    return std::nullopt;
}

std::optional<EdgeInsertionCandidate> find_node_on_edge_insertion(
    const GraphStore& store,
    const GraphSceneGeometry& geometry,
    const SchemaCatalog& catalog,
    size_t dragged_node_index,
    double mouse_world_x,
    double mouse_world_y
) {
    const auto& nodes = store.nodes();
    const auto& edges = store.edges();
    if (dragged_node_index >= nodes.size() || dragged_node_index >= geometry.nodes().size()) {
        return std::nullopt;
    }
    if (!std::isfinite(mouse_world_x) || !std::isfinite(mouse_world_y)) {
        return std::nullopt;
    }

    const NodeRecord& dragged = nodes[dragged_node_index];
    if (dragged.is_locked || is_breakpoint_node(dragged) || is_note_schema(dragged.schema_id)) {
        return std::nullopt;
    }

    // Stock ReactFlowBox.tsx:168-173: only unconnected (orphan) ordinary nodes can be inserted onto an edge.
    const GraphTopologyIndex& topo = store.topology_index();
    if (topo.in_offset[dragged_node_index] != topo.in_offset[dragged_node_index + 1u]
        || topo.out_offset[dragged_node_index] != topo.out_offset[dragged_node_index + 1u]) {
        return std::nullopt;
    }

    const NodeSchema* dragged_schema = catalog.find(dragged.schema_id);
    if (!dragged_schema || dragged_schema->inputs.empty() || dragged_schema->outputs.empty()) {
        return std::nullopt;
    }

    const NodeWorldBox& box = geometry.nodes()[dragged_node_index].box;
    const double node_min_x = box.x;
    const double node_min_y = box.y;
    const double node_max_x = box.x + box.width;
    const double node_max_y = box.y + box.height;

    ConnectionTypes types(store, catalog);

    bool found = false;
    EdgeInsertionCandidate best{};
    double best_dist_sq = std::numeric_limits<double>::infinity();

    for (const EdgeGeometryEntry& eg : geometry.edges()) {
        if (eg.edge_index >= edges.size()
            || eg.src_node_index >= nodes.size()
            || eg.dst_node_index >= nodes.size()) {
            continue;
        }
        if (eg.src_node_index == dragged_node_index || eg.dst_node_index == dragged_node_index) {
            continue;
        }

        // Fast AABB reject against the curve's world bounding box.
        if (eg.max_x < node_min_x || eg.min_x > node_max_x
            || eg.max_y < node_min_y || eg.min_y > node_max_y) {
            continue;
        }

        const NodeRecord& src_node = nodes[eg.src_node_index];
        const NodeRecord& dst_node = nodes[eg.dst_node_index];
        if (src_node.is_locked || dst_node.is_locked) {
            continue;
        }

        const EdgeRecord& edge = edges[eg.edge_index];
        if (edge.source_output_id < 0 || edge.target_input_id < 0) {
            continue;
        }

        // Check curve-vs-AABB geometry before heavier type simulation.
        EdgeCurveGeometry curve{};
        curve.sx = eg.sx;
        curve.sy = eg.sy;
        curve.c1x = eg.c1x;
        curve.c1y = eg.c1y;
        curve.c2x = eg.c2x;
        curve.c2y = eg.c2y;
        curve.tx = eg.tx;
        curve.ty = eg.ty;
        curve.center_x = eg.center_x;
        curve.center_y = eg.center_y;
        curve.min_x = eg.min_x;
        curve.max_x = eg.max_x;
        curve.min_y = eg.min_y;
        curve.max_y = eg.max_y;
        curve.is_straight = eg.is_straight;

        if (!edge_curve_intersects_aabb(curve, node_min_x, node_min_y, node_max_x, node_max_y)) {
            continue;
        }

        const auto ports = resolve_edge_insertion_ports(nodes, catalog, types, dragged_node_index,
            {eg.src_node_index, edge.source_output_id}, eg.dst_node_index, edge.target_input_id, &store);
        if (!ports) {
            continue;
        }

        const double dist_sq = point_to_edge_curve_distance_sq_world(mouse_world_x, mouse_world_y, curve);
        if (!found || dist_sq < best_dist_sq) {
            found = true;
            best_dist_sq = dist_sq;
            best.edge_index = eg.edge_index;
            best.edge_id = edge.id;
            best.target_input_id = ports->input;
            best.source_output_id = ports->output;
            best.distance_world = std::sqrt(dist_sq);
        }
    }

    return found ? std::optional<EdgeInsertionCandidate>(std::move(best)) : std::nullopt;
}

} // namespace cn::app
