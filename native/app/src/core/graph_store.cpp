#include "core/graph_store.hpp"

#include "authoring/graph_authoring.hpp"
#include "core/connection_types.hpp"
#include "core/editor_chain.hpp"
#include "core/settings.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <iterator>
#include <unordered_set>
#include <utility>

namespace cn::app {
namespace {

std::atomic<uint64_t> g_next_store_instance_id{1};

// HistoryProvider.tsx keeps 100 states: the current one and 99 to undo to.
constexpr size_t kMaxUndoSteps = 99u;

constexpr uint8_t kFeedsDropdown = 1u;
constexpr uint8_t kHasDropdownConnection = 2u;

uint64_t next_store_instance_id() noexcept {
    return g_next_store_instance_id.fetch_add(1, std::memory_order_relaxed);
}

} // namespace

GraphCommand GraphCommand::make_authoring(cn::app::AuthoringTransaction tx) {
    GraphCommand cmd;
    cmd.type = Type::AuthoringTransaction;
    cmd.coalesce_id = tx.coalesce_id;
    cmd.authoring_tx = std::make_shared<const cn::app::AuthoringTransaction>(std::move(tx));
    return cmd;
}

JsonValue GraphCommand::to_json() const {
    JsonValue obj = JsonValue::make_object();
    switch (type) {
        case Type::MoveNodes: {
            obj.set("type", "move_nodes");
            if (coalesce_id != 0) {
                obj.set("coalesceId", static_cast<double>(coalesce_id));
            }
            JsonValue arr = JsonValue::make_array();
            for (const auto& m : moves) {
                JsonValue entry = JsonValue::make_object();
                entry.set("nodeId", m.node_id);
                entry.set("oldX", m.old_x);
                entry.set("oldY", m.old_y);
                entry.set("newX", m.new_x);
                entry.set("newY", m.new_y);
                arr.as_array().push_back(std::move(entry));
            }
            obj.set("moves", std::move(arr));
            break;
        }
        case Type::SelectNodes: {
            obj.set("type", "select_nodes");
            JsonValue old_arr = JsonValue::make_array();
            for (const auto& id : old_selection) old_arr.as_array().emplace_back(id);
            JsonValue new_arr = JsonValue::make_array();
            for (const auto& id : new_selection) new_arr.as_array().emplace_back(id);
            obj.set("oldSelection", std::move(old_arr));
            obj.set("newSelection", std::move(new_arr));
            break;
        }
        case Type::SetNodeDisabled:
            obj.set("type", "set_node_disabled");
            if (!disables.empty()) {
                JsonValue arr = JsonValue::make_array();
                arr.as_array().reserve(disables.size());
                for (const auto& d : disables) {
                    JsonValue entry = JsonValue::make_object();
                    entry.set("nodeId", d.node_id);
                    entry.set("oldDisabled", d.old_disabled);
                    entry.set("newDisabled", d.new_disabled);
                    arr.as_array().push_back(std::move(entry));
                }
                obj.set("disables", std::move(arr));
            } else {
                obj.set("nodeId", target_node_id);
                obj.set("oldDisabled", old_disabled);
                obj.set("newDisabled", new_disabled);
            }
            break;
        case Type::AuthoringTransaction:
            obj.set("type", "authoring_transaction");
            if (coalesce_id != 0) {
                obj.set("coalesceId", static_cast<double>(coalesce_id));
            }
            if (authoring_tx) {
                obj.set("transaction", authoring_tx->to_json());
            }
            break;
    }
    return obj;
}

std::optional<GraphCommand> GraphCommand::from_json(const JsonValue& json) {
    if (!json.is_object()) return std::nullopt;
    const JsonValue* type_v = json.find("type");
    if (!type_v || !type_v->is_string()) return std::nullopt;
    const std::string& t = type_v->as_string();

    if (t == "move_nodes") {
        const JsonValue* moves_v = json.find("moves");
        if (!moves_v || !moves_v->is_array()) return std::nullopt;
        GraphCommand cmd;
        cmd.type = Type::MoveNodes;
        if (const JsonValue* cid = json.find("coalesceId"); cid && cid->is_number()) {
            cmd.coalesce_id = static_cast<uint64_t>(cid->as_number());
        }
        for (const auto& item : moves_v->as_array()) {
            if (!item.is_object()) return std::nullopt;
            const JsonValue* nid = item.find("nodeId");
            const JsonValue* ox = item.find("oldX");
            const JsonValue* oy = item.find("oldY");
            const JsonValue* nx = item.find("newX");
            const JsonValue* ny = item.find("newY");
            if (!nid || !nid->is_string() || !ox || !ox->is_number() || !oy || !oy->is_number()
                || !nx || !nx->is_number() || !ny || !ny->is_number()) {
                return std::nullopt;
            }
            cmd.moves.push_back({nid->as_string(), ox->as_number(), oy->as_number(), nx->as_number(), ny->as_number()});
        }
        return cmd;
    }

    if (t == "select_nodes") {
        const JsonValue* old_v = json.find("oldSelection");
        const JsonValue* new_v = json.find("newSelection");
        if (!old_v || !old_v->is_array() || !new_v || !new_v->is_array()) return std::nullopt;
        GraphCommand cmd;
        cmd.type = Type::SelectNodes;
        for (const auto& item : old_v->as_array()) {
            if (!item.is_string()) return std::nullopt;
            cmd.old_selection.push_back(item.as_string());
        }
        for (const auto& item : new_v->as_array()) {
            if (!item.is_string()) return std::nullopt;
            cmd.new_selection.push_back(item.as_string());
        }
        return cmd;
    }

    if (t == "set_node_disabled") {
        if (const JsonValue* list_v = json.find("disables"); list_v && list_v->is_array()) {
            GraphCommand cmd;
            cmd.type = Type::SetNodeDisabled;
            cmd.disables.reserve(list_v->as_array().size());
            for (const auto& item : list_v->as_array()) {
                if (!item.is_object()) return std::nullopt;
                const JsonValue* nid = item.find("nodeId");
                const JsonValue* od = item.find("oldDisabled");
                const JsonValue* nd = item.find("newDisabled");
                if (!nid || !nid->is_string() || !od || !od->is_bool() || !nd || !nd->is_bool()) {
                    return std::nullopt;
                }
                cmd.disables.push_back({nid->as_string(), od->as_bool(), nd->as_bool()});
            }
            return cmd;
        }
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* od = json.find("oldDisabled");
        const JsonValue* nd = json.find("newDisabled");
        if (!nid || !nid->is_string() || !od || !od->is_bool() || !nd || !nd->is_bool()) {
            return std::nullopt;
        }
        GraphCommand cmd;
        cmd.type = Type::SetNodeDisabled;
        cmd.target_node_id = nid->as_string();
        cmd.old_disabled = od->as_bool();
        cmd.new_disabled = nd->as_bool();
        return cmd;
    }

    if (t == "authoring_transaction") {
        const JsonValue* tx_v = json.find("transaction");
        if (!tx_v) return std::nullopt;
        auto parsed = cn::app::AuthoringTransaction::from_json(*tx_v);
        if (!parsed.has_value()) return std::nullopt;
        if (const JsonValue* cid = json.find("coalesceId");
            cid && cid->is_number() && std::isfinite(cid->as_number()) && cid->as_number() >= 0.0) {
            parsed->coalesce_id = static_cast<uint64_t>(cid->as_number());
        }
        return make_authoring(std::move(*parsed));
    }

    return std::nullopt;
}

std::optional<GraphCommand> GraphCommand::inverted() const {
    switch (type) {
        case Type::MoveNodes: {
            GraphCommand inv;
            inv.type = Type::MoveNodes;
            inv.moves.reserve(moves.size());
            for (const auto& m : moves) {
                inv.moves.push_back({m.node_id, m.new_x, m.new_y, m.old_x, m.old_y});
            }
            return inv;
        }
        case Type::SelectNodes: {
            GraphCommand inv;
            inv.type = Type::SelectNodes;
            inv.old_selection = new_selection;
            inv.new_selection = old_selection;
            return inv;
        }
        case Type::SetNodeDisabled: {
            GraphCommand inv;
            inv.type = Type::SetNodeDisabled;
            if (!disables.empty()) {
                inv.disables.reserve(disables.size());
                for (const auto& d : disables) {
                    inv.disables.push_back({d.node_id, d.new_disabled, d.old_disabled});
                }
            } else {
                inv.target_node_id = target_node_id;
                inv.old_disabled = new_disabled;
                inv.new_disabled = old_disabled;
            }
            return inv;
        }
        case Type::AuthoringTransaction: {
            if (!authoring_tx) return std::nullopt;
            return make_authoring(authoring_tx->inverted());
        }
    }
    return std::nullopt;
}

GraphStore::GraphStore()
    : saved_snapshot_(std::make_shared<const CanonicalChainSnapshot>()),
      instance_id_(next_store_instance_id()) {}

GraphStore::GraphStore(const GraphStore& other)
    : envelope_(other.envelope_),
      nodes_(other.nodes_),
      edges_(other.edges_),
      index_by_id_(other.index_by_id_),
      selected_indices_(other.selected_indices_),
      saved_snapshot_(other.saved_snapshot_),
      dirty_node_ids_(other.dirty_node_ids_),
      live_edge_counts_(other.live_edge_counts_),
      dirty_edge_key_count_(other.dirty_edge_key_count_),
      has_duplicate_live_node_ids_(other.has_duplicate_live_node_ids_),
      duplicate_nodes_dirty_(other.duplicate_nodes_dirty_),
      cached_is_dirty_(other.cached_is_dirty_),
      display_grid_(other.display_grid_),
      compared_display_grid_(other.compared_display_grid_),
      topology_index_{},
      topology_index_valid_(false),
      edge_index_by_id_{},
      edge_index_valid_(false),
      has_duplicate_live_edge_ids_(false),
      undo_stack_(other.undo_stack_),
      redo_stack_(other.redo_stack_),
      repeated_connections_(other.repeated_connections_),
      active_move_gesture_(other.active_move_gesture_),
      tentative_coalesce_id_(other.tentative_coalesce_id_),
      tentative_coalesce_type_(other.tentative_coalesce_type_),
      tentative_coalesce_redo_(other.tentative_coalesce_redo_),
      instance_id_(next_store_instance_id()),
      document_id_(other.document_id_),
      next_state_token_(other.next_state_token_),
      current_state_token_(other.current_state_token_),
      saved_state_token_(other.saved_state_token_),
      revision_(other.revision_),
      topology_revision_(other.topology_revision_),
      layout_revision_(other.layout_revision_),
      content_revision_(other.content_revision_),
      geometry_revision_(other.geometry_revision_),
      selection_revision_(other.selection_revision_),
      runtime_nodes_(other.runtime_nodes_),
      next_runtime_generation_(other.next_runtime_generation_),
      runtime_output_revision_(other.runtime_output_revision_) {}

GraphStore& GraphStore::operator=(const GraphStore& other) {
    if (this == &other) return *this;
    envelope_ = other.envelope_;
    nodes_ = other.nodes_;
    edges_ = other.edges_;
    index_by_id_ = other.index_by_id_;
    selected_indices_ = other.selected_indices_;
    saved_snapshot_ = other.saved_snapshot_;
    dirty_node_ids_ = other.dirty_node_ids_;
    live_edge_counts_ = other.live_edge_counts_;
    dirty_edge_key_count_ = other.dirty_edge_key_count_;
    has_duplicate_live_node_ids_ = other.has_duplicate_live_node_ids_;
    duplicate_nodes_dirty_ = other.duplicate_nodes_dirty_;
    cached_is_dirty_ = other.cached_is_dirty_;
    display_grid_ = other.display_grid_;
    compared_display_grid_ = other.compared_display_grid_;
    topology_index_ = {};
    topology_index_valid_ = false;
    edge_index_by_id_.clear();
    edge_index_valid_ = false;
    has_duplicate_live_edge_ids_ = false;
    undo_stack_ = other.undo_stack_;
    redo_stack_ = other.redo_stack_;
    repeated_connections_ = other.repeated_connections_;
    active_move_gesture_ = other.active_move_gesture_;
    tentative_coalesce_id_ = other.tentative_coalesce_id_;
    tentative_coalesce_type_ = other.tentative_coalesce_type_;
    tentative_coalesce_redo_ = other.tentative_coalesce_redo_;
    instance_id_ = next_store_instance_id();
    document_id_ = other.document_id_;
    next_state_token_ = other.next_state_token_;
    current_state_token_ = other.current_state_token_;
    saved_state_token_ = other.saved_state_token_;
    revision_ = other.revision_;
    topology_revision_ = other.topology_revision_;
    layout_revision_ = other.layout_revision_;
    content_revision_ = other.content_revision_;
    geometry_revision_ = other.geometry_revision_;
    selection_revision_ = other.selection_revision_;
    runtime_nodes_ = other.runtime_nodes_;
    next_runtime_generation_ = other.next_runtime_generation_;
    runtime_output_revision_ = other.runtime_output_revision_;
    return *this;
}

GraphStore::GraphStore(GraphStore&& other)
    : envelope_(std::move(other.envelope_)),
      nodes_(std::move(other.nodes_)),
      edges_(std::move(other.edges_)),
      index_by_id_(std::move(other.index_by_id_)),
      selected_indices_(std::move(other.selected_indices_)),
      saved_snapshot_(std::move(other.saved_snapshot_)),
      dirty_node_ids_(std::move(other.dirty_node_ids_)),
      live_edge_counts_(std::move(other.live_edge_counts_)),
      dirty_edge_key_count_(other.dirty_edge_key_count_),
      has_duplicate_live_node_ids_(other.has_duplicate_live_node_ids_),
      duplicate_nodes_dirty_(other.duplicate_nodes_dirty_),
      cached_is_dirty_(other.cached_is_dirty_),
      display_grid_(other.display_grid_),
      compared_display_grid_(other.compared_display_grid_),
      topology_index_(std::move(other.topology_index_)),
      topology_index_valid_(other.topology_index_valid_),
      edge_index_by_id_(std::move(other.edge_index_by_id_)),
      edge_index_valid_(other.edge_index_valid_),
      has_duplicate_live_edge_ids_(other.has_duplicate_live_edge_ids_),
      undo_stack_(std::move(other.undo_stack_)),
      redo_stack_(std::move(other.redo_stack_)),
      repeated_connections_(std::move(other.repeated_connections_)),
      active_move_gesture_(std::move(other.active_move_gesture_)),
      tentative_coalesce_id_(other.tentative_coalesce_id_),
      tentative_coalesce_type_(other.tentative_coalesce_type_),
      tentative_coalesce_redo_(std::move(other.tentative_coalesce_redo_)),
      instance_id_(other.instance_id_),
      document_id_(other.document_id_),
      next_state_token_(other.next_state_token_),
      current_state_token_(other.current_state_token_),
      saved_state_token_(other.saved_state_token_),
      revision_(other.revision_),
      topology_revision_(other.topology_revision_),
      layout_revision_(other.layout_revision_),
      content_revision_(other.content_revision_),
      geometry_revision_(other.geometry_revision_),
      selection_revision_(other.selection_revision_),
      runtime_nodes_(std::move(other.runtime_nodes_)),
      next_runtime_generation_(other.next_runtime_generation_),
      runtime_output_revision_(other.runtime_output_revision_) {
    other.instance_id_ = next_store_instance_id();
    other.topology_index_valid_ = false;
    other.edge_index_valid_ = false;
    other.has_duplicate_live_edge_ids_ = false;
    other.active_move_gesture_ = {};
    other.tentative_coalesce_id_ = 0;
    other.dirty_node_ids_.clear();
    other.live_edge_counts_.clear();
    other.dirty_edge_key_count_ = 0u;
    other.has_duplicate_live_node_ids_ = false;
    other.duplicate_nodes_dirty_ = false;
    other.cached_is_dirty_ = false;
}

GraphStore& GraphStore::operator=(GraphStore&& other) {
    if (this == &other) return *this;
    envelope_ = std::move(other.envelope_);
    nodes_ = std::move(other.nodes_);
    edges_ = std::move(other.edges_);
    index_by_id_ = std::move(other.index_by_id_);
    selected_indices_ = std::move(other.selected_indices_);
    saved_snapshot_ = std::move(other.saved_snapshot_);
    dirty_node_ids_ = std::move(other.dirty_node_ids_);
    live_edge_counts_ = std::move(other.live_edge_counts_);
    dirty_edge_key_count_ = other.dirty_edge_key_count_;
    has_duplicate_live_node_ids_ = other.has_duplicate_live_node_ids_;
    duplicate_nodes_dirty_ = other.duplicate_nodes_dirty_;
    cached_is_dirty_ = other.cached_is_dirty_;
    display_grid_ = other.display_grid_;
    compared_display_grid_ = other.compared_display_grid_;
    topology_index_ = std::move(other.topology_index_);
    topology_index_valid_ = other.topology_index_valid_;
    edge_index_by_id_ = std::move(other.edge_index_by_id_);
    edge_index_valid_ = other.edge_index_valid_;
    has_duplicate_live_edge_ids_ = other.has_duplicate_live_edge_ids_;
    undo_stack_ = std::move(other.undo_stack_);
    redo_stack_ = std::move(other.redo_stack_);
    repeated_connections_ = std::move(other.repeated_connections_);
    active_move_gesture_ = std::move(other.active_move_gesture_);
    tentative_coalesce_id_ = other.tentative_coalesce_id_;
    tentative_coalesce_type_ = other.tentative_coalesce_type_;
    tentative_coalesce_redo_ = std::move(other.tentative_coalesce_redo_);
    instance_id_ = other.instance_id_;
    document_id_ = other.document_id_;
    next_state_token_ = other.next_state_token_;
    current_state_token_ = other.current_state_token_;
    saved_state_token_ = other.saved_state_token_;
    revision_ = other.revision_;
    topology_revision_ = other.topology_revision_;
    layout_revision_ = other.layout_revision_;
    content_revision_ = other.content_revision_;
    geometry_revision_ = other.geometry_revision_;
    selection_revision_ = other.selection_revision_;
    runtime_nodes_ = std::move(other.runtime_nodes_);
    next_runtime_generation_ = other.next_runtime_generation_;
    runtime_output_revision_ = other.runtime_output_revision_;
    other.instance_id_ = next_store_instance_id();
    other.topology_index_valid_ = false;
    other.edge_index_valid_ = false;
    other.has_duplicate_live_edge_ids_ = false;
    other.active_move_gesture_ = {};
    other.tentative_coalesce_id_ = 0;
    other.dirty_node_ids_.clear();
    other.live_edge_counts_.clear();
    other.dirty_edge_key_count_ = 0u;
    other.has_duplicate_live_node_ids_ = false;
    other.duplicate_nodes_dirty_ = false;
    other.cached_is_dirty_ = false;
    return *this;
}

void GraphStore::rebuild_index() {
    index_by_id_.clear();
    index_by_id_.reserve(nodes_.size());
    for (size_t i = 0; i < nodes_.size(); ++i) {
        index_by_id_[nodes_[i].id] = i;
    }
    has_duplicate_live_node_ids_ = (index_by_id_.size() != nodes_.size());
}

void GraphStore::rebuild_edge_index() const {
    edge_index_by_id_.clear();
    edge_index_by_id_.reserve(edges_.size());
    for (size_t i = 0; i < edges_.size(); ++i) {
        edge_index_by_id_[edges_[i].id] = i;
    }
    has_duplicate_live_edge_ids_ = (edge_index_by_id_.size() != edges_.size());
    edge_index_valid_ = true;
}

void GraphStore::rebuild_selected_indices() {
    selected_indices_.clear();
    for (size_t i = 0; i < nodes_.size(); ++i) {
        if (nodes_[i].selected) {
            selected_indices_.push_back(i);
        }
    }
}

void GraphStore::rebuild_topology_index() const {
    const size_t n_count = nodes_.size();
    const size_t e_count = edges_.size();

    topology_index_.out_offset.assign(n_count + 1u, 0u);
    topology_index_.in_offset.assign(n_count + 1u, 0u);
    topology_index_.edge_source_node.resize(e_count);
    topology_index_.edge_target_node.resize(e_count);
    topology_index_.dropdown_catalog_generation = 0;
    topology_index_.dropdown_reachability.clear();

    for (size_t ei = 0; ei < e_count; ++ei) {
        const EdgeRecord& e = edges_[ei];
        const auto sidx = find_node_index(e.source);
        const auto tidx = find_node_index(e.target);
        if (sidx.has_value()) {
            const uint32_t u = static_cast<uint32_t>(*sidx);
            topology_index_.edge_source_node[ei] = u;
            ++topology_index_.out_offset[static_cast<size_t>(u) + 1u];
        } else {
            topology_index_.edge_source_node[ei] = GraphTopologyIndex::kInvalidNodeIndex;
        }
        if (tidx.has_value()) {
            const uint32_t v = static_cast<uint32_t>(*tidx);
            topology_index_.edge_target_node[ei] = v;
            ++topology_index_.in_offset[static_cast<size_t>(v) + 1u];
        } else {
            topology_index_.edge_target_node[ei] = GraphTopologyIndex::kInvalidNodeIndex;
        }
    }

    for (size_t i = 0; i < n_count; ++i) {
        topology_index_.out_offset[i + 1u] += topology_index_.out_offset[i];
        topology_index_.in_offset[i + 1u] += topology_index_.in_offset[i];
    }

    topology_index_.out_edges.resize(topology_index_.out_offset[n_count]);
    topology_index_.in_edges.resize(topology_index_.in_offset[n_count]);

    std::vector<uint32_t> out_cursor(topology_index_.out_offset.begin(), topology_index_.out_offset.begin() + static_cast<std::ptrdiff_t>(n_count));
    std::vector<uint32_t> in_cursor(topology_index_.in_offset.begin(), topology_index_.in_offset.begin() + static_cast<std::ptrdiff_t>(n_count));

    for (size_t ei = 0; ei < e_count; ++ei) {
        const uint32_t u = topology_index_.edge_source_node[ei];
        if (u != GraphTopologyIndex::kInvalidNodeIndex) {
            topology_index_.out_edges[out_cursor[u]++] = static_cast<uint32_t>(ei);
        }
        const uint32_t v = topology_index_.edge_target_node[ei];
        if (v != GraphTopologyIndex::kInvalidNodeIndex) {
            topology_index_.in_edges[in_cursor[v]++] = static_cast<uint32_t>(ei);
        }
    }

    topology_index_valid_ = true;
}

const GraphTopologyIndex& GraphStore::topology_index() const {
    if (!topology_index_valid_) {
        rebuild_topology_index();
    }
    return topology_index_;
}

void GraphStore::append_dropdown_recipients(
    std::span<const size_t> sources, const SchemaCatalog& catalog, std::vector<size_t>& candidates
) {
    if (sources.empty() || edges_.empty()) return;
    (void)topology_index();
    auto& graph = topology_index_;
    if (std::ranges::none_of(sources, [&](size_t node) {
        return graph.out_offset[node] != graph.out_offset[node + 1u];
    })) return;

    auto& reachability = graph.dropdown_reachability;
    const auto is_dependency_input = [&](size_t node, int input) {
        const auto* schema = catalog.find(nodes_[node].schema_id);
        return schema && std::ranges::binary_search(schema->dependent_dropdown_graph_inputs, input);
    };

    if (graph.dropdown_catalog_generation != catalog.generation()) {
        reachability.clear();
        // Find ancestors of wires terminating at a graph-dependent condition input.
        // Ordinary wires into the same node do not make their sources relevant.
        std::vector<uint32_t> ancestors;
        const auto mark_ancestor = [&](uint32_t node) {
            if (node != GraphTopologyIndex::kInvalidNodeIndex && !(reachability[node] & kFeedsDropdown)) {
                reachability[node] |= kFeedsDropdown;
                ancestors.push_back(node);
            }
        };
        for (size_t target = 0; target < nodes_.size(); ++target) {
            if (graph.in_offset[target] == graph.in_offset[target + 1u]) continue;
            const auto* schema = catalog.find(nodes_[target].schema_id);
            if (!schema || schema->dependent_dropdown_graph_inputs.empty()) continue;
            for (uint32_t p = graph.in_offset[target]; p < graph.in_offset[target + 1u]; ++p) {
                const uint32_t edge = graph.in_edges[p];
                const uint32_t source = graph.edge_source_node[edge];
                if (source == GraphTopologyIndex::kInvalidNodeIndex
                    || !std::ranges::binary_search(schema->dependent_dropdown_graph_inputs, edges_[edge].target_input_id)) continue;
                if (reachability.empty()) reachability.resize(nodes_.size());
                reachability[target] |= kHasDropdownConnection;
                mark_ancestor(source);
            }
        }
        for (size_t i = 0; i < ancestors.size(); ++i) {
            const uint32_t node = ancestors[i];
            for (uint32_t p = graph.in_offset[node]; p < graph.in_offset[node + 1u]; ++p) {
                mark_ancestor(graph.edge_source_node[graph.in_edges[p]]);
            }
        }
        graph.dropdown_catalog_generation = catalog.generation();
    }
    if (reachability.empty()) return;

    std::unordered_set<size_t> visited;
    std::vector<size_t> pending;
    const auto enqueue = [&](size_t node) {
        if ((reachability[node] & kFeedsDropdown) && visited.insert(node).second) pending.push_back(node);
    };
    for (const size_t source : sources) enqueue(source);
    for (size_t i = 0; i < pending.size(); ++i) {
        const size_t node = pending[i];
        for (uint32_t p = graph.out_offset[node]; p < graph.out_offset[node + 1u]; ++p) {
            const uint32_t edge = graph.out_edges[p];
            const uint32_t target = graph.edge_target_node[edge];
            if (target == GraphTopologyIndex::kInvalidNodeIndex) continue;
            if ((reachability[target] & kHasDropdownConnection) && is_dependency_input(target, edges_[edge].target_input_id)) {
                candidates.push_back(target);
            }
            enqueue(target);
        }
    }
}

void GraphStore::reconcile_dropdown_edits(AuthoringTransaction& tx, const SchemaCatalog& catalog) {
    std::vector<size_t> candidates;
    const auto collect_step = [&](const AuthoringStep& step) -> std::optional<size_t> {
        std::string_view id;
        std::optional<int> edited_input;
        bool wire_changed = false;
        switch (step.kind) {
            case AuthoringStep::Kind::InsertNode:
                id = step.node.id;
                break;
            case AuthoringStep::Kind::InsertEdge:
            case AuthoringStep::Kind::RemoveEdge:
                id = step.edge.target;
                edited_input = step.edge.target_input_id;
                wire_changed = true;
                break;
            case AuthoringStep::Kind::SetNodeInput:
                id = step.node_id;
                edited_input = step.input_id;
                break;
            case AuthoringStep::Kind::SetNodeProperty:
                if (step.property != NodeAuthoringProperty::Inputs && step.property != NodeAuthoringProperty::Disabled
                    && step.property != NodeAuthoringProperty::Passthrough) return std::nullopt;
                id = step.node_id;
                break;
            default:
                return std::nullopt;
        }
        const auto index = find_node_index(id);
        if (!index) return std::nullopt;
        const auto* schema = catalog.find(nodes_[*index].schema_id);
        if (schema && !schema->dependent_dropdown_layouts.empty()) {
            const auto& dependencies = wire_changed ? schema->dependent_dropdown_graph_inputs
                                                   : schema->dependent_dropdown_local_inputs;
            if (!edited_input || std::ranges::binary_search(dependencies, *edited_input)) candidates.push_back(*index);
        }
        if (step.kind != AuthoringStep::Kind::InsertNode && !edges_.empty() && (!schema || !schema->outputs.empty())) {
            return index;
        }
        return std::nullopt;
    };
    if (tx.steps.size() == 1u) {
        if (const auto source = collect_step(tx.steps.front())) append_dropdown_recipients({&*source, 1u}, catalog, candidates);
    } else {
        std::vector<size_t> changed_outputs;
        for (const auto& step : tx.steps) {
            if (const auto source = collect_step(step)) changed_outputs.push_back(*source);
        }
        append_dropdown_recipients(changed_outputs, catalog, candidates);
    }
    if (candidates.empty()) return;

    ConnectionTypes types(*this, catalog);
    AuthoringTransaction corrections;
    reconcile_dependent_dropdowns(nodes_, candidates, catalog, types, &corrections);
    if (corrections.empty()) return;
    on_transaction_applied(corrections);
    tx.steps.insert(tx.steps.end(), std::make_move_iterator(corrections.steps.begin()),
                    std::make_move_iterator(corrections.steps.end()));
}

bool GraphStore::reconcile_dropdowns_for_output_changes(std::span<const std::string> sources, const SchemaCatalog& catalog) {
    if (envelope_.read_only || sources.empty() || edges_.empty()) return false;
    std::vector<size_t> indices;
    for (const auto& source : sources) {
        if (const auto index = find_node_index(source)) indices.push_back(*index);
    }
    std::vector<size_t> candidates;
    append_dropdown_recipients(indices, catalog, candidates);
    if (candidates.empty()) return false;

    ConnectionTypes types(*this, catalog);
    AuthoringTransaction corrections;
    reconcile_dependent_dropdowns(nodes_, candidates, catalog, types, &corrections);
    if (corrections.empty()) return false;

    // Keep the history token of an in-flight move independent of this durable edit.
    if (active_move_gesture_.active) (void)finish_move_gesture(true);
    on_transaction_applied(corrections);
    commit_history_command(GraphCommand::make_authoring(std::move(corrections)), true);
    return true;
}

void GraphStore::update_cached_is_dirty() {
    if (envelope_.read_only) {
        cached_is_dirty_ = false;
        return;
    }
    if (compared_display_grid_ != display_grid_) recompute_dirty_nodes_against_saved();
    const bool has_unsaved_changes = !saved_snapshot_
        || !dirty_node_ids_.empty()
        || dirty_edge_key_count_ != 0u
        || duplicate_nodes_dirty_;
    cached_is_dirty_ = has_unsaved_changes && (!nodes_.empty() || !envelope_.source_path.empty());
}

void GraphStore::refresh_dirty_node(std::string_view node_id) {
    if (!saved_snapshot_ || compared_display_grid_ != display_grid_) {
        return;
    }
    if (saved_snapshot_->has_duplicate_node_ids() || has_duplicate_live_node_ids_ || duplicate_nodes_dirty_) {
        recompute_dirty_nodes_against_saved();
        return;
    }

    const auto live_idx = find_node_index(node_id);
    const auto saved_it = saved_snapshot_->nodes.find(node_id);

    bool matches = false;
    if (live_idx.has_value() && saved_it != saved_snapshot_->nodes.end()) {
        matches = node_matches_canonical(nodes_[*live_idx], saved_it->second, display_grid_);
    } else if (!live_idx.has_value() && saved_it == saved_snapshot_->nodes.end()) {
        matches = true;
    }

    if (matches) {
        if (const auto dit = dirty_node_ids_.find(node_id); dit != dirty_node_ids_.end()) {
            dirty_node_ids_.erase(dit);
        }
    } else if (!dirty_node_ids_.contains(node_id)) {
        dirty_node_ids_.emplace(node_id);
    }
}

void GraphStore::adjust_live_edge(const EdgeRecord& edge, int delta) {
    CanonicalEdgeEntry key = canonicalize_edge_record(edge);
    size_t saved_count = 0u;
    if (saved_snapshot_) {
        if (const auto sit = saved_snapshot_->edges.find(key); sit != saved_snapshot_->edges.end()) {
            saved_count = sit->second;
        }
    }

    size_t old_live = 0u;
    auto lit = live_edge_counts_.find(key);
    if (lit != live_edge_counts_.end()) {
        old_live = lit->second;
    }

    size_t new_live = old_live;
    if (delta > 0) {
        new_live = old_live + static_cast<size_t>(delta);
    } else if (delta < 0) {
        const size_t dec = static_cast<size_t>(-delta);
        new_live = (old_live > dec) ? (old_live - dec) : 0u;
    }

    if (new_live == 0u) {
        if (lit != live_edge_counts_.end()) {
            live_edge_counts_.erase(lit);
        }
    } else if (lit != live_edge_counts_.end()) {
        lit->second = new_live;
    } else {
        live_edge_counts_.emplace(std::move(key), new_live);
    }

    if (saved_snapshot_) {
        const bool was_diff = (old_live != saved_count);
        const bool now_diff = (new_live != saved_count);
        if (!was_diff && now_diff) {
            ++dirty_edge_key_count_;
        } else if (was_diff && !now_diff && dirty_edge_key_count_ > 0u) {
            --dirty_edge_key_count_;
        }
    }
}

void GraphStore::recompute_dirty_nodes_against_saved() {
    compared_display_grid_ = display_grid_;
    dirty_node_ids_.clear();
    duplicate_nodes_dirty_ = false;
    if (!saved_snapshot_) {
        return;
    }
    if (has_duplicate_live_node_ids_ || saved_snapshot_->has_duplicate_node_ids()) {
        duplicate_nodes_dirty_ = !nodes_match_canonical_snapshot_multiset(nodes_, *saved_snapshot_, display_grid_);
        return;
    }

    for (const NodeRecord& n : nodes_) {
        const auto sit = saved_snapshot_->nodes.find(n.id);
        if (sit == saved_snapshot_->nodes.end() || !node_matches_canonical(n, sit->second, display_grid_)) {
            dirty_node_ids_.insert(n.id);
        }
    }
    for (const auto& entry : saved_snapshot_->nodes) {
        if (!index_by_id_.contains(entry.first)) {
            dirty_node_ids_.insert(entry.first);
        }
    }
}

void GraphStore::recompute_dirty_edges_against_saved() noexcept {
    dirty_edge_key_count_ = 0u;
    if (!saved_snapshot_) {
        return;
    }
    for (const auto& [edge_key, live_cnt] : live_edge_counts_) {
        const auto sit = saved_snapshot_->edges.find(edge_key);
        const size_t saved_cnt = (sit != saved_snapshot_->edges.end()) ? sit->second : 0u;
        if (live_cnt != saved_cnt) {
            ++dirty_edge_key_count_;
        }
    }
    for (const auto& [edge_key, saved_cnt] : saved_snapshot_->edges) {
        if (saved_cnt != 0u && !live_edge_counts_.contains(edge_key)) {
            ++dirty_edge_key_count_;
        }
    }
}

std::shared_ptr<const CanonicalChainSnapshot> GraphStore::capture_canonical_snapshot() const {
    if (saved_snapshot_ && compared_display_grid_ == display_grid_
        && dirty_node_ids_.empty()
        && dirty_edge_key_count_ == 0u
        && !duplicate_nodes_dirty_) {
        return saved_snapshot_;
    }

    return std::make_shared<const CanonicalChainSnapshot>(
        compute_canonical_chain_snapshot(nodes_, edges_, display_grid_)
    );
}

bool GraphStore::matches_canonical_snapshot(const CanonicalChainSnapshot& snapshot) const {
    if (saved_snapshot_.get() == &snapshot && compared_display_grid_ == display_grid_) {
        return dirty_node_ids_.empty() && dirty_edge_key_count_ == 0u && !duplicate_nodes_dirty_;
    }
    return graph_matches_canonical_snapshot(
        nodes_, has_duplicate_live_node_ids_, live_edge_counts_, edges_.size(), snapshot, display_grid_
    );
}

void GraphStore::update_index_for_transaction(const cn::app::AuthoringTransaction& tx) {
    bool touched_nodes = false;
    bool only_back_inserts = true;
    const size_t prev_count = index_by_id_.size();
    size_t insert_count = 0;

    for (const auto& step : tx.steps) {
        if (step.kind == AuthoringStep::Kind::InsertNode) {
            touched_nodes = true;
            ++insert_count;
            if (step.index < prev_count || step.index >= nodes_.size() || nodes_[step.index].id != step.node.id) {
                only_back_inserts = false;
            }
        } else if (step.kind == AuthoringStep::Kind::RemoveNode) {
            touched_nodes = true;
            only_back_inserts = false;
        }
    }

    if (!touched_nodes) {
        return;
    }
    if (only_back_inserts && prev_count + insert_count == nodes_.size()) {
        for (const auto& step : tx.steps) {
            if (step.kind == AuthoringStep::Kind::InsertNode) {
                index_by_id_[step.node.id] = step.index;
            }
        }
        has_duplicate_live_node_ids_ = (index_by_id_.size() != nodes_.size());
        return;
    }
    rebuild_index();
}

void GraphStore::on_transaction_applied(const cn::app::AuthoringTransaction& tx) {
    update_index_for_transaction(tx);

    bool touched_topology = false;
    bool touched_layout = false;
    bool touched_geometry = false;
    bool touched_content = false;
    bool touched_selection = false;
    std::vector<std::string_view> runtime_changes;
    bool durable_changed = false;
    std::string_view last_refreshed_node_id;

    for (const auto& step : tx.steps) {
        switch (step.kind) {
            case AuthoringStep::Kind::InsertNode:
            case AuthoringStep::Kind::RemoveNode:
                if (!runtime_nodes_.empty()) runtime_changes.push_back(step.node.id);
                touched_topology = true;
                touched_layout = true;
                touched_content = true;
                touched_selection = true;
                if (step.node.id != last_refreshed_node_id) {
                    refresh_dirty_node(step.node.id);
                    last_refreshed_node_id = step.node.id;
                }
                durable_changed = true;
                break;
            case AuthoringStep::Kind::InsertEdge:
                if (!runtime_nodes_.empty()) runtime_changes.push_back(step.edge.target);
                touched_topology = true;
                touched_layout = true;
                touched_content = true;
                adjust_live_edge(step.edge, +1);
                durable_changed = true;
                break;
            case AuthoringStep::Kind::RemoveEdge:
                if (!runtime_nodes_.empty()) runtime_changes.push_back(step.edge.target);
                touched_topology = true;
                touched_layout = true;
                touched_content = true;
                adjust_live_edge(step.edge, -1);
                durable_changed = true;
                break;
            case AuthoringStep::Kind::SetNodeInput:
                if (!runtime_nodes_.empty()) runtime_changes.push_back(step.node_id);
                touched_layout = true;
                touched_content = true;
                if (step.node_id != last_refreshed_node_id) {
                    refresh_dirty_node(step.node_id);
                    last_refreshed_node_id = step.node_id;
                }
                durable_changed = true;
                break;
            case AuthoringStep::Kind::SetNodeLocked:
                touched_topology = true;
                touched_content = true;
                if (step.node_id != last_refreshed_node_id) {
                    refresh_dirty_node(step.node_id);
                    last_refreshed_node_id = step.node_id;
                }
                durable_changed = true;
                break;
            case AuthoringStep::Kind::SetNodeProperty:
                if (!runtime_nodes_.empty() && (step.property == NodeAuthoringProperty::Inputs
                    || step.property == NodeAuthoringProperty::NodeType
                    || step.property == NodeAuthoringProperty::Disabled
                    || step.property == NodeAuthoringProperty::Passthrough)) runtime_changes.push_back(step.node_id);
                touched_layout |= step.property == NodeAuthoringProperty::Name
                    || step.property == NodeAuthoringProperty::Collapsed
                    || step.property == NodeAuthoringProperty::NodeType
                    || step.property == NodeAuthoringProperty::Inputs
                    || step.property == NodeAuthoringProperty::NodeWidth
                    || step.property == NodeAuthoringProperty::InputHeight
                    || step.property == NodeAuthoringProperty::OutputHeight;
                touched_topology |= step.property == NodeAuthoringProperty::Disabled
                    || step.property == NodeAuthoringProperty::NodeType
                    || step.property == NodeAuthoringProperty::Passthrough;
                touched_content |= step.property != NodeAuthoringProperty::ImageCompare
                    && step.property != NodeAuthoringProperty::NodeWidth
                    && step.property != NodeAuthoringProperty::InputHeight;
                if (step.node_id != last_refreshed_node_id) {
                    refresh_dirty_node(step.node_id);
                    last_refreshed_node_id = step.node_id;
                }
                durable_changed = true;
                break;
            case AuthoringStep::Kind::SetNodeSelected:
                touched_selection = true;
                break;
            case AuthoringStep::Kind::MoveNode:
                touched_geometry = true;
                break;
        }
    }

    if (durable_changed) {
        update_cached_is_dirty();
    }

    if (touched_topology) {
        topology_index_valid_ = false;
        edge_index_valid_ = false;
        ++topology_revision_;
    }
    if (touched_layout) {
        ++layout_revision_;
        ++geometry_revision_;
    } else if (touched_geometry) {
        ++geometry_revision_;
    }
    if (touched_content) {
        ++content_revision_;
    }
    if (touched_selection) {
        rebuild_selected_indices();
        ++selection_revision_;
    }
    invalidate_runtime_output_types(runtime_changes);
    ++revision_;
}

void GraphStore::on_edge_order_changed() noexcept {
    topology_index_valid_ = false;
    edge_index_valid_ = false;
    ++topology_revision_;
    ++layout_revision_; // Edge paths retain their indices in the live edge array.
    ++geometry_revision_;
    ++revision_;
}

void GraphStore::load_document(ChnDocument doc) {
    ++document_id_;
    clear_runtime_output_types();
    envelope_ = std::move(doc.envelope);
    nodes_ = std::move(doc.nodes);
    edges_ = std::move(doc.edges);
    rebuild_index();
    rebuild_selected_indices();
    topology_index_valid_ = false;
    edge_index_by_id_.clear();
    edge_index_valid_ = false;
    has_duplicate_live_edge_ids_ = false;
    active_move_gesture_ = {};
    clear_tentative_coalesce_redo();
    undo_stack_.clear();
    redo_stack_.clear();
    repeated_connections_.clear();
    const uint64_t init_token = next_state_token_++;
    current_state_token_ = init_token;
    saved_state_token_ = doc.has_unsaved_repairs ? 0u : init_token;
    CanonicalChainSnapshot baseline = compute_canonical_chain_snapshot(nodes_, edges_, display_grid_);
    live_edge_counts_ = baseline.edges;
    saved_snapshot_ = doc.has_unsaved_repairs ? nullptr
        : std::make_shared<const CanonicalChainSnapshot>(std::move(baseline));
    compared_display_grid_ = display_grid_;
    dirty_node_ids_.clear();
    dirty_edge_key_count_ = 0u;
    duplicate_nodes_dirty_ = false;
    update_cached_is_dirty();
    ++topology_revision_;
    ++layout_revision_;
    ++content_revision_;
    ++geometry_revision_;
    ++selection_revision_;
    ++revision_;
}

std::vector<DocumentOpenWarning> GraphStore::revalidate_editor_catalog(const SchemaCatalog& catalog) {
    AuthoringTransaction transaction;
    auto warnings = prepare_editor_catalog_revalidation(*this, catalog, transaction);
    const bool was_dirty = is_dirty();
    // Without a warning the revalidation only writes the stored form of the same values (the defaults of inputs
    // a chain omits, numbers given as text): every input keeps its value, so the types a run reported stay. A
    // source's run before the full node list was read with the same values and is not run again.
    auto reported = warnings.empty() ? std::optional(runtime_nodes_) : std::nullopt;
    if (transaction.empty() || !apply(GraphCommand::make_authoring(std::move(transaction)))) return {};
    if (reported && runtime_nodes_ != *reported) {
        runtime_nodes_ = std::move(*reported);
        ++runtime_output_revision_;
    }
    if (!warnings.empty()) {
        saved_state_token_ = 0u;
        saved_snapshot_.reset();
        dirty_node_ids_.clear();
        dirty_edge_key_count_ = 0u;
        duplicate_nodes_dirty_ = false;
        update_cached_is_dirty();
    } else if (!was_dirty) {
        mark_saved({}, {});
    }
    return warnings;
}

void GraphStore::clear_tentative_coalesce_redo() noexcept {
    tentative_coalesce_redo_.clear();
    tentative_coalesce_id_ = 0;
}

bool GraphStore::apply_impl(const GraphCommand& cmd, bool exact_history) {
    switch (cmd.type) {
        case GraphCommand::Type::MoveNodes: {
            if (envelope_.read_only) return false;
            bool changed = false;
            for (const auto& m : cmd.moves) {
                const auto idx = find_node_index(m.node_id);
                if (!idx.has_value()) continue;
                NodeRecord& node = nodes_[*idx];
                if (node.x != m.new_x || node.y != m.new_y) {
                    node.x = m.new_x;
                    node.y = m.new_y;
                    node.position_dirty = true;
                    refresh_dirty_node(node.id);
                    changed = true;
                }
            }
            if (changed) {
                update_cached_is_dirty();
                ++geometry_revision_;
                ++revision_;
            }
            return changed;
        }
        case GraphCommand::Type::SelectNodes: {
            // O(|selection|) resolution + unchanged early-out without scanning all nodes.
            std::vector<size_t> next_indices;
            next_indices.reserve(cmd.new_selection.size());
            for (const auto& id : cmd.new_selection) {
                if (const auto idx = find_node_index(id); idx.has_value()) {
                    next_indices.push_back(*idx);
                }
            }
            if (next_indices.size() > 1u) {
                std::sort(next_indices.begin(), next_indices.end());
                next_indices.erase(std::unique(next_indices.begin(), next_indices.end()), next_indices.end());
            }
            if (next_indices == selected_indices_) {
                return false;
            }
            for (size_t idx : selected_indices_) {
                if (idx < nodes_.size()) {
                    nodes_[idx].selected = false;
                    nodes_[idx].selection_touched = true;
                }
            }
            for (size_t idx : next_indices) {
                nodes_[idx].selected = true;
                nodes_[idx].selection_touched = true;
            }
            selected_indices_ = std::move(next_indices);
            ++selection_revision_;
            ++revision_;
            return true;
        }
        case GraphCommand::Type::SetNodeDisabled: {
            if (envelope_.read_only) return false;
            bool changed = false;
            std::vector<std::string_view> runtime_changes;
            if (!cmd.disables.empty()) {
                for (const auto& d : cmd.disables) {
                    const auto idx = find_node_index(d.node_id);
                    if (!idx.has_value()) continue;
                    NodeRecord& node = nodes_[*idx];
                    if (node.is_disabled != d.new_disabled) {
                        if (!runtime_nodes_.empty()) runtime_changes.push_back(d.node_id);
                        node.is_disabled = d.new_disabled;
                        node.disabled_dirty = true;
                        refresh_dirty_node(node.id);
                        changed = true;
                    }
                }
            } else {
                const auto idx = find_node_index(cmd.target_node_id);
                if (!idx.has_value()) return false;
                NodeRecord& node = nodes_[*idx];
                if (node.is_disabled != cmd.new_disabled) {
                    if (!runtime_nodes_.empty()) runtime_changes.push_back(cmd.target_node_id);
                    node.is_disabled = cmd.new_disabled;
                    node.disabled_dirty = true;
                    refresh_dirty_node(node.id);
                    changed = true;
                }
            }
            if (changed) {
                invalidate_runtime_output_types(runtime_changes);
                update_cached_is_dirty();
                ++content_revision_;
                ++revision_;
            }
            return changed;
        }
        case GraphCommand::Type::AuthoringTransaction: {
            if (envelope_.read_only || !cmd.authoring_tx || cmd.authoring_tx->empty()) return false;
            const TransactionReplayMode mode = exact_history
                ? TransactionReplayMode::ExactHistory
                : TransactionReplayMode::Strict;
            const AuthoringApplyResult res = apply_authoring_transaction(nodes_, edges_, *cmd.authoring_tx, mode);
            if (!res.ok || !res.changed) return false;
            on_transaction_applied(res.transaction);
            return true;
        }
    }
    return false;
}

const RuntimeOutputTypes* GraphStore::runtime_output_types(std::string_view node_id) const noexcept {
    const auto found = runtime_nodes_.find(node_id);
    return found != runtime_nodes_.end() && !found->second.types.empty() ? &found->second.types : nullptr;
}

uint64_t GraphStore::bind_runtime_output_types(std::string_view node_id, bool temporary) {
    if (!find_node(node_id)) return 0;
    const auto [entry, inserted] = runtime_nodes_.try_emplace(std::string(node_id));
    if (inserted) entry->second.generation = ++next_runtime_generation_;
    entry->second.temporary = temporary;
    return entry->second.generation;
}

bool GraphStore::update_runtime_output_types(std::string_view node_id, uint64_t generation, RuntimeOutputTypes types) {
    const auto found = runtime_nodes_.find(node_id);
    if (found == runtime_nodes_.end() || found->second.generation != generation) return false;
    // A generator's broadcasts of its items carry no sequence types: the length its start reported stays.
    if (types.sequences.empty()) types.sequences = found->second.types.sequences;
    if (found->second.types == types) return false;
    found->second.types = std::move(types);
    ++runtime_output_revision_;
    return true;
}

bool GraphStore::invalidate_runtime_output_types(std::span<const std::string_view> roots) {
    if (runtime_nodes_.empty() || roots.empty()) return false;
    bool changed = false;
    const auto erase = [&](std::string_view id) {
        const auto found = runtime_nodes_.find(id);
        if (found == runtime_nodes_.end()) return;
        changed |= !found->second.types.empty();
        runtime_nodes_.erase(found);
    };
    const auto& graph = topology_index();
    std::vector<uint8_t> visited(nodes_.size());
    std::vector<size_t> pending;
    for (const auto id : roots) {
        if (const auto index = find_node_index(id); index && !visited[*index]) {
            visited[*index] = true;
            pending.push_back(*index);
        } else if (!index) {
            erase(id);
        }
    }
    for (size_t i = 0; i < pending.size(); ++i) {
        const size_t index = pending[i];
        erase(nodes_[index].id);
        for (uint32_t edge = graph.out_offset[index]; edge < graph.out_offset[index + 1u]; ++edge) {
            const auto target = graph.edge_target_node[graph.out_edges[edge]];
            if (target == GraphTopologyIndex::kInvalidNodeIndex || visited[target]) continue;
            visited[target] = true;
            pending.push_back(target);
        }
    }
    if (changed) ++runtime_output_revision_;
    return changed;
}

void GraphStore::clear_runtime_output_types(bool temporary_only, std::vector<std::string>* changed_nodes) {
    bool changed = false;
    std::erase_if(runtime_nodes_, [&](const auto& entry) {
        if (temporary_only && !entry.second.temporary) return false;
        if (!entry.second.types.empty()) {
            changed = true;
            if (changed_nodes) changed_nodes->push_back(entry.first);
        }
        return true;
    });
    if (changed) ++runtime_output_revision_;
}

void GraphStore::commit_history_command(
    GraphCommand cmd,
    bool record_undo,
    std::vector<bool> old_position_dirty,
    std::vector<bool> old_disabled_dirty,
    std::vector<std::string> replaced_edge_selection
) {
    if (cmd.type == GraphCommand::Type::SelectNodes) {
        // Selection is transient UI state: never modifies durable state token, dirty flag, or redo stack.
        return;
    }

    const uint64_t before_token = current_state_token_;
    const uint64_t after_token = next_state_token_++;
    current_state_token_ = after_token;

    if (!record_undo) {
        clear_tentative_coalesce_redo();
        return;
    }

    if (cmd.type == GraphCommand::Type::MoveNodes && cmd.coalesce_id != 0 && repeated_connections_.empty()
        && !undo_stack_.empty()
        && undo_stack_.back().command.type == GraphCommand::Type::MoveNodes
        && undo_stack_.back().command.coalesce_id == cmd.coalesce_id
        && undo_stack_.back().command.moves.size() == cmd.moves.size()) {
        bool same_ids = true;
        for (size_t i = 0; i < cmd.moves.size(); ++i) {
            if (undo_stack_.back().command.moves[i].node_id != cmd.moves[i].node_id) {
                same_ids = false;
                break;
            }
        }
        if (same_ids) {
            redo_stack_.clear();
            bool all_net_zero = true;
            for (size_t i = 0; i < cmd.moves.size(); ++i) {
                auto& entry = undo_stack_.back().command.moves[i];
                entry.new_x = cmd.moves[i].new_x;
                entry.new_y = cmd.moves[i].new_y;
                if (entry.old_x != entry.new_x || entry.old_y != entry.new_y) {
                    all_net_zero = false;
                }
            }
            if (all_net_zero) {
                // Coalesced drag returned every moved node to its exact starting coordinates:
                // restore pre-drag position_dirty flags, restore before_token (preserving saved
                // revision semantics), pop the net-zero entry, and restore any O(1)-stashed redo stack.
                const auto& prev_dirty = undo_stack_.back().old_position_dirty;
                const auto& prev_moves = undo_stack_.back().command.moves;
                if (prev_dirty.size() == prev_moves.size()) {
                    bool any_flag_restored = false;
                    for (size_t i = 0; i < prev_moves.size(); ++i) {
                        if (const auto idx = find_node_index(prev_moves[i].node_id); idx.has_value()) {
                            if (nodes_[*idx].position_dirty != prev_dirty[i]) {
                                nodes_[*idx].position_dirty = prev_dirty[i];
                                refresh_dirty_node(nodes_[*idx].id);
                                any_flag_restored = true;
                            }
                        }
                    }
                    if (any_flag_restored) {
                        update_cached_is_dirty();
                    }
                }
                current_state_token_ = undo_stack_.back().before_token;
                repeated_connections_ = std::move(undo_stack_.back().prior_repeated_connections);
                undo_stack_.pop_back();
                if (tentative_coalesce_id_ == cmd.coalesce_id
                    && tentative_coalesce_type_ == GraphCommand::Type::MoveNodes) {
                    redo_stack_ = std::move(tentative_coalesce_redo_);
                    clear_tentative_coalesce_redo();
                }
            } else {
                // Advance after_token to the new unique token so any in-flight save of an
                // earlier intermediate drag snapshot can never falsely clear is_dirty().
                undo_stack_.back().after_token = after_token;
            }
            return;
        }
    }

    if (cmd.type == GraphCommand::Type::AuthoringTransaction && cmd.coalesce_id != 0 && repeated_connections_.empty()
        && cmd.authoring_tx
        && !undo_stack_.empty()
        && undo_stack_.back().command.type == GraphCommand::Type::AuthoringTransaction
        && undo_stack_.back().command.coalesce_id == cmd.coalesce_id
        && undo_stack_.back().command.authoring_tx) {
        cn::app::AuthoringTransaction merged = *undo_stack_.back().command.authoring_tx;
        if (merged.try_coalesce_with(*cmd.authoring_tx)) {
            redo_stack_.clear();
            if (merged.empty()) {
                // Coalesced session returned to the exact pre-edit state: restore before_token, pop,
                // and restore any O(1)-stashed redo stack.
                current_state_token_ = undo_stack_.back().before_token;
                repeated_connections_ = std::move(undo_stack_.back().prior_repeated_connections);
                undo_stack_.pop_back();
                if (tentative_coalesce_id_ == cmd.coalesce_id
                    && tentative_coalesce_type_ == GraphCommand::Type::AuthoringTransaction) {
                    redo_stack_ = std::move(tentative_coalesce_redo_);
                    clear_tentative_coalesce_redo();
                }
            } else {
                undo_stack_.back().command.authoring_tx =
                    std::make_shared<const cn::app::AuthoringTransaction>(std::move(merged));
                undo_stack_.back().after_token = after_token;
            }
            return;
        }
    }

    // Starting a new coalesced session moves redo_stack_ aside in O(1) (zero history copy) so
    // an out-and-back net-zero gesture preserves redo; any non-coalesced edit discards it immediately.
    if (cmd.coalesce_id != 0
        && (cmd.type == GraphCommand::Type::MoveNodes || cmd.type == GraphCommand::Type::AuthoringTransaction)) {
        tentative_coalesce_redo_ = std::move(redo_stack_);
        redo_stack_.clear();
        tentative_coalesce_id_ = cmd.coalesce_id;
        tentative_coalesce_type_ = cmd.type;
    } else {
        clear_tentative_coalesce_redo();
        redo_stack_.clear();
    }

    undo_stack_.push_back({
        std::move(cmd),
        before_token,
        after_token,
        std::move(old_position_dirty),
        std::move(old_disabled_dirty),
        std::move(replaced_edge_selection),
        std::exchange(repeated_connections_, {}),
    });
    if (undo_stack_.size() > kMaxUndoSteps) undo_stack_.erase(undo_stack_.begin());
}

bool GraphStore::begin_move_gesture(const std::vector<std::string>& node_ids, uint64_t session_id, int display_grid) {
    if (envelope_.read_only || node_ids.empty()) {
        return false;
    }
    if (active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }

    ActiveMoveGesture g;
    g.session_id = session_id;
    g.pre_gesture_token = current_state_token_;
    g.display_grid = display_grid;
    g.entries.reserve(node_ids.size());
    g.old_position_dirty.reserve(node_ids.size());

    for (const std::string& id : node_ids) {
        const auto idx = find_node_index(id);
        if (!idx.has_value()) continue;
        bool duplicate = false;
        for (const auto& existing : g.entries) {
            if (existing.node_id == nodes_[*idx].id) {
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;
        const NodeRecord& n = nodes_[*idx];
        g.entries.push_back({n.id, n.x, n.y, n.x, n.y});
        g.old_position_dirty.push_back(n.position_dirty);
    }
    if (g.entries.empty()) {
        return false;
    }

    g.active = true;
    active_move_gesture_ = std::move(g);
    return true;
}

bool GraphStore::update_move_gesture(double dx, double dy) {
    if (!active_move_gesture_.active || envelope_.read_only
        || !std::isfinite(dx) || !std::isfinite(dy)) {
        return false;
    }

    const int grid = active_move_gesture_.display_grid;
    if (grid > 0) {
        // All displayed local origins are grid multiples. Rounding a common delta keeps their spacing.
        dx = round_coordinate_to_grid(dx, grid);
        dy = round_coordinate_to_grid(dy, grid);
    }
    // A drag with no display displacement preserves the original authored positions.
    const bool move_from_display = grid > 0 && (dx != 0.0 || dy != 0.0);
    bool any_changed = false;
    bool any_dirty_flag_changed = false;
    bool all_at_start = true;
    const size_t count = active_move_gesture_.entries.size();
    for (size_t i = 0; i < count; ++i) {
        NodeMoveEntry& entry = active_move_gesture_.entries[i];
        const auto idx = find_node_index(entry.node_id);
        if (!idx.has_value()) continue;

        const double target_x = (move_from_display ? snap_coordinate_to_grid(entry.old_x, grid) : entry.old_x) + dx;
        const double target_y = (move_from_display ? snap_coordinate_to_grid(entry.old_y, grid) : entry.old_y) + dy;
        NodeRecord& node = nodes_[*idx];
        bool node_touched = false;
        if (node.x != target_x || node.y != target_y) {
            node.x = target_x;
            node.y = target_y;
            entry.new_x = target_x;
            entry.new_y = target_y;
            any_changed = true;
            node_touched = true;
        }
        const bool at_start = (entry.new_x == entry.old_x && entry.new_y == entry.old_y);
        bool target_pos_dirty = node.position_dirty;
        if (at_start) {
            if (i < active_move_gesture_.old_position_dirty.size()) {
                target_pos_dirty = active_move_gesture_.old_position_dirty[i];
            }
        } else {
            target_pos_dirty = true;
            all_at_start = false;
        }
        if (node.position_dirty != target_pos_dirty) {
            node.position_dirty = target_pos_dirty;
            any_dirty_flag_changed = true;
            node_touched = true;
        }
        if (node_touched) {
            refresh_dirty_node(node.id);
        }
    }

    if (!any_changed) {
        if (any_dirty_flag_changed) {
            update_cached_is_dirty();
        }
        return false;
    }

    if (all_at_start) {
        current_state_token_ = active_move_gesture_.pre_gesture_token;
    } else {
        current_state_token_ = next_state_token_++;
    }
    update_cached_is_dirty();
    ++geometry_revision_;
    ++revision_;
    return true;
}

bool GraphStore::finish_move_gesture(bool record_undo) {
    if (!active_move_gesture_.active) {
        return false;
    }

    ActiveMoveGesture g = std::move(active_move_gesture_);
    active_move_gesture_ = {};

    bool any_net_moved = false;
    const size_t count = g.entries.size();
    for (size_t i = 0; i < count; ++i) {
        const NodeMoveEntry& entry = g.entries[i];
        const auto idx = find_node_index(entry.node_id);
        if (!idx.has_value()) continue;
        if (entry.old_x != entry.new_x || entry.old_y != entry.new_y) {
            any_net_moved = true;
            break;
        }
    }

    if (!any_net_moved) {
        // Net-zero gesture: restore original position_dirty flags and pre-gesture state token
        // without touching undo_stack_ or redo_stack_.
        bool any_flag_restored = false;
        for (size_t i = 0; i < count; ++i) {
            if (const auto idx = find_node_index(g.entries[i].node_id); idx.has_value()) {
                if (i < g.old_position_dirty.size()
                    && nodes_[*idx].position_dirty != g.old_position_dirty[i]) {
                    nodes_[*idx].position_dirty = g.old_position_dirty[i];
                    refresh_dirty_node(nodes_[*idx].id);
                    any_flag_restored = true;
                }
            }
        }
        if (any_flag_restored) {
            update_cached_is_dirty();
        }
        current_state_token_ = g.pre_gesture_token;
        return false;
    }

    clear_tentative_coalesce_redo();
    if (current_state_token_ == g.pre_gesture_token) {
        current_state_token_ = next_state_token_++;
    }
    const uint64_t after_token = current_state_token_;

    if (record_undo) {
        redo_stack_.clear();
        GraphCommand cmd;
        cmd.type = GraphCommand::Type::MoveNodes;
        cmd.coalesce_id = g.session_id;
        cmd.moves = std::move(g.entries);
        undo_stack_.push_back({
            std::move(cmd),
            g.pre_gesture_token,
            after_token,
            std::move(g.old_position_dirty),
            {},
            {},
            std::exchange(repeated_connections_, {}),
        });
        if (undo_stack_.size() > kMaxUndoSteps) undo_stack_.erase(undo_stack_.begin());
    }
    return true;
}

bool GraphStore::cancel_move_gesture() {
    if (!active_move_gesture_.active) {
        return false;
    }

    ActiveMoveGesture g = std::move(active_move_gesture_);
    active_move_gesture_ = {};

    bool any_restored = false;
    bool any_flag_restored = false;
    const size_t count = g.entries.size();
    for (size_t i = 0; i < count; ++i) {
        const NodeMoveEntry& entry = g.entries[i];
        const auto idx = find_node_index(entry.node_id);
        if (!idx.has_value()) continue;
        NodeRecord& node = nodes_[*idx];
        bool node_touched = false;
        if (node.x != entry.old_x || node.y != entry.old_y) {
            node.x = entry.old_x;
            node.y = entry.old_y;
            any_restored = true;
            node_touched = true;
        }
        if (i < g.old_position_dirty.size() && node.position_dirty != g.old_position_dirty[i]) {
            node.position_dirty = g.old_position_dirty[i];
            any_flag_restored = true;
            node_touched = true;
        }
        if (node_touched) {
            refresh_dirty_node(node.id);
        }
    }

    current_state_token_ = g.pre_gesture_token;
    if (any_restored || any_flag_restored) {
        update_cached_is_dirty();
    }
    if (any_restored) {
        ++geometry_revision_;
        ++revision_;
    }
    return true;
}

void GraphStore::discard_move_gesture() noexcept {
    active_move_gesture_ = {};
}

bool GraphStore::apply(const GraphCommand& cmd, bool record_undo) {
    if (cmd.type != GraphCommand::Type::SelectNodes && active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }

    GraphCommand recorded_cmd = cmd;
    std::vector<bool> old_pos_dirty;
    std::vector<bool> old_dis_dirty;

    if (record_undo && !envelope_.read_only) {
        if (cmd.type == GraphCommand::Type::MoveNodes) {
            old_pos_dirty.reserve(cmd.moves.size());
            for (size_t i = 0; i < cmd.moves.size(); ++i) {
                if (const auto idx = find_node_index(cmd.moves[i].node_id); idx.has_value()) {
                    const NodeRecord& n = nodes_[*idx];
                    recorded_cmd.moves[i].old_x = n.x;
                    recorded_cmd.moves[i].old_y = n.y;
                    old_pos_dirty.push_back(n.position_dirty);
                } else {
                    recorded_cmd.moves[i].old_x = recorded_cmd.moves[i].new_x;
                    recorded_cmd.moves[i].old_y = recorded_cmd.moves[i].new_y;
                    old_pos_dirty.push_back(false);
                }
            }
        } else if (cmd.type == GraphCommand::Type::SetNodeDisabled) {
            if (!cmd.disables.empty()) {
                old_dis_dirty.reserve(cmd.disables.size());
                for (size_t i = 0; i < cmd.disables.size(); ++i) {
                    if (const auto idx = find_node_index(cmd.disables[i].node_id); idx.has_value()) {
                        const NodeRecord& n = nodes_[*idx];
                        recorded_cmd.disables[i].old_disabled = n.is_disabled;
                        old_dis_dirty.push_back(n.disabled_dirty);
                    } else {
                        old_dis_dirty.push_back(false);
                    }
                }
            } else if (const auto idx = find_node_index(cmd.target_node_id); idx.has_value()) {
                const NodeRecord& n = nodes_[*idx];
                recorded_cmd.old_disabled = n.is_disabled;
                old_dis_dirty.push_back(n.disabled_dirty);
            }
        }
    }

    if (!apply_impl(recorded_cmd, false)) {
        return false;
    }
    commit_history_command(
        std::move(recorded_cmd),
        record_undo,
        std::move(old_pos_dirty),
        std::move(old_dis_dirty)
    );
    return true;
}

AuthoringApplyResult GraphStore::apply_authoring(
    const AuthoringEdit& edit,
    const SchemaCatalog& catalog,
    bool record_undo,
    std::span<const std::string> checkpoint_edge_selection
) {
    if (active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }

    AuthoringApplyResult res;
    if (envelope_.read_only) {
        res.error = !envelope_.read_only_reason.empty()
            ? envelope_.read_only_reason
            : "This chain is view-only and cannot be edited.";
        return res;
    }

    res = apply_authoring_edit(nodes_, edges_, edit, catalog, this);
    if (!res.ok || !res.changed) {
        return res;
    }

    if (res.only_edge_identity_changed) {
        const auto& replaced_id = res.replaced_edge_ids.front();
        const auto existing = std::ranges::find_if(repeated_connections_, [&](const RepeatedConnection& change) {
            return change.transaction->steps.back().edge.id == replaced_id;
        });
        if (existing == repeated_connections_.end()) {
            repeated_connections_.push_back({
                std::make_shared<const AuthoringTransaction>(res.transaction),
                res.transaction.steps.front().index,
                std::ranges::binary_search(checkpoint_edge_selection, replaced_id),
            });
        } else {
            auto change = std::make_shared<AuthoringTransaction>();
            change->steps = {existing->transaction->steps.front(), res.transaction.steps.back()};
            // Replay this renewal last. Its original wire remains in the earlier
            // positions until then, shifting subsequent removals past that slot.
            for (auto later = std::next(existing); later != repeated_connections_.end(); ++later) {
                if (later->removal_index < existing->removal_index) {
                    --existing->removal_index;
                } else {
                    ++later->removal_index;
                }
            }
            existing->transaction = std::move(change);
            std::rotate(existing, std::next(existing), repeated_connections_.end());
        }
        on_edge_order_changed();
        return res;
    }

    on_transaction_applied(res.transaction);
    reconcile_dropdown_edits(res.transaction, catalog);
    std::vector<std::string> replaced_edge_selection;
    if (record_undo && !checkpoint_edge_selection.empty()) {
        for (const auto& id : res.replaced_edge_ids) {
            if (std::ranges::binary_search(checkpoint_edge_selection, id)) {
                replaced_edge_selection.push_back(id);
            }
        }
    }
    commit_history_command(GraphCommand::make_authoring(res.transaction), record_undo,
                           {}, {}, std::move(replaced_edge_selection));
    return res;
}

AuthoringApplyResult GraphStore::paste_clipboard_chain(
    std::string_view utf8_json,
    const ClipboardPastePlacement& placement,
    bool select_created,
    bool record_undo,
    std::string_view deterministic_seed,
    const SchemaCatalog* catalog,
    bool complete_catalog
) {
    if (active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }

    AuthoringApplyResult res;
    if (envelope_.read_only) {
        res.error = !envelope_.read_only_reason.empty()
            ? envelope_.read_only_reason
            : "This chain is view-only and cannot be edited.";
        return res;
    }

    res = apply_paste_clipboard_chain(
        nodes_, edges_, utf8_json, placement, select_created, deterministic_seed, catalog, complete_catalog
    );
    if (!res.ok || !res.changed) {
        return res;
    }

    on_transaction_applied(res.transaction);
    commit_history_command(GraphCommand::make_authoring(res.transaction), record_undo);
    return res;
}

void GraphStore::append_repeated_connection_steps(AuthoringTransaction& transaction,
    std::span<const RepeatedConnection> changes, bool inverse) {
    if (inverse) {
        for (auto i = changes.rbegin(); i != changes.rend(); ++i) {
            const auto& steps = i->transaction->steps;
            transaction.steps.push_back(steps.back().inverted());
            transaction.steps.push_back(steps.front().inverted());
            transaction.steps.back().index = i->removal_index;
        }
    } else {
        for (const auto& change : changes) {
            const auto& steps = change.transaction->steps;
            transaction.steps.push_back(steps.front());
            transaction.steps.back().index = change.removal_index;
            transaction.steps.push_back(steps.back());
        }
    }
}

void GraphStore::append_repeated_connection_selection(
    std::span<const RepeatedConnection> changes, std::vector<std::string>& ids) {
    for (const auto& change : changes) {
        if (change.restore_selection) ids.push_back(change.transaction->steps.front().edge.id);
    }
}

bool GraphStore::reapply_connection_checkpoint(std::vector<std::string>* restored_selection) {
    if (repeated_connections_.empty() || envelope_.read_only) return false;
    AuthoringTransaction restore;
    append_repeated_connection_steps(restore, repeated_connections_, /*inverse=*/true);
    const auto applied = apply_authoring_transaction(nodes_, edges_, restore, TransactionReplayMode::ExactHistory);
    if (!applied.ok || !applied.changed) return false;
    if (restored_selection) {
        restored_selection->clear();
        append_repeated_connection_selection(repeated_connections_, *restored_selection);
    }
    repeated_connections_.clear();
    on_edge_order_changed();
    return true;
}

bool GraphStore::replay_history(const GraphCommand& cmd, const UndoEntry& entry, bool undo) {
    const auto& prior = entry.prior_repeated_connections;
    if (repeated_connections_.empty() && prior.empty()) return apply_impl(cmd, true);
    if (envelope_.read_only) return false;
    const bool authoring = cmd.type == GraphCommand::Type::AuthoringTransaction;
    if (authoring && (!cmd.authoring_tx || cmd.authoring_tx->empty())) return false;

    // Undo first returns from the live IDs to the current checkpoint. The next
    // real history entry includes only the identity changes present when it was made.
    AuthoringTransaction replay;
    append_repeated_connection_steps(replay, repeated_connections_, /*inverse=*/true);
    if (!undo) append_repeated_connection_steps(replay, prior, /*inverse=*/false);
    if (authoring) {
        const auto& steps = cmd.authoring_tx->steps;
        replay.steps.insert(replay.steps.end(), steps.begin(), steps.end());
    }
    if (undo) append_repeated_connection_steps(replay, prior, /*inverse=*/true);

    const auto applied = apply_authoring_transaction(nodes_, edges_, replay, TransactionReplayMode::ExactHistory);
    if (!applied.ok || !applied.changed) return false;
    topology_index_valid_ = false;
    edge_index_valid_ = false;
    if (authoring) {
        // Equivalent wire renewals do not change dirty counts, inputs or runtime facts.
        on_transaction_applied(*cmd.authoring_tx);
    } else if (!apply_impl(cmd, true)) {
        [[maybe_unused]] const auto rollback = apply_authoring_transaction(
            nodes_, edges_, applied.transaction.inverted(), TransactionReplayMode::ExactHistory);
        assert(rollback.ok && rollback.changed);
        topology_index_valid_ = false;
        edge_index_valid_ = false;
        return false;
    }
    on_edge_order_changed();
    repeated_connections_.clear();
    return true;
}

bool GraphStore::undo(std::vector<std::string>* restored_rewire_selection) {
    if (active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }
    if (undo_stack_.empty()) return reapply_connection_checkpoint(restored_rewire_selection);
    clear_tentative_coalesce_redo();
    UndoEntry top = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    const auto inv = top.command.inverted();
    if (!inv.has_value()) {
        undo_stack_.push_back(std::move(top));
        return false;
    }
    if (!replay_history(*inv, top, true)) {
        undo_stack_.push_back(std::move(top));
        return false;
    }
    bool any_flag_restored = false;
    if (top.command.type == GraphCommand::Type::MoveNodes
        && top.old_position_dirty.size() == top.command.moves.size()) {
        for (size_t i = 0; i < top.command.moves.size(); ++i) {
            if (const auto idx = find_node_index(top.command.moves[i].node_id); idx.has_value()) {
                if (nodes_[*idx].position_dirty != top.old_position_dirty[i]) {
                    nodes_[*idx].position_dirty = top.old_position_dirty[i];
                    refresh_dirty_node(nodes_[*idx].id);
                    any_flag_restored = true;
                }
            }
        }
    } else if (top.command.type == GraphCommand::Type::SetNodeDisabled) {
        if (!top.command.disables.empty()
            && top.old_disabled_dirty.size() == top.command.disables.size()) {
            for (size_t i = 0; i < top.command.disables.size(); ++i) {
                if (const auto idx = find_node_index(top.command.disables[i].node_id); idx.has_value()) {
                    if (nodes_[*idx].disabled_dirty != top.old_disabled_dirty[i]) {
                        nodes_[*idx].disabled_dirty = top.old_disabled_dirty[i];
                        refresh_dirty_node(nodes_[*idx].id);
                        any_flag_restored = true;
                    }
                }
            }
        } else if (top.command.disables.empty() && top.old_disabled_dirty.size() == 1u) {
            if (const auto idx = find_node_index(top.command.target_node_id); idx.has_value()) {
                if (nodes_[*idx].disabled_dirty != top.old_disabled_dirty[0]) {
                    nodes_[*idx].disabled_dirty = top.old_disabled_dirty[0];
                    refresh_dirty_node(nodes_[*idx].id);
                    any_flag_restored = true;
                }
            }
        }
    }
    if (any_flag_restored) {
        update_cached_is_dirty();
    }
    current_state_token_ = top.before_token;
    if (restored_rewire_selection) {
        *restored_rewire_selection = top.replaced_edge_selection;
        append_repeated_connection_selection(top.prior_repeated_connections, *restored_rewire_selection);
    }
    redo_stack_.push_back(std::move(top));
    return true;
}

bool GraphStore::redo() {
    if (active_move_gesture_.active) {
        (void)finish_move_gesture(true);
    }
    if (redo_stack_.empty()) return reapply_connection_checkpoint();
    clear_tentative_coalesce_redo();
    UndoEntry top = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    if (!replay_history(top.command, top, false)) {
        redo_stack_.push_back(std::move(top));
        return false;
    }
    current_state_token_ = top.after_token;
    undo_stack_.push_back(std::move(top));
    return true;
}

void GraphStore::mark_saved(std::string path, std::string display_name) {
    if (!path.empty()) {
        envelope_.source_path = std::move(path);
        envelope_.display_name = std::move(display_name);
        envelope_.is_synthetic_example = false;
    }
    saved_state_token_ = current_state_token_;
    saved_snapshot_ = capture_canonical_snapshot();
    compared_display_grid_ = display_grid_;
    dirty_node_ids_.clear();
    dirty_edge_key_count_ = 0u;
    duplicate_nodes_dirty_ = false;
    update_cached_is_dirty();
    ++revision_;
}

bool GraphStore::mark_saved(
    uint64_t expected_doc_id,
    uint64_t snapshotted_state_token,
    std::shared_ptr<const CanonicalChainSnapshot> snapshotted_canonical,
    std::string path,
    std::string display_name,
    bool update_path
) {
    if (expected_doc_id != document_id_) {
        return false;
    }
    if (update_path && !path.empty()) {
        envelope_.source_path = std::move(path);
        envelope_.display_name = std::move(display_name);
        envelope_.is_synthetic_example = false;
    }
    saved_state_token_ = snapshotted_state_token;
    if (snapshotted_canonical != nullptr) {
        if (saved_snapshot_.get() != snapshotted_canonical.get()) {
            saved_snapshot_ = std::move(snapshotted_canonical);
            recompute_dirty_nodes_against_saved();
            recompute_dirty_edges_against_saved();
        }
    } else if (snapshotted_state_token == current_state_token_) {
        saved_snapshot_ = capture_canonical_snapshot();
        compared_display_grid_ = display_grid_;
        dirty_node_ids_.clear();
        dirty_edge_key_count_ = 0u;
        duplicate_nodes_dirty_ = false;
    } else {
        saved_snapshot_.reset();
        dirty_node_ids_.clear();
        dirty_edge_key_count_ = 0u;
        duplicate_nodes_dirty_ = false;
    }
    update_cached_is_dirty();
    ++revision_;
    return true;
}

const NodeRecord* GraphStore::find_node(std::string_view id) const noexcept {
    const auto idx = find_node_index(id);
    return idx.has_value() ? &nodes_[*idx] : nullptr;
}

std::optional<size_t> GraphStore::find_node_index(std::string_view id) const noexcept {
    const auto it = index_by_id_.find(id);
    if (it == index_by_id_.end()) return std::nullopt;
    return it->second;
}

void GraphStore::resolve_world_position(size_t node_index, double& out_x, double& out_y, int display_grid) const noexcept {
    if (node_index >= nodes_.size()) {
        out_x = 0.0;
        out_y = 0.0;
        return;
    }
    const auto local = [display_grid](double value) {
        return display_grid > 0 ? snap_coordinate_to_grid(value, display_grid) : value;
    };
    double wx = local(nodes_[node_index].x);
    double wy = local(nodes_[node_index].y);
    std::string_view parent_id = nodes_[node_index].parent_node;
    int guard = 0;
    while (!parent_id.empty() && guard < 8) {
        const auto pidx = find_node_index(parent_id);
        if (!pidx.has_value()) break;
        wx += local(nodes_[*pidx].x);
        wy += local(nodes_[*pidx].y);
        parent_id = nodes_[*pidx].parent_node;
        ++guard;
    }
    out_x = wx;
    out_y = wy;
}

const NodeRecord* GraphStore::primary_selected_node() const noexcept {
    if (selected_indices_.empty()) return nullptr;
    const size_t idx = selected_indices_.front();
    return idx < nodes_.size() ? &nodes_[idx] : nullptr;
}

std::string_view GraphStore::primary_selected_node_id() const noexcept {
    const NodeRecord* n = primary_selected_node();
    return n ? std::string_view(n->id) : std::string_view{};
}

std::vector<std::string> GraphStore::selected_node_ids() const {
    std::vector<std::string> ids;
    ids.reserve(selected_indices_.size());
    for (size_t idx : selected_indices_) {
        if (idx < nodes_.size()) {
            ids.push_back(nodes_[idx].id);
        }
    }
    return ids;
}

void GraphStore::mark_edges_selection_touched(std::span<const std::string> edge_ids) {
    if (edge_ids.empty() || edges_.empty()) return;
    if (!edge_index_valid_) {
        rebuild_edge_index();
    }
    if (has_duplicate_live_edge_ids_) {
        std::unordered_set<std::string_view> targets(edge_ids.begin(), edge_ids.end());
        for (EdgeRecord& edge : edges_) {
            if (targets.contains(edge.id)) {
                edge.selection_touched = true;
            }
        }
        return;
    }
    for (const std::string& id : edge_ids) {
        if (const auto it = edge_index_by_id_.find(id);
            it != edge_index_by_id_.end() && it->second < edges_.size()) {
            edges_[it->second].selection_touched = true;
        }
    }
}

std::vector<std::string> SettledNodeIds::take_departed(const GraphStore& store) {
    // Only a node add or remove, or a load, can change the set; every other edit leaves it settled.
    if (store.topology_revision() == topology_revision_) return {};
    topology_revision_ = store.topology_revision();
    std::vector<std::string> departed;
    for (std::string& id : ids_) {
        if (!store.find_node(id)) departed.push_back(std::move(id));
    }
    ids_.clear();
    ids_.reserve(store.nodes().size());
    for (const NodeRecord& node : store.nodes()) ids_.push_back(node.id);
    return departed;
}

} // namespace cn::app
