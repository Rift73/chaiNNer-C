#include "authoring/graph_authoring.hpp"

#include "authoring/edge_routing.hpp"
#include "core/connection_types.hpp"
#include "core/migrations.hpp"
#include "core/node_card_state.hpp"
#include "core/save_file.hpp"
#include "core/settings.hpp"
#include "core/editor_chain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace cn::app {
namespace {

constexpr int kMaxBatchDepth = 16;

ConnectionCheckResult check_vector_connection(
    const std::vector<NodeRecord>& nodes, const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog, const PortRef& from, const PortRef& to,
    std::string_view requested_edge_id, ConnectionTypeBasis basis);

// Flat downstream reachability on GraphStore's CSR index: returns true iff `goal_node`
// is reachable downstream from `start_node` along directed outgoing edges.
// Note: connecting (source -> target) creates a cycle iff `source` is reachable downstream
// from `target` (removing incoming edges into `target` never alters simple paths leaving `target`).
bool can_reach_downstream_csr(
    const GraphTopologyIndex& topo,
    size_t node_count,
    uint32_t start_node,
    uint32_t goal_node
) {
    if (start_node == goal_node) return true;
    if (start_node >= node_count || goal_node >= node_count) return false;
    if (topo.out_offset[start_node] == topo.out_offset[start_node + 1u]) return false;

    std::vector<uint8_t> visited(node_count, 0u);
    std::vector<uint32_t> stack;
    stack.reserve(32);
    visited[start_node] = 1u;
    stack.push_back(start_node);

    while (!stack.empty()) {
        const uint32_t u = stack.back();
        stack.pop_back();
        const uint32_t begin = topo.out_offset[u];
        const uint32_t end = topo.out_offset[u + 1u];
        for (uint32_t k = begin; k < end; ++k) {
            const uint32_t v = topo.edge_target_node[topo.out_edges[k]];
            if (v == goal_node) return true;
            if (v != GraphTopologyIndex::kInvalidNodeIndex && !visited[v]) {
                visited[v] = 1u;
                stack.push_back(v);
            }
        }
    }
    return false;
}

bool is_finite_json_number(const JsonValue* v) noexcept {
    return v && v->is_number() && std::isfinite(v->as_number());
}

double normalize_zero(double v) noexcept {
    return (v == 0.0) ? 0.0 : v;
}

std::optional<size_t> find_node_idx(const std::vector<NodeRecord>& nodes, std::string_view id) noexcept {
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (nodes[i].id == id) return i;
    }
    return std::nullopt;
}

std::optional<size_t> find_edge_idx(const std::vector<EdgeRecord>& edges, std::string_view id) noexcept {
    for (size_t i = 0; i < edges.size(); ++i) {
        if (edges[i].id == id) return i;
    }
    return std::nullopt;
}

bool edge_targets_port(const EdgeRecord& edge, std::string_view node_id, int input_id) noexcept {
    return edge.target == node_id && edge.target_input_id == input_id;
}

std::optional<size_t> find_object_key_index(const JsonValue& obj, std::string_view key) noexcept {
    if (!obj.is_object()) return std::nullopt;
    const auto& pairs = obj.as_object();
    for (size_t i = 0; i < pairs.size(); ++i) {
        if (pairs[i].first == key) return i;
    }
    return std::nullopt;
}

void set_object_key_at(
    JsonValue& obj,
    std::string key,
    JsonValue value,
    std::optional<size_t> preferred_index
) {
    if (!obj.is_object()) {
        obj = JsonValue::make_object();
    }
    auto& pairs = obj.as_object();
    for (auto& [k, v] : pairs) {
        if (k == key) {
            v = std::move(value);
            return;
        }
    }
    if (preferred_index.has_value() && *preferred_index <= pairs.size()) {
        pairs.insert(
            pairs.begin() + static_cast<std::ptrdiff_t>(*preferred_index),
            std::make_pair(std::move(key), std::move(value))
        );
    } else {
        pairs.emplace_back(std::move(key), std::move(value));
    }
}

bool node_records_equal(const NodeRecord& a, const NodeRecord& b) noexcept {
    return a.id == b.id
        && a.schema_id == b.schema_id
        && a.node_type == b.node_type
        && a.node_name == b.node_name
        && a.parent_node == b.parent_node
        && a.x == b.x
        && a.y == b.y
        && a.width == b.width
        && a.height == b.height
        && a.has_width == b.has_width
        && a.has_height == b.has_height
        && a.node_width == b.node_width
        && a.input_height == b.input_height
        && a.output_height == b.output_height
        && a.image_compare == b.image_compare
        && a.selected == b.selected
        && a.is_disabled == b.is_disabled
        && a.is_locked == b.is_locked
        && a.is_collapsed == b.is_collapsed
        && a.is_passthrough == b.is_passthrough
        && a.input_data == b.input_data
        && a.raw_json == b.raw_json
        && a.position_dirty == b.position_dirty
        && a.disabled_dirty == b.disabled_dirty;
}

bool edge_records_equal(const EdgeRecord& a, const EdgeRecord& b) noexcept {
    return a.id == b.id
        && a.source == b.source
        && a.source_handle == b.source_handle
        && a.target == b.target
        && a.target_handle == b.target_handle
        && a.edge_type == b.edge_type
        && a.animated == b.animated
        && a.selected == b.selected
        && a.source_output_id == b.source_output_id
        && a.target_input_id == b.target_input_id
        && a.raw_json == b.raw_json;
}

// Iterative upstream reachability check matching src/renderer/helpers/canConnect.ts:
// returns true if `target_id` is reachable upstream from `from_id`, ignoring edges in `skip_edge_ids`.
bool can_reach_upstream(
    const std::vector<EdgeRecord>& edges,
    std::string_view from_id,
    std::string_view target_id,
    const std::unordered_set<std::string_view>& skip_edge_ids = {}
) {
    if (from_id == target_id) return true;

    std::unordered_map<std::string_view, std::vector<std::string_view>> incoming;
    incoming.reserve(edges.size());
    for (const auto& e : edges) {
        if (!skip_edge_ids.empty() && skip_edge_ids.contains(e.id)) {
            continue;
        }
        incoming[e.target].push_back(e.source);
    }

    std::unordered_set<std::string_view> visited;
    std::vector<std::string_view> stack;
    stack.push_back(from_id);

    while (!stack.empty()) {
        const std::string_view cur = stack.back();
        stack.pop_back();
        if (!visited.insert(cur).second) continue;

        const auto it = incoming.find(cur);
        if (it == incoming.end()) continue;
        for (std::string_view src : it->second) {
            if (src == target_id) return true;
            if (!visited.contains(src)) {
                stack.push_back(src);
            }
        }
    }
    return false;
}

std::string allocate_unique_node_id(const std::vector<NodeRecord>& nodes) {
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::string id = generate_uuid_v4();
        if (!find_node_idx(nodes, id).has_value()) {
            return id;
        }
    }
    return generate_uuid_v4();
}

std::string allocate_unique_edge_id(const std::vector<EdgeRecord>& edges) {
    for (int attempt = 0; attempt < 16; ++attempt) {
        std::string id = generate_uuid_v4();
        if (!find_edge_idx(edges, id).has_value()) {
            return id;
        }
    }
    return generate_uuid_v4();
}

NodeRecord build_new_node_record(
    const NodeSchema& schema,
    std::string node_id,
    double x,
    double y,
    bool selected,
    bool locked,
    JsonValue input_data,
    std::string_view node_type_override = {}
) {
    x = normalize_zero(x);
    y = normalize_zero(y);
    const std::string node_type = !node_type_override.empty()
        ? std::string(node_type_override)
        : (schema.kind.empty() ? std::string("regularNode") : schema.kind);

    // Newly synthesized nodes leave raw_json empty so save_file.cpp serializes all live
    // structured fields (including input_data, position, isLocked, isDisabled) cleanly
    // without baking transient selection state into raw_json.
    NodeRecord rec;
    rec.id = std::move(node_id);
    rec.schema_id = schema.schema_id;
    rec.node_type = node_type;
    rec.x = x;
    rec.y = y;
    rec.selected = selected;
    rec.is_locked = locked;
    rec.input_data = std::move(input_data);
    rec.raw_json = JsonValue::make_object();
    return rec;
}

NodeRecord build_new_breakpoint_record(std::string node_id, double x, double y) {
    NodeRecord rec;
    rec.id = std::move(node_id);
    rec.schema_id = std::string(kPassThroughSchemaId);
    rec.node_type = std::string(kBreakpointNodeType);
    rec.x = normalize_zero(x);
    rec.y = normalize_zero(y);
    rec.selected = false;
    rec.is_locked = false;
    rec.input_data = JsonValue::make_object();
    rec.raw_json = JsonValue::make_object();
    return rec;
}

EdgeRecord build_new_edge_record(
    std::string edge_id,
    std::string source_node_id,
    int source_output_id,
    std::string target_node_id,
    int target_input_id
) {
    const std::string sh = make_source_handle(source_node_id, source_output_id);
    const std::string th = make_target_handle(target_node_id, target_input_id);

    // Newly synthesized edges leave raw_json empty; save_file.cpp emits canonical edge JSON.
    EdgeRecord rec;
    rec.id = std::move(edge_id);
    rec.source = std::move(source_node_id);
    rec.target = std::move(target_node_id);
    rec.source_handle = sh;
    rec.target_handle = th;
    rec.edge_type = "main";
    rec.animated = false;
    rec.source_output_id = source_output_id;
    rec.target_input_id = target_input_id;
    rec.raw_json = JsonValue::make_object();
    return rec;
}

void apply_set_node_input_to_record(NodeRecord& node, const AuthoringStep& step) {
    const std::string key = std::to_string(step.input_id);

    if (step.has_new_value) {
        set_object_key_at(node.input_data, key, step.new_value, step.new_key_index);
    } else {
        node.input_data.erase(key);
    }

    // Keep raw_json["data"]["inputData"] synchronized when raw_json holds a data object,
    // without touching any unknown node/data/inputData keys or creating a partial data object.
    if (node.raw_json.is_object()) {
        JsonValue* data = node.raw_json.find("data");
        if (data && data->is_object()) {
            JsonValue* raw_in = data->find("inputData");
            if (step.has_new_value) {
                if (!raw_in || !raw_in->is_object()) {
                    raw_in = &data->set("inputData", JsonValue::make_object());
                }
                set_object_key_at(*raw_in, key, step.new_value, step.new_raw_key_index);
            } else {
                if (raw_in && raw_in->is_object()) {
                    raw_in->erase(key);
                }
                if (!step.new_raw_had_input_data) {
                    data->erase("inputData");
                }
            }
        }
    }
}

void apply_set_node_selected_to_record(NodeRecord& node, const AuthoringStep& step) noexcept {
    if (node.selected != step.new_selected) {
        node.selected = step.new_selected;
        node.selection_touched = true;
    }
}

void apply_set_node_locked_to_record(NodeRecord& node, const AuthoringStep& step) {
    node.is_locked = step.new_locked;
    if (node.raw_json.is_object()) {
        JsonValue* data = node.raw_json.find("data");
        if (data && data->is_object()) {
            if (step.new_raw_had_is_locked) {
                set_object_key_at(*data, "isLocked", JsonValue(step.new_raw_is_locked), step.new_raw_key_index);
            } else {
                data->erase("isLocked");
            }
        }
    }
}

std::string_view node_property_key(NodeAuthoringProperty property) noexcept {
    switch (property) {
        case NodeAuthoringProperty::Name: return "nodeName";
        case NodeAuthoringProperty::Collapsed: return "isCollapsed";
        case NodeAuthoringProperty::Disabled: return "isDisabled";
        case NodeAuthoringProperty::Passthrough: return "isPassthrough";
        case NodeAuthoringProperty::Inputs: return "inputData";
        case NodeAuthoringProperty::ImageCompare: return "imageCompare";
        case NodeAuthoringProperty::NodeWidth: return "nodeWidth";
        case NodeAuthoringProperty::InputHeight: return "inputHeight";
        case NodeAuthoringProperty::OutputHeight: return "outputHeight";
        case NodeAuthoringProperty::NodeType: return "type";
    }
    return {};
}

std::optional<NodeAuthoringProperty> parse_node_property(const JsonValue* value) noexcept {
    if (!value || !value->is_string()) return std::nullopt;
    if (value->as_string() == "nodeName") return NodeAuthoringProperty::Name;
    if (value->as_string() == "isCollapsed") return NodeAuthoringProperty::Collapsed;
    if (value->as_string() == "isDisabled") return NodeAuthoringProperty::Disabled;
    if (value->as_string() == "isPassthrough") return NodeAuthoringProperty::Passthrough;
    if (value->as_string() == "inputData") return NodeAuthoringProperty::Inputs;
    if (value->as_string() == "imageCompare") return NodeAuthoringProperty::ImageCompare;
    if (value->as_string() == "nodeWidth") return NodeAuthoringProperty::NodeWidth;
    if (value->as_string() == "inputHeight") return NodeAuthoringProperty::InputHeight;
    if (value->as_string() == "outputHeight") return NodeAuthoringProperty::OutputHeight;
    if (value->as_string() == "type") return NodeAuthoringProperty::NodeType;
    return std::nullopt;
}

bool is_height_property(NodeAuthoringProperty property) noexcept {
    return property == NodeAuthoringProperty::InputHeight || property == NodeAuthoringProperty::OutputHeight;
}

bool valid_height_changes(const JsonValue& existing, const JsonValue& proposed) noexcept {
    for (const auto& [key, value] : proposed.as_object()) {
        if (const auto* old = existing.find(key); old && *old == value) continue;
        if (key.empty() || !is_finite_json_number(&value) || value.as_number() <= 0.0) return false;
    }
    return true;
}

bool valid_node_property(NodeAuthoringProperty property, const JsonValue& value) noexcept {
    if (property == NodeAuthoringProperty::Inputs || property == NodeAuthoringProperty::ImageCompare) return value.is_object();
    if (property == NodeAuthoringProperty::NodeWidth) {
        return value.is_null() || (is_finite_json_number(&value) && value.as_number() > 0.0);
    }
    if (is_height_property(property)) return value.is_object();
    return property == NodeAuthoringProperty::Name || property == NodeAuthoringProperty::NodeType
        ? value.is_string() && is_valid_utf8(value.as_string()) && value.as_string().find('\0') == std::string::npos
        : value.is_bool();
}

JsonValue node_property_value(const NodeRecord& node, NodeAuthoringProperty property) {
    switch (property) {
        case NodeAuthoringProperty::Name: return JsonValue(node.node_name);
        case NodeAuthoringProperty::NodeType: return JsonValue(node.node_type);
        case NodeAuthoringProperty::Collapsed: return JsonValue(node.is_collapsed);
        case NodeAuthoringProperty::Disabled: return JsonValue(node.is_disabled);
        case NodeAuthoringProperty::Passthrough: return JsonValue(node.is_passthrough);
        case NodeAuthoringProperty::Inputs: return node.input_data;
        case NodeAuthoringProperty::ImageCompare:
            return node.image_compare.is_object() ? node.image_compare : JsonValue::make_object();
        case NodeAuthoringProperty::NodeWidth:
            return node.node_width.has_value() ? JsonValue(*node.node_width) : JsonValue(nullptr);
        case NodeAuthoringProperty::InputHeight:
            return node.input_height.is_object() ? node.input_height : JsonValue::make_object();
        case NodeAuthoringProperty::OutputHeight:
            return node.output_height.is_object() ? node.output_height : JsonValue::make_object();
    }
    return {};
}

void apply_set_node_property(NodeRecord& node, const AuthoringStep& step) {
    switch (step.property) {
        case NodeAuthoringProperty::Name: node.node_name = step.new_value.as_string(); break;
        case NodeAuthoringProperty::NodeType: node.node_type = step.new_value.as_string(); break;
        case NodeAuthoringProperty::Collapsed: node.is_collapsed = step.new_value.as_bool(); break;
        case NodeAuthoringProperty::Disabled: node.is_disabled = step.new_value.as_bool(); break;
        case NodeAuthoringProperty::Passthrough: node.is_passthrough = step.new_value.as_bool(); break;
        case NodeAuthoringProperty::Inputs: node.input_data = step.new_value; break;
        case NodeAuthoringProperty::ImageCompare:
            node.image_compare = step.new_value.is_object() ? step.new_value : JsonValue::make_object();
            break;
        case NodeAuthoringProperty::NodeWidth:
            node.node_width = step.new_value.is_number()
                ? std::optional<double>(step.new_value.as_number())
                : std::nullopt;
            break;
        case NodeAuthoringProperty::InputHeight:
            node.input_height = step.new_value.is_object() ? step.new_value : JsonValue::make_object();
            break;
        case NodeAuthoringProperty::OutputHeight:
            node.output_height = step.new_value.is_object() ? step.new_value : JsonValue::make_object();
            break;
    }
    JsonValue* data = step.property == NodeAuthoringProperty::NodeType ? &node.raw_json : node.raw_json.find("data");
    if (data && data->is_object()) {
        const auto key = node_property_key(step.property);
        if (step.new_raw_key_index) {
            set_object_key_at(*data, std::string(key), step.new_raw_property, step.new_raw_key_index);
        } else {
            data->erase(key);
        }
    }
}

AuthoringStep make_node_property_step(const NodeRecord& node, NodeAuthoringProperty property, const JsonValue& value) {
    AuthoringStep step;
    step.kind = AuthoringStep::Kind::SetNodeProperty;
    step.node_id = node.id;
    step.property = property;
    step.old_value = node_property_value(node, property);
    step.new_value = value;
    const JsonValue* data = property == NodeAuthoringProperty::NodeType ? &node.raw_json : node.raw_json.find("data");
    if (data && data->is_object()) {
        step.old_raw_key_index = find_object_key_index(*data, node_property_key(property));
        if (step.old_raw_key_index) step.old_raw_property = data->as_object()[*step.old_raw_key_index].second;
        const bool erase_raw =
            (property == NodeAuthoringProperty::Name && value.as_string().empty())
            || (property == NodeAuthoringProperty::NodeWidth && value.is_null())
            || (is_height_property(property) && value.is_object() && value.as_object().empty())
            || (property == NodeAuthoringProperty::ImageCompare && value.is_object() && value.as_object().empty());
        if (!erase_raw) {
            step.new_raw_key_index = step.old_raw_key_index.value_or(data->as_object().size());
            step.new_raw_property = value;
        }
    }
    return step;
}

AuthoringStep make_set_input_step_from_record(
    const NodeRecord& node,
    int input_id,
    bool has_new_value,
    JsonValue new_value
) {
    const std::string key = std::to_string(input_id);

    AuthoringStep step;
    step.kind = AuthoringStep::Kind::SetNodeInput;
    step.node_id = node.id;
    step.input_id = input_id;

    if (const auto idx = find_object_key_index(node.input_data, key); idx.has_value()) {
        step.had_old_value = true;
        step.old_value = node.input_data.as_object()[*idx].second;
        step.old_key_index = *idx;
    }

    step.has_new_value = has_new_value;
    if (has_new_value) {
        step.new_value = std::move(new_value);
        step.new_key_index = step.old_key_index.has_value()
            ? step.old_key_index
            : std::optional<size_t>(node.input_data.is_object() ? node.input_data.as_object().size() : 0u);
    }

    const JsonValue* raw_data = node.raw_json.is_object() ? node.raw_json.find("data") : nullptr;
    step.old_raw_had_data = (raw_data && raw_data->is_object());
    step.new_raw_had_data = step.old_raw_had_data;

    const JsonValue* raw_in = step.old_raw_had_data ? raw_data->find("inputData") : nullptr;
    step.old_raw_had_input_data = (raw_in && raw_in->is_object());
    if (step.old_raw_had_input_data) {
        step.old_raw_key_index = find_object_key_index(*raw_in, key);
    }

    if (has_new_value) {
        step.new_raw_had_input_data = step.old_raw_had_data;
        if (step.old_raw_had_data) {
            step.new_raw_key_index = step.old_raw_key_index.has_value()
                ? step.old_raw_key_index
                : std::optional<size_t>(step.old_raw_had_input_data ? raw_in->as_object().size() : 0u);
        }
    } else {
        step.new_raw_had_input_data = step.old_raw_had_input_data;
        step.new_raw_key_index = std::nullopt;
    }

    return step;
}

AuthoringStep make_set_locked_step_from_record(const NodeRecord& node, bool new_locked) {
    AuthoringStep step;
    step.kind = AuthoringStep::Kind::SetNodeLocked;
    step.node_id = node.id;
    step.old_locked = node.is_locked;
    step.new_locked = new_locked;

    const JsonValue* raw_data = node.raw_json.is_object() ? node.raw_json.find("data") : nullptr;
    step.old_raw_had_data = (raw_data && raw_data->is_object());
    step.new_raw_had_data = step.old_raw_had_data;

    if (step.old_raw_had_data) {
        if (const auto idx = find_object_key_index(*raw_data, "isLocked"); idx.has_value()) {
            step.old_raw_had_is_locked = true;
            step.old_raw_is_locked = raw_data->as_object()[*idx].second.as_bool(node.is_locked);
            step.old_raw_key_index = *idx;
        }
        if (new_locked) {
            step.new_raw_had_is_locked = true;
            step.new_raw_is_locked = true;
            step.new_raw_key_index = step.old_raw_key_index.has_value()
                ? step.old_raw_key_index
                : std::optional<size_t>(raw_data->as_object().size());
        } else {
            // Preserve presence as false if already present; avoid injecting key if never present.
            step.new_raw_had_is_locked = step.old_raw_had_is_locked;
            step.new_raw_is_locked = false;
            step.new_raw_key_index = step.old_raw_key_index;
        }
    }
    return step;
}

bool input_slot_already_matches(const NodeRecord& node, int input_id, bool has_val, const JsonValue& val) {
    const std::string key = std::to_string(input_id);
    const JsonValue* existing = node.input_data.find(key);
    if (!has_val) {
        return existing == nullptr;
    }
    return existing != nullptr && *existing == val;
}

// Applies a single already-validated step directly to nodes/edges.
void execute_step_unchecked(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringStep& step
) {
    switch (step.kind) {
        case AuthoringStep::Kind::InsertNode: {
            const size_t pos = std::min(step.index, nodes.size());
            nodes.insert(nodes.begin() + static_cast<std::ptrdiff_t>(pos), step.node);
            break;
        }
        case AuthoringStep::Kind::RemoveNode: {
            size_t pos = step.index;
            if (pos >= nodes.size() || nodes[pos].id != step.node.id) {
                const auto found = find_node_idx(nodes, step.node.id);
                if (!found.has_value()) return;
                pos = *found;
            }
            nodes.erase(nodes.begin() + static_cast<std::ptrdiff_t>(pos));
            break;
        }
        case AuthoringStep::Kind::InsertEdge: {
            const size_t pos = std::min(step.index, edges.size());
            edges.insert(edges.begin() + static_cast<std::ptrdiff_t>(pos), step.edge);
            break;
        }
        case AuthoringStep::Kind::RemoveEdge: {
            size_t pos = step.index;
            if (pos >= edges.size() || edges[pos].id != step.edge.id) {
                const auto found = find_edge_idx(edges, step.edge.id);
                if (!found.has_value()) return;
                pos = *found;
            }
            edges.erase(edges.begin() + static_cast<std::ptrdiff_t>(pos));
            break;
        }
        case AuthoringStep::Kind::SetNodeInput: {
            if (const auto idx = find_node_idx(nodes, step.node_id); idx.has_value()) {
                apply_set_node_input_to_record(nodes[*idx], step);
            }
            break;
        }
        case AuthoringStep::Kind::SetNodeSelected: {
            if (const auto idx = find_node_idx(nodes, step.node_id); idx.has_value()) {
                apply_set_node_selected_to_record(nodes[*idx], step);
            }
            break;
        }
        case AuthoringStep::Kind::SetNodeLocked: {
            if (const auto idx = find_node_idx(nodes, step.node_id); idx.has_value()) {
                apply_set_node_locked_to_record(nodes[*idx], step);
            }
            break;
        }
        case AuthoringStep::Kind::SetNodeProperty: {
            if (const auto idx = find_node_idx(nodes, step.node_id)) apply_set_node_property(nodes[*idx], step);
            break;
        }
        case AuthoringStep::Kind::MoveNode: {
            if (const auto idx = find_node_idx(nodes, step.node_id); idx.has_value()) {
                nodes[*idx].x = step.new_x;
                nodes[*idx].y = step.new_y;
                nodes[*idx].position_dirty = step.new_position_dirty;
            }
            break;
        }
    }
}

void rollback_executed_steps(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const std::vector<AuthoringStep>& executed
) {
    for (size_t rev = executed.size(); rev > 0; --rev) {
        execute_step_unchecked(nodes, edges, executed[rev - 1].inverted());
    }
}

bool validate_step_for_forward_apply(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const AuthoringStep& step,
    TransactionReplayMode mode,
    std::string& out_error,
    size_t& out_resolved_index
) {
    out_resolved_index = step.index;
    const bool exact_restore = step.restore_exact || (mode == TransactionReplayMode::ExactHistory);
    switch (step.kind) {
        case AuthoringStep::Kind::InsertNode: {
            if (step.node.id.empty() || (!exact_restore && !is_valid_graph_id(step.node.id))) {
                out_error = "Invalid node ID in transaction.";
                return false;
            }
            if (!std::isfinite(step.node.x) || !std::isfinite(step.node.y)) {
                out_error = "Non-finite node coordinates in transaction.";
                return false;
            }
            if (find_node_idx(nodes, step.node.id).has_value()) {
                out_error = "Duplicate node ID: " + step.node.id;
                return false;
            }
            if (step.index > nodes.size()) {
                out_error = "InsertNode index out of range for node: " + step.node.id;
                return false;
            }
            return true;
        }
        case AuthoringStep::Kind::RemoveNode: {
            std::optional<size_t> idx;
            if (step.index < nodes.size() && nodes[step.index].id == step.node.id) {
                idx = step.index;
            } else {
                idx = find_node_idx(nodes, step.node.id);
            }
            if (!idx.has_value()) {
                out_error = "Node not found for removal: " + step.node.id;
                return false;
            }
            for (const auto& e : edges) {
                if (e.source == step.node.id || e.target == step.node.id) {
                    out_error = "Cannot remove node while incident edges remain: " + step.node.id;
                    return false;
                }
            }
            out_resolved_index = *idx;
            return true;
        }
        case AuthoringStep::Kind::InsertEdge: {
            if (!exact_restore && !is_valid_graph_id(step.edge.id)) {
                out_error = "Invalid edge ID in transaction.";
                return false;
            }
            if (find_edge_idx(edges, step.edge.id).has_value()) {
                out_error = "Duplicate edge ID: " + step.edge.id;
                return false;
            }
            if (step.index > edges.size()) {
                out_error = "InsertEdge index out of range for edge: " + step.edge.id;
                return false;
            }
            // Exact stored inverses (e.g. undo of DeleteNodes / DisconnectEdge on a loaded graph)
            // restore original loaded edges losslessly without rejecting legacy/unusual stored edges.
            if (step.restore_exact) {
                return true;
            }
            if (step.edge.source == step.edge.target) {
                out_error = "Cannot connect a node to itself.";
                return false;
            }
            if (!find_node_idx(nodes, step.edge.source).has_value()
                || !find_node_idx(nodes, step.edge.target).has_value()) {
                out_error = "Edge endpoints must exist before inserting edge: " + step.edge.id;
                return false;
            }
            if (step.edge.source_output_id < 0 || step.edge.target_input_id < 0) {
                out_error = "Invalid handle ID in edge transaction.";
                return false;
            }
            if (mode == TransactionReplayMode::Strict) {
                for (const auto& e : edges) {
                    if (edge_targets_port(e, step.edge.target, step.edge.target_input_id)) {
                        out_error = "Target input already has an incoming edge: " + step.edge.target_handle;
                        return false;
                    }
                }
                if (can_reach_upstream(edges, step.edge.source, step.edge.target)) {
                    out_error = "Connection would create an infinite loop.";
                    return false;
                }
            }
            return true;
        }
        case AuthoringStep::Kind::RemoveEdge: {
            std::optional<size_t> idx;
            if (step.index < edges.size() && edges[step.index].id == step.edge.id) {
                idx = step.index;
            } else {
                idx = find_edge_idx(edges, step.edge.id);
            }
            if (!idx.has_value()) {
                out_error = "Edge not found for removal: " + step.edge.id;
                return false;
            }
            out_resolved_index = *idx;
            return true;
        }
        case AuthoringStep::Kind::SetNodeInput: {
            if (!find_node_idx(nodes, step.node_id).has_value()) {
                out_error = "Node not found: " + step.node_id;
                return false;
            }
            if (step.input_id < 0) {
                out_error = "Invalid input ID in transaction.";
                return false;
            }
            if (step.has_new_value && step.new_value.is_number() && !std::isfinite(step.new_value.as_number())) {
                out_error = "Non-finite number in SetNodeInput transaction.";
                return false;
            }
            return true;
        }
        case AuthoringStep::Kind::SetNodeProperty:
            if (!valid_node_property(step.property, step.new_value)) {
                out_error = "Invalid node property in transaction.";
                return false;
            }
            [[fallthrough]];
        case AuthoringStep::Kind::SetNodeSelected:
        case AuthoringStep::Kind::SetNodeLocked: {
            if (!find_node_idx(nodes, step.node_id).has_value()) {
                out_error = "Node not found: " + step.node_id;
                return false;
            }
            return true;
        }
        case AuthoringStep::Kind::MoveNode: {
            if (!find_node_idx(nodes, step.node_id).has_value()) {
                out_error = "Node not found: " + step.node_id;
                return false;
            }
            if (!std::isfinite(step.new_x) || !std::isfinite(step.new_y)) {
                out_error = "Non-finite node coordinates in MoveNode transaction.";
                return false;
            }
            return true;
        }
    }
    out_error = "Unknown transaction step.";
    return false;
}

// Checks whether the live graph is already in the exact post-state of `tx`
// by inspecting ONLY the node/edge IDs touched by `tx` (O(|tx|), no whole-graph copy).
bool is_transaction_already_applied(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const AuthoringTransaction& tx
) {
    if (tx.steps.empty()) return true;

    struct InputExpectation {
        bool has_value = false;
        JsonValue value;
    };

    // Tracks net final state for nodes/edges explicitly inserted or removed by tx.
    std::unordered_map<std::string, std::optional<NodeRecord>> node_lifecycle;
    std::unordered_map<std::string, std::optional<EdgeRecord>> edge_lifecycle;

    // Tracks final field states for pre-existing nodes modified without being inserted/removed.
    std::unordered_map<std::string, std::unordered_map<int, InputExpectation>> input_expectations;
    std::unordered_map<std::string, bool> selected_expectations;
    std::unordered_map<std::string, bool> locked_expectations;
    struct MoveExpectation {
        double x = 0.0;
        double y = 0.0;
    };
    std::unordered_map<std::string, MoveExpectation> move_expectations;
    constexpr size_t property_count = static_cast<size_t>(NodeAuthoringProperty::NodeType) + 1u;
    std::unordered_map<std::string, std::array<const AuthoringStep*, property_count>> property_expectations;

    for (const auto& step : tx.steps) {
        switch (step.kind) {
            case AuthoringStep::Kind::InsertNode:
                node_lifecycle[step.node.id] = step.node;
                input_expectations.erase(step.node.id);
                selected_expectations.erase(step.node.id);
                locked_expectations.erase(step.node.id);
                move_expectations.erase(step.node.id);
                property_expectations.erase(step.node.id);
                break;
            case AuthoringStep::Kind::RemoveNode:
                node_lifecycle[step.node.id] = std::nullopt;
                input_expectations.erase(step.node.id);
                selected_expectations.erase(step.node.id);
                locked_expectations.erase(step.node.id);
                move_expectations.erase(step.node.id);
                property_expectations.erase(step.node.id);
                break;
            case AuthoringStep::Kind::InsertEdge:
                edge_lifecycle[step.edge.id] = step.edge;
                break;
            case AuthoringStep::Kind::RemoveEdge:
                edge_lifecycle[step.edge.id] = std::nullopt;
                break;
            case AuthoringStep::Kind::SetNodeInput: {
                const auto it = node_lifecycle.find(step.node_id);
                if (it != node_lifecycle.end()) {
                    if (!it->second.has_value()) return false;
                    apply_set_node_input_to_record(*it->second, step);
                } else {
                    input_expectations[step.node_id][step.input_id] = {step.has_new_value, step.new_value};
                }
                break;
            }
            case AuthoringStep::Kind::SetNodeSelected: {
                const auto it = node_lifecycle.find(step.node_id);
                if (it != node_lifecycle.end()) {
                    if (!it->second.has_value()) return false;
                    apply_set_node_selected_to_record(*it->second, step);
                } else {
                    selected_expectations[step.node_id] = step.new_selected;
                }
                break;
            }
            case AuthoringStep::Kind::SetNodeLocked: {
                const auto it = node_lifecycle.find(step.node_id);
                if (it != node_lifecycle.end()) {
                    if (!it->second.has_value()) return false;
                    apply_set_node_locked_to_record(*it->second, step);
                } else {
                    locked_expectations[step.node_id] = step.new_locked;
                }
                break;
            }
            case AuthoringStep::Kind::SetNodeProperty: {
                const auto it = node_lifecycle.find(step.node_id);
                if (it != node_lifecycle.end()) {
                    if (!it->second) return false;
                    apply_set_node_property(*it->second, step);
                } else {
                    property_expectations[step.node_id][static_cast<size_t>(step.property)] = &step;
                    if (step.property == NodeAuthoringProperty::Inputs) input_expectations.erase(step.node_id);
                }
                break;
            }
            case AuthoringStep::Kind::MoveNode: {
                const auto it = node_lifecycle.find(step.node_id);
                if (it != node_lifecycle.end()) {
                    if (!it->second.has_value()) return false;
                    it->second->x = step.new_x;
                    it->second->y = step.new_y;
                    it->second->position_dirty = step.new_position_dirty;
                } else {
                    move_expectations[step.node_id] = {step.new_x, step.new_y};
                }
                break;
            }
        }
    }

    std::unordered_map<std::string_view, size_t> node_idx_map;
    std::unordered_map<std::string_view, size_t> edge_idx_map;
    const bool use_node_map = (tx.steps.size() > 8u && nodes.size() > 8u);
    const bool use_edge_map = (tx.steps.size() > 8u && edges.size() > 8u);
    if (use_node_map) {
        node_idx_map.reserve(nodes.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            node_idx_map[nodes[i].id] = i;
        }
    }
    if (use_edge_map) {
        edge_idx_map.reserve(edges.size());
        for (size_t i = 0; i < edges.size(); ++i) {
            edge_idx_map[edges[i].id] = i;
        }
    }
    auto lookup_node = [&](std::string_view id) noexcept -> std::optional<size_t> {
        if (use_node_map) {
            const auto it = node_idx_map.find(id);
            return (it != node_idx_map.end()) ? std::optional<size_t>(it->second) : std::nullopt;
        }
        return find_node_idx(nodes, id);
    };
    auto lookup_edge = [&](std::string_view id) noexcept -> std::optional<size_t> {
        if (use_edge_map) {
            const auto it = edge_idx_map.find(id);
            return (it != edge_idx_map.end()) ? std::optional<size_t>(it->second) : std::nullopt;
        }
        return find_edge_idx(edges, id);
    };

    for (const auto& [nid, expected] : node_lifecycle) {
        const auto idx = lookup_node(nid);
        if (expected.has_value()) {
            if (!idx.has_value() || !node_records_equal(nodes[*idx], *expected)) {
                return false;
            }
        } else {
            if (idx.has_value()) return false;
        }
    }

    for (const auto& [eid, expected] : edge_lifecycle) {
        const auto idx = lookup_edge(eid);
        if (expected.has_value()) {
            if (!idx.has_value() || !edge_records_equal(edges[*idx], *expected)) {
                return false;
            }
        } else {
            if (idx.has_value()) return false;
        }
    }

    for (const auto& [nid, per_input] : input_expectations) {
        const auto idx = lookup_node(nid);
        if (!idx.has_value()) return false;
        for (const auto& [iid, exp] : per_input) {
            if (!input_slot_already_matches(nodes[*idx], iid, exp.has_value, exp.value)) {
                return false;
            }
        }
    }

    for (const auto& [nid, want_sel] : selected_expectations) {
        const auto idx = lookup_node(nid);
        if (!idx.has_value() || nodes[*idx].selected != want_sel) {
            return false;
        }
    }

    for (const auto& [nid, want_lock] : locked_expectations) {
        const auto idx = lookup_node(nid);
        if (!idx.has_value() || nodes[*idx].is_locked != want_lock) {
            return false;
        }
    }
    for (const auto& [nid, want_pos] : move_expectations) {
        const auto idx = lookup_node(nid);
        if (!idx.has_value() || nodes[*idx].x != want_pos.x || nodes[*idx].y != want_pos.y) {
            return false;
        }
    }
    for (const auto& [nid, properties] : property_expectations) {
        const auto idx = lookup_node(nid);
        if (!idx) return false;
        for (const auto* step : properties) {
            if (!step) continue;
            const auto& node = nodes[*idx];
            if (step->property == NodeAuthoringProperty::Inputs) {
                // A batch may reset all inputs and then edit individual slots.
                const auto later = input_expectations.find(nid);
                if (later != input_expectations.end()) {
                    auto expected = step->new_value;
                    for (const auto& [id, value] : later->second) {
                        const auto key = std::to_string(id);
                        if (value.has_value) expected.set(key, value.value);
                        else expected.erase(key);
                    }
                    const auto& fields = expected.as_object();
                    if (!node.input_data.is_object() || fields.size() != node.input_data.as_object().size()) return false;
                    for (const auto& [key, value] : fields) {
                        const auto* field = node.input_data.find(key);
                        if (!field || *field != value) return false;
                    }
                    continue;
                }
            }
            if (node_property_value(node, step->property) != step->new_value) return false;
            const auto* data = step->property == NodeAuthoringProperty::NodeType
                ? &node.raw_json : node.raw_json.find("data");
            if (data && data->is_object()) {
                const auto key = node_property_key(step->property);
                if (find_object_key_index(*data, key) != step->new_raw_key_index) return false;
                if (const auto* raw = data->find(key); raw && *raw != step->new_raw_property) return false;
            }
        }
    }

    return true;
}

// Lossless JSON serialization for NodeRecord and EdgeRecord inside AuthoringTransaction.
JsonValue node_record_to_json(const NodeRecord& n) {
    JsonValue obj = JsonValue::make_object();
    obj.set("id", n.id);
    obj.set("schemaId", n.schema_id);
    obj.set("nodeType", n.node_type);
    obj.set("nodeName", n.node_name);
    obj.set("parentNode", n.parent_node);
    obj.set("x", n.x);
    obj.set("y", n.y);
    obj.set("width", n.width);
    obj.set("height", n.height);
    obj.set("hasWidth", n.has_width);
    obj.set("hasHeight", n.has_height);
    if (n.node_width.has_value() && std::isfinite(*n.node_width)) {
        obj.set("nodeWidth", *n.node_width);
    }
    if (n.input_height.is_object() && !n.input_height.as_object().empty()) {
        obj.set("inputHeight", n.input_height);
    }
    if (n.output_height.is_object() && !n.output_height.as_object().empty()) {
        obj.set("outputHeight", n.output_height);
    }
    if (n.image_compare.is_object() && !n.image_compare.as_object().empty()) {
        obj.set("imageCompare", n.image_compare);
    }
    obj.set("selected", n.selected);
    obj.set("isDisabled", n.is_disabled);
    obj.set("isLocked", n.is_locked);
    obj.set("isCollapsed", n.is_collapsed);
    obj.set("isPassthrough", n.is_passthrough);
    obj.set("inputData", n.input_data);
    obj.set("rawJson", n.raw_json);
    obj.set("positionDirty", n.position_dirty);
    obj.set("disabledDirty", n.disabled_dirty);
    return obj;
}

std::optional<NodeRecord> node_record_from_json(const JsonValue& json) {
    if (!json.is_object()) return std::nullopt;
    const JsonValue* id = json.find("id");
    const JsonValue* sid = json.find("schemaId");
    const JsonValue* x = json.find("x");
    const JsonValue* y = json.find("y");
    if (!id || !id->is_string() || !sid || !sid->is_string()
        || !is_finite_json_number(x) || !is_finite_json_number(y)) {
        return std::nullopt;
    }

    NodeRecord n;
    n.id = id->as_string();
    n.schema_id = sid->as_string();
    n.x = x->as_number();
    n.y = y->as_number();
    if (const JsonValue* v = json.find("nodeType"); v && v->is_string()) n.node_type = v->as_string();
    if (const JsonValue* v = json.find("nodeName"); v && v->is_string()) n.node_name = v->as_string();
    if (const JsonValue* v = json.find("parentNode"); v && v->is_string()) n.parent_node = v->as_string();
    if (const JsonValue* v = json.find("width"); is_finite_json_number(v)) n.width = v->as_number();
    if (const JsonValue* v = json.find("height"); is_finite_json_number(v)) n.height = v->as_number();
    if (const JsonValue* v = json.find("hasWidth"); v && v->is_bool()) n.has_width = v->as_bool();
    if (const JsonValue* v = json.find("hasHeight"); v && v->is_bool()) n.has_height = v->as_bool();
    if (const JsonValue* v = json.find("nodeWidth"); is_finite_json_number(v) && v->as_number() > 0.0) {
        n.node_width = v->as_number();
    }
    if (const JsonValue* v = json.find("inputHeight"); v && v->is_object()) {
        n.input_height = *v;
    }
    if (const JsonValue* v = json.find("outputHeight"); v && v->is_object()) {
        n.output_height = *v;
    }
    if (const JsonValue* v = json.find("imageCompare"); v && v->is_object()) {
        n.image_compare = *v;
    }
    if (const JsonValue* v = json.find("selected"); v && v->is_bool()) n.selected = v->as_bool();
    if (const JsonValue* v = json.find("isDisabled"); v && v->is_bool()) n.is_disabled = v->as_bool();
    if (const JsonValue* v = json.find("isLocked"); v && v->is_bool()) n.is_locked = v->as_bool();
    if (const JsonValue* v = json.find("isCollapsed"); v && v->is_bool()) n.is_collapsed = v->as_bool();
    if (const JsonValue* v = json.find("isPassthrough"); v && v->is_bool()) n.is_passthrough = v->as_bool();
    if (const JsonValue* v = json.find("inputData"); v && v->is_object()) n.input_data = *v;
    if (const JsonValue* v = json.find("rawJson"); v && v->is_object()) n.raw_json = *v;
    if (const JsonValue* v = json.find("positionDirty"); v && v->is_bool()) n.position_dirty = v->as_bool();
    if (const JsonValue* v = json.find("disabledDirty"); v && v->is_bool()) n.disabled_dirty = v->as_bool();
    return n;
}

JsonValue edge_record_to_json(const EdgeRecord& e) {
    JsonValue obj = JsonValue::make_object();
    obj.set("id", e.id);
    obj.set("source", e.source);
    obj.set("sourceHandle", e.source_handle);
    obj.set("target", e.target);
    obj.set("targetHandle", e.target_handle);
    obj.set("edgeType", e.edge_type);
    obj.set("animated", e.animated);
    if (e.selected) obj.set("selected", true);
    obj.set("sourceOutputId", e.source_output_id);
    obj.set("targetInputId", e.target_input_id);
    obj.set("rawJson", e.raw_json);
    return obj;
}

std::optional<EdgeRecord> edge_record_from_json(const JsonValue& json) {
    if (!json.is_object()) return std::nullopt;
    const JsonValue* id = json.find("id");
    const JsonValue* src = json.find("source");
    const JsonValue* tgt = json.find("target");
    const JsonValue* so = json.find("sourceOutputId");
    const JsonValue* ti = json.find("targetInputId");
    if (!id || !id->is_string() || !src || !src->is_string() || !tgt || !tgt->is_string()
        || !is_finite_json_number(so) || !is_finite_json_number(ti)) {
        return std::nullopt;
    }

    EdgeRecord e;
    e.id = id->as_string();
    e.source = src->as_string();
    e.target = tgt->as_string();
    e.source_output_id = static_cast<int>(so->as_number());
    e.target_input_id = static_cast<int>(ti->as_number());
    if (const JsonValue* v = json.find("sourceHandle"); v && v->is_string()) {
        e.source_handle = v->as_string();
    } else {
        e.source_handle = make_source_handle(e.source, e.source_output_id);
    }
    if (const JsonValue* v = json.find("targetHandle"); v && v->is_string()) {
        e.target_handle = v->as_string();
    } else {
        e.target_handle = make_target_handle(e.target, e.target_input_id);
    }
    if (const JsonValue* v = json.find("edgeType"); v && v->is_string()) e.edge_type = v->as_string();
    if (const JsonValue* v = json.find("animated"); v && v->is_bool()) e.animated = v->as_bool();
    if (const JsonValue* v = json.find("selected"); v && v->is_bool()) e.selected = v->as_bool();
    if (const JsonValue* v = json.find("rawJson"); v && v->is_object()) e.raw_json = *v;
    return e;
}

const char* direction_to_str(PortDirection d) noexcept {
    return d == PortDirection::Output ? "output" : "input";
}

std::optional<PortDirection> direction_from_str(std::string_view s) noexcept {
    if (s == "output") return PortDirection::Output;
    if (s == "input") return PortDirection::Input;
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Shared subgraph JSON serialization, clipboard parsing, lost-ancestor
// resolution, and core remap routine (shared by Duplicate & Paste).
// ---------------------------------------------------------------------------

std::string_view strip_utf8_bom_and_trailing_nuls(std::string_view s) noexcept {
    if (s.size() >= 3u
        && static_cast<unsigned char>(s[0]) == 0xEFu
        && static_cast<unsigned char>(s[1]) == 0xBBu
        && static_cast<unsigned char>(s[2]) == 0xBFu) {
        s.remove_prefix(3u);
    }
    while (!s.empty() && s.back() == '\0') {
        s.remove_suffix(1u);
    }
    return s;
}

void resolve_world_position_in_vec(
    const std::vector<NodeRecord>& nodes,
    const std::unordered_map<std::string_view, size_t>& id_to_idx,
    size_t node_idx,
    double& out_x,
    double& out_y
) noexcept {
    if (node_idx >= nodes.size()) {
        out_x = 0.0;
        out_y = 0.0;
        return;
    }
    double wx = nodes[node_idx].x;
    double wy = nodes[node_idx].y;
    std::string_view parent_id = nodes[node_idx].parent_node;
    int guard = 0;
    while (!parent_id.empty() && guard < 8) {
        const auto it = id_to_idx.find(parent_id);
        if (it == id_to_idx.end()) break;
        const NodeRecord& p = nodes[it->second];
        wx += p.x;
        wy += p.y;
        parent_id = p.parent_node;
        ++guard;
    }
    out_x = normalize_zero(wx);
    out_y = normalize_zero(wy);
}

JsonValue build_canonical_node_json(
    const NodeRecord& n,
    const std::string& id,
    double x,
    double y,
    const std::string& parent_node
) {
    JsonValue obj = JsonValue::make_object();
    JsonValue data = JsonValue::make_object();
    data.set("schemaId", n.schema_id);
    data.set("inputData", n.input_data.is_object() ? n.input_data : JsonValue::make_object());
    data.set("id", id);
    if (!n.node_name.empty()) data.set("nodeName", n.node_name);
    if (n.is_disabled) data.set("isDisabled", true);
    if (n.is_locked) data.set("isLocked", true);
    if (n.is_collapsed) data.set("isCollapsed", true);
    if (n.is_passthrough) data.set("isPassthrough", true);
    if (n.node_width.has_value() && std::isfinite(*n.node_width)) {
        data.set("nodeWidth", *n.node_width);
    }
    if (n.input_height.is_object() && !n.input_height.as_object().empty()) {
        data.set("inputHeight", n.input_height);
    }
    if (n.output_height.is_object() && !n.output_height.as_object().empty()) {
        data.set("outputHeight", n.output_height);
    }
    if (n.image_compare.is_object() && !n.image_compare.as_object().empty()) {
        data.set("imageCompare", n.image_compare);
    }
    obj.set("data", std::move(data));
    obj.set("id", id);

    JsonValue pos = JsonValue::make_object();
    pos.set("x", normalize_zero(x));
    pos.set("y", normalize_zero(y));
    obj.set("position", std::move(pos));
    obj.set("type", n.node_type.empty() ? std::string("regularNode") : n.node_type);
    obj.set("selected", false);
    if (!parent_node.empty()) obj.set("parentNode", parent_node);
    if (n.has_height) obj.set("height", n.height);
    if (n.has_width) obj.set("width", n.width);
    return obj;
}

JsonValue materialize_node_json(
    const NodeRecord& n,
    const std::string& id,
    double x,
    double y,
    const std::string& parent_node
) {
    if (!n.raw_json.is_object() || n.raw_json.as_object().empty()) {
        return build_canonical_node_json(n, id, x, y, parent_node);
    }

    // Preserve every original and unknown future key on both node and data objects.
    JsonValue obj = n.raw_json;
    obj.set("id", id);

    JsonValue pos = (obj.find("position") && obj.find("position")->is_object())
        ? *obj.find("position")
        : JsonValue::make_object();
    pos.set("x", normalize_zero(x));
    pos.set("y", normalize_zero(y));
    obj.set("position", std::move(pos));
    // Drop transient ReactFlow layout cache so reopened files never hold stale absolute coords.
    obj.erase("positionAbsolute");

    if (obj.contains("selected")) {
        obj.set("selected", false);
    }

    JsonValue* data = obj.find("data");
    if (!data || !data->is_object()) {
        data = &obj.set("data", JsonValue::make_object());
    }
    data->set("id", id);
    if (!data->contains("schemaId") && !n.schema_id.empty()) {
        data->set("schemaId", n.schema_id);
    }
    if (const JsonValue* raw_in = data->find("inputData");
        !raw_in || !raw_in->is_object() || *raw_in != n.input_data) {
        if (raw_in || (n.input_data.is_object() && !n.input_data.as_object().empty())) {
            data->set("inputData", n.input_data.is_object() ? n.input_data : JsonValue::make_object());
        }
    }
    if (!n.node_name.empty() && !data->contains("nodeName")) {
        data->set("nodeName", n.node_name);
    }
    if (n.is_disabled) {
        data->set("isDisabled", true);
    } else if (n.disabled_dirty && data->contains("isDisabled")) {
        data->set("isDisabled", false);
    }
    if (n.is_locked) {
        data->set("isLocked", true);
    } else if (data->contains("isLocked")) {
        data->set("isLocked", false);
    }
    if (n.node_width.has_value() && std::isfinite(*n.node_width)) {
        if (const JsonValue* raw_nw = data->find("nodeWidth");
            !raw_nw || !raw_nw->is_number() || raw_nw->as_number() != *n.node_width) {
            data->set("nodeWidth", *n.node_width);
        }
    }
    if (n.input_height.is_object() && !n.input_height.as_object().empty()) {
        if (const JsonValue* raw_ih = data->find("inputHeight"); !raw_ih || *raw_ih != n.input_height) {
            data->set("inputHeight", n.input_height);
        }
    }
    if (n.output_height.is_object() && !n.output_height.as_object().empty()) {
        if (const JsonValue* raw_oh = data->find("outputHeight"); !raw_oh || *raw_oh != n.output_height) {
            data->set("outputHeight", n.output_height);
        }
    }
    if (n.image_compare.is_object() && !n.image_compare.as_object().empty()) {
        if (const JsonValue* raw_ic = data->find("imageCompare"); !raw_ic || *raw_ic != n.image_compare) {
            data->set("imageCompare", n.image_compare);
        }
    }

    if (!parent_node.empty()) {
        obj.set("parentNode", parent_node);
        if (data->contains("parentNode")) {
            data->set("parentNode", parent_node);
        }
    } else {
        obj.erase("parentNode");
        data->erase("parentNode");
    }

    return obj;
}

struct ValidatedEdgeHandles {
    bool ok = false;
    int source_output_id = -1;
    int target_input_id = -1;
    std::string reason;
};

// Strictly validates BOTH semantic handle strings and stored endpoint/port fields before any
// remapping (Duplicate, Cut, Paste). Guarantees we never fabricate a port-0 wire from an
// imported missing or malformed handle.
ValidatedEdgeHandles validate_edge_handles_for_remap(const EdgeRecord& e) {
    ValidatedEdgeHandles out;
    const std::string label = e.id.empty() ? std::string("<unnamed>") : e.id;
    if (e.source.empty() || e.target.empty()) {
        out.reason = "Edge '" + label + "' is missing source or target node ID.";
        return out;
    }
    if (e.source == e.target) {
        out.reason = "Edge '" + label + "' connects a node to itself.";
        return out;
    }
    if (e.source_handle.empty() || e.target_handle.empty()) {
        out.reason = "Edge '" + label + "' is missing sourceHandle or targetHandle.";
        return out;
    }

    const auto parsed_src = parse_edge_handle(e.source_handle);
    if (!parsed_src.has_value() || parsed_src->port_id < 0) {
        out.reason = "Edge '" + label + "' has malformed sourceHandle '" + e.source_handle + "'.";
        return out;
    }
    if (parsed_src->node_id != e.source) {
        out.reason = "Edge '" + label + "' sourceHandle '" + e.source_handle
            + "' does not match source node '" + e.source + "'.";
        return out;
    }
    if (parsed_src->port_id != e.source_output_id) {
        out.reason = "Edge '" + label + "' sourceHandle port " + std::to_string(parsed_src->port_id)
            + " does not match stored source_output_id " + std::to_string(e.source_output_id) + ".";
        return out;
    }

    const auto parsed_tgt = parse_edge_handle(e.target_handle);
    if (!parsed_tgt.has_value() || parsed_tgt->port_id < 0) {
        out.reason = "Edge '" + label + "' has malformed targetHandle '" + e.target_handle + "'.";
        return out;
    }
    if (parsed_tgt->node_id != e.target) {
        out.reason = "Edge '" + label + "' targetHandle '" + e.target_handle
            + "' does not match target node '" + e.target + "'.";
        return out;
    }
    if (parsed_tgt->port_id != e.target_input_id) {
        out.reason = "Edge '" + label + "' targetHandle port " + std::to_string(parsed_tgt->port_id)
            + " does not match stored target_input_id " + std::to_string(e.target_input_id) + ".";
        return out;
    }

    out.ok = true;
    out.source_output_id = parsed_src->port_id;
    out.target_input_id = parsed_tgt->port_id;
    return out;
}

// A breakpoint can split or rejoin an existing direct connection to a locked node.
// The same edge supplies both endpoints when splitting. A join supplies its two segments.
std::string validate_direct_breakpoint_link(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    const GraphStore* current_store,
    size_t source_idx,
    size_t target_idx,
    const EdgeRecord& left,
    const EdgeRecord& right
) {
    const auto& source = nodes[source_idx];
    const auto& target = nodes[target_idx];
    if (is_breakpoint_node(source) || is_breakpoint_node(target)) {
        return "Cannot edit a breakpoint chain connected to a locked node.";
    }
    if (const auto handles = validate_edge_handles_for_remap(left); !handles.ok) {
        return handles.reason;
    }
    if (&left != &right) {
        if (left.target_input_id != 0 || right.source_output_id != 0) {
            return "Cannot join a breakpoint with invalid handle IDs.";
        }
        if (const auto handles = validate_edge_handles_for_remap(right); !handles.ok) {
            return handles.reason;
        }
    }
    if (std::ranges::count_if(edges, [&](const EdgeRecord& e) {
            return edge_targets_port(e, target.id, right.target_input_id);
        }) != 1) {
        return "Target input has multiple incoming edges: " + right.target_handle;
    }
    if (can_reach_upstream(edges, source.id, target.id)) {
        return "Connection would create an infinite loop.";
    }
    const auto* source_schema = catalog.find(source.schema_id);
    const auto* target_schema = catalog.find(target.schema_id);
    const auto* output = source_schema ? source_schema->find_output(left.source_output_id) : nullptr;
    const auto* input = target_schema ? target_schema->find_input(right.target_input_id) : nullptr;
    if (!output || !output->has_handle || !input || !input->has_handle) {
        return "Cannot edit a breakpoint on a wire without valid connection handles.";
    }
    ConnectionTypes types = current_store
        ? ConnectionTypes(*current_store, catalog)
        : ConnectionTypes(nodes, edges, catalog);
    std::string reason;
    if (!types.check(source_idx, left.source_output_id, target_idx, *input, reason)) return reason;
    return {};
}

// Preserves original opaque metadata on non-destructive Copy without inventing missing handles.
JsonValue materialize_edge_json_verbatim(const EdgeRecord& e) {
    if (e.raw_json.is_object() && !e.raw_json.as_object().empty()) {
        JsonValue obj = e.raw_json;
        if (obj.contains("selected")) {
            obj.set("selected", false);
        }
        return obj;
    }
    JsonValue obj = JsonValue::make_object();
    obj.set("id", e.id);
    if (!e.source_handle.empty()) obj.set("sourceHandle", e.source_handle);
    if (!e.target_handle.empty()) obj.set("targetHandle", e.target_handle);
    obj.set("source", e.source);
    obj.set("target", e.target);
    obj.set("type", e.edge_type.empty() ? std::string("main") : e.edge_type);
    obj.set("animated", e.animated);
    obj.set("data", JsonValue::make_object());
    return obj;
}

JsonValue materialize_edge_json(
    const EdgeRecord& e,
    const std::string& id,
    const std::string& source,
    const std::string& source_handle,
    const std::string& target,
    const std::string& target_handle
) {
    if (!e.raw_json.is_object() || e.raw_json.as_object().empty()) {
        JsonValue obj = JsonValue::make_object();
        obj.set("id", id);
        obj.set("sourceHandle", source_handle);
        obj.set("targetHandle", target_handle);
        obj.set("source", source);
        obj.set("target", target);
        obj.set("type", e.edge_type.empty() ? std::string("main") : e.edge_type);
        obj.set("animated", e.animated);
        obj.set("data", JsonValue::make_object());
        return obj;
    }

    JsonValue obj = e.raw_json;
    obj.set("id", id);
    obj.set("source", source);
    obj.set("sourceHandle", source_handle);
    obj.set("target", target);
    obj.set("targetHandle", target_handle);
    if (obj.contains("selected")) {
        obj.set("selected", false);
    }
    return obj;
}

struct ParsedClipboardNode {
    NodeRecord node;
    std::optional<std::pair<double, double>> position_absolute;
};

struct ParsedClipboardChain {
    bool ok = false;
    std::vector<ParsedClipboardNode> nodes;
    std::vector<EdgeRecord> edges;
    size_t filtered_internal_edge_count = 0;
    std::vector<DocumentOpenWarning> warnings;
    std::string error;
};

// Single-pass O(V + E) flat CSR Kahn topological check (zero per-edge allocations).
bool is_subgraph_dag_kahn(
    size_t node_count,
    const std::vector<std::pair<size_t, size_t>>& directed_edges
) {
    if (directed_edges.empty() || node_count <= 1u) {
        return true;
    }

    std::vector<uint32_t> out_offset(node_count + 1u, 0u);
    std::vector<uint32_t> in_degree(node_count, 0u);
    for (const auto& [u, v] : directed_edges) {
        if (u == v || u >= node_count || v >= node_count) {
            return false;
        }
        ++out_offset[u + 1u];
        ++in_degree[v];
    }
    for (size_t i = 0; i < node_count; ++i) {
        out_offset[i + 1u] += out_offset[i];
    }

    std::vector<uint32_t> out_targets(directed_edges.size(), 0u);
    std::vector<uint32_t> cursor(
        out_offset.begin(),
        out_offset.begin() + static_cast<std::ptrdiff_t>(node_count)
    );
    for (const auto& [u, v] : directed_edges) {
        out_targets[cursor[u]++] = static_cast<uint32_t>(v);
    }

    std::vector<uint32_t> queue;
    queue.reserve(node_count);
    for (size_t i = 0; i < node_count; ++i) {
        if (in_degree[i] == 0u) {
            queue.push_back(static_cast<uint32_t>(i));
        }
    }

    size_t visited = 0;
    for (size_t head = 0; head < queue.size(); ++head) {
        const uint32_t u = queue[head];
        ++visited;
        const uint32_t begin = out_offset[u];
        const uint32_t end = out_offset[u + 1u];
        for (uint32_t k = begin; k < end; ++k) {
            const uint32_t v = out_targets[k];
            if (--in_degree[v] == 0u) {
                queue.push_back(v);
            }
        }
    }
    return visited == node_count;
}

// Deterministic cycle-breaking filter invoked ONLY when an arbitrary external paste fails
// the O(V + E) Kahn DAG check. Reuses ONE pre-allocated timestamp buffer + stack across all
// candidate edges (zero per-edge V-sized allocations) and keeps the first valid acyclic edges
// in exact input order.
std::vector<uint8_t> filter_cyclic_edges_deterministic(
    size_t node_count,
    const std::vector<std::pair<size_t, size_t>>& candidate_pairs
) {
    std::vector<uint8_t> keep(candidate_pairs.size(), 0u);
    std::vector<std::vector<uint32_t>> out_adj(node_count);
    std::vector<uint32_t> visit_stamp(node_count, 0u);
    std::vector<uint32_t> stack;
    stack.reserve(std::min<size_t>(node_count, 64u));
    uint32_t stamp = 0u;

    for (size_t i = 0; i < candidate_pairs.size(); ++i) {
        const size_t si = candidate_pairs[i].first;
        const size_t ti = candidate_pairs[i].second;
        if (si == ti || si >= node_count || ti >= node_count) {
            continue;
        }
        if (++stamp == 0u) {
            std::fill(visit_stamp.begin(), visit_stamp.end(), 0u);
            stamp = 1u;
        }
        bool creates_cycle = false;
        if (!out_adj[ti].empty()) {
            stack.clear();
            visit_stamp[ti] = stamp;
            stack.push_back(static_cast<uint32_t>(ti));
            while (!stack.empty()) {
                const uint32_t u = stack.back();
                stack.pop_back();
                for (uint32_t v : out_adj[u]) {
                    if (v == static_cast<uint32_t>(si)) {
                        creates_cycle = true;
                        break;
                    }
                    if (visit_stamp[v] != stamp) {
                        visit_stamp[v] = stamp;
                        stack.push_back(v);
                    }
                }
                if (creates_cycle) {
                    break;
                }
            }
        }
        if (!creates_cycle) {
            keep[i] = 1u;
            out_adj[si].push_back(static_cast<uint32_t>(ti));
        }
    }
    return keep;
}

void compute_parsed_clipboard_bounds(
    const std::vector<ParsedClipboardNode>& nodes,
    const GraphStore* target_store,
    const std::vector<NodeRecord>* target_nodes_vec,
    double& out_min_x,
    double& out_min_y,
    double& out_max_x,
    double& out_max_y
) {
    const size_t n_count = nodes.size();
    std::unordered_map<std::string_view, size_t> payload_idx;
    payload_idx.reserve(n_count);
    for (size_t i = 0; i < n_count; ++i) {
        payload_idx[nodes[i].node.id] = i;
    }

    // Lazily build external node lookup ONLY when a pasted node references a missing parentNode.
    std::unordered_map<std::string_view, size_t> external_idx;
    bool built_external_idx = false;
    auto ensure_external_idx = [&]() {
        if (built_external_idx || !target_nodes_vec) return;
        built_external_idx = true;
        external_idx.reserve(target_nodes_vec->size());
        for (size_t i = 0; i < target_nodes_vec->size(); ++i) {
            external_idx[(*target_nodes_vec)[i].id] = i;
        }
    };

    double min_x = std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < n_count; ++i) {
        const ParsedClipboardNode& entry = nodes[i];
        const ParsedClipboardNode* cur_owner = &entry;
        double wx = entry.node.x;
        double wy = entry.node.y;
        std::string_view parent_id = entry.node.parent_node;
        int guard = 0;
        while (!parent_id.empty() && guard < 8) {
            if (const auto pit = payload_idx.find(parent_id); pit != payload_idx.end()) {
                const ParsedClipboardNode& p = nodes[pit->second];
                wx += p.node.x;
                wy += p.node.y;
                cur_owner = &p;
                parent_id = p.node.parent_node;
                ++guard;
                continue;
            }
            if (target_store) {
                if (const auto tidx = target_store->find_node_index(parent_id); tidx.has_value()) {
                    double px = 0.0;
                    double py = 0.0;
                    target_store->resolve_world_position(*tidx, px, py);
                    wx += px;
                    wy += py;
                    break;
                }
            } else if (target_nodes_vec) {
                ensure_external_idx();
                if (const auto eit = external_idx.find(parent_id); eit != external_idx.end()) {
                    double px = 0.0;
                    double py = 0.0;
                    resolve_world_position_in_vec(*target_nodes_vec, external_idx, eit->second, px, py);
                    wx += px;
                    wy += py;
                    break;
                }
            }
            if (cur_owner->position_absolute.has_value()) {
                wx = (wx - cur_owner->node.x) + cur_owner->position_absolute->first;
                wy = (wy - cur_owner->node.y) + cur_owner->position_absolute->second;
            } else if (entry.position_absolute.has_value()) {
                wx = entry.position_absolute->first;
                wy = entry.position_absolute->second;
            }
            break;
        }
        const double w = entry.node.has_width ? entry.node.width : 240.0;
        const double h = entry.node.has_height ? entry.node.height : 160.0;
        min_x = std::min(min_x, wx);
        min_y = std::min(min_y, wy);
        max_x = std::max(max_x, wx + w);
        max_y = std::max(max_y, wy + h);
    }

    out_min_x = std::isfinite(min_x) ? min_x : 0.0;
    out_min_y = std::isfinite(min_y) ? min_y : 0.0;
    out_max_x = std::isfinite(max_x) ? max_x : 0.0;
    out_max_y = std::isfinite(max_y) ? max_y : 0.0;
}

ParsedClipboardChain parse_clipboard_chain_value_impl(
    JsonValue& root, const SchemaCatalog* catalog = nullptr, bool complete_catalog = false
) {
    ParsedClipboardChain out;
    if (!root.is_object()) {
        out.error = "Clipboard data is not valid chaiNNer JSON.";
        return out;
    }

    const JsonValue* nodes_check = root.find("nodes");
    const JsonValue* edges_check = root.find("edges");
    if (!nodes_check || !nodes_check->is_array() || !edges_check || !edges_check->is_array()) {
        out.error = "Clipboard JSON does not contain a valid chaiNNer chain.";
        return out;
    }

    // Use shared migration capability from core/migrations.hpp (no hardcoded version bounds).
    if (const JsonValue* mig_v = root.find("migration"); mig_v && !mig_v->is_null()) {
        const auto mig = parse_migration_version(*mig_v);
        if (!mig.has_value()) {
            out.error = "Clipboard chain has an invalid migration version.";
            return out;
        }
        if (*mig == kTargetMigration) {
            // Current format: ready directly.
        } else if (is_supported_modern_migration(*mig)) {
            const ChnMigrationResult mig_res = migrate_chn_content(root, *mig);
            if (!mig_res.ok) {
                out.error = "Could not migrate clipboard chain: " + mig_res.error;
                return out;
            }
        } else if (*mig > kTargetMigration) {
            out.error = "Clipboard chain uses newer migration " + std::to_string(*mig)
                + " (supported up to " + std::to_string(kTargetMigration) + ").";
            return out;
        } else {
            out.error = "Clipboard chain uses unsupported legacy migration " + std::to_string(*mig)
                + " (supported migrations: " + std::to_string(kMinSupportedModernMigration)
                + ".." + std::to_string(kTargetMigration) + ").";
            return out;
        }
    }

    const JsonValue* nodes_v = root.find("nodes");
    const JsonValue* edges_v = root.find("edges");
    if (!nodes_v || !nodes_v->is_array() || !edges_v || !edges_v->is_array()) {
        out.error = "Clipboard chain is missing nodes or edges.";
        return out;
    }

    const auto& nodes_arr = nodes_v->as_array();
    if (nodes_arr.empty()) {
        out.error = "Clipboard chain contains no nodes.";
        return out;
    }

    out.nodes.reserve(nodes_arr.size());
    std::unordered_map<std::string, size_t> seen_node_idx;
    seen_node_idx.reserve(nodes_arr.size());

    for (size_t i = 0; i < nodes_arr.size(); ++i) {
        const JsonValue& nj = nodes_arr[i];
        if (!nj.is_object()) {
            out.error = "Clipboard chain contains a malformed node entry.";
            return out;
        }
        const JsonValue* id_v = nj.find("id");
        const JsonValue* data_v = nj.find("data");
        const JsonValue* pos_v = nj.find("position");
        if (!id_v || !id_v->is_string() || !is_valid_graph_id(id_v->as_string())
            || !data_v || !data_v->is_object()
            || !pos_v || !pos_v->is_object()) {
            out.error = "Clipboard chain contains a node missing required id, data, or position.";
            return out;
        }
        const JsonValue* sid_v = data_v->find("schemaId");
        const JsonValue* px_v = pos_v->find("x");
        const JsonValue* py_v = pos_v->find("y");
        if (!sid_v || !sid_v->is_string() || sid_v->as_string().empty()
            || !is_finite_json_number(px_v) || !is_finite_json_number(py_v)) {
            out.error = "Clipboard chain contains a node with invalid schemaId or coordinates.";
            return out;
        }
        if (!seen_node_idx.emplace(id_v->as_string(), out.nodes.size()).second) {
            out.error = "Clipboard chain contains duplicate node ID: " + id_v->as_string();
            return out;
        }

        ParsedClipboardNode entry;
        NodeRecord& n = entry.node;
        n.raw_json = nj;
        n.id = id_v->as_string();
        n.schema_id = sid_v->as_string();
        n.x = normalize_zero(px_v->as_number());
        n.y = normalize_zero(py_v->as_number());
        if (const JsonValue* v = nj.find("type"); v && v->is_string() && !v->as_string().empty()) {
            n.node_type = v->as_string();
        }
        if (const JsonValue* v = nj.find("width"); is_finite_json_number(v) && v->as_number() > 20.0) {
            n.width = v->as_number();
            n.has_width = true;
        }
        if (const JsonValue* v = nj.find("height"); is_finite_json_number(v) && v->as_number() > 20.0) {
            n.height = v->as_number();
            n.has_height = true;
        }
        if (const JsonValue* v = nj.find("parentNode"); v && v->is_string()) {
            n.parent_node = v->as_string();
        }
        if (const JsonValue* v = data_v->find("nodeName"); v && v->is_string()) n.node_name = v->as_string();
        if (const JsonValue* v = data_v->find("isDisabled"); v && v->is_bool()) n.is_disabled = v->as_bool();
        if (const JsonValue* v = data_v->find("isLocked"); v && v->is_bool()) n.is_locked = v->as_bool();
        if (const JsonValue* v = data_v->find("isCollapsed"); v && v->is_bool()) n.is_collapsed = v->as_bool();
        if (const JsonValue* v = data_v->find("isPassthrough"); v && v->is_bool()) n.is_passthrough = v->as_bool();
        if (const JsonValue* v = data_v->find("nodeWidth"); is_finite_json_number(v) && v->as_number() > 20.0) {
            n.node_width = v->as_number();
            if (!n.has_width) {
                n.width = v->as_number();
                n.has_width = true;
            }
        }
        if (const JsonValue* v = data_v->find("inputHeight"); v && v->is_object()) {
            n.input_height = *v;
        }
        if (const JsonValue* v = data_v->find("outputHeight"); v && v->is_object()) {
            n.output_height = *v;
        }
        if (const JsonValue* v = data_v->find("imageCompare"); v && v->is_object()) {
            n.image_compare = *v;
        }
        if (const JsonValue* v = data_v->find("parentNode"); v && v->is_string() && n.parent_node.empty()) {
            n.parent_node = v->as_string();
        }
        if (const JsonValue* v = data_v->find("inputData"); v && v->is_object()) {
            n.input_data = *v;
        }
        if (const JsonValue* abs_v = nj.find("positionAbsolute"); abs_v && abs_v->is_object()) {
            const JsonValue* ax = abs_v->find("x");
            const JsonValue* ay = abs_v->find("y");
            if (is_finite_json_number(ax) && is_finite_json_number(ay)) {
                entry.position_absolute = std::make_pair(normalize_zero(ax->as_number()), normalize_zero(ay->as_number()));
            }
        }
        out.nodes.push_back(std::move(entry));
    }

    struct ParsedTargetPortKey {
        size_t node_idx = 0;
        int input_id = 0;
        bool operator==(const ParsedTargetPortKey& o) const noexcept {
            return node_idx == o.node_idx && input_id == o.input_id;
        }
    };
    struct ParsedTargetPortHash {
        size_t operator()(const ParsedTargetPortKey& k) const noexcept {
            return (k.node_idx * 1315423911u) ^ static_cast<size_t>(k.input_id);
        }
    };
    std::unordered_set<ParsedTargetPortKey, ParsedTargetPortHash> used_target_ports;

    const bool use_editor_catalog = catalog && !catalog->empty() && (complete_catalog
        || std::ranges::all_of(out.nodes, [&](const ParsedClipboardNode& n) {
            return catalog->find(n.node.schema_id) != nullptr;
        }));
    const auto& edges_arr = edges_v->as_array();
    std::vector<EdgeRecord> candidate_edges;
    candidate_edges.reserve(edges_arr.size());
    std::vector<std::pair<size_t, size_t>> candidate_pairs;
    if (!use_editor_catalog) {
        used_target_ports.reserve(edges_arr.size());
        candidate_pairs.reserve(edges_arr.size());
    }

    for (const JsonValue& ej : edges_arr) {
        if (!ej.is_object()) {
            out.error = "Clipboard chain contains a malformed edge entry.";
            return out;
        }
        EdgeRecord e;
        e.raw_json = ej;
        e.source_output_id = -1;
        e.target_input_id = -1;
        if (const JsonValue* v = ej.find("id"); v && v->is_string()) e.id = v->as_string();
        if (const JsonValue* v = ej.find("source"); v && v->is_string()) e.source = v->as_string();
        if (const JsonValue* v = ej.find("target"); v && v->is_string()) e.target = v->as_string();
        if (const JsonValue* v = ej.find("sourceHandle"); v && v->is_string()) e.source_handle = v->as_string();
        if (const JsonValue* v = ej.find("targetHandle"); v && v->is_string()) e.target_handle = v->as_string();
        if (const JsonValue* v = ej.find("type"); v && v->is_string() && !v->as_string().empty()) e.edge_type = v->as_string();
        if (const JsonValue* v = ej.find("animated"); v && v->is_bool()) e.animated = v->as_bool();

        if (use_editor_catalog) {
            candidate_edges.push_back(std::move(e));
            continue;
        }

        // Skip genuinely dangling external edges when either explicit endpoint is outside the pasted node set.
        if ((!e.source.empty() && !seen_node_idx.contains(e.source))
            || (!e.target.empty() && !seen_node_idx.contains(e.target))) {
            continue;
        }

        // Strict handle parsing: an incomplete/missing/malformed foreign handle can NEVER become port 0.
        const auto parsed_src = !e.source_handle.empty() ? parse_edge_handle(e.source_handle) : std::nullopt;
        const auto parsed_tgt = !e.target_handle.empty() ? parse_edge_handle(e.target_handle) : std::nullopt;
        if (!parsed_src.has_value() || !parsed_tgt.has_value()
            || parsed_src->port_id < 0 || parsed_tgt->port_id < 0) {
            ++out.filtered_internal_edge_count;
            continue;
        }
        if (e.source.empty()) e.source = parsed_src->node_id;
        if (e.target.empty()) e.target = parsed_tgt->node_id;
        const auto sit = seen_node_idx.find(e.source);
        const auto tit = seen_node_idx.find(e.target);
        if (sit == seen_node_idx.end() || tit == seen_node_idx.end()) {
            continue;
        }
        if (parsed_src->node_id != e.source || parsed_tgt->node_id != e.target) {
            ++out.filtered_internal_edge_count;
            continue;
        }
        const size_t si = sit->second;
        const size_t ti = tit->second;
        if (si == ti) {
            ++out.filtered_internal_edge_count;
            continue;
        }
        // Deterministically keep the first valid incoming edge per target port.
        const ParsedTargetPortKey pk{ti, parsed_tgt->port_id};
        if (!used_target_ports.insert(pk).second) {
            ++out.filtered_internal_edge_count;
            continue;
        }
        e.source_output_id = parsed_src->port_id;
        e.target_input_id = parsed_tgt->port_id;
        candidate_edges.push_back(std::move(e));
        candidate_pairs.emplace_back(si, ti);
    }

    if (use_editor_catalog) {
        ChnDocument document;
        document.nodes.reserve(out.nodes.size());
        for (auto& entry : out.nodes) document.nodes.push_back(std::move(entry.node));
        document.edges = std::move(candidate_edges);
        out.warnings = normalize_editor_document(document, *catalog, complete_catalog);
        std::erase_if(out.warnings, [](const DocumentOpenWarning& warning) {
            return warning.kind == DocumentOpenWarningKind::DeprecatedNodes;
        });
        // The editor only removes nodes, so retained placement entries compact in order.
        for (size_t i = 0; i < document.nodes.size(); ++i) {
            NodeRecord& node = document.nodes[i];
            out.nodes[i].position_absolute = out.nodes[seen_node_idx.at(node.id)].position_absolute;
            out.nodes[i].node = std::move(node);
        }
        out.nodes.resize(document.nodes.size());
        out.edges = std::move(document.edges);
    } else if (is_subgraph_dag_kahn(out.nodes.size(), candidate_pairs)) {
        out.edges = std::move(candidate_edges);
    } else {
        // Rare cyclic foreign clipboard: deterministically keep first valid acyclic edges with
        // one reusable stamp buffer (zero per-edge V-sized allocations).
        const std::vector<uint8_t> keep = filter_cyclic_edges_deterministic(out.nodes.size(), candidate_pairs);
        out.edges.reserve(candidate_edges.size());
        for (size_t i = 0; i < candidate_edges.size(); ++i) {
            if (keep[i]) {
                out.edges.push_back(std::move(candidate_edges[i]));
            } else {
                ++out.filtered_internal_edge_count;
            }
        }
    }

    out.ok = true;
    return out;
}

ParsedClipboardChain parse_clipboard_chain_json_impl(
    std::string_view utf8_json, const SchemaCatalog* catalog = nullptr, bool complete_catalog = false
) {
    ParsedClipboardChain out;
    const std::string_view cleaned = strip_utf8_bom_and_trailing_nuls(utf8_json);
    if (cleaned.empty()) {
        out.error = "Clipboard does not contain a chain.";
        return out;
    }
    if (cleaned.size() > kMaxChainClipboardBytes) {
        out.error = "Clipboard chain exceeds the maximum supported size.";
        return out;
    }
    if (cleaned.find('\0') != std::string_view::npos) {
        out.error = "Clipboard chain contains unexpected NUL bytes.";
        return out;
    }

    JsonParseResult parsed = parse_json(cleaned);
    if (!parsed.ok || !parsed.value.is_object()) {
        out.error = "Clipboard data is not valid chaiNNer JSON.";
        return out;
    }
    return parse_clipboard_chain_value_impl(parsed.value, catalog, complete_catalog);
}

std::string allocate_fresh_id(
    const std::unordered_set<std::string_view>& existing_ids,
    std::unordered_set<std::string>& allocated_ids,
    std::string_view deterministic_seed,
    std::string_view key_hint
) {
    if (!deterministic_seed.empty()) {
        std::string base_input;
        base_input.reserve(deterministic_seed.size() + key_hint.size() + 16u);
        base_input.append(deterministic_seed);
        base_input.push_back(':');
        base_input.append(key_hint);
        for (int attempt = 0; attempt < 64; ++attempt) {
            std::string candidate = (attempt == 0)
                ? derive_unique_id(base_input)
                : derive_unique_id(base_input + "#" + std::to_string(attempt));
            if (!existing_ids.contains(candidate) && !allocated_ids.contains(candidate)) {
                allocated_ids.insert(candidate);
                return candidate;
            }
        }
    }
    for (int attempt = 0; attempt < 64; ++attempt) {
        std::string candidate = generate_uuid_v4();
        if (!existing_ids.contains(candidate) && !allocated_ids.contains(candidate)) {
            allocated_ids.insert(candidate);
            return candidate;
        }
    }
    std::string fallback = generate_uuid_v4();
    allocated_ids.insert(fallback);
    return fallback;
}

// Shared core remap & insertion transaction planner used by BOTH DuplicateNodes and PasteClipboardChain.
// Performs zero full-graph copies and bulk-remaps valid DAG subgraphs in O(V + E) with a single Kahn check.
AuthoringApplyResult plan_remap_and_insert_subgraph(
    const std::vector<NodeRecord>& existing_nodes,
    const std::vector<EdgeRecord>& existing_edges,
    const std::vector<ParsedClipboardNode>& source_nodes,
    const std::vector<EdgeRecord>& internal_edges,
    const std::vector<EdgeRecord>& inbound_edges,
    double offset_x,
    double offset_y,
    bool select_created,
    std::string_view deterministic_seed,
    bool edges_prevalidated = false
) {
    AuthoringApplyResult res;
    if (!std::isfinite(offset_x) || !std::isfinite(offset_y)) {
        res.error = "Subgraph placement offset must be finite.";
        return res;
    }
    if (source_nodes.empty()) {
        res.ok = true;
        res.changed = false;
        return res;
    }

    const size_t sub_count = source_nodes.size();

    std::unordered_set<std::string_view> existing_node_ids;
    existing_node_ids.reserve(existing_nodes.size());
    for (const auto& n : existing_nodes) {
        existing_node_ids.insert(n.id);
    }

    std::unordered_set<std::string_view> existing_edge_ids;
    existing_edge_ids.reserve(existing_edges.size());
    for (const auto& e : existing_edges) {
        existing_edge_ids.insert(e.id);
    }

    std::unordered_set<std::string> allocated_node_ids;
    allocated_node_ids.reserve(sub_count);
    std::unordered_set<std::string> allocated_edge_ids;
    allocated_edge_ids.reserve(internal_edges.size() + inbound_edges.size());

    std::vector<std::string> new_node_ids;
    new_node_ids.reserve(sub_count);
    std::unordered_map<std::string_view, size_t> old_to_source_idx;
    old_to_source_idx.reserve(sub_count);
    const std::string duplication_id = deterministic_seed.empty() ? generate_uuid_v4() : std::string{};

    for (size_t i = 0; i < sub_count; ++i) {
        const std::string& old_id = source_nodes[i].node.id;
        old_to_source_idx[old_id] = i;
        if (!duplication_id.empty()) {
            // Stock copyNodes derives each node UUID v5 from one operation UUID and the original ID.
            auto id = derive_unique_id(duplication_id + old_id);
            if (!existing_node_ids.contains(id) && allocated_node_ids.insert(id).second) {
                new_node_ids.push_back(std::move(id));
                continue;
            }
        }
        new_node_ids.push_back(allocate_fresh_id(
            existing_node_ids,
            allocated_node_ids,
            deterministic_seed,
            old_id
        ));
    }

    // Lazily build existing_node_idx_by_id ONLY when a cloned node has a parentNode outside the cloned set.
    std::unordered_map<std::string_view, size_t> existing_idx_map;
    bool built_existing_idx_map = false;
    auto ensure_existing_idx_map = [&]() {
        if (built_existing_idx_map) return;
        built_existing_idx_map = true;
        existing_idx_map.reserve(existing_nodes.size());
        for (size_t i = 0; i < existing_nodes.size(); ++i) {
            existing_idx_map[existing_nodes[i].id] = i;
        }
    };

    auto parent_chain_is_cyclic = [&](size_t start_idx) noexcept -> bool {
        std::string_view cur = source_nodes[start_idx].node.parent_node;
        int guard = 0;
        while (!cur.empty() && guard < 8) {
            const auto it = old_to_source_idx.find(cur);
            if (it == old_to_source_idx.end()) return false;
            if (it->second == start_idx) return true;
            cur = source_nodes[it->second].node.parent_node;
            ++guard;
        }
        return !cur.empty() && old_to_source_idx.contains(cur);
    };

    std::vector<NodeRecord> cloned_nodes;
    cloned_nodes.reserve(sub_count);
    for (size_t i = 0; i < sub_count; ++i) {
        const ParsedClipboardNode& src_entry = source_nodes[i];
        const NodeRecord& src = src_entry.node;
        NodeRecord cloned = src;
        cloned.id = new_node_ids[i];
        cloned.selected = select_created;

        const bool had_raw = (src.raw_json.is_object() && !src.raw_json.as_object().empty());
        bool kept_parent_in_subgraph = false;
        if (!src.parent_node.empty()) {
            const auto pit = old_to_source_idx.find(src.parent_node);
            if (pit != old_to_source_idx.end() && !parent_chain_is_cyclic(i)) {
                // Ancestor moves with the cloned subgraph: remap parentNode and preserve relative coords.
                cloned.parent_node = new_node_ids[pit->second];
                cloned.x = normalize_zero(src.x);
                cloned.y = normalize_zero(src.y);
                kept_parent_in_subgraph = true;
            } else {
                // Lost ancestor: recover original world position if determinable, clear parentNode, then offset.
                double world_x = src.x;
                double world_y = src.y;
                ensure_existing_idx_map();
                if (const auto e_pit = existing_idx_map.find(src.parent_node); e_pit != existing_idx_map.end()) {
                    double px = 0.0;
                    double py = 0.0;
                    resolve_world_position_in_vec(existing_nodes, existing_idx_map, e_pit->second, px, py);
                    world_x = src.x + px;
                    world_y = src.y + py;
                } else if (src_entry.position_absolute.has_value()) {
                    world_x = src_entry.position_absolute->first;
                    world_y = src_entry.position_absolute->second;
                }
                cloned.parent_node.clear();
                cloned.x = normalize_zero(world_x + offset_x);
                cloned.y = normalize_zero(world_y + offset_y);
            }
        } else {
            cloned.x = normalize_zero(src.x + offset_x);
            cloned.y = normalize_zero(src.y + offset_y);
        }

        if (had_raw || kept_parent_in_subgraph) {
            cloned.raw_json = materialize_node_json(src, cloned.id, cloned.x, cloned.y, cloned.parent_node);
        } else {
            cloned.raw_json = JsonValue::make_object();
        }
        cloned.position_dirty = false;
        cloned.disabled_dirty = false;
        cloned.selection_touched = false;
        cloned_nodes.push_back(std::move(cloned));
    }

    // Track per-target-port uniqueness and validate internal DAG ONCE via O(V + E) Kahn.
    struct TargetPortKey {
        size_t node_idx = 0;
        int input_id = 0;
        bool operator==(const TargetPortKey& o) const noexcept {
            return node_idx == o.node_idx && input_id == o.input_id;
        }
    };
    struct TargetPortHash {
        size_t operator()(const TargetPortKey& k) const noexcept {
            return (k.node_idx * 1315423911u) ^ static_cast<size_t>(k.input_id);
        }
    };
    std::unordered_set<TargetPortKey, TargetPortHash> used_target_ports;
    if (!edges_prevalidated || !inbound_edges.empty()) {
        used_target_ports.reserve(internal_edges.size() + inbound_edges.size());
    }

    struct ResolvedInternalEdge {
        size_t edge_idx = 0;
        size_t si = 0;
        size_t ti = 0;
        int source_output_id = -1;
        int target_input_id = -1;
    };
    std::vector<ResolvedInternalEdge> validated_internal;
    validated_internal.reserve(internal_edges.size());
    std::vector<std::pair<size_t, size_t>> internal_pairs;
    if (!edges_prevalidated) {
        internal_pairs.reserve(internal_edges.size());
    }

    for (size_t ei = 0; ei < internal_edges.size(); ++ei) {
        const EdgeRecord& e = internal_edges[ei];
        const auto sit = old_to_source_idx.find(e.source);
        const auto tit = old_to_source_idx.find(e.target);
        if (sit == old_to_source_idx.end() || tit == old_to_source_idx.end()) {
            res.error = "Internal edge references a node outside the remapped subgraph.";
            return res;
        }
        const size_t si = sit->second;
        const size_t ti = tit->second;
        int src_port = e.source_output_id;
        int dst_port = e.target_input_id;
        if (!edges_prevalidated) {
            const ValidatedEdgeHandles hcheck = validate_edge_handles_for_remap(e);
            if (!hcheck.ok) {
                res.error = "Cannot remap internal wire: " + hcheck.reason;
                return res;
            }
            if (si == ti) {
                res.error = "Cannot remap self-connecting edge '" + e.id + "'.";
                return res;
            }
            src_port = hcheck.source_output_id;
            dst_port = hcheck.target_input_id;
            const TargetPortKey port_key{ti, dst_port};
            if (!used_target_ports.insert(port_key).second) {
                res.error = "Cannot remap duplicate incoming edge on target handle '" + e.target_handle + "'.";
                return res;
            }
            internal_pairs.emplace_back(si, ti);
        } else if (!inbound_edges.empty()) {
            used_target_ports.insert(TargetPortKey{ti, dst_port});
        }
        validated_internal.push_back({ei, si, ti, src_port, dst_port});
    }

    // Single O(V + E) Kahn check: valid DAG induced subgraph bulk-remaps once with zero per-edge DFS.
    if (!edges_prevalidated && !is_subgraph_dag_kahn(sub_count, internal_pairs)) {
        res.error = "Cannot remap cyclic internal edges in subgraph.";
        return res;
    }

    std::vector<EdgeRecord> cloned_edges;
    cloned_edges.reserve(validated_internal.size() + inbound_edges.size());

    size_t edge_seq = 0;
    for (const ResolvedInternalEdge& item : validated_internal) {
        const EdgeRecord& e = internal_edges[item.edge_idx];
        const std::string& new_src = new_node_ids[item.si];
        const std::string& new_tgt = new_node_ids[item.ti];
        const std::string new_sh = make_source_handle(new_src, item.source_output_id);
        const std::string new_th = make_target_handle(new_tgt, item.target_input_id);
        const std::string edge_hint = "e:" + std::to_string(edge_seq++) + ":" + e.id;
        const std::string new_eid = allocate_fresh_id(
            existing_edge_ids, allocated_edge_ids, deterministic_seed, edge_hint
        );

        EdgeRecord cloned = e;
        cloned.id = new_eid;
        cloned.source = new_src;
        cloned.target = new_tgt;
        cloned.source_output_id = item.source_output_id;
        cloned.target_input_id = item.target_input_id;
        cloned.source_handle = new_sh;
        cloned.target_handle = new_th;
        cloned.selected = false;
        cloned.selection_touched = false;
        if (e.raw_json.is_object() && !e.raw_json.as_object().empty()) {
            cloned.raw_json = materialize_edge_json(e, new_eid, new_src, new_sh, new_tgt, new_th);
        } else {
            cloned.raw_json = JsonValue::make_object();
        }
        cloned_edges.push_back(std::move(cloned));
    }

    for (const EdgeRecord& e : inbound_edges) {
        const auto tit = old_to_source_idx.find(e.target);
        if (tit == old_to_source_idx.end()) continue;
        if (old_to_source_idx.contains(e.source)) continue;
        if (!existing_node_ids.contains(e.source)) continue;

        const ValidatedEdgeHandles hcheck = validate_edge_handles_for_remap(e);
        if (!hcheck.ok) {
            res.error = "Cannot remap inbound wire: " + hcheck.reason;
            return res;
        }

        const size_t ti = tit->second;
        const TargetPortKey port_key{ti, hcheck.target_input_id};
        if (used_target_ports.contains(port_key)) {
            res.error = "Cannot remap duplicate inbound edge on target handle '" + e.target_handle + "'.";
            return res;
        }
        used_target_ports.insert(port_key);

        const std::string& keep_src = e.source;
        const std::string& keep_sh = e.source_handle;
        const std::string& new_tgt = new_node_ids[ti];
        const std::string new_th = make_target_handle(new_tgt, hcheck.target_input_id);
        const std::string edge_hint = "in:" + std::to_string(edge_seq++) + ":" + e.id;
        const std::string new_eid = allocate_fresh_id(
            existing_edge_ids, allocated_edge_ids, deterministic_seed, edge_hint
        );

        EdgeRecord cloned = e;
        cloned.id = new_eid;
        cloned.source = keep_src;
        cloned.source_output_id = hcheck.source_output_id;
        cloned.source_handle = keep_sh;
        cloned.target = new_tgt;
        cloned.target_input_id = hcheck.target_input_id;
        cloned.target_handle = new_th;
        cloned.selected = false;
        cloned.selection_touched = false;
        if (e.raw_json.is_object() && !e.raw_json.as_object().empty()) {
            cloned.raw_json = materialize_edge_json(e, new_eid, keep_src, keep_sh, new_tgt, new_th);
        } else {
            cloned.raw_json = JsonValue::make_object();
        }
        cloned_edges.push_back(std::move(cloned));
    }

    // Stock BreakPoint.tsx invariant: never materialize orphaned breakpoints from a partial
    // Duplicate or Paste selection (cascades across chained breakpoints in the cloned subgraph).
    bool has_cloned_breakpoint = false;
    for (const NodeRecord& cn : cloned_nodes) {
        if (is_breakpoint_node(cn)) {
            has_cloned_breakpoint = true;
            break;
        }
    }
    if (has_cloned_breakpoint) {
        std::unordered_map<std::string_view, size_t> cloned_idx;
        cloned_idx.reserve(cloned_nodes.size());
        for (size_t i = 0; i < cloned_nodes.size(); ++i) {
            cloned_idx[cloned_nodes[i].id] = i;
        }
        std::vector<uint8_t> node_alive(cloned_nodes.size(), 1u);
        std::vector<uint8_t> edge_alive(cloned_edges.size(), 1u);
        bool changed_prune = true;
        while (changed_prune) {
            changed_prune = false;
            std::vector<uint8_t> has_in(cloned_nodes.size(), 0u);
            std::vector<uint8_t> has_out(cloned_nodes.size(), 0u);
            for (size_t ei = 0; ei < cloned_edges.size(); ++ei) {
                if (!edge_alive[ei]) continue;
                const EdgeRecord& ce = cloned_edges[ei];
                if (const auto sit = cloned_idx.find(ce.source); sit != cloned_idx.end()) {
                    has_out[sit->second] = 1u;
                }
                if (const auto tit = cloned_idx.find(ce.target); tit != cloned_idx.end()) {
                    has_in[tit->second] = 1u;
                }
            }
            for (size_t i = 0; i < cloned_nodes.size(); ++i) {
                if (!node_alive[i] || !is_breakpoint_node(cloned_nodes[i])) continue;
                if (!has_in[i] || !has_out[i]) {
                    node_alive[i] = 0u;
                    changed_prune = true;
                    const std::string_view dead_id = cloned_nodes[i].id;
                    for (size_t ei = 0; ei < cloned_edges.size(); ++ei) {
                        if (edge_alive[ei] && (cloned_edges[ei].source == dead_id || cloned_edges[ei].target == dead_id)) {
                            edge_alive[ei] = 0u;
                        }
                    }
                }
            }
        }
        std::vector<NodeRecord> kept_nodes;
        kept_nodes.reserve(cloned_nodes.size());
        for (size_t i = 0; i < cloned_nodes.size(); ++i) {
            if (node_alive[i]) kept_nodes.push_back(std::move(cloned_nodes[i]));
        }
        std::vector<EdgeRecord> kept_edges;
        kept_edges.reserve(cloned_edges.size());
        for (size_t ei = 0; ei < cloned_edges.size(); ++ei) {
            if (edge_alive[ei]) kept_edges.push_back(std::move(cloned_edges[ei]));
        }
        cloned_nodes = std::move(kept_nodes);
        cloned_edges = std::move(kept_edges);
        if (cloned_nodes.empty()) {
            res.ok = true;
            res.changed = false;
            return res;
        }
    }

    // Build ONE coherent reversible transaction: deselect old -> insert cloned nodes -> insert cloned edges.
    size_t prev_selected_count = 0;
    if (select_created) {
        for (const auto& existing : existing_nodes) {
            if (existing.selected) ++prev_selected_count;
        }
    }
    res.transaction.steps.reserve(prev_selected_count + cloned_nodes.size() + cloned_edges.size());
    res.created_node_ids.reserve(cloned_nodes.size());
    res.created_edge_ids.reserve(cloned_edges.size());

    if (select_created) {
        for (const auto& existing : existing_nodes) {
            if (existing.selected) {
                AuthoringStep desel;
                desel.kind = AuthoringStep::Kind::SetNodeSelected;
                desel.node_id = existing.id;
                desel.old_selected = true;
                desel.new_selected = false;
                res.transaction.steps.push_back(std::move(desel));
            }
        }
    }

    const size_t base_node_idx = existing_nodes.size();
    for (size_t i = 0; i < cloned_nodes.size(); ++i) {
        res.created_node_ids.push_back(cloned_nodes[i].id);
        AuthoringStep ins;
        ins.kind = AuthoringStep::Kind::InsertNode;
        ins.index = base_node_idx + i;
        ins.node = std::move(cloned_nodes[i]);
        res.transaction.steps.push_back(std::move(ins));
    }

    const size_t base_edge_idx = existing_edges.size();
    for (size_t i = 0; i < cloned_edges.size(); ++i) {
        res.created_edge_ids.push_back(cloned_edges[i].id);
        AuthoringStep ins;
        ins.kind = AuthoringStep::Kind::InsertEdge;
        ins.index = base_edge_idx + i;
        ins.edge = std::move(cloned_edges[i]);
        res.transaction.steps.push_back(std::move(ins));
    }

    if (!res.created_node_ids.empty()) {
        res.created_node_id = res.created_node_ids.front();
    }
    if (!res.created_edge_ids.empty()) {
        res.created_edge_id = res.created_edge_ids.front();
    }
    res.ok = true;
    res.changed = true;
    return res;
}

struct OrphanBreakpointCascade {
    bool ok = true;
    std::string error;
    std::vector<size_t> removed_edge_indices; // sorted ascending
    std::vector<size_t> removed_node_indices; // sorted ascending
};

// Expands an initial set of removed edges/nodes to also remove any breakPoint node that
// lost an incident edge and thereby became orphaned (missing either an incoming or outgoing edge),
// cascading across chained breakpoints within the same broken wire while never touching unrelated edges.
OrphanBreakpointCascade expand_orphan_breakpoint_cascade(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const std::vector<size_t>& initial_removed_edges,
    const std::vector<size_t>& initial_removed_nodes
) {
    OrphanBreakpointCascade out;
    out.removed_edge_indices = initial_removed_edges;
    out.removed_node_indices = initial_removed_nodes;
    std::sort(out.removed_edge_indices.begin(), out.removed_edge_indices.end());
    out.removed_edge_indices.erase(
        std::unique(out.removed_edge_indices.begin(), out.removed_edge_indices.end()),
        out.removed_edge_indices.end()
    );
    std::sort(out.removed_node_indices.begin(), out.removed_node_indices.end());
    out.removed_node_indices.erase(
        std::unique(out.removed_node_indices.begin(), out.removed_node_indices.end()),
        out.removed_node_indices.end()
    );

    if (out.removed_edge_indices.empty()) {
        return out;
    }

    bool any_breakpoint = false;
    for (const NodeRecord& n : nodes) {
        if (is_breakpoint_node(n)) {
            any_breakpoint = true;
            break;
        }
    }
    if (!any_breakpoint) {
        return out;
    }

    std::unordered_map<std::string_view, size_t> id_to_idx;
    id_to_idx.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        id_to_idx[nodes[i].id] = i;
    }

    std::vector<uint8_t> node_removed(nodes.size(), 0u);
    for (size_t ni : out.removed_node_indices) {
        if (ni < nodes.size()) node_removed[ni] = 1u;
    }
    std::vector<uint8_t> edge_removed(edges.size(), 0u);
    for (size_t ei : out.removed_edge_indices) {
        if (ei < edges.size()) edge_removed[ei] = 1u;
    }

    std::vector<size_t> edge_src(edges.size(), nodes.size());
    std::vector<size_t> edge_dst(edges.size(), nodes.size());
    std::vector<std::vector<size_t>> in_edges_of(nodes.size());
    std::vector<std::vector<size_t>> out_edges_of(nodes.size());
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        if (const auto sit = id_to_idx.find(edges[ei].source); sit != id_to_idx.end()) {
            edge_src[ei] = sit->second;
            out_edges_of[sit->second].push_back(ei);
        }
        if (const auto tit = id_to_idx.find(edges[ei].target); tit != id_to_idx.end()) {
            edge_dst[ei] = tit->second;
            in_edges_of[tit->second].push_back(ei);
        }
    }

    std::vector<size_t> queue;
    std::vector<uint8_t> queued(nodes.size(), 0u);
    auto enqueue_if_bp = [&](size_t ni) {
        if (ni < nodes.size() && !node_removed[ni] && !queued[ni] && is_breakpoint_node(nodes[ni])) {
            queued[ni] = 1u;
            queue.push_back(ni);
        }
    };

    for (size_t ei : out.removed_edge_indices) {
        if (ei < edges.size()) {
            enqueue_if_bp(edge_src[ei]);
            enqueue_if_bp(edge_dst[ei]);
        }
    }

    for (size_t head = 0; head < queue.size(); ++head) {
        const size_t bp_idx = queue[head];
        queued[bp_idx] = 0u;
        if (node_removed[bp_idx]) continue;

        bool has_in = false;
        for (size_t ei : in_edges_of[bp_idx]) {
            if (!edge_removed[ei]) {
                has_in = true;
                break;
            }
        }
        bool has_out = false;
        for (size_t ei : out_edges_of[bp_idx]) {
            if (!edge_removed[ei]) {
                has_out = true;
                break;
            }
        }
        if (has_in && has_out) {
            continue;
        }

        if (nodes[bp_idx].is_locked) {
            out.ok = false;
            out.error = "Breakpoint '" + nodes[bp_idx].id + "' is locked and cannot be removed.";
            return out;
        }

        node_removed[bp_idx] = 1u;

        auto cascade_edges = [&](const std::vector<size_t>& incident) -> bool {
            for (size_t ei : incident) {
                if (edge_removed[ei]) continue;
                const size_t other = (edge_src[ei] == bp_idx) ? edge_dst[ei] : edge_src[ei];
                if (other < nodes.size() && !node_removed[other] && nodes[other].is_locked) {
                    out.ok = false;
                    out.error = "Node '" + nodes[other].id + "' is locked and its connected wire cannot be removed.";
                    return false;
                }
                edge_removed[ei] = 1u;
                enqueue_if_bp(other);
            }
            return true;
        };

        if (!cascade_edges(in_edges_of[bp_idx]) || !cascade_edges(out_edges_of[bp_idx])) {
            return out;
        }
    }

    out.removed_edge_indices.clear();
    for (size_t ei = 0; ei < edges.size(); ++ei) {
        if (edge_removed[ei]) out.removed_edge_indices.push_back(ei);
    }
    out.removed_node_indices.clear();
    for (size_t ni = 0; ni < nodes.size(); ++ni) {
        if (node_removed[ni]) out.removed_node_indices.push_back(ni);
    }
    return out;
}

struct InputValueExtraction {
    size_t node_index;
    size_t input_index;
    const NodeSchema* target_schema;
    const NodeSchema* value_schema;
    const OutputSchema* value_output;
    const JsonValue* value;
};

bool has_wire_to_input(const std::vector<EdgeRecord>& edges, std::string_view node_id, int input_id) {
    return std::ranges::any_of(edges, [&](const EdgeRecord& edge) { return edge_targets_port(edge, node_id, input_id); });
}

std::optional<InputValueExtraction> find_input_value_extraction(
    const std::vector<NodeRecord>& nodes, const SchemaCatalog& catalog, std::string_view node_id, int input_id
) {
    const auto index = find_node_idx(nodes, node_id);
    if (!index || is_breakpoint_node(nodes[*index])) return std::nullopt;
    const auto& node = nodes[*index];
    const auto* schema = catalog.find(node.schema_id);
    const auto input_index = schema ? schema->find_input_index(input_id) : std::nullopt;
    if (!input_index) return std::nullopt;
    const auto& input = schema->inputs[*input_index];
    if (!input.has_handle) return std::nullopt;
    const auto* value = resolve_effective_input_value(*schema, node.input_data, input_id);

    std::string_view value_schema_id;
    std::string_view value_kind;
    if (input.kind == "number" || input.kind == "slider") {
        if (!value || !value->is_number() || !std::isfinite(value->as_number())) return std::nullopt;
        value_schema_id = "chainner:utility:number";
        value_kind = "number";
    } else if (input.kind == "text" && !input.multiline) {
        const bool allows_empty_text = input.allow_empty_string && input.min_length.value_or(0u) == 0u;
        if (!value && allows_empty_text) {
            // Stock materializes an empty value in this textbox even without a declared default.
            static const JsonValue empty_text("");
            value = &empty_text;
        }
        if (!value || !value->is_string() || (value->as_string().empty() && !allows_empty_text)) return std::nullopt;
        value_schema_id = "chainner:utility:text";
        value_kind = "text";
    } else if (input.kind == "directory") {
        if (!value || !value->is_string() || value->as_string().empty()) return std::nullopt;
        value_schema_id = "chainner:utility:directory";
        value_kind = "directory";
    } else {
        return std::nullopt;
    }
    const auto* value_schema = catalog.find(value_schema_id);
    const auto* value_input = value_schema ? value_schema->find_input(0) : nullptr;
    const auto* value_output = value_schema ? value_schema->find_output(0) : nullptr;
    if (!value_input || value_input->kind != value_kind || !value_output || !value_output->has_handle) return std::nullopt;
    return InputValueExtraction{*index, *input_index, schema, value_schema, value_output, value};
}

AuthoringApplyResult plan_single_edit(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const AuthoringEdit& edit,
    const SchemaCatalog& catalog,
    ConnectionTypeBasis basis,
    const GraphStore* current_store
) {
    AuthoringApplyResult res;
    res.transaction.coalesce_id = edit.coalesce_id;

    switch (edit.kind) {
        case AuthoringEdit::Kind::AddNode: {
            const NodeSchema* schema = catalog.find(edit.schema_id);
            if (!schema) {
                res.error = "Unknown node schema: " + edit.schema_id;
                return res;
            }
            if (!std::isfinite(edit.x) || !std::isfinite(edit.y)) {
                res.error = "Node position must be finite.";
                return res;
            }
            std::string new_id = edit.node_id;
            if (!new_id.empty()) {
                if (!is_valid_graph_id(new_id)) {
                    res.error = "Invalid node ID: " + new_id;
                    return res;
                }
                if (find_node_idx(nodes, new_id).has_value()) {
                    res.error = "Duplicate node ID: " + new_id;
                    return res;
                }
            } else {
                new_id = allocate_unique_node_id(nodes);
            }

            JsonValue input_data = build_default_input_data(*schema);
            std::unordered_set<int> seen_override_ids;
            for (const auto& [iid, raw_val] : edit.initial_inputs) {
                if (!seen_override_ids.insert(iid).second) {
                    res.error = "Duplicate initial input override for input ID " + std::to_string(iid) + ".";
                    return res;
                }
                const InputSchema* inp = schema->find_input(iid);
                if (!inp) {
                    res.error = "Node '" + schema->name + "' has no input with ID " + std::to_string(iid) + ".";
                    return res;
                }
                const std::optional<JsonValue> opt_val = raw_val.is_null()
                    ? std::nullopt
                    : std::optional<JsonValue>(raw_val);
                const InputValueValidation check = validate_and_canonicalize_input_value(*inp, opt_val);
                if (!check.ok) {
                    res.error = check.error;
                    return res;
                }
                const std::string key = std::to_string(iid);
                if (check.clear_value) {
                    input_data.erase(key);
                } else {
                    input_data.set(key, check.canonical_value);
                }
            }

            if (edit.select_new_node) {
                for (const auto& existing : nodes) {
                    if (existing.selected) {
                        AuthoringStep desel;
                        desel.kind = AuthoringStep::Kind::SetNodeSelected;
                        desel.node_id = existing.id;
                        desel.old_selected = true;
                        desel.new_selected = false;
                        res.transaction.steps.push_back(std::move(desel));
                    }
                }
            }

            AuthoringStep ins;
            ins.kind = AuthoringStep::Kind::InsertNode;
            ins.index = nodes.size();
            ins.node = build_new_node_record(
                *schema, new_id, edit.x, edit.y, edit.select_new_node, edit.initial_locked,
                std::move(input_data), edit.node_type
            );
            res.transaction.steps.push_back(std::move(ins));

            res.ok = true;
            res.changed = true;
            res.created_node_ids.push_back(new_id);
            res.created_node_id = std::move(new_id);
            return res;
        }
        case AuthoringEdit::Kind::AddImageViewer: {
            const auto source_index = current_store ? current_store->find_node_index(edit.source_node_id)
                                                    : find_node_idx(nodes, edit.source_node_id);
            if (edit.source_direction != PortDirection::Output || !source_index || !std::isfinite(edit.x) || !std::isfinite(edit.y)) {
                res.error = "The image output or viewer position is unavailable.";
                return res;
            }
            const auto& source = nodes[*source_index];
            const auto* schema = catalog.find(source.schema_id);
            const auto* output = schema ? schema->find_output(edit.source_output_id) : nullptr;
            if (!output || source.is_collapsed || is_breakpoint_node(source) || !image_viewer_available(catalog)) {
                res.error = "The image output or View Image node is unavailable.";
                return res;
            }

            const auto& viewer = *catalog.find(kImageViewerSchemaId);
            const auto& input = *viewer.find_input(0);
            auto types = current_store ? ConnectionTypes(*current_store, catalog) : ConnectionTypes(nodes, edges, catalog);
            const auto type = types.output(*source_index, output->id);
            if (!can_view_image_output(types, *schema, *output, type)
                || !types.assignable(type, types.default_input(viewer, input), input)
                || !accepts_sequence_length(type, viewer, input.id)) {
                res.error = "View Image does not accept this output with its current settings.";
                return res;
            }

            // The eye can read a locked output by adding a fresh viewer and its first wire.
            const std::string viewer_id = allocate_unique_node_id(nodes);
            const std::string edge_id = allocate_unique_edge_id(edges);
            AuthoringStep node;
            node.kind = AuthoringStep::Kind::InsertNode;
            node.index = nodes.size();
            node.node = build_new_node_record(viewer, viewer_id, edit.x, edit.y, false, false, build_default_input_data(viewer));
            res.transaction.steps.push_back(std::move(node));
            AuthoringStep edge;
            edge.kind = AuthoringStep::Kind::InsertEdge;
            edge.index = edges.size();
            edge.edge = build_new_edge_record(edge_id, source.id, output->id, viewer_id, input.id);
            res.transaction.steps.push_back(std::move(edge));
            res.ok = true;
            res.changed = true;
            res.created_node_id = viewer_id;
            res.created_node_ids.push_back(viewer_id);
            res.created_edge_id = edge_id;
            res.created_edge_ids.push_back(edge_id);
            return res;
        }
        case AuthoringEdit::Kind::ExtractInputValue: {
            if (has_wire_to_input(edges, edit.target_node_id, edit.input_id)) {
                res.ok = true;
                return res;
            }
            const auto extraction = find_input_value_extraction(nodes, catalog, edit.target_node_id, edit.input_id);
            if (!extraction) {
                res.error = "This input has no value that can be extracted into a node.";
                return res;
            }
            const auto& target = nodes[extraction->node_index];
            const auto& input = extraction->target_schema->inputs[extraction->input_index];
            auto types = current_store ? ConnectionTypes(*current_store, catalog) : ConnectionTypes(nodes, edges, catalog);
            const auto source = types.default_output(*extraction->value_schema, *extraction->value_output);
            if (!types.assignable(source, types.expected_input(extraction->node_index, input), input)
                || is_iterated_input(*extraction->target_schema, input.id)) {
                res.error = "This input does not accept the extracted value node.";
                return res;
            }

            // Stock starts from the input node's local display position and creates a root node.
            const int grid = current_store ? current_store->display_grid() : 0;
            const double x = snap_coordinate_to_grid(target.x, grid);
            const double y = snap_coordinate_to_grid(target.y, grid);
            const auto add = AuthoringEdit::make_add_node(extraction->value_schema->schema_id, x - 300.0,
                y - 30.0 + static_cast<double>(extraction->input_index) * 50.0, {}, true, {{0, *extraction->value}});
            auto planned = plan_single_edit(nodes, edges, add, catalog, basis, current_store);
            if (!planned.ok) return planned;

            // Extract can give a locked input its first wire from the fresh value node.
            const std::string edge_id = allocate_unique_edge_id(edges);
            AuthoringStep edge;
            edge.kind = AuthoringStep::Kind::InsertEdge;
            edge.index = edges.size();
            edge.edge = build_new_edge_record(edge_id, planned.created_node_id, extraction->value_output->id, target.id, input.id);
            planned.transaction.steps.push_back(std::move(edge));
            planned.created_edge_id = edge_id;
            planned.created_edge_ids.push_back(edge_id);
            return planned;
        }
        case AuthoringEdit::Kind::SetNodeInput:
        case AuthoringEdit::Kind::ClearStoredPath: {
            const bool clear_stored_path = edit.kind == AuthoringEdit::Kind::ClearStoredPath;
            const auto nidx = find_node_idx(nodes, edit.target_node_id);
            if (!nidx.has_value()) {
                res.error = "Node not found: " + edit.target_node_id;
                return res;
            }
            const NodeRecord& node = nodes[*nidx];
            if (is_breakpoint_node(node)) {
                res.error = "Breakpoint nodes do not have editable inputs.";
                return res;
            }
            if (node.is_locked && !clear_stored_path) {
                res.error = "Node '" + node.id + "' is locked and its inputs cannot be edited.";
                return res;
            }
            const NodeSchema* schema = catalog.find(node.schema_id);
            if (!schema) {
                res.error = "Unknown node schema: " + node.schema_id;
                return res;
            }
            const InputSchema* inp = schema->find_input(edit.input_id);
            if (!inp) {
                res.error = "Node '" + schema->name + "' has no input with ID " + std::to_string(edit.input_id) + ".";
                return res;
            }

            if (clear_stored_path) {
                if (inp->kind != "file" && inp->kind != "directory") {
                    res.error = "This input does not store a file or directory path.";
                    return res;
                }
                const auto* stored = node.input_data.find(std::to_string(edit.input_id));
                if (!stored || !stored->is_string() || stored->as_string().empty()) {
                    res.ok = true;
                    return res;
                }
            }
            const std::optional<JsonValue> unset;
            const InputValueValidation check =
                validate_and_canonicalize_input_value(*inp, clear_stored_path ? unset : edit.value);
            if (!check.ok) {
                res.error = check.error;
                return res;
            }

            const bool has_new = !check.clear_value;
            if (input_slot_already_matches(node, edit.input_id, has_new, check.canonical_value)) {
                res.ok = true;
                res.changed = false;
                return res;
            }

            res.transaction.steps.push_back(
                make_set_input_step_from_record(node, edit.input_id, has_new, check.canonical_value)
            );
            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::ResetNodeInput: {
            const auto nidx = find_node_idx(nodes, edit.target_node_id);
            if (!nidx.has_value()) {
                res.error = "Node not found: " + edit.target_node_id;
                return res;
            }
            const NodeRecord& node = nodes[*nidx];
            if (is_breakpoint_node(node)) {
                res.error = "Breakpoint nodes do not have resettable inputs.";
                return res;
            }
            if (node.is_locked) {
                res.error = "Node '" + node.id + "' is locked and its inputs cannot be reset.";
                return res;
            }
            const NodeSchema* schema = catalog.find(node.schema_id);
            if (!schema) {
                res.error = "Unknown node schema: " + node.schema_id;
                return res;
            }
            const InputSchema* inp = schema->find_input(edit.input_id);
            if (!inp) {
                res.error = "Node '" + schema->name + "' has no input with ID " + std::to_string(edit.input_id) + ".";
                return res;
            }
            if (!is_value_editable_kind(classify_input_kind(inp->kind))) {
                res.error = "Input '" + inp->label + "' has no editable value to reset.";
                return res;
            }

            const bool has_new = inp->has_default && !inp->default_value.is_null();
            const JsonValue target_val = has_new ? inp->default_value : JsonValue(nullptr);
            if (input_slot_already_matches(node, edit.input_id, has_new, target_val)) {
                res.ok = true;
                res.changed = false;
                return res;
            }

            res.transaction.steps.push_back(
                make_set_input_step_from_record(node, edit.input_id, has_new, target_val)
            );
            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::ConnectPorts: {
            const PortRef from{edit.source_node_id, edit.source_output_id, edit.source_direction};
            const PortRef to{edit.target_node_id, edit.input_id, edit.target_direction};
            const ConnectionCheckResult check = current_store
                ? can_connect(*current_store, catalog, from, to, edit.edge_id)
                : check_vector_connection(nodes, edges, catalog, from, to, edit.edge_id, basis);
            if (!check.valid) {
                res.error = check.reason;
                return res;
            }
            const bool repeat = check.already_connected && current_store
                && edit.replace_identical_connection && edit.edge_id.empty();
            if (check.already_connected && !repeat) {
                res.ok = true;
                res.changed = false;
                res.created_edge_id = check.existing_edge_id;
                return res;
            }

            // Collect any existing incoming edges on target port and cascade orphaned breakpoints.
            std::vector<size_t> replace_indices;
            for (size_t i = 0; i < edges.size(); ++i) {
                if (edge_targets_port(edges[i], edit.target_node_id, edit.input_id)) {
                    replace_indices.push_back(i);
                }
            }
            OrphanBreakpointCascade cascade;
            if (repeat) {
                cascade.removed_edge_indices = std::move(replace_indices);
            } else {
                cascade = expand_orphan_breakpoint_cascade(nodes, edges, replace_indices, {});
            }
            if (!cascade.ok) {
                res.error = cascade.error;
                return res;
            }
            for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                const size_t eidx = cascade.removed_edge_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveEdge;
                rem.index = eidx;
                rem.edge = edges[eidx];
                rem.restore_exact = true;
                res.replaced_edge_ids.push_back(edges[eidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.replaced_edge_ids.begin(), res.replaced_edge_ids.end());

            for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                const size_t nidx = cascade.removed_node_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveNode;
                rem.index = nidx;
                rem.node = nodes[nidx];
                rem.restore_exact = true;
                res.removed_node_ids.push_back(nodes[nidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());

            const std::string new_edge_id = !edit.edge_id.empty()
                ? edit.edge_id
                : allocate_unique_edge_id(edges);

            AuthoringStep ins;
            ins.kind = AuthoringStep::Kind::InsertEdge;
            ins.index = edges.size() - cascade.removed_edge_indices.size();
            ins.edge = build_new_edge_record(
                new_edge_id,
                edit.source_node_id,
                edit.source_output_id,
                edit.target_node_id,
                edit.input_id
            );
            if (repeat) {
                const auto& old_edge = res.transaction.steps.front().edge;
                res.only_edge_identity_changed = old_edge.source_handle == ins.edge.source_handle
                    && old_edge.target_handle == ins.edge.target_handle;
            }
            res.transaction.steps.push_back(std::move(ins));

            res.ok = true;
            res.changed = true;
            res.created_edge_id = new_edge_id;
            res.created_edge_ids.push_back(new_edge_id);
            return res;
        }
        case AuthoringEdit::Kind::DisconnectEdge: {
            if (edit.edge_id.empty()) {
                res.error = "Edge ID is required to disconnect an edge.";
                return res;
            }
            const auto eidx = find_edge_idx(edges, edit.edge_id);
            if (!eidx.has_value()) {
                res.error = "Edge not found: " + edit.edge_id;
                return res;
            }
            // The requested wire is editable independently of its endpoint nodes.
            // Any orphaned breakpoint and its remaining wires still need validation.
            const OrphanBreakpointCascade cascade = expand_orphan_breakpoint_cascade(
                nodes, edges, {*eidx}, {}
            );
            if (!cascade.ok) {
                res.error = cascade.error;
                return res;
            }

            for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                const size_t idx = cascade.removed_edge_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveEdge;
                rem.index = idx;
                rem.edge = edges[idx];
                rem.restore_exact = true;
                res.removed_edge_ids.push_back(edges[idx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());

            for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                const size_t nidx = cascade.removed_node_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveNode;
                rem.index = nidx;
                rem.node = nodes[nidx];
                rem.restore_exact = true;
                res.removed_node_ids.push_back(nodes[nidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());

            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::DisconnectInput: {
            const auto tidx = find_node_idx(nodes, edit.target_node_id);
            if (!tidx.has_value()) {
                res.error = "Node not found: " + edit.target_node_id;
                return res;
            }
            const NodeRecord& target_node = nodes[*tidx];
            if (target_node.is_locked) {
                res.error = "Node '" + target_node.id + "' is locked and cannot be disconnected.";
                return res;
            }
            const NodeSchema* schema = catalog.find(target_node.schema_id);
            if (!schema) {
                res.error = "Unknown node schema: " + target_node.schema_id;
                return res;
            }
            const InputSchema* inp = schema->find_input(edit.input_id);
            if (!inp) {
                res.error = "Node '" + schema->name + "' has no input with ID " + std::to_string(edit.input_id) + ".";
                return res;
            }

            std::vector<size_t> edge_indices;
            for (size_t i = 0; i < edges.size(); ++i) {
                if (edge_targets_port(edges[i], edit.target_node_id, edit.input_id)) {
                    if (const auto sidx = find_node_idx(nodes, edges[i].source);
                        sidx.has_value() && nodes[*sidx].is_locked) {
                        res.error = "Source node '" + edges[i].source + "' is locked and cannot be disconnected.";
                        return res;
                    }
                    edge_indices.push_back(i);
                }
            }
            if (edge_indices.empty()) {
                res.ok = true;
                res.changed = false;
                return res;
            }

            const OrphanBreakpointCascade cascade = expand_orphan_breakpoint_cascade(
                nodes, edges, edge_indices, {}
            );
            if (!cascade.ok) {
                res.error = cascade.error;
                return res;
            }

            for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                const size_t eidx = cascade.removed_edge_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveEdge;
                rem.index = eidx;
                rem.edge = edges[eidx];
                rem.restore_exact = true;
                res.removed_edge_ids.push_back(edges[eidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());

            for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                const size_t nidx = cascade.removed_node_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveNode;
                rem.index = nidx;
                rem.node = nodes[nidx];
                rem.restore_exact = true;
                res.removed_node_ids.push_back(nodes[nidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());

            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::DeleteNodes: {
            if (edit.node_ids.empty() && edit.edge_ids.empty()) {
                res.ok = true;
                res.changed = false;
                return res;
            }

            std::unordered_map<std::string_view, size_t> node_idx_map;
            const bool use_map = (edit.node_ids.size() > 8u && nodes.size() > 8u);
            if (use_map) {
                node_idx_map.reserve(nodes.size());
                for (size_t i = 0; i < nodes.size(); ++i) {
                    node_idx_map[nodes[i].id] = i;
                }
            }

            std::unordered_set<std::string_view> to_remove;
            to_remove.reserve(edit.node_ids.size());
            std::vector<size_t> node_indices;
            node_indices.reserve(edit.node_ids.size());

            for (const std::string& nid : edit.node_ids) {
                if (nid.empty()) {
                    res.error = "Empty node ID in DeleteNodes.";
                    return res;
                }
                std::optional<size_t> nidx;
                if (use_map) {
                    const auto it = node_idx_map.find(nid);
                    if (it != node_idx_map.end()) nidx = it->second;
                } else {
                    nidx = find_node_idx(nodes, nid);
                }
                if (!nidx.has_value()) {
                    res.error = "Node not found: " + nid;
                    return res;
                }
                // A lock keeps a node from moving and from new connections, not from deletion (the old app's
                // toggleNodeLock, removeNodesById and Delete key).
                if (to_remove.insert(nodes[*nidx].id).second) {
                    node_indices.push_back(*nidx);
                }
            }

            std::sort(node_indices.begin(), node_indices.end());

            std::unordered_set<std::string_view> selected_edges(edit.edge_ids.begin(), edit.edge_ids.end());
            std::vector<size_t> removed_edge_indices;
            for (size_t i = 0; i < edges.size(); ++i) {
                const auto& edge = edges[i];
                const bool selected_edge = selected_edges.erase(edge.id) != 0u;
                const bool deleting_endpoint = to_remove.contains(edge.source) || to_remove.contains(edge.target);
                if (!deleting_endpoint && !selected_edge) continue;
                // A selected wire goes, a locked node's too, as an edge-only selection deletes it.
                removed_edge_indices.push_back(i);
            }
            if (!selected_edges.empty()) {
                res.error = "A selected edge no longer exists.";
                return res;
            }

            const OrphanBreakpointCascade cascade = expand_orphan_breakpoint_cascade(
                nodes, edges, removed_edge_indices, node_indices
            );
            if (!cascade.ok) {
                res.error = cascade.error;
                return res;
            }

            // Remove edges first (descending indices), then nodes (descending indices).
            // Inverse restores exact nodes (ascending indices) before re-inserting exact edges (ascending indices).
            res.transaction.steps.reserve(cascade.removed_edge_indices.size() + cascade.removed_node_indices.size());
            for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                const size_t eidx = cascade.removed_edge_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveEdge;
                rem.index = eidx;
                rem.edge = edges[eidx];
                rem.restore_exact = true;
                res.removed_edge_ids.push_back(edges[eidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());

            for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                const size_t nidx = cascade.removed_node_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveNode;
                rem.index = nidx;
                rem.node = nodes[nidx];
                rem.restore_exact = true;
                res.removed_node_ids.push_back(nodes[nidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());

            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::SetNodeLocked: {
            const auto nidx = find_node_idx(nodes, edit.target_node_id);
            if (!nidx.has_value()) {
                res.error = "Node not found: " + edit.target_node_id;
                return res;
            }
            const NodeRecord& node = nodes[*nidx];
            if (is_breakpoint_node(node) && edit.locked) {
                res.error = "Breakpoint nodes cannot be locked.";
                return res;
            }
            if (node.is_locked == edit.locked) {
                res.ok = true;
                res.changed = false;
                return res;
            }
            res.transaction.steps.push_back(make_set_locked_step_from_record(node, edit.locked));
            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::SetNodeProperty: {
            const auto idx = find_node_idx(nodes, edit.target_node_id);
            if (!idx || !edit.value || edit.property == NodeAuthoringProperty::Inputs
                || !valid_node_property(edit.property, *edit.value)) {
                res.error = "The node or its property is unavailable.";
                return res;
            }
            const NodeRecord& node = nodes[*idx];
            if (is_breakpoint_node(node)) {
                res.error = "Breakpoint nodes do not support node properties.";
                return res;
            }
            if (is_height_property(edit.property)) {
                const auto& existing = edit.property == NodeAuthoringProperty::InputHeight
                    ? node.input_height : node.output_height;
                if (!valid_height_changes(existing, *edit.value)) {
                    res.error = "A field height must be a positive number.";
                    return res;
                }
            }
            if (is_note_schema(node.schema_id)
                && ((edit.property == NodeAuthoringProperty::Collapsed && edit.value->as_bool())
                    || (edit.property == NodeAuthoringProperty::Disabled && edit.value->as_bool())
                    || (edit.property == NodeAuthoringProperty::Passthrough && edit.value->as_bool()))) {
                res.error = "Note nodes cannot be collapsed, disabled, or skipped.";
                return res;
            }
            if (node.is_locked && (edit.property == NodeAuthoringProperty::NodeWidth
                    || edit.property == NodeAuthoringProperty::InputHeight)) {
                const auto* schema = catalog.find(node.schema_id);
                const bool has_resizable_output = schema && std::ranges::any_of(schema->outputs,
                    [](const OutputSchema& output) { return output.kind == "large-image"; });
                if (edit.property == NodeAuthoringProperty::InputHeight || !has_resizable_output) {
                    res.error = "Node '" + node.id + "' is locked and cannot be resized.";
                    return res;
                }
            }
            if (is_note_schema(node.schema_id)
                && ((edit.property == NodeAuthoringProperty::Collapsed && edit.value->as_bool())
                    || (edit.property == NodeAuthoringProperty::Disabled && edit.value->as_bool())
                    || (edit.property == NodeAuthoringProperty::Passthrough && edit.value->as_bool()))) {
                res.error = "Note nodes cannot be collapsed, disabled, or skipped.";
                return res;
            }
            if (edit.property == NodeAuthoringProperty::Passthrough && edit.value->as_bool()) {
                const auto* schema = catalog.find(node.schema_id);
                const auto* semantics = schema ? catalog.run_semantics().find_matching(*schema) : nullptr;
                if (!semantics || !semantics->can_passthrough) {
                    res.error = "This node cannot be skipped.";
                    return res;
                }
            }
            res.ok = true;
            if (node_property_value(node, edit.property) == *edit.value) return res;
            res.transaction.coalesce_id = edit.coalesce_id;
            res.transaction.steps.push_back(make_node_property_step(node, edit.property, *edit.value));
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::ResetNode: {
            const auto idx = find_node_idx(nodes, edit.target_node_id);
            if (!idx) {
                res.error = "Node not found: " + edit.target_node_id;
                return res;
            }
            const auto& node = nodes[*idx];
            if (is_breakpoint_node(node)) {
                res.error = "Breakpoint nodes cannot be reset.";
                return res;
            }
            if (edit.reset_inputs) {
                const auto* schema = catalog.find(node.schema_id);
                if (!schema) {
                    res.error = "Could not find the node's default inputs.";
                    return res;
                }
                const auto defaults = build_default_input_data(*schema);
                if (node.input_data != defaults) {
                    res.transaction.steps.push_back(make_node_property_step(node, NodeAuthoringProperty::Inputs, defaults));
                }
            }
            if (edit.reset_connections) {
                std::vector<size_t> incident_edges;
                for (size_t i = 0; i < edges.size(); ++i) {
                    if (edges[i].source == node.id || edges[i].target == node.id) {
                        incident_edges.push_back(i);
                    }
                }
                const OrphanBreakpointCascade cascade = expand_orphan_breakpoint_cascade(
                    nodes, edges, incident_edges, {}
                );
                if (!cascade.ok) {
                    res.error = cascade.error;
                    return res;
                }
                for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                    const size_t eidx = cascade.removed_edge_indices[rev - 1];
                    AuthoringStep remove;
                    remove.kind = AuthoringStep::Kind::RemoveEdge;
                    remove.index = eidx;
                    remove.edge = edges[eidx];
                    remove.restore_exact = true;
                    res.transaction.steps.push_back(std::move(remove));
                    res.removed_edge_ids.push_back(edges[eidx].id);
                }
                std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());
                for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                    const size_t nidx = cascade.removed_node_indices[rev - 1];
                    AuthoringStep remove;
                    remove.kind = AuthoringStep::Kind::RemoveNode;
                    remove.index = nidx;
                    remove.node = nodes[nidx];
                    remove.restore_exact = true;
                    res.transaction.steps.push_back(std::move(remove));
                    res.removed_node_ids.push_back(nodes[nidx].id);
                }
                std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());
            }
            res.ok = true;
            res.changed = !res.transaction.steps.empty();
            return res;
        }
        case AuthoringEdit::Kind::AddEdgeBreakpoint: {
            if (edit.edge_id.empty()) {
                res.error = "Edge ID is required to add a breakpoint.";
                return res;
            }
            if (!std::isfinite(edit.x) || !std::isfinite(edit.y)) {
                res.error = "Breakpoint position must be finite.";
                return res;
            }
            const auto eidx = find_edge_idx(edges, edit.edge_id);
            if (!eidx.has_value()) {
                res.error = "Edge not found: " + edit.edge_id;
                return res;
            }
            const EdgeRecord& old_edge = edges[*eidx];
            const auto sidx = find_node_idx(nodes, old_edge.source);
            const auto tidx = find_node_idx(nodes, old_edge.target);
            if (!sidx.has_value() || !tidx.has_value()) {
                res.error = "Cannot add a breakpoint to an edge with missing endpoints.";
                return res;
            }
            if (old_edge.source_output_id < 0 || old_edge.target_input_id < 0) {
                res.error = "Cannot add a breakpoint to an edge with invalid handle IDs.";
                return res;
            }
            if (nodes[*sidx].is_locked || nodes[*tidx].is_locked) {
                res.error = validate_direct_breakpoint_link(nodes, edges, catalog, current_store,
                    *sidx, *tidx, old_edge, old_edge);
                if (!res.error.empty()) return res;
            }

            std::string bp_id = edit.node_id;
            if (!bp_id.empty()) {
                if (!is_valid_graph_id(bp_id)) {
                    res.error = "Invalid breakpoint node ID: " + bp_id;
                    return res;
                }
                if (find_node_idx(nodes, bp_id).has_value()) {
                    res.error = "Duplicate node ID: " + bp_id;
                    return res;
                }
            } else {
                bp_id = allocate_unique_node_id(nodes);
            }

            std::string left_id = edit.left_edge_id;
            if (!left_id.empty()) {
                if (!is_valid_graph_id(left_id)) {
                    res.error = "Invalid left edge ID: " + left_id;
                    return res;
                }
                if (left_id != old_edge.id && find_edge_idx(edges, left_id).has_value()) {
                    res.error = "Duplicate edge ID: " + left_id;
                    return res;
                }
            } else {
                left_id = allocate_unique_edge_id(edges);
            }

            std::string right_id = edit.right_edge_id;
            if (!right_id.empty()) {
                if (!is_valid_graph_id(right_id)) {
                    res.error = "Invalid right edge ID: " + right_id;
                    return res;
                }
                if (right_id == left_id || (right_id != old_edge.id && find_edge_idx(edges, right_id).has_value())) {
                    res.error = "Duplicate edge ID: " + right_id;
                    return res;
                }
            } else {
                for (int attempt = 0; attempt < 16; ++attempt) {
                    right_id = allocate_unique_edge_id(edges);
                    if (right_id != left_id) break;
                }
            }

            // 1. Remove old edge -> 2. Insert breakPoint node -> 3. Insert left & right edges.
            AuthoringStep rem_old;
            rem_old.kind = AuthoringStep::Kind::RemoveEdge;
            rem_old.index = *eidx;
            rem_old.edge = old_edge;
            rem_old.restore_exact = true;
            res.transaction.steps.push_back(std::move(rem_old));

            AuthoringStep ins_bp;
            ins_bp.kind = AuthoringStep::Kind::InsertNode;
            ins_bp.index = nodes.size();
            ins_bp.node = build_new_breakpoint_record(bp_id, edit.x, edit.y);
            res.transaction.steps.push_back(std::move(ins_bp));

            EdgeRecord left_edge = build_new_edge_record(
                left_id, old_edge.source, old_edge.source_output_id, bp_id, 0
            );
            EdgeRecord right_edge = build_new_edge_record(
                right_id, bp_id, 0, old_edge.target, old_edge.target_input_id
            );

            const size_t base_edge_idx = edges.size() - 1u;
            AuthoringStep ins_left;
            ins_left.kind = AuthoringStep::Kind::InsertEdge;
            ins_left.index = base_edge_idx;
            ins_left.edge = std::move(left_edge);
            res.transaction.steps.push_back(std::move(ins_left));

            AuthoringStep ins_right;
            ins_right.kind = AuthoringStep::Kind::InsertEdge;
            ins_right.index = base_edge_idx + 1u;
            ins_right.edge = std::move(right_edge);
            res.transaction.steps.push_back(std::move(ins_right));

            res.ok = true;
            res.changed = true;
            res.created_node_id = bp_id;
            res.created_node_ids.push_back(bp_id);
            res.created_edge_id = left_id;
            res.created_edge_ids.push_back(left_id);
            res.created_edge_ids.push_back(right_id);
            res.removed_edge_ids.push_back(old_edge.id);
            return res;
        }
        case AuthoringEdit::Kind::RemoveEdgeBreakpoint: {
            const auto bp_idx = find_node_idx(nodes, edit.target_node_id);
            if (!bp_idx.has_value()) {
                res.error = "Breakpoint node not found: " + edit.target_node_id;
                return res;
            }
            const NodeRecord& bp = nodes[*bp_idx];
            if (!is_breakpoint_node(bp)) {
                res.error = "Node '" + bp.id + "' is not a breakpoint.";
                return res;
            }
            if (bp.is_locked) {
                res.error = "Breakpoint '" + bp.id + "' is locked and cannot be removed.";
                return res;
            }

            std::vector<size_t> in_indices;
            std::vector<size_t> out_indices;
            for (size_t i = 0; i < edges.size(); ++i) {
                if (edges[i].target == bp.id) in_indices.push_back(i);
                if (edges[i].source == bp.id) out_indices.push_back(i);
            }

            // Join each outgoing wire to the single incoming source.
            if (in_indices.size() == 1u && !out_indices.empty()) {
                const EdgeRecord& left_edge = edges[in_indices[0]];
                const auto src_idx = find_node_idx(nodes, left_edge.source);
                if (!src_idx.has_value()) {
                    res.error = "Upstream node missing for breakpoint join.";
                    return res;
                }
                std::vector<size_t> all_removed_edges;
                all_removed_edges.reserve(1u + out_indices.size());
                all_removed_edges.push_back(in_indices[0]);
                for (size_t oi : out_indices) {
                    const EdgeRecord& right_edge = edges[oi];
                    const auto dst_idx = find_node_idx(nodes, right_edge.target);
                    if (!dst_idx.has_value()) {
                        res.error = "Downstream node missing for breakpoint join.";
                        return res;
                    }
                    if (left_edge.source == right_edge.target) {
                        res.error = "Joining breakpoint would create a self-loop.";
                        return res;
                    }
                    if (nodes[*src_idx].is_locked || nodes[*dst_idx].is_locked) {
                        if (out_indices.size() != 1u) {
                            res.error = "Cannot join a branching breakpoint connected to a locked node.";
                            return res;
                        }
                        res.error = validate_direct_breakpoint_link(nodes, edges, catalog, current_store,
                            *src_idx, *dst_idx, left_edge, right_edge);
                        if (!res.error.empty()) return res;
                    }
                    all_removed_edges.push_back(oi);
                }

                std::sort(all_removed_edges.begin(), all_removed_edges.end());
                all_removed_edges.erase(
                    std::unique(all_removed_edges.begin(), all_removed_edges.end()),
                    all_removed_edges.end()
                );

                // Validate optional caller-supplied joined edge ID.
                if (!edit.edge_id.empty()) {
                    if (!is_valid_graph_id(edit.edge_id)) {
                        res.error = "Invalid edge ID: " + edit.edge_id;
                        return res;
                    }
                    const auto existing = find_edge_idx(edges, edit.edge_id);
                    const bool is_being_removed = existing.has_value()
                        && std::binary_search(all_removed_edges.begin(), all_removed_edges.end(), *existing);
                    if (existing.has_value() && !is_being_removed) {
                        res.error = "Duplicate edge ID: " + edit.edge_id;
                        return res;
                    }
                }

                // 1. Remove incident edges (descending indices) -> 2. Remove breakpoint node -> 3. Insert joined edge(s).
                for (size_t rev = all_removed_edges.size(); rev > 0; --rev) {
                    const size_t idx = all_removed_edges[rev - 1];
                    AuthoringStep rem;
                    rem.kind = AuthoringStep::Kind::RemoveEdge;
                    rem.index = idx;
                    rem.edge = edges[idx];
                    rem.restore_exact = true;
                    res.removed_edge_ids.push_back(edges[idx].id);
                    res.transaction.steps.push_back(std::move(rem));
                }
                std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());

                AuthoringStep rem_bp;
                rem_bp.kind = AuthoringStep::Kind::RemoveNode;
                rem_bp.index = *bp_idx;
                rem_bp.node = bp;
                rem_bp.restore_exact = true;
                res.removed_node_ids.push_back(bp.id);
                res.transaction.steps.push_back(std::move(rem_bp));

                std::unordered_set<std::string> allocated_ids;
                size_t insert_pos = edges.size() - all_removed_edges.size();
                for (size_t k = 0; k < out_indices.size(); ++k) {
                    const EdgeRecord& right_edge = edges[out_indices[k]];
                    std::string new_eid;
                    if (k == 0u && !edit.edge_id.empty()) {
                        new_eid = edit.edge_id;
                    } else {
                        for (int attempt = 0; attempt < 16; ++attempt) {
                            new_eid = allocate_unique_edge_id(edges);
                            if (!allocated_ids.contains(new_eid)) break;
                        }
                    }
                    allocated_ids.insert(new_eid);

                    AuthoringStep ins;
                    ins.kind = AuthoringStep::Kind::InsertEdge;
                    ins.index = insert_pos++;
                    ins.edge = build_new_edge_record(
                        new_eid,
                        left_edge.source,
                        left_edge.source_output_id,
                        right_edge.target,
                        right_edge.target_input_id
                    );
                    res.created_edge_ids.push_back(new_eid);
                    if (res.created_edge_id.empty()) res.created_edge_id = new_eid;
                    res.transaction.steps.push_back(std::move(ins));
                }

                res.ok = true;
                res.changed = true;
                return res;
            }

            // Degenerate/orphaned breakpoint missing either left or right edge: cascade cleanup cleanly.
            std::vector<size_t> incident_edges = in_indices;
            incident_edges.insert(incident_edges.end(), out_indices.begin(), out_indices.end());
            const OrphanBreakpointCascade cascade = expand_orphan_breakpoint_cascade(
                nodes, edges, incident_edges, {*bp_idx}
            );
            if (!cascade.ok) {
                res.error = cascade.error;
                return res;
            }
            for (size_t rev = cascade.removed_edge_indices.size(); rev > 0; --rev) {
                const size_t idx = cascade.removed_edge_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveEdge;
                rem.index = idx;
                rem.edge = edges[idx];
                rem.restore_exact = true;
                res.removed_edge_ids.push_back(edges[idx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_edge_ids.begin(), res.removed_edge_ids.end());
            for (size_t rev = cascade.removed_node_indices.size(); rev > 0; --rev) {
                const size_t nidx = cascade.removed_node_indices[rev - 1];
                AuthoringStep rem;
                rem.kind = AuthoringStep::Kind::RemoveNode;
                rem.index = nidx;
                rem.node = nodes[nidx];
                rem.restore_exact = true;
                res.removed_node_ids.push_back(nodes[nidx].id);
                res.transaction.steps.push_back(std::move(rem));
            }
            std::reverse(res.removed_node_ids.begin(), res.removed_node_ids.end());

            res.ok = true;
            res.changed = true;
            return res;
        }
        case AuthoringEdit::Kind::InsertNodeOnEdge: {
            if (edit.edge_id.empty() || edit.target_node_id.empty()) {
                res.error = "Edge ID and node ID are required to insert a node onto an edge.";
                return res;
            }
            if (edit.input_id < 0 || edit.source_output_id < 0) {
                res.error = "Valid input and output handle IDs are required to insert a node onto an edge.";
                return res;
            }
            if (edit.has_position && (!std::isfinite(edit.x) || !std::isfinite(edit.y))) {
                res.error = "Node position must be finite.";
                return res;
            }

            const auto eidx = find_edge_idx(edges, edit.edge_id);
            if (!eidx.has_value()) {
                res.error = "Edge not found: " + edit.edge_id;
                return res;
            }
            const EdgeRecord& old_edge = edges[*eidx];
            const auto lookup = [&](std::string_view id) {
                return current_store ? current_store->find_node_index(id) : find_node_idx(nodes, id);
            };
            const auto src_idx = lookup(old_edge.source);
            const auto dst_idx = lookup(old_edge.target);
            const auto ins_idx = lookup(edit.target_node_id);
            if (!src_idx.has_value() || !dst_idx.has_value() || !ins_idx.has_value()) {
                res.error = "Node or edge endpoints not found for wire insertion.";
                return res;
            }
            if (*ins_idx == *src_idx || *ins_idx == *dst_idx) {
                res.error = "Cannot insert a node onto an edge it already owns.";
                return res;
            }

            const NodeRecord& src_node = nodes[*src_idx];
            const NodeRecord& dst_node = nodes[*dst_idx];
            const NodeRecord& ins_node = nodes[*ins_idx];
            if (src_node.is_locked || dst_node.is_locked || ins_node.is_locked) {
                res.error = "Cannot insert onto an edge involving a locked node.";
                return res;
            }
            if (is_breakpoint_node(ins_node) || is_note_schema(ins_node.schema_id)) {
                res.error = "Only ordinary nodes can be inserted onto an edge.";
                return res;
            }

            // Stock ReactFlowBox.tsx invariant: only unconnected (orphan) nodes can be inserted onto an edge.
            bool has_edges = false;
            if (current_store) {
                const auto& graph = current_store->topology_index();
                has_edges = graph.in_offset[*ins_idx] != graph.in_offset[*ins_idx + 1u]
                    || graph.out_offset[*ins_idx] != graph.out_offset[*ins_idx + 1u];
            } else {
                has_edges = std::ranges::any_of(edges, [&](const EdgeRecord& edge) {
                    return edge.source == ins_node.id || edge.target == ins_node.id;
                });
            }
            if (has_edges) {
                res.error = "Only an unconnected node can be inserted onto an edge.";
                return res;
            }

            const NodeSchema* ins_schema = catalog.find(ins_node.schema_id);
            if (!ins_schema) {
                res.error = "Unknown node schema: " + ins_node.schema_id;
                return res;
            }
            const InputSchema* ins_in = ins_schema->find_input(edit.input_id);
            const OutputSchema* ins_out = ins_schema->find_output(edit.source_output_id);
            if (!ins_in || !ins_in->has_handle || !ins_out || !ins_out->has_handle) {
                res.error = "Selected insertion handles are unavailable on this node.";
                return res;
            }

            auto types = current_store ? ConnectionTypes(*current_store, catalog) : ConnectionTypes(nodes, edges, catalog);
            if (!resolve_edge_insertion_ports(nodes, catalog, types, *ins_idx, {*src_idx, old_edge.source_output_id},
                    *dst_idx, old_edge.target_input_id, current_store,
                    EdgeInsertionPorts{edit.input_id, edit.source_output_id})) {
                res.error = "The selected handles do not form a compatible edge insertion.";
                return res;
            }

            std::string left_id = edit.left_edge_id;
            if (!left_id.empty()) {
                if (!is_valid_graph_id(left_id)) {
                    res.error = "Invalid left edge ID: " + left_id;
                    return res;
                }
                if (left_id != old_edge.id && find_edge_idx(edges, left_id).has_value()) {
                    res.error = "Duplicate edge ID: " + left_id;
                    return res;
                }
            } else {
                left_id = allocate_unique_edge_id(edges);
            }

            std::string right_id = edit.right_edge_id;
            if (!right_id.empty()) {
                if (!is_valid_graph_id(right_id)) {
                    res.error = "Invalid right edge ID: " + right_id;
                    return res;
                }
                if (right_id == left_id || (right_id != old_edge.id && find_edge_idx(edges, right_id).has_value())) {
                    res.error = "Duplicate edge ID: " + right_id;
                    return res;
                }
            } else {
                for (int attempt = 0; attempt < 16; ++attempt) {
                    right_id = allocate_unique_edge_id(edges);
                    if (right_id != left_id) break;
                }
            }

            // 1. Optional atomic MoveNode -> 2. Remove old edge -> 3. Insert left & right edges.
            if (edit.has_position) {
                const double nx = normalize_zero(edit.x);
                const double ny = normalize_zero(edit.y);
                if (ins_node.x != nx || ins_node.y != ny) {
                    AuthoringStep mv;
                    mv.kind = AuthoringStep::Kind::MoveNode;
                    mv.node_id = ins_node.id;
                    mv.old_x = ins_node.x;
                    mv.old_y = ins_node.y;
                    mv.new_x = nx;
                    mv.new_y = ny;
                    mv.old_position_dirty = ins_node.position_dirty;
                    mv.new_position_dirty = true;
                    res.transaction.steps.push_back(std::move(mv));
                }
            }

            AuthoringStep rem_old;
            rem_old.kind = AuthoringStep::Kind::RemoveEdge;
            rem_old.index = *eidx;
            rem_old.edge = old_edge;
            rem_old.restore_exact = true;
            res.transaction.steps.push_back(std::move(rem_old));

            const size_t base_edge_idx = edges.size() - 1u;
            AuthoringStep ins_left;
            ins_left.kind = AuthoringStep::Kind::InsertEdge;
            ins_left.index = base_edge_idx;
            ins_left.edge = build_new_edge_record(
                left_id, old_edge.source, old_edge.source_output_id, ins_node.id, edit.input_id
            );
            res.transaction.steps.push_back(std::move(ins_left));

            AuthoringStep ins_right;
            ins_right.kind = AuthoringStep::Kind::InsertEdge;
            ins_right.index = base_edge_idx + 1u;
            ins_right.edge = build_new_edge_record(
                right_id, ins_node.id, edit.source_output_id, old_edge.target, old_edge.target_input_id
            );
            res.transaction.steps.push_back(std::move(ins_right));

            res.ok = true;
            res.changed = true;
            res.created_edge_id = left_id;
            res.created_edge_ids.push_back(left_id);
            res.created_edge_ids.push_back(right_id);
            res.removed_edge_ids.push_back(old_edge.id);
            return res;
        }
        case AuthoringEdit::Kind::DuplicateNodes: {
            if (edit.node_ids.empty()) {
                res.ok = true;
                res.changed = false;
                return res;
            }

            std::unordered_map<std::string_view, size_t> node_idx_map;
            node_idx_map.reserve(nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i) {
                node_idx_map[nodes[i].id] = i;
            }

            std::unordered_set<std::string_view> selected_set;
            selected_set.reserve(edit.node_ids.size());
            std::vector<size_t> selected_indices;
            selected_indices.reserve(edit.node_ids.size());

            for (const std::string& nid : edit.node_ids) {
                if (nid.empty()) {
                    res.error = "Empty node ID in DuplicateNodes.";
                    return res;
                }
                const auto it = node_idx_map.find(nid);
                if (it == node_idx_map.end()) {
                    res.error = "Node not found: " + nid;
                    return res;
                }
                if (selected_set.insert(nodes[it->second].id).second) {
                    selected_indices.push_back(it->second);
                }
            }
            // Preserve deterministic store node order.
            std::sort(selected_indices.begin(), selected_indices.end());

            std::vector<ParsedClipboardNode> source_nodes;
            source_nodes.reserve(selected_indices.size());
            for (size_t idx : selected_indices) {
                ParsedClipboardNode entry;
                entry.node = nodes[idx];
                source_nodes.push_back(std::move(entry));
            }

            std::vector<EdgeRecord> internal_edges;
            std::vector<EdgeRecord> inbound_edges;
            for (const EdgeRecord& e : edges) {
                const bool has_src = selected_set.contains(e.source);
                const bool has_tgt = selected_set.contains(e.target);
                if (has_src && has_tgt) {
                    internal_edges.push_back(e);
                } else if (edit.include_inbound_edges && !has_src && has_tgt) {
                    inbound_edges.push_back(e);
                }
            }

            AuthoringApplyResult planned = plan_remap_and_insert_subgraph(
                nodes,
                edges,
                source_nodes,
                internal_edges,
                inbound_edges,
                edit.x,
                edit.y,
                edit.select_new_node,
                edit.deterministic_seed
            );
            planned.transaction.coalesce_id = edit.coalesce_id;
            return planned;
        }
        case AuthoringEdit::Kind::PasteClipboardChain: {
            ParsedClipboardChain parsed = parse_clipboard_chain_json_impl(edit.clipboard_json, &catalog);
            if (!parsed.ok) {
                res.error = std::move(parsed.error);
                return res;
            }
            AuthoringApplyResult planned = plan_remap_and_insert_subgraph(
                nodes,
                edges,
                parsed.nodes,
                parsed.edges,
                {},
                edit.x,
                edit.y,
                edit.select_new_node,
                edit.deterministic_seed,
                /*edges_prevalidated=*/true
            );
            planned.clipboard_warnings = std::move(parsed.warnings);
            planned.transaction.coalesce_id = edit.coalesce_id;
            return planned;
        }
        case AuthoringEdit::Kind::Batch:
            res.error = "Internal error: Batch must be dispatched through apply_edit_impl.";
            return res;
    }

    res.error = "Unsupported authoring edit kind.";
    return res;
}

AuthoringApplyResult apply_edit_impl(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringEdit& edit,
    const SchemaCatalog& catalog,
    int depth,
    ConnectionTypeBasis basis = ConnectionTypeBasis::Current,
    const GraphStore* current_store = nullptr
) {
    if (depth > kMaxBatchDepth) {
        AuthoringApplyResult fail;
        fail.error = "Maximum nested batch depth exceeded.";
        return fail;
    }

    if (edit.kind != AuthoringEdit::Kind::Batch) {
        AuthoringApplyResult planned = plan_single_edit(nodes, edges, edit, catalog, basis, current_store);
        if (!planned.ok || !planned.changed) {
            return planned;
        }
        for (const auto& step : planned.transaction.steps) {
            execute_step_unchecked(nodes, edges, step);
        }
        return planned;
    }

    AuthoringApplyResult batch_res;
    batch_res.transaction.coalesce_id = edit.coalesce_id;
    if (edit.sub_edits.empty()) {
        batch_res.ok = true;
        batch_res.changed = false;
        return batch_res;
    }

    std::vector<AuthoringStep> executed_steps;
    std::string just_added;
    for (const auto& sub : edit.sub_edits) {
        // A pane insertion matches the new schema definition before any defaults are instantiated.
        // For example a newly added Number starts at zero even when attached to an Image Width.
        ConnectionTypeBasis sub_basis = ConnectionTypeBasis::Current;
        if (!just_added.empty() && sub.kind == AuthoringEdit::Kind::ConnectPorts) {
            if (sub.source_node_id == just_added) sub_basis = ConnectionTypeBasis::NewSource;
            else if (sub.target_node_id == just_added) sub_basis = ConnectionTypeBasis::NewTarget;
        }
        // Subsequent batch operations see the in-place vectors. The committed topology
        // and runtime facts only describe the graph before those operations.
        AuthoringApplyResult sub_res = apply_edit_impl(nodes, edges, sub, catalog, depth + 1, sub_basis);
        if (!sub_res.ok) {
            rollback_executed_steps(nodes, edges, executed_steps);
            AuthoringApplyResult fail;
            fail.error = std::move(sub_res.error);
            return fail;
        }
        just_added = sub.kind == AuthoringEdit::Kind::AddNode ? sub_res.created_node_id : std::string{};
        if (sub_res.changed) {
            if (!sub_res.created_node_id.empty()) batch_res.created_node_id = sub_res.created_node_id;
            if (!sub_res.created_edge_id.empty()) batch_res.created_edge_id = sub_res.created_edge_id;
            batch_res.created_node_ids.insert(
                batch_res.created_node_ids.end(),
                sub_res.created_node_ids.begin(),
                sub_res.created_node_ids.end()
            );
            batch_res.created_edge_ids.insert(
                batch_res.created_edge_ids.end(),
                sub_res.created_edge_ids.begin(),
                sub_res.created_edge_ids.end()
            );
            batch_res.replaced_edge_ids.insert(
                batch_res.replaced_edge_ids.end(),
                sub_res.replaced_edge_ids.begin(),
                sub_res.replaced_edge_ids.end()
            );
            batch_res.removed_node_ids.insert(
                batch_res.removed_node_ids.end(),
                sub_res.removed_node_ids.begin(),
                sub_res.removed_node_ids.end()
            );
            batch_res.removed_edge_ids.insert(
                batch_res.removed_edge_ids.end(),
                sub_res.removed_edge_ids.begin(),
                sub_res.removed_edge_ids.end()
            );
            for (auto& st : sub_res.transaction.steps) {
                executed_steps.push_back(st);
                batch_res.transaction.steps.push_back(std::move(st));
            }
        }
    }

    batch_res.ok = true;
    batch_res.changed = !batch_res.transaction.steps.empty();
    return batch_res;
}

} // namespace

void append_node_property_difference(AuthoringTransaction& transaction, const NodeRecord& old_node,
                                     const NodeRecord& new_node, NodeAuthoringProperty property) {
    auto step = make_node_property_step(old_node, property, node_property_value(new_node, property));
    const auto* raw = property == NodeAuthoringProperty::NodeType ? &new_node.raw_json : new_node.raw_json.find("data");
    step.new_raw_key_index = raw && raw->is_object() ? find_object_key_index(*raw, node_property_key(property)) : std::nullopt;
    if (step.new_raw_key_index) step.new_raw_property = raw->as_object()[*step.new_raw_key_index].second;
    if (step.old_value != step.new_value || step.old_raw_key_index != step.new_raw_key_index
        || (step.old_raw_key_index && step.old_raw_property != step.new_raw_property)) {
        transaction.steps.push_back(std::move(step));
    }
}

std::optional<ConnectionEndpoints> normalize_connection_endpoints(
    const PortRef& a,
    const PortRef& b
) {
    if (a.direction == PortDirection::Output && b.direction == PortDirection::Input) {
        return ConnectionEndpoints{a.node_id, a.port_id, b.node_id, b.port_id};
    }
    if (a.direction == PortDirection::Input && b.direction == PortDirection::Output) {
        return ConnectionEndpoints{b.node_id, b.port_id, a.node_id, a.port_id};
    }
    return std::nullopt;
}

namespace {

ConnectionCheckResult check_vector_connection(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    const PortRef& from,
    const PortRef& to,
    std::string_view requested_edge_id,
    ConnectionTypeBasis basis
) {
    ConnectionCheckResult res;

    if (from.direction != PortDirection::Output || to.direction != PortDirection::Input) {
        res.reason = "Invalid connection direction: must connect an output handle to an input handle.";
        return res;
    }
    if (from.port_id < 0 || to.port_id < 0) {
        res.reason = "Invalid handle ID.";
        return res;
    }

    const auto sidx = find_node_idx(nodes, from.node_id);
    const auto tidx = find_node_idx(nodes, to.node_id);
    if (!sidx.has_value()) {
        res.reason = "Source node not found: " + from.node_id;
        return res;
    }
    if (!tidx.has_value()) {
        res.reason = "Target node not found: " + to.node_id;
        return res;
    }
    if (from.node_id == to.node_id) {
        res.reason = "Cannot connect a node to itself.";
        return res;
    }

    const NodeRecord& source_node = nodes[*sidx];
    const NodeRecord& target_node = nodes[*tidx];
    if (is_breakpoint_node(source_node) || is_breakpoint_node(target_node)) {
        res.reason = "Breakpoint handles cannot be connected directly.";
        return res;
    }
    if (source_node.is_locked) {
        res.reason = "Source node '" + source_node.id + "' is locked and cannot be connected.";
        return res;
    }
    if (target_node.is_locked) {
        res.reason = "Target node '" + target_node.id + "' is locked and cannot be connected.";
        return res;
    }

    const NodeSchema* source_schema = catalog.find(source_node.schema_id);
    if (!source_schema) {
        res.reason = "Source node schema not found in catalog: " + source_node.schema_id;
        return res;
    }
    const NodeSchema* target_schema = catalog.find(target_node.schema_id);
    if (!target_schema) {
        res.reason = "Target node schema not found in catalog: " + target_node.schema_id;
        return res;
    }

    const OutputSchema* source_out = source_schema->find_output(from.port_id);
    if (!source_out) {
        res.reason = "Source node '" + source_schema->name + "' has no output handle with ID "
            + std::to_string(from.port_id) + ".";
        return res;
    }
    if (!source_out->has_handle) {
        res.reason = "Output '" + source_out->label + "' on '" + source_schema->name + "' has no connection handle.";
        return res;
    }

    const InputSchema* target_in = target_schema->find_input(to.port_id);
    if (!target_in) {
        res.reason = "Target node '" + target_schema->name + "' has no input handle with ID "
            + std::to_string(to.port_id) + ".";
        return res;
    }
    if (!target_in->has_handle) {
        res.reason = "Input '" + target_in->label + "' on '" + target_schema->name + "' does not accept connections.";
        return res;
    }

    // Inspect existing incoming edge(s) into target port.
    size_t existing_count = 0;
    const EdgeRecord* first_existing = nullptr;
    std::unordered_set<std::string_view> replaced_ids;
    for (const auto& e : edges) {
        if (edge_targets_port(e, to.node_id, to.port_id)) {
            if (existing_count == 0) first_existing = &e;
            ++existing_count;
            replaced_ids.insert(e.id);
        }
    }

    const bool already_connected = existing_count == 1
        && first_existing->source == from.node_id
        && first_existing->source_output_id == from.port_id
        && (requested_edge_id.empty() || requested_edge_id == first_existing->id);
    const bool valid_edge_id = requested_edge_id.empty() || is_valid_graph_id(requested_edge_id);
    const bool duplicate_edge_id = valid_edge_id && !already_connected && !requested_edge_id.empty()
        && find_edge_idx(edges, requested_edge_id).has_value();

    if (valid_edge_id && !already_connected && !duplicate_edge_id
        && can_reach_upstream(edges, from.node_id, to.node_id, replaced_ids)) {
        res.reason = "Connection would create an infinite loop.";
        return res;
    }

    ConnectionTypes types(nodes, edges, catalog);
    // Replay can include a newly inserted regular producer that becomes iterated when wired later.
    if (!types.check(*sidx, from.port_id, *tidx, *target_in, res.reason, false, basis)) {
        return res;
    }

    if (!valid_edge_id) {
        res.reason = "Invalid edge ID: " + std::string(requested_edge_id);
        return res;
    }

    if (already_connected) {
        res.valid = true;
        res.already_connected = true;
        res.existing_edge_id = first_existing->id;
        return res;
    }

    // Reject duplicate caller-supplied edge ID against any existing edge.
    if (duplicate_edge_id) {
        res.reason = "Duplicate edge ID: " + std::string(requested_edge_id);
        return res;
    }

    res.valid = true;
    res.would_rewire = existing_count != 0;
    if (first_existing) {
        res.existing_edge_id = first_existing->id;
    }
    return res;
}

} // namespace

ConnectionCheckResult can_connect(
    const std::vector<NodeRecord>& nodes, const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog, const PortRef& from, const PortRef& to, std::string_view requested_edge_id
) {
    return check_vector_connection(nodes, edges, catalog, from, to, requested_edge_id, ConnectionTypeBasis::Current);
}

namespace {

ConnectionCheckResult check_store_connection(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    ConnectionTypes& types,
    const PortRef& from,
    const PortRef& to,
    std::string_view requested_edge_id,
    std::optional<bool> creates_cycle
) {
    ConnectionCheckResult res;

    if (from.direction != PortDirection::Output || to.direction != PortDirection::Input) {
        res.reason = "Invalid connection direction: must connect an output handle to an input handle.";
        return res;
    }
    if (from.port_id < 0 || to.port_id < 0) {
        res.reason = "Invalid handle ID.";
        return res;
    }

    const auto sidx = store.find_node_index(from.node_id);
    const auto tidx = store.find_node_index(to.node_id);
    if (!sidx.has_value()) {
        res.reason = "Source node not found: " + from.node_id;
        return res;
    }
    if (!tidx.has_value()) {
        res.reason = "Target node not found: " + to.node_id;
        return res;
    }
    if (*sidx == *tidx) {
        res.reason = "Cannot connect a node to itself.";
        return res;
    }

    const auto& nodes = store.nodes();
    const auto& edges = store.edges();
    const NodeRecord& source_node = nodes[*sidx];
    const NodeRecord& target_node = nodes[*tidx];
    if (is_breakpoint_node(source_node) || is_breakpoint_node(target_node)) {
        res.reason = "Breakpoint handles cannot be connected directly.";
        return res;
    }
    if (source_node.is_locked) {
        res.reason = "Source node '" + source_node.id + "' is locked and cannot be connected.";
        return res;
    }
    if (target_node.is_locked) {
        res.reason = "Target node '" + target_node.id + "' is locked and cannot be connected.";
        return res;
    }

    const NodeSchema* source_schema = catalog.find(source_node.schema_id);
    if (!source_schema) {
        res.reason = "Source node schema not found in catalog: " + source_node.schema_id;
        return res;
    }
    const NodeSchema* target_schema = catalog.find(target_node.schema_id);
    if (!target_schema) {
        res.reason = "Target node schema not found in catalog: " + target_node.schema_id;
        return res;
    }

    const OutputSchema* source_out = source_schema->find_output(from.port_id);
    if (!source_out) {
        res.reason = "Source node '" + source_schema->name + "' has no output handle with ID "
            + std::to_string(from.port_id) + ".";
        return res;
    }
    if (!source_out->has_handle) {
        res.reason = "Output '" + source_out->label + "' on '" + source_schema->name + "' has no connection handle.";
        return res;
    }

    const InputSchema* target_in = target_schema->find_input(to.port_id);
    if (!target_in) {
        res.reason = "Target node '" + target_schema->name + "' has no input handle with ID "
            + std::to_string(to.port_id) + ".";
        return res;
    }
    if (!target_in->has_handle) {
        res.reason = "Input '" + target_in->label + "' on '" + target_schema->name + "' does not accept connections.";
        return res;
    }

    const GraphTopologyIndex& topo = store.topology_index();
    size_t existing_count = 0;
    const EdgeRecord* first_existing = nullptr;
    const uint32_t in_begin = topo.in_offset[*tidx];
    const uint32_t in_end = topo.in_offset[*tidx + 1u];
    for (uint32_t k = in_begin; k < in_end; ++k) {
        const uint32_t eidx = topo.in_edges[k];
        const EdgeRecord& e = edges[eidx];
        if (e.target_input_id != to.port_id) continue;
        if (existing_count == 0) {
            first_existing = &e;
        }
        ++existing_count;
    }

    const bool already_connected = existing_count == 1
        && first_existing->source == from.node_id
        && first_existing->source_output_id == from.port_id
        && (requested_edge_id.empty() || requested_edge_id == first_existing->id);
    const bool valid_edge_id = requested_edge_id.empty() || is_valid_graph_id(requested_edge_id);
    const bool duplicate_edge_id = valid_edge_id && !already_connected && !requested_edge_id.empty()
        && find_edge_idx(edges, requested_edge_id).has_value();

    if (valid_edge_id && !already_connected && !duplicate_edge_id
        && (creates_cycle ? *creates_cycle : can_reach_downstream_csr(
            topo, nodes.size(), static_cast<uint32_t>(*tidx), static_cast<uint32_t>(*sidx)
        ))) {
        res.reason = "Connection would create an infinite loop.";
        return res;
    }

    if (!types.check(*sidx, from.port_id, *tidx, *target_in, res.reason)) {
        return res;
    }

    if (!valid_edge_id) {
        res.reason = "Invalid edge ID: " + std::string(requested_edge_id);
        return res;
    }

    if (already_connected) {
        res.valid = true;
        res.already_connected = true;
        res.existing_edge_id = first_existing->id;
        return res;
    }

    if (duplicate_edge_id) {
        res.reason = "Duplicate edge ID: " + std::string(requested_edge_id);
        return res;
    }

    res.valid = true;
    res.would_rewire = (existing_count > 0);
    if (first_existing != nullptr) {
        res.existing_edge_id = first_existing->id;
    }
    return res;
}

} // namespace

ConnectionCheckResult can_connect(
    const GraphStore& store, const SchemaCatalog& catalog, const PortRef& from,
    const PortRef& to, std::string_view requested_edge_id
) {
    ConnectionTypes types(store, catalog);
    return check_store_connection(store, catalog, types, from, to, requested_edge_id, std::nullopt);
}

ConnectionCandidatePorts find_connection_candidate_ports(
    const GraphStore& store, const SchemaCatalog& catalog, const PortRef& anchor
) {
    ConnectionCandidatePorts result;
    const auto anchor_node = store.find_node_index(anchor.node_id);
    if (!anchor_node || store.nodes()[*anchor_node].is_locked) return result;

    const bool find_inputs = anchor.direction == PortDirection::Output;
    const auto& topo = store.topology_index();
    const auto& offsets = find_inputs ? topo.in_offset : topo.out_offset;
    const auto& edges = find_inputs ? topo.in_edges : topo.out_edges;
    const auto& neighbors = find_inputs ? topo.edge_source_node : topo.edge_target_node;

    // All cycles for this gesture end at, or begin from, the fixed anchor.
    // Traverse once and reuse the result for every opposite socket.
    std::vector<uint8_t> visited(store.nodes().size(), 0u);
    std::vector<size_t> pending{*anchor_node};
    visited[*anchor_node] = 1u;
    while (!pending.empty()) {
        const size_t current = pending.back();
        pending.pop_back();
        for (uint32_t link = offsets[current]; link < offsets[current + 1u]; ++link) {
            const auto neighbor = neighbors[edges[link]];
            if (neighbor == GraphTopologyIndex::kInvalidNodeIndex || visited[neighbor]) continue;
            visited[neighbor] = 1u;
            pending.push_back(neighbor);
        }
    }

    ConnectionTypes types(store, catalog);
    PortRef candidate;
    candidate.direction = find_inputs ? PortDirection::Input : PortDirection::Output;
    for (size_t i = 0; i < store.nodes().size(); ++i) {
        const auto& node = store.nodes()[i];
        if (i == *anchor_node || node.is_collapsed || node.is_locked) continue;
        const auto* schema = catalog.find(node.schema_id);
        if (!schema) continue;
        candidate.node_id = node.id;
        auto consider = [&](const auto& ports) {
            for (const auto& port : ports) {
                if (!port.has_handle) continue;
                candidate.port_id = port.id;
                const auto& source = find_inputs ? anchor : candidate;
                const auto& target = find_inputs ? candidate : anchor;
                if (check_store_connection(store, catalog, types, source, target, {}, visited[i] != 0u).valid) {
                    result.emplace_back(i, port.id);
                }
            }
        };
        if (find_inputs) consider(schema->inputs);
        else consider(schema->outputs);
    }
    std::ranges::sort(result);
    return result;
}

std::vector<CompatibleSourcePort> find_compatible_sources(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view target_node_id,
    int target_input_id
) {
    std::vector<CompatibleSourcePort> out;
    if (target_input_id < 0) return out;

    const auto tidx_opt = store.find_node_index(target_node_id);
    if (!tidx_opt.has_value()) return out;
    const size_t tidx = *tidx_opt;

    const auto& nodes = store.nodes();
    const auto& edges = store.edges();
    const NodeRecord& target_node = nodes[tidx];
    if (target_node.is_locked || is_breakpoint_node(target_node)) return out;

    const NodeSchema* target_schema = catalog.find(target_node.schema_id);
    if (!target_schema) return out;
    const InputSchema* target_in = target_schema->find_input(target_input_id);
    if (!target_in || !target_in->has_handle) return out;

    ConnectionTypes types(store, catalog);
    const auto expected = types.expected_input(tidx, *target_in);
    const bool check_iteration = !is_auto_iterable(*target_schema);
    const bool expected_iteration = is_iterated_input(*target_schema, target_in->id);

    const GraphTopologyIndex& topo = store.topology_index();
    size_t existing_count = 0;
    const EdgeRecord* first_existing = nullptr;
    uint32_t first_existing_src_node = GraphTopologyIndex::kInvalidNodeIndex;
    const uint32_t in_begin = topo.in_offset[tidx];
    const uint32_t in_end = topo.in_offset[tidx + 1u];
    for (uint32_t k = in_begin; k < in_end; ++k) {
        const uint32_t eidx = topo.in_edges[k];
        const EdgeRecord& e = edges[eidx];
        if (e.target_input_id != target_input_id) continue;
        if (existing_count == 0) {
            first_existing = &e;
            first_existing_src_node = topo.edge_source_node[eidx];
        }
        ++existing_count;
    }

    // Single flat downstream reachability traversal from target_node:
    // every node reachable downstream from target_node (plus target_node itself) would form a cycle.
    const size_t n_count = nodes.size();
    std::vector<uint8_t> blocked(n_count, 0u);
    blocked[tidx] = 1u;
    if (topo.out_offset[tidx] != topo.out_offset[tidx + 1u]) {
        std::vector<uint32_t> stack;
        stack.reserve(32);
        stack.push_back(static_cast<uint32_t>(tidx));
        while (!stack.empty()) {
            const uint32_t u = stack.back();
            stack.pop_back();
            const uint32_t o_begin = topo.out_offset[u];
            const uint32_t o_end = topo.out_offset[u + 1u];
            for (uint32_t k = o_begin; k < o_end; ++k) {
                const uint32_t v = topo.edge_target_node[topo.out_edges[k]];
                if (v != GraphTopologyIndex::kInvalidNodeIndex && !blocked[v]) {
                    blocked[v] = 1u;
                    stack.push_back(v);
                }
            }
        }
    }

    out.reserve(32);
    bool has_last_schema = false;
    std::string_view last_schema_id;
    const NodeSchema* last_schema = nullptr;

    for (size_t i = 0; i < n_count; ++i) {
        if (i == tidx) continue;
        const bool is_existing_source_node = (existing_count == 1 && first_existing_src_node == static_cast<uint32_t>(i));
        if (blocked[i] && !is_existing_source_node) continue;
        const NodeRecord& src_node = nodes[i];
        if (src_node.is_locked || is_breakpoint_node(src_node)) continue;

        const NodeSchema* src_schema = nullptr;
        if (has_last_schema && src_node.schema_id == last_schema_id) {
            src_schema = last_schema;
        } else {
            src_schema = catalog.find(src_node.schema_id);
            has_last_schema = true;
            last_schema_id = src_node.schema_id;
            last_schema = src_schema;
        }
        if (!src_schema) continue;

        auto consider_output = [&](size_t out_idx) {
            const OutputSchema& src_out = src_schema->outputs[out_idx];
            const bool is_already = is_existing_source_node && (first_existing->source_output_id == src_out.id);
            if (blocked[i] && !is_already) {
                return;
            }
            if (!types.assignable(types.output(i, src_out.id), expected, *target_in)
                || (check_iteration && types.output_is_iterated(i, src_out.id) != expected_iteration)) {
                return;
            }
            CompatibleSourcePort item;
            item.source_node_index = i;
            item.source_node_id = src_node.id;
            item.source_output_id = src_out.id;
            item.output_schema_index = out_idx;
            item.already_connected = is_already;
            item.would_rewire = (!is_already && existing_count > 0);
            if (existing_count > 0 && first_existing != nullptr) {
                item.existing_edge_id = first_existing->id;
            }
            out.push_back(std::move(item));
        };

        if (src_schema->precomputed_ready) {
            for (size_t out_idx : src_schema->cached_handle_outputs) {
                consider_output(out_idx);
            }
        } else {
            for (size_t out_idx = 0; out_idx < src_schema->outputs.size(); ++out_idx) {
                if (src_schema->outputs[out_idx].has_handle) {
                    consider_output(out_idx);
                }
            }
        }
    }

    return out;
}

// ---------------------------------------------------------------------------
// Multi-node selection, group-drag filtering, & stock clipboard serialization
// ---------------------------------------------------------------------------

std::vector<std::string> collect_movable_selected_node_ids(const GraphStore& store, std::string_view grabbed_node) {
    std::vector<std::string> out;
    const auto& nodes = store.nodes();
    const auto& sel_indices = store.selected_node_indices();
    out.reserve(sel_indices.size() + (grabbed_node.empty() ? 0u : 1u));

    auto has_moving_selected_ancestor = [&](size_t idx) noexcept -> bool {
        if (idx >= nodes.size()) return false;
        std::string_view cur_parent = nodes[idx].parent_node;
        int guard = 0;
        while (!cur_parent.empty() && guard < 8) {
            const auto pidx = store.find_node_index(cur_parent);
            if (!pidx.has_value()) break;
            const NodeRecord& ancestor = nodes[*pidx];
            if (ancestor.selected && !ancestor.is_locked) {
                return true;
            }
            cur_parent = ancestor.parent_node;
            ++guard;
        }
        return false;
    };

    for (size_t idx : sel_indices) {
        if (idx >= nodes.size()) continue;
        const NodeRecord& n = nodes[idx];
        if (n.is_locked) continue;
        if (has_moving_selected_ancestor(idx)) continue;
        out.push_back(n.id);
    }
    if (!grabbed_node.empty()) {
        // React Flow keeps a grabbed card in the move even when Ctrl deselects it.
        const auto idx = store.find_node_index(grabbed_node);
        if (idx && !nodes[*idx].selected && !nodes[*idx].is_locked && !has_moving_selected_ancestor(*idx)) {
            out.push_back(nodes[*idx].id);
        }
    }
    return out;
}

std::vector<std::string> select_nodes_contained_in_rect(
    const std::vector<WorldRectBox>& boxes,
    double x0,
    double y0,
    double x1,
    double y1
) {
    std::vector<std::string> out;
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1)) {
        return out;
    }
    const double min_x = std::min(x0, x1);
    const double max_x = std::max(x0, x1);
    const double min_y = std::min(y0, y1);
    const double max_y = std::max(y0, y1);

    out.reserve(boxes.size());
    for (const auto& b : boxes) {
        if (b.x >= min_x && (b.x + b.width) <= max_x
            && b.y >= min_y && (b.y + b.height) <= max_y) {
            out.push_back(b.node_id);
        }
    }
    return out;
}

ClipboardExportResult export_subgraph_to_clipboard(
    const GraphStore& store,
    const std::vector<std::string>& node_ids,
    bool require_invertible_cut
) {
    ClipboardExportResult out;
    if (node_ids.empty()) {
        out.error = "No nodes selected.";
        return out;
    }

    const auto& env = store.envelope();
    if (require_invertible_cut && !env.can_edit_and_save()) {
        out.error = !env.read_only_reason.empty()
            ? env.read_only_reason
            : "This chain is view-only and cannot be cut.";
        out.cut_refusal_reason = out.error;
        return out;
    }

    const auto& nodes = store.nodes();
    const auto& edges = store.edges();
    const int display_grid = store.display_grid();

    std::unordered_set<std::string_view> selected_set;
    selected_set.reserve(node_ids.size());
    std::vector<size_t> selected_indices;
    selected_indices.reserve(node_ids.size());

    for (const std::string& nid : node_ids) {
        if (const auto idx = store.find_node_index(nid); idx.has_value()) {
            if (selected_set.insert(nodes[*idx].id).second) {
                selected_indices.push_back(*idx);
            }
        }
    }
    if (selected_indices.empty()) {
        out.error = "No valid nodes found in selection.";
        return out;
    }
    std::sort(selected_indices.begin(), selected_indices.end());

    std::string cut_blocker;
    if (!env.can_edit_and_save()) {
        cut_blocker = !env.read_only_reason.empty()
            ? env.read_only_reason
            : "This chain is view-only and cannot be cut.";
    }

    std::unordered_map<std::string_view, size_t> sel_local_idx;
    sel_local_idx.reserve(selected_indices.size());
    JsonValue nodes_arr = JsonValue::make_array();
    nodes_arr.as_array().reserve(selected_indices.size());

    for (size_t local_i = 0; local_i < selected_indices.size(); ++local_i) {
        const size_t idx = selected_indices[local_i];
        const NodeRecord& n = nodes[idx];
        sel_local_idx[n.id] = local_i;

        if (cut_blocker.empty()) {
            if (!is_valid_graph_id(n.id)) {
                cut_blocker = "Node '" + n.id + "' has an invalid ID that cannot round-trip through Paste.";
            } else if (n.schema_id.empty()) {
                cut_blocker = "Node '" + n.id + "' is missing a schemaId and cannot round-trip through Paste.";
            } else if (!std::isfinite(n.x) || !std::isfinite(n.y)) {
                cut_blocker = "Node '" + n.id + "' has non-finite coordinates and cannot round-trip through Paste.";
            }
        }

        // The clipboard carries the current layout even when the destination uses a different grid.
        double out_x = snap_coordinate_to_grid(n.x, display_grid);
        double out_y = snap_coordinate_to_grid(n.y, display_grid);
        std::string out_parent;
        if (!n.parent_node.empty()) {
            if (selected_set.contains(n.parent_node)) {
                out_parent = n.parent_node;
            } else {
                // Selected child without its ancestor: bake resolved world position and drop missing parentNode.
                store.resolve_world_position(idx, out_x, out_y, display_grid);
            }
        }
        if (cut_blocker.empty() && (!std::isfinite(out_x) || !std::isfinite(out_y))) {
            cut_blocker = "Node '" + n.id + "' resolves to non-finite coordinates and cannot round-trip through Paste.";
        }
        nodes_arr.as_array().push_back(materialize_node_json(n, n.id, out_x, out_y, out_parent));
    }

    // Track per-target-port uniqueness and validate DAG ONCE via O(V + E) Kahn for Cut invertibility.
    struct LocalTargetPortKey {
        size_t node_idx = 0;
        int input_id = 0;
        bool operator==(const LocalTargetPortKey& o) const noexcept {
            return node_idx == o.node_idx && input_id == o.input_id;
        }
    };
    struct LocalTargetPortHash {
        size_t operator()(const LocalTargetPortKey& k) const noexcept {
            return (k.node_idx * 1315423911u) ^ static_cast<size_t>(k.input_id);
        }
    };
    std::unordered_set<LocalTargetPortKey, LocalTargetPortHash> used_target_ports;
    std::vector<std::pair<size_t, size_t>> internal_pairs;

    JsonValue edges_arr = JsonValue::make_array();
    size_t internal_edge_count = 0;
    for (const EdgeRecord& e : edges) {
        if (!selected_set.contains(e.source) || !selected_set.contains(e.target)) {
            continue;
        }
        ++internal_edge_count;

        const ValidatedEdgeHandles hcheck = validate_edge_handles_for_remap(e);
        if (hcheck.ok) {
            const size_t si = sel_local_idx[e.source];
            const size_t ti = sel_local_idx[e.target];
            const LocalTargetPortKey pk{ti, hcheck.target_input_id};
            if (cut_blocker.empty()) {
                if (!used_target_ports.insert(pk).second) {
                    cut_blocker = "Cannot cut selection: duplicate incoming edge on target handle '"
                        + e.target_handle + "' cannot round-trip losslessly.";
                } else {
                    internal_pairs.emplace_back(si, ti);
                }
            }
            edges_arr.as_array().push_back(
                materialize_edge_json(e, e.id, e.source, e.source_handle, e.target, e.target_handle)
            );
        } else {
            // Never fabricate a port-0 handle on malformed imported edges: preserve opaque metadata for Copy,
            // and refuse destructive Cut before touching clipboard or removing nodes.
            if (cut_blocker.empty()) {
                cut_blocker = "Cannot cut selection: " + hcheck.reason + " Use Copy instead.";
            }
            edges_arr.as_array().push_back(materialize_edge_json_verbatim(e));
        }
    }

    if (cut_blocker.empty() && !is_subgraph_dag_kahn(selected_indices.size(), internal_pairs)) {
        cut_blocker = "Cannot cut selection: cyclic internal edges cannot round-trip through Paste.";
    }

    int migration_out = kTargetMigration;
    if (env.is_legacy_elements || !env.has_envelope || !env.migration.has_value()) {
        migration_out = 0;
    } else {
        migration_out = *env.migration;
    }
    const bool migration_paste_eligible =
        (migration_out == kTargetMigration) || is_supported_modern_migration(migration_out);
    if (cut_blocker.empty() && !migration_paste_eligible) {
        cut_blocker = "Cannot cut selection: document migration " + std::to_string(migration_out)
            + " is not paste-compatible with native Paste.";
    }

    JsonValue root = JsonValue::make_object();
    root.set("nodes", std::move(nodes_arr));
    root.set("edges", std::move(edges_arr));
    root.set("migration", migration_out);

    std::string serialized = root.stringify_js();
    if (serialized.empty()) {
        out.error = "Failed to serialize selection to clipboard JSON.";
        out.cut_refusal_reason = out.error;
        return out;
    }
    if (serialized.size() > kMaxChainClipboardBytes) {
        out.error = "Selection exceeds maximum clipboard transfer size ("
            + std::to_string(kMaxChainClipboardBytes / (1024u * 1024u)) + " MiB).";
        out.cut_refusal_reason = out.error;
        return out;
    }
    if (serialized.find('\0') != std::string::npos) {
        out.error = "Serialized clipboard chain contains unsupported NUL bytes.";
        out.cut_refusal_reason = out.error;
        return out;
    }

    // For older supported modern migrations (e.g. 31..46), verify in-memory migration round-trip
    // without re-parsing the serialized JSON string; current-format payloads are already validated above.
    if (cut_blocker.empty() && migration_out != kTargetMigration) {
        JsonValue migrated_copy = root;
        const ParsedClipboardChain roundtrip = parse_clipboard_chain_value_impl(migrated_copy);
        if (!roundtrip.ok) {
            cut_blocker = "Cannot cut selection: " + roundtrip.error;
        } else if (roundtrip.nodes.size() != selected_indices.size()
            || roundtrip.edges.size() != internal_edge_count
            || roundtrip.filtered_internal_edge_count != 0u) {
            cut_blocker = "Cannot cut selection: clipboard migration round-trip would lose nodes or internal connections.";
        }
    }

    out.node_count = selected_indices.size();
    out.edge_count = internal_edge_count;
    out.cut_refusal_reason = cut_blocker;
    out.invertible_for_cut = cut_blocker.empty();

    if (require_invertible_cut && !out.invertible_for_cut) {
        out.ok = false;
        out.error = out.cut_refusal_reason;
        return out;
    }

    out.ok = true;
    out.json = std::move(serialized);
    return out;
}

std::optional<std::string> serialize_subgraph_to_clipboard_json(
    const GraphStore& store,
    const std::vector<std::string>& node_ids
) {
    ClipboardExportResult res = export_subgraph_to_clipboard(store, node_ids, false);
    if (!res.ok) {
        return std::nullopt;
    }
    return std::move(res.json);
}

ClipboardChainInspection inspect_clipboard_chain_json(
    std::string_view utf8_json,
    const GraphStore* target_store
) {
    ClipboardChainInspection out;
    ParsedClipboardChain parsed = parse_clipboard_chain_json_impl(utf8_json);
    if (!parsed.ok) {
        out.error = std::move(parsed.error);
        return out;
    }

    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
    compute_parsed_clipboard_bounds(parsed.nodes, target_store, nullptr, min_x, min_y, max_x, max_y);

    out.valid = true;
    out.node_count = parsed.nodes.size();
    out.edge_count = parsed.edges.size();
    out.min_x = min_x;
    out.min_y = min_y;
    out.max_x = max_x;
    out.max_y = max_y;
    return out;
}

// ---------------------------------------------------------------------------
// AuthoringEdit builders & JSON serialization
// ---------------------------------------------------------------------------

AuthoringEdit AuthoringEdit::make_add_node(
    std::string schema_id,
    double x,
    double y,
    std::string node_id,
    bool select_new_node,
    std::vector<std::pair<int, JsonValue>> initial_inputs
) {
    AuthoringEdit e;
    e.kind = Kind::AddNode;
    e.schema_id = std::move(schema_id);
    e.x = x;
    e.y = y;
    e.node_id = std::move(node_id);
    e.select_new_node = select_new_node;
    e.initial_inputs = std::move(initial_inputs);
    return e;
}

AuthoringEdit AuthoringEdit::make_add_image_viewer(const PortRef& source, double x, double y) {
    AuthoringEdit e;
    e.kind = Kind::AddImageViewer;
    e.source_node_id = source.node_id;
    e.source_output_id = source.port_id;
    e.source_direction = source.direction;
    e.x = x;
    e.y = y;
    return e;
}

AuthoringEdit AuthoringEdit::make_extract_input_value(std::string node_id, int input_id) {
    AuthoringEdit edit;
    edit.kind = Kind::ExtractInputValue;
    edit.target_node_id = std::move(node_id);
    edit.input_id = input_id;
    return edit;
}

AuthoringEdit AuthoringEdit::make_set_node_input(
    std::string node_id,
    int input_id,
    JsonValue value,
    uint64_t coalesce_id
) {
    AuthoringEdit e;
    e.kind = Kind::SetNodeInput;
    e.coalesce_id = coalesce_id;
    e.target_node_id = std::move(node_id);
    e.input_id = input_id;
    e.value = std::move(value);
    return e;
}

AuthoringEdit AuthoringEdit::make_clear_node_input(
    std::string node_id,
    int input_id,
    uint64_t coalesce_id
) {
    AuthoringEdit e;
    e.kind = Kind::SetNodeInput;
    e.coalesce_id = coalesce_id;
    e.target_node_id = std::move(node_id);
    e.input_id = input_id;
    e.value = std::nullopt;
    return e;
}

AuthoringEdit AuthoringEdit::make_clear_stored_path(std::string node_id, int input_id) {
    auto edit = make_clear_node_input(std::move(node_id), input_id);
    edit.kind = Kind::ClearStoredPath;
    return edit;
}

AuthoringEdit AuthoringEdit::make_reset_node_input(std::string node_id, int input_id) {
    AuthoringEdit e;
    e.kind = Kind::ResetNodeInput;
    e.target_node_id = std::move(node_id);
    e.input_id = input_id;
    return e;
}

AuthoringEdit AuthoringEdit::make_connect_ports(
    std::string source_node_id,
    int source_output_id,
    std::string target_node_id,
    int target_input_id,
    std::string edge_id
) {
    AuthoringEdit e;
    e.kind = Kind::ConnectPorts;
    e.source_node_id = std::move(source_node_id);
    e.source_output_id = source_output_id;
    e.source_direction = PortDirection::Output;
    e.target_node_id = std::move(target_node_id);
    e.input_id = target_input_id;
    e.target_direction = PortDirection::Input;
    e.edge_id = std::move(edge_id);
    return e;
}

AuthoringEdit AuthoringEdit::make_connect_ports(
    const PortRef& from,
    const PortRef& to,
    std::string edge_id
) {
    AuthoringEdit e;
    e.kind = Kind::ConnectPorts;
    e.source_node_id = from.node_id;
    e.source_output_id = from.port_id;
    e.source_direction = from.direction;
    e.target_node_id = to.node_id;
    e.input_id = to.port_id;
    e.target_direction = to.direction;
    e.edge_id = std::move(edge_id);
    return e;
}

AuthoringEdit AuthoringEdit::make_disconnect_edge(std::string edge_id) {
    AuthoringEdit e;
    e.kind = Kind::DisconnectEdge;
    e.edge_id = std::move(edge_id);
    return e;
}

AuthoringEdit AuthoringEdit::make_disconnect_input(std::string node_id, int input_id) {
    AuthoringEdit e;
    e.kind = Kind::DisconnectInput;
    e.target_node_id = std::move(node_id);
    e.input_id = input_id;
    return e;
}

AuthoringEdit AuthoringEdit::make_delete_nodes(
    std::vector<std::string> node_ids, std::vector<std::string> edge_ids
) {
    AuthoringEdit e;
    e.kind = Kind::DeleteNodes;
    e.node_ids = std::move(node_ids);
    e.edge_ids = std::move(edge_ids);
    return e;
}

std::optional<AuthoringEdit> AuthoringEdit::make_delete_selection(
    const GraphStore& store, std::span<const std::string> edge_ids
) {
    if (!store.has_selection()) {
        if (edge_ids.empty()) return std::nullopt;
        if (edge_ids.size() == 1u) return make_disconnect_edge(edge_ids.front());
    }
    return make_delete_nodes(store.selected_node_ids(), {edge_ids.begin(), edge_ids.end()});
}

AuthoringEdit AuthoringEdit::make_set_node_locked(std::string node_id, bool locked) {
    AuthoringEdit e;
    e.kind = Kind::SetNodeLocked;
    e.target_node_id = std::move(node_id);
    e.locked = locked;
    return e;
}

AuthoringEdit AuthoringEdit::make_set_node_property(
    std::string node_id, NodeAuthoringProperty property, JsonValue value, uint64_t coalesce_id
) {
    AuthoringEdit edit;
    edit.kind = Kind::SetNodeProperty;
    edit.coalesce_id = coalesce_id;
    edit.target_node_id = std::move(node_id);
    edit.property = property;
    edit.value = std::move(value);
    return edit;
}

AuthoringEdit AuthoringEdit::make_reset_node(std::string node_id, bool inputs, bool connections) {
    AuthoringEdit edit;
    edit.kind = Kind::ResetNode;
    edit.target_node_id = std::move(node_id);
    edit.reset_inputs = inputs;
    edit.reset_connections = connections;
    return edit;
}

AuthoringEdit AuthoringEdit::make_add_edge_breakpoint(
    std::string edge_id,
    double x,
    double y,
    std::string breakpoint_node_id,
    std::string left_edge_id,
    std::string right_edge_id
) {
    AuthoringEdit edit;
    edit.kind = Kind::AddEdgeBreakpoint;
    edit.edge_id = std::move(edge_id);
    edit.x = x;
    edit.y = y;
    edit.node_id = std::move(breakpoint_node_id);
    edit.left_edge_id = std::move(left_edge_id);
    edit.right_edge_id = std::move(right_edge_id);
    return edit;
}

AuthoringEdit AuthoringEdit::make_remove_edge_breakpoint(
    std::string breakpoint_node_id,
    std::string joined_edge_id
) {
    AuthoringEdit edit;
    edit.kind = Kind::RemoveEdgeBreakpoint;
    edit.target_node_id = std::move(breakpoint_node_id);
    edit.edge_id = std::move(joined_edge_id);
    return edit;
}

AuthoringEdit AuthoringEdit::make_insert_node_on_edge(
    std::string edge_id,
    std::string node_id,
    int target_input_id,
    int source_output_id,
    std::optional<std::pair<double, double>> new_position,
    std::string left_edge_id,
    std::string right_edge_id
) {
    AuthoringEdit edit;
    edit.kind = Kind::InsertNodeOnEdge;
    edit.edge_id = std::move(edge_id);
    edit.target_node_id = std::move(node_id);
    edit.input_id = target_input_id;
    edit.source_output_id = source_output_id;
    if (new_position.has_value()) {
        edit.has_position = true;
        edit.x = new_position->first;
        edit.y = new_position->second;
    }
    edit.left_edge_id = std::move(left_edge_id);
    edit.right_edge_id = std::move(right_edge_id);
    return edit;
}

AuthoringEdit AuthoringEdit::make_batch(std::vector<AuthoringEdit> edits, uint64_t coalesce_id) {
    AuthoringEdit e;
    e.kind = Kind::Batch;
    e.coalesce_id = coalesce_id;
    e.sub_edits = std::move(edits);
    return e;
}

AuthoringEdit AuthoringEdit::make_duplicate_nodes(
    std::vector<std::string> node_ids,
    bool include_inbound_edges,
    double offset_x,
    double offset_y,
    bool select_created,
    std::string deterministic_seed
) {
    AuthoringEdit e;
    e.kind = Kind::DuplicateNodes;
    e.node_ids = std::move(node_ids);
    e.include_inbound_edges = include_inbound_edges;
    e.x = offset_x;
    e.y = offset_y;
    e.select_new_node = select_created;
    e.deterministic_seed = std::move(deterministic_seed);
    return e;
}

AuthoringEdit AuthoringEdit::make_paste_clipboard_chain(
    std::string clipboard_json,
    double offset_x,
    double offset_y,
    bool select_created,
    std::string deterministic_seed
) {
    AuthoringEdit e;
    e.kind = Kind::PasteClipboardChain;
    e.clipboard_json = std::move(clipboard_json);
    e.x = offset_x;
    e.y = offset_y;
    e.select_new_node = select_created;
    e.deterministic_seed = std::move(deterministic_seed);
    return e;
}

JsonValue AuthoringEdit::to_json() const {
    JsonValue obj = JsonValue::make_object();
    if (coalesce_id != 0) {
        obj.set("coalesceId", static_cast<double>(coalesce_id));
    }
    switch (kind) {
        case Kind::AddNode: {
            obj.set("kind", "add_node");
            obj.set("schemaId", schema_id);
            if (!node_type.empty()) obj.set("nodeType", node_type);
            obj.set("x", x);
            obj.set("y", y);
            if (!node_id.empty()) obj.set("nodeId", node_id);
            obj.set("selectNewNode", select_new_node);
            if (initial_locked) obj.set("locked", true);
            if (!initial_inputs.empty()) {
                JsonValue arr = JsonValue::make_array();
                arr.as_array().reserve(initial_inputs.size());
                for (const auto& [iid, val] : initial_inputs) {
                    JsonValue entry = JsonValue::make_object();
                    entry.set("inputId", iid);
                    entry.set("value", val);
                    arr.as_array().push_back(std::move(entry));
                }
                obj.set("initialInputs", std::move(arr));
            }
            break;
        }
        case Kind::AddImageViewer:
            obj.set("kind", "add_image_viewer");
            obj.set("sourceNodeId", source_node_id);
            obj.set("sourceOutputId", source_output_id);
            obj.set("sourceDirection", direction_to_str(source_direction));
            obj.set("x", x);
            obj.set("y", y);
            break;
        case Kind::SetNodeInput:
            obj.set("kind", "set_node_input");
            obj.set("nodeId", target_node_id);
            obj.set("inputId", input_id);
            obj.set("value", value.has_value() ? *value : JsonValue(nullptr));
            break;
        case Kind::ResetNodeInput:
        case Kind::ClearStoredPath:
            obj.set("kind", kind == Kind::ResetNodeInput ? "reset_node_input" : "clear_stored_path");
            obj.set("nodeId", target_node_id);
            obj.set("inputId", input_id);
            break;
        case Kind::ExtractInputValue:
            obj.set("kind", "extract_input_value");
            obj.set("nodeId", target_node_id);
            obj.set("inputId", input_id);
            break;
        case Kind::ConnectPorts:
            obj.set("kind", "connect_ports");
            obj.set("sourceNodeId", source_node_id);
            obj.set("sourceOutputId", source_output_id);
            obj.set("sourceDirection", direction_to_str(source_direction));
            obj.set("targetNodeId", target_node_id);
            obj.set("targetInputId", input_id);
            obj.set("targetDirection", direction_to_str(target_direction));
            if (!edge_id.empty()) obj.set("edgeId", edge_id);
            break;
        case Kind::DisconnectEdge:
            obj.set("kind", "disconnect_edge");
            obj.set("edgeId", edge_id);
            break;
        case Kind::DisconnectInput:
            obj.set("kind", "disconnect_input");
            obj.set("nodeId", target_node_id);
            obj.set("inputId", input_id);
            break;
        case Kind::DeleteNodes: {
            obj.set("kind", "delete_nodes");
            JsonValue arr = JsonValue::make_array();
            arr.as_array().reserve(node_ids.size());
            for (const auto& id : node_ids) arr.as_array().emplace_back(id);
            obj.set("nodeIds", std::move(arr));
            if (!edge_ids.empty()) {
                JsonValue edge_arr = JsonValue::make_array();
                edge_arr.as_array().reserve(edge_ids.size());
                for (const auto& id : edge_ids) edge_arr.as_array().emplace_back(id);
                obj.set("edgeIds", std::move(edge_arr));
            }
            break;
        }
        case Kind::SetNodeLocked:
            obj.set("kind", "set_node_locked");
            obj.set("nodeId", target_node_id);
            obj.set("locked", locked);
            break;
        case Kind::SetNodeProperty:
            obj.set("kind", "set_node_property");
            obj.set("nodeId", target_node_id);
            obj.set("property", node_property_key(property));
            if (value) obj.set("value", *value);
            break;
        case Kind::ResetNode:
            obj.set("kind", "reset_node");
            obj.set("nodeId", target_node_id);
            obj.set("inputs", reset_inputs);
            obj.set("connections", reset_connections);
            break;
        case Kind::AddEdgeBreakpoint:
            obj.set("kind", "add_edge_breakpoint");
            obj.set("edgeId", edge_id);
            obj.set("x", x);
            obj.set("y", y);
            if (!node_id.empty()) obj.set("nodeId", node_id);
            if (!left_edge_id.empty()) obj.set("leftEdgeId", left_edge_id);
            if (!right_edge_id.empty()) obj.set("rightEdgeId", right_edge_id);
            break;
        case Kind::RemoveEdgeBreakpoint:
            obj.set("kind", "remove_edge_breakpoint");
            obj.set("nodeId", target_node_id);
            if (!edge_id.empty()) obj.set("edgeId", edge_id);
            break;
        case Kind::InsertNodeOnEdge:
            obj.set("kind", "insert_node_on_edge");
            obj.set("edgeId", edge_id);
            obj.set("nodeId", target_node_id);
            obj.set("targetInputId", input_id);
            obj.set("sourceOutputId", source_output_id);
            if (has_position) {
                obj.set("x", x);
                obj.set("y", y);
            }
            if (!left_edge_id.empty()) obj.set("leftEdgeId", left_edge_id);
            if (!right_edge_id.empty()) obj.set("rightEdgeId", right_edge_id);
            break;
        case Kind::Batch: {
            obj.set("kind", "batch");
            JsonValue arr = JsonValue::make_array();
            arr.as_array().reserve(sub_edits.size());
            for (const auto& sub : sub_edits) {
                arr.as_array().push_back(sub.to_json());
            }
            obj.set("edits", std::move(arr));
            break;
        }
        case Kind::DuplicateNodes: {
            obj.set("kind", "duplicate_nodes");
            JsonValue arr = JsonValue::make_array();
            arr.as_array().reserve(node_ids.size());
            for (const auto& id : node_ids) arr.as_array().emplace_back(id);
            obj.set("nodeIds", std::move(arr));
            obj.set("includeInboundEdges", include_inbound_edges);
            obj.set("offsetX", x);
            obj.set("offsetY", y);
            obj.set("selectCreated", select_new_node);
            if (!deterministic_seed.empty()) obj.set("deterministicSeed", deterministic_seed);
            break;
        }
        case Kind::PasteClipboardChain: {
            obj.set("kind", "paste_clipboard_chain");
            obj.set("clipboardJson", clipboard_json);
            obj.set("offsetX", x);
            obj.set("offsetY", y);
            obj.set("selectCreated", select_new_node);
            if (!deterministic_seed.empty()) obj.set("deterministicSeed", deterministic_seed);
            break;
        }
    }
    return obj;
}

namespace {

std::optional<AuthoringEdit> edit_from_json_impl(const JsonValue& json, int depth) {
    if (depth > kMaxBatchDepth) return std::nullopt;
    if (!json.is_object()) return std::nullopt;
    const JsonValue* kind_v = json.find("kind");
    if (!kind_v || !kind_v->is_string()) return std::nullopt;
    const std::string& k = kind_v->as_string();

    uint64_t cid = 0;
    if (const JsonValue* cv = json.find("coalesceId"); is_finite_json_number(cv) && cv->as_number() >= 0.0) {
        cid = static_cast<uint64_t>(cv->as_number());
    }

    if (k == "add_image_viewer") {
        const auto* node = json.find("sourceNodeId");
        const auto* output = json.find("sourceOutputId");
        const auto* direction = json.find("sourceDirection");
        const auto* x = json.find("x");
        const auto* y = json.find("y");
        if (!node || !node->is_string() || !is_finite_json_number(output) || !direction || !direction->is_string()
            || !is_finite_json_number(x) || !is_finite_json_number(y)) return std::nullopt;
        const double id = output->as_number();
        const auto port_direction = direction_from_str(direction->as_string());
        if (id < 0 || id > std::numeric_limits<int>::max() || std::trunc(id) != id || !port_direction) return std::nullopt;
        auto e = AuthoringEdit::make_add_image_viewer(
            {node->as_string(), static_cast<int>(id), *port_direction}, x->as_number(), y->as_number());
        e.coalesce_id = cid;
        return e;
    }

    if (k == "add_node") {
        const JsonValue* sid = json.find("schemaId");
        const JsonValue* x = json.find("x");
        const JsonValue* y = json.find("y");
        if (!sid || !sid->is_string() || !is_finite_json_number(x) || !is_finite_json_number(y)) {
            return std::nullopt;
        }
        AuthoringEdit e;
        e.kind = AuthoringEdit::Kind::AddNode;
        e.coalesce_id = cid;
        e.schema_id = sid->as_string();
        if (const JsonValue* nt = json.find("nodeType"); nt && nt->is_string()) e.node_type = nt->as_string();
        e.x = x->as_number();
        e.y = y->as_number();
        if (const JsonValue* nid = json.find("nodeId"); nid && nid->is_string()) e.node_id = nid->as_string();
        if (const JsonValue* sel = json.find("selectNewNode"); sel && sel->is_bool()) e.select_new_node = sel->as_bool();
        if (const JsonValue* lk = json.find("locked"); lk && lk->is_bool()) e.initial_locked = lk->as_bool();
        if (const JsonValue* inits = json.find("initialInputs"); inits && inits->is_array()) {
            for (const auto& item : inits->as_array()) {
                if (!item.is_object()) return std::nullopt;
                const JsonValue* iid = item.find("inputId");
                const JsonValue* val = item.find("value");
                if (!is_finite_json_number(iid) || !val) return std::nullopt;
                e.initial_inputs.emplace_back(static_cast<int>(iid->as_number()), *val);
            }
        }
        return e;
    }

    if (k == "set_node_input") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* iid = json.find("inputId");
        const JsonValue* val = json.find("value");
        if (!nid || !nid->is_string() || !is_finite_json_number(iid) || !val) return std::nullopt;
        AuthoringEdit e;
        e.kind = AuthoringEdit::Kind::SetNodeInput;
        e.coalesce_id = cid;
        e.target_node_id = nid->as_string();
        e.input_id = static_cast<int>(iid->as_number());
        if (!val->is_null()) e.value = *val;
        return e;
    }

    if (k == "reset_node_input") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* iid = json.find("inputId");
        if (!nid || !nid->is_string() || !is_finite_json_number(iid)) return std::nullopt;
        AuthoringEdit e = AuthoringEdit::make_reset_node_input(nid->as_string(), static_cast<int>(iid->as_number()));
        e.coalesce_id = cid;
        return e;
    }

    if (k == "clear_stored_path" || k == "extract_input_value") {
        const auto* node = json.find("nodeId");
        const auto* input = json.find("inputId");
        if (!node || !node->is_string() || !is_finite_json_number(input)) return std::nullopt;
        const double id = input->as_number();
        if (id < 0 || id > std::numeric_limits<int>::max() || std::trunc(id) != id) return std::nullopt;
        return k == "clear_stored_path" ? AuthoringEdit::make_clear_stored_path(node->as_string(), static_cast<int>(id))
            : AuthoringEdit::make_extract_input_value(node->as_string(), static_cast<int>(id));
    }

    if (k == "connect_ports") {
        const JsonValue* s_nid = json.find("sourceNodeId");
        const JsonValue* s_oid = json.find("sourceOutputId");
        const JsonValue* t_nid = json.find("targetNodeId");
        const JsonValue* t_iid = json.find("targetInputId");
        if (!s_nid || !s_nid->is_string() || !is_finite_json_number(s_oid)
            || !t_nid || !t_nid->is_string() || !is_finite_json_number(t_iid)) {
            return std::nullopt;
        }
        AuthoringEdit e;
        e.kind = AuthoringEdit::Kind::ConnectPorts;
        e.coalesce_id = cid;
        e.source_node_id = s_nid->as_string();
        e.source_output_id = static_cast<int>(s_oid->as_number());
        e.target_node_id = t_nid->as_string();
        e.input_id = static_cast<int>(t_iid->as_number());
        if (const JsonValue* sd = json.find("sourceDirection"); sd && sd->is_string()) {
            const auto d = direction_from_str(sd->as_string());
            if (!d.has_value()) return std::nullopt;
            e.source_direction = *d;
        }
        if (const JsonValue* td = json.find("targetDirection"); td && td->is_string()) {
            const auto d = direction_from_str(td->as_string());
            if (!d.has_value()) return std::nullopt;
            e.target_direction = *d;
        }
        if (const JsonValue* eid = json.find("edgeId"); eid && eid->is_string()) e.edge_id = eid->as_string();
        return e;
    }

    if (k == "disconnect_edge") {
        const JsonValue* eid = json.find("edgeId");
        if (!eid || !eid->is_string()) return std::nullopt;
        AuthoringEdit e = AuthoringEdit::make_disconnect_edge(eid->as_string());
        e.coalesce_id = cid;
        return e;
    }

    if (k == "disconnect_input") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* iid = json.find("inputId");
        if (!nid || !nid->is_string() || !is_finite_json_number(iid)) return std::nullopt;
        AuthoringEdit e = AuthoringEdit::make_disconnect_input(nid->as_string(), static_cast<int>(iid->as_number()));
        e.coalesce_id = cid;
        return e;
    }

    if (k == "delete_nodes") {
        const JsonValue* ids = json.find("nodeIds");
        if (!ids || !ids->is_array()) return std::nullopt;
        std::vector<std::string> list;
        list.reserve(ids->as_array().size());
        for (const auto& item : ids->as_array()) {
            if (!item.is_string()) return std::nullopt;
            list.push_back(item.as_string());
        }
        std::vector<std::string> edges;
        if (const auto* edge_ids = json.find("edgeIds")) {
            if (!edge_ids->is_array()) return std::nullopt;
            edges.reserve(edge_ids->as_array().size());
            for (const auto& item : edge_ids->as_array()) {
                if (!item.is_string()) return std::nullopt;
                edges.push_back(item.as_string());
            }
        }
        AuthoringEdit e = AuthoringEdit::make_delete_nodes(std::move(list), std::move(edges));
        e.coalesce_id = cid;
        return e;
    }

    if (k == "set_node_locked") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* lk = json.find("locked");
        if (!nid || !nid->is_string() || !lk || !lk->is_bool()) return std::nullopt;
        AuthoringEdit e = AuthoringEdit::make_set_node_locked(nid->as_string(), lk->as_bool());
        e.coalesce_id = cid;
        return e;
    }

    if (k == "set_node_property") {
        const auto* nid = json.find("nodeId");
        const auto property = parse_node_property(json.find("property"));
        const auto* value = json.find("value");
        if (!nid || !nid->is_string() || !property || *property == NodeAuthoringProperty::Inputs
            || !value || !valid_node_property(*property, *value)) {
            return std::nullopt;
        }
        return AuthoringEdit::make_set_node_property(nid->as_string(), *property, *value, cid);
    }

    if (k == "reset_node") {
        const auto* nid = json.find("nodeId");
        const auto* inputs = json.find("inputs");
        const auto* connections = json.find("connections");
        if (!nid || !nid->is_string() || !inputs || !inputs->is_bool() || !connections || !connections->is_bool()) {
            return std::nullopt;
        }
        return AuthoringEdit::make_reset_node(nid->as_string(), inputs->as_bool(), connections->as_bool());
    }

    if (k == "add_edge_breakpoint") {
        const JsonValue* eid = json.find("edgeId");
        const JsonValue* x = json.find("x");
        const JsonValue* y = json.find("y");
        if (!eid || !eid->is_string() || !is_finite_json_number(x) || !is_finite_json_number(y)) {
            return std::nullopt;
        }
        std::string bp_id;
        std::string left_id;
        std::string right_id;
        if (const JsonValue* v = json.find("nodeId"); v && v->is_string()) bp_id = v->as_string();
        if (const JsonValue* v = json.find("leftEdgeId"); v && v->is_string()) left_id = v->as_string();
        if (const JsonValue* v = json.find("rightEdgeId"); v && v->is_string()) right_id = v->as_string();
        AuthoringEdit e = AuthoringEdit::make_add_edge_breakpoint(
            eid->as_string(), x->as_number(), y->as_number(), std::move(bp_id), std::move(left_id), std::move(right_id)
        );
        e.coalesce_id = cid;
        return e;
    }

    if (k == "remove_edge_breakpoint") {
        const JsonValue* nid = json.find("nodeId");
        if (!nid || !nid->is_string()) return std::nullopt;
        std::string joined_id;
        if (const JsonValue* v = json.find("edgeId"); v && v->is_string()) joined_id = v->as_string();
        AuthoringEdit e = AuthoringEdit::make_remove_edge_breakpoint(nid->as_string(), std::move(joined_id));
        e.coalesce_id = cid;
        return e;
    }

    if (k == "insert_node_on_edge") {
        const JsonValue* eid = json.find("edgeId");
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* iid = json.find("targetInputId");
        const JsonValue* oid = json.find("sourceOutputId");
        if (!eid || !eid->is_string() || !nid || !nid->is_string()
            || !is_finite_json_number(iid) || !is_finite_json_number(oid)) {
            return std::nullopt;
        }
        std::optional<std::pair<double, double>> pos;
        const JsonValue* xv = json.find("x");
        const JsonValue* yv = json.find("y");
        if (xv || yv) {
            if (!is_finite_json_number(xv) || !is_finite_json_number(yv)) return std::nullopt;
            pos = std::make_pair(xv->as_number(), yv->as_number());
        }
        std::string left_id;
        std::string right_id;
        if (const JsonValue* v = json.find("leftEdgeId"); v && v->is_string()) left_id = v->as_string();
        if (const JsonValue* v = json.find("rightEdgeId"); v && v->is_string()) right_id = v->as_string();
        AuthoringEdit e = AuthoringEdit::make_insert_node_on_edge(
            eid->as_string(),
            nid->as_string(),
            static_cast<int>(iid->as_number()),
            static_cast<int>(oid->as_number()),
            pos,
            std::move(left_id),
            std::move(right_id)
        );
        e.coalesce_id = cid;
        return e;
    }

    if (k == "batch") {
        const JsonValue* edits_v = json.find("edits");
        if (!edits_v || !edits_v->is_array()) return std::nullopt;
        std::vector<AuthoringEdit> subs;
        subs.reserve(edits_v->as_array().size());
        for (const auto& item : edits_v->as_array()) {
            auto parsed = edit_from_json_impl(item, depth + 1);
            if (!parsed.has_value()) return std::nullopt;
            subs.push_back(std::move(*parsed));
        }
        return AuthoringEdit::make_batch(std::move(subs), cid);
    }

    if (k == "duplicate_nodes") {
        const JsonValue* ids = json.find("nodeIds");
        if (!ids || !ids->is_array()) return std::nullopt;
        std::vector<std::string> list;
        list.reserve(ids->as_array().size());
        for (const auto& item : ids->as_array()) {
            if (!item.is_string()) return std::nullopt;
            list.push_back(item.as_string());
        }
        bool include_in = false;
        double ox = kDefaultDuplicateOffsetX;
        double oy = kDefaultDuplicateOffsetY;
        bool sel = true;
        std::string seed;
        if (const JsonValue* v = json.find("includeInboundEdges"); v && v->is_bool()) include_in = v->as_bool();
        if (const JsonValue* v = json.find("offsetX"); is_finite_json_number(v)) ox = v->as_number();
        if (const JsonValue* v = json.find("offsetY"); is_finite_json_number(v)) oy = v->as_number();
        if (const JsonValue* v = json.find("selectCreated"); v && v->is_bool()) sel = v->as_bool();
        if (const JsonValue* v = json.find("deterministicSeed"); v && v->is_string()) seed = v->as_string();
        AuthoringEdit e = AuthoringEdit::make_duplicate_nodes(std::move(list), include_in, ox, oy, sel, std::move(seed));
        e.coalesce_id = cid;
        return e;
    }

    if (k == "paste_clipboard_chain") {
        const JsonValue* raw = json.find("clipboardJson");
        if (!raw || !raw->is_string()) return std::nullopt;
        double ox = kDefaultDuplicateOffsetX;
        double oy = kDefaultDuplicateOffsetY;
        bool sel = true;
        std::string seed;
        if (const JsonValue* v = json.find("offsetX"); is_finite_json_number(v)) ox = v->as_number();
        if (const JsonValue* v = json.find("offsetY"); is_finite_json_number(v)) oy = v->as_number();
        if (const JsonValue* v = json.find("selectCreated"); v && v->is_bool()) sel = v->as_bool();
        if (const JsonValue* v = json.find("deterministicSeed"); v && v->is_string()) seed = v->as_string();
        AuthoringEdit e = AuthoringEdit::make_paste_clipboard_chain(raw->as_string(), ox, oy, sel, std::move(seed));
        e.coalesce_id = cid;
        return e;
    }

    return std::nullopt;
}

} // namespace

std::optional<AuthoringEdit> AuthoringEdit::from_json(const JsonValue& json) {
    return edit_from_json_impl(json, 0);
}

// ---------------------------------------------------------------------------
// AuthoringStep & AuthoringTransaction inversion, coalescing, serialization
// ---------------------------------------------------------------------------

AuthoringStep AuthoringStep::inverted() const {
    AuthoringStep inv = *this;
    switch (kind) {
        case Kind::InsertNode:
            inv.kind = Kind::RemoveNode;
            break;
        case Kind::RemoveNode:
            inv.kind = Kind::InsertNode;
            break;
        case Kind::InsertEdge:
            inv.kind = Kind::RemoveEdge;
            break;
        case Kind::RemoveEdge:
            inv.kind = Kind::InsertEdge;
            break;
        case Kind::SetNodeInput:
            std::swap(inv.had_old_value, inv.has_new_value);
            std::swap(inv.old_value, inv.new_value);
            std::swap(inv.old_raw_had_data, inv.new_raw_had_data);
            std::swap(inv.old_raw_had_input_data, inv.new_raw_had_input_data);
            std::swap(inv.old_key_index, inv.new_key_index);
            std::swap(inv.old_raw_key_index, inv.new_raw_key_index);
            break;
        case Kind::SetNodeSelected:
            std::swap(inv.old_selected, inv.new_selected);
            break;
        case Kind::SetNodeLocked:
            std::swap(inv.old_locked, inv.new_locked);
            std::swap(inv.old_raw_had_data, inv.new_raw_had_data);
            std::swap(inv.old_raw_had_is_locked, inv.new_raw_had_is_locked);
            std::swap(inv.old_raw_is_locked, inv.new_raw_is_locked);
            std::swap(inv.old_raw_key_index, inv.new_raw_key_index);
            break;
        case Kind::SetNodeProperty:
            std::swap(inv.old_value, inv.new_value);
            std::swap(inv.old_raw_property, inv.new_raw_property);
            std::swap(inv.old_raw_key_index, inv.new_raw_key_index);
            break;
        case Kind::MoveNode:
            std::swap(inv.old_x, inv.new_x);
            std::swap(inv.old_y, inv.new_y);
            std::swap(inv.old_position_dirty, inv.new_position_dirty);
            break;
    }
    return inv;
}

JsonValue AuthoringStep::to_json() const {
    JsonValue obj = JsonValue::make_object();
    switch (kind) {
        case Kind::InsertNode:
            obj.set("kind", "insert_node");
            obj.set("index", static_cast<double>(index));
            obj.set("node", node_record_to_json(node));
            if (restore_exact) obj.set("restoreExact", true);
            break;
        case Kind::RemoveNode:
            obj.set("kind", "remove_node");
            obj.set("index", static_cast<double>(index));
            obj.set("node", node_record_to_json(node));
            if (restore_exact) obj.set("restoreExact", true);
            break;
        case Kind::InsertEdge:
            obj.set("kind", "insert_edge");
            obj.set("index", static_cast<double>(index));
            obj.set("edge", edge_record_to_json(edge));
            if (restore_exact) obj.set("restoreExact", true);
            break;
        case Kind::RemoveEdge:
            obj.set("kind", "remove_edge");
            obj.set("index", static_cast<double>(index));
            obj.set("edge", edge_record_to_json(edge));
            if (restore_exact) obj.set("restoreExact", true);
            break;
        case Kind::SetNodeInput:
            obj.set("kind", "set_node_input");
            obj.set("nodeId", node_id);
            obj.set("inputId", input_id);
            obj.set("hadOldValue", had_old_value);
            if (had_old_value) obj.set("oldValue", old_value);
            obj.set("hasNewValue", has_new_value);
            if (has_new_value) obj.set("newValue", new_value);
            obj.set("oldRawHadData", old_raw_had_data);
            obj.set("newRawHadData", new_raw_had_data);
            obj.set("oldRawHadInputData", old_raw_had_input_data);
            obj.set("newRawHadInputData", new_raw_had_input_data);
            if (old_key_index.has_value()) obj.set("oldKeyIndex", static_cast<double>(*old_key_index));
            if (new_key_index.has_value()) obj.set("newKeyIndex", static_cast<double>(*new_key_index));
            if (old_raw_key_index.has_value()) obj.set("oldRawKeyIndex", static_cast<double>(*old_raw_key_index));
            if (new_raw_key_index.has_value()) obj.set("newRawKeyIndex", static_cast<double>(*new_raw_key_index));
            break;
        case Kind::SetNodeSelected:
            obj.set("kind", "set_node_selected");
            obj.set("nodeId", node_id);
            obj.set("oldSelected", old_selected);
            obj.set("newSelected", new_selected);
            break;
        case Kind::SetNodeLocked:
            obj.set("kind", "set_node_locked");
            obj.set("nodeId", node_id);
            obj.set("oldLocked", old_locked);
            obj.set("newLocked", new_locked);
            obj.set("oldRawHadData", old_raw_had_data);
            obj.set("newRawHadData", new_raw_had_data);
            obj.set("oldRawHadIsLocked", old_raw_had_is_locked);
            obj.set("newRawHadIsLocked", new_raw_had_is_locked);
            obj.set("oldRawIsLocked", old_raw_is_locked);
            obj.set("newRawIsLocked", new_raw_is_locked);
            if (old_raw_key_index.has_value()) obj.set("oldRawKeyIndex", static_cast<double>(*old_raw_key_index));
            if (new_raw_key_index.has_value()) obj.set("newRawKeyIndex", static_cast<double>(*new_raw_key_index));
            break;
        case Kind::SetNodeProperty:
            obj.set("kind", "set_node_property");
            obj.set("nodeId", node_id);
            obj.set("property", node_property_key(property));
            obj.set("oldValue", old_value);
            obj.set("newValue", new_value);
            if (old_raw_key_index) {
                obj.set("oldRawKeyIndex", static_cast<double>(*old_raw_key_index));
                obj.set("oldRawValue", old_raw_property);
            }
            if (new_raw_key_index) {
                obj.set("newRawKeyIndex", static_cast<double>(*new_raw_key_index));
                obj.set("newRawValue", new_raw_property);
            }
            break;
        case Kind::MoveNode:
            obj.set("kind", "move_node");
            obj.set("nodeId", node_id);
            obj.set("oldX", old_x);
            obj.set("oldY", old_y);
            obj.set("newX", new_x);
            obj.set("newY", new_y);
            obj.set("oldPositionDirty", old_position_dirty);
            obj.set("newPositionDirty", new_position_dirty);
            break;
    }
    return obj;
}

std::optional<AuthoringStep> AuthoringStep::from_json(const JsonValue& json) {
    if (!json.is_object()) return std::nullopt;
    const JsonValue* kind_v = json.find("kind");
    if (!kind_v || !kind_v->is_string()) return std::nullopt;
    const std::string& k = kind_v->as_string();

    if (k == "insert_node" || k == "remove_node") {
        const JsonValue* idx_v = json.find("index");
        const JsonValue* node_v = json.find("node");
        if (!is_finite_json_number(idx_v) || idx_v->as_number() < 0.0 || !node_v) return std::nullopt;
        auto node = node_record_from_json(*node_v);
        if (!node.has_value()) return std::nullopt;
        AuthoringStep st;
        st.kind = (k == "insert_node") ? Kind::InsertNode : Kind::RemoveNode;
        st.index = static_cast<size_t>(idx_v->as_number());
        st.node = std::move(*node);
        if (const JsonValue* re = json.find("restoreExact"); re && re->is_bool()) {
            st.restore_exact = re->as_bool();
        }
        return st;
    }

    if (k == "insert_edge" || k == "remove_edge") {
        const JsonValue* idx_v = json.find("index");
        const JsonValue* edge_v = json.find("edge");
        if (!is_finite_json_number(idx_v) || idx_v->as_number() < 0.0 || !edge_v) return std::nullopt;
        auto edge = edge_record_from_json(*edge_v);
        if (!edge.has_value()) return std::nullopt;
        AuthoringStep st;
        st.kind = (k == "insert_edge") ? Kind::InsertEdge : Kind::RemoveEdge;
        st.index = static_cast<size_t>(idx_v->as_number());
        st.edge = std::move(*edge);
        if (const JsonValue* re = json.find("restoreExact"); re && re->is_bool()) {
            st.restore_exact = re->as_bool();
        }
        return st;
    }

    if (k == "set_node_input") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* iid = json.find("inputId");
        const JsonValue* ho = json.find("hadOldValue");
        const JsonValue* hn = json.find("hasNewValue");
        if (!nid || !nid->is_string() || !is_finite_json_number(iid)
            || !ho || !ho->is_bool() || !hn || !hn->is_bool()) {
            return std::nullopt;
        }
        AuthoringStep st;
        st.kind = Kind::SetNodeInput;
        st.node_id = nid->as_string();
        st.input_id = static_cast<int>(iid->as_number());
        st.had_old_value = ho->as_bool();
        st.has_new_value = hn->as_bool();
        if (st.had_old_value) {
            const JsonValue* ov = json.find("oldValue");
            if (!ov) return std::nullopt;
            st.old_value = *ov;
        }
        if (st.has_new_value) {
            const JsonValue* nv = json.find("newValue");
            if (!nv) return std::nullopt;
            st.new_value = *nv;
        }
        if (const JsonValue* v = json.find("oldRawHadData"); v && v->is_bool()) st.old_raw_had_data = v->as_bool();
        if (const JsonValue* v = json.find("newRawHadData"); v && v->is_bool()) st.new_raw_had_data = v->as_bool();
        if (const JsonValue* v = json.find("oldRawHadInputData"); v && v->is_bool()) st.old_raw_had_input_data = v->as_bool();
        if (const JsonValue* v = json.find("newRawHadInputData"); v && v->is_bool()) st.new_raw_had_input_data = v->as_bool();
        if (const JsonValue* v = json.find("oldKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.old_key_index = static_cast<size_t>(v->as_number());
        }
        if (const JsonValue* v = json.find("newKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.new_key_index = static_cast<size_t>(v->as_number());
        }
        if (const JsonValue* v = json.find("oldRawKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.old_raw_key_index = static_cast<size_t>(v->as_number());
        }
        if (const JsonValue* v = json.find("newRawKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.new_raw_key_index = static_cast<size_t>(v->as_number());
        }
        return st;
    }

    if (k == "set_node_selected") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* os = json.find("oldSelected");
        const JsonValue* ns = json.find("newSelected");
        if (!nid || !nid->is_string() || !os || !os->is_bool() || !ns || !ns->is_bool()) {
            return std::nullopt;
        }
        AuthoringStep st;
        st.kind = Kind::SetNodeSelected;
        st.node_id = nid->as_string();
        st.old_selected = os->as_bool();
        st.new_selected = ns->as_bool();
        return st;
    }

    if (k == "set_node_property") {
        const auto* nid = json.find("nodeId");
        const auto property = parse_node_property(json.find("property"));
        const auto* old_value = json.find("oldValue");
        const auto* new_value = json.find("newValue");
        if (!nid || !nid->is_string() || !property || !old_value || !new_value
            || !valid_node_property(*property, *old_value) || !valid_node_property(*property, *new_value)) {
            return std::nullopt;
        }
        AuthoringStep step;
        step.kind = Kind::SetNodeProperty;
        step.node_id = nid->as_string();
        step.property = *property;
        step.old_value = *old_value;
        step.new_value = *new_value;
        auto read_raw = [&](const char* index_key, const char* value_key, auto& index, auto& raw) {
            if (const auto* stored_index = json.find(index_key)) {
                const auto* stored_value = json.find(value_key);
                if (!is_finite_json_number(stored_index) || stored_index->as_number() < 0 || !stored_value) return false;
                const auto parsed = stored_index->as_int64(-1);
                if (parsed < 0) return false;
                index = static_cast<size_t>(parsed);
                raw = *stored_value;
            }
            return true;
        };
        if (!read_raw("oldRawKeyIndex", "oldRawValue", step.old_raw_key_index, step.old_raw_property)
            || !read_raw("newRawKeyIndex", "newRawValue", step.new_raw_key_index, step.new_raw_property)) {
            return std::nullopt;
        }
        return step;
    }

    if (k == "set_node_locked") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* ol = json.find("oldLocked");
        const JsonValue* nl = json.find("newLocked");
        if (!nid || !nid->is_string() || !ol || !ol->is_bool() || !nl || !nl->is_bool()) {
            return std::nullopt;
        }
        AuthoringStep st;
        st.kind = Kind::SetNodeLocked;
        st.node_id = nid->as_string();
        st.old_locked = ol->as_bool();
        st.new_locked = nl->as_bool();
        if (const JsonValue* v = json.find("oldRawHadData"); v && v->is_bool()) st.old_raw_had_data = v->as_bool();
        if (const JsonValue* v = json.find("newRawHadData"); v && v->is_bool()) st.new_raw_had_data = v->as_bool();
        if (const JsonValue* v = json.find("oldRawHadIsLocked"); v && v->is_bool()) st.old_raw_had_is_locked = v->as_bool();
        if (const JsonValue* v = json.find("newRawHadIsLocked"); v && v->is_bool()) st.new_raw_had_is_locked = v->as_bool();
        if (const JsonValue* v = json.find("oldRawIsLocked"); v && v->is_bool()) st.old_raw_is_locked = v->as_bool();
        if (const JsonValue* v = json.find("newRawIsLocked"); v && v->is_bool()) st.new_raw_is_locked = v->as_bool();
        if (const JsonValue* v = json.find("oldRawKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.old_raw_key_index = static_cast<size_t>(v->as_number());
        }
        if (const JsonValue* v = json.find("newRawKeyIndex"); is_finite_json_number(v) && v->as_number() >= 0.0) {
            st.new_raw_key_index = static_cast<size_t>(v->as_number());
        }
        return st;
    }

    if (k == "move_node") {
        const JsonValue* nid = json.find("nodeId");
        const JsonValue* ox = json.find("oldX");
        const JsonValue* oy = json.find("oldY");
        const JsonValue* nx = json.find("newX");
        const JsonValue* ny = json.find("newY");
        if (!nid || !nid->is_string()
            || !is_finite_json_number(ox) || !is_finite_json_number(oy)
            || !is_finite_json_number(nx) || !is_finite_json_number(ny)) {
            return std::nullopt;
        }
        AuthoringStep st;
        st.kind = Kind::MoveNode;
        st.node_id = nid->as_string();
        st.old_x = ox->as_number();
        st.old_y = oy->as_number();
        st.new_x = nx->as_number();
        st.new_y = ny->as_number();
        if (const JsonValue* v = json.find("oldPositionDirty"); v && v->is_bool()) st.old_position_dirty = v->as_bool();
        if (const JsonValue* v = json.find("newPositionDirty"); v && v->is_bool()) st.new_position_dirty = v->as_bool();
        return st;
    }

    return std::nullopt;
}

AuthoringTransaction AuthoringTransaction::inverted() const {
    AuthoringTransaction inv;
    inv.coalesce_id = 0;
    inv.steps.reserve(steps.size());
    for (size_t rev = steps.size(); rev > 0; --rev) {
        inv.steps.push_back(steps[rev - 1].inverted());
    }
    return inv;
}

bool AuthoringTransaction::try_coalesce_with(const AuthoringTransaction& next) {
    if (coalesce_id == 0 || coalesce_id != next.coalesce_id || steps.empty() || next.steps.empty()) {
        return false;
    }
    if (steps.size() == 1 && next.steps.size() == 1
        && steps[0].kind == AuthoringStep::Kind::SetNodeInput
        && next.steps[0].kind == AuthoringStep::Kind::SetNodeInput) {
        AuthoringStep& cur = steps[0];
        const AuthoringStep& nxt = next.steps[0];
        if (cur.node_id != nxt.node_id || cur.input_id != nxt.input_id) {
            return false;
        }
        cur.has_new_value = nxt.has_new_value;
        cur.new_value = nxt.new_value;
        cur.new_raw_had_data = nxt.new_raw_had_data;
        cur.new_raw_had_input_data = nxt.new_raw_had_input_data;
        cur.new_key_index = nxt.new_key_index;
        cur.new_raw_key_index = nxt.new_raw_key_index;
        const bool is_noop =
            cur.had_old_value == cur.has_new_value
            && (!cur.had_old_value || cur.old_value == cur.new_value)
            && cur.old_raw_had_data == cur.new_raw_had_data
            && cur.old_raw_had_input_data == cur.new_raw_had_input_data
            && cur.old_key_index == cur.new_key_index
            && cur.old_raw_key_index == cur.new_raw_key_index;
        if (is_noop) {
            steps.clear();
        }
        return true;
    }

    // Coalesce consecutive same-node SetNodeProperty transactions (e.g. live Note resize drag
    // updating data.nodeWidth and data.inputHeight under one coalesce_id).
    const std::string& target_node = steps[0].node_id;
    auto all_same_node_props = [&](const std::vector<AuthoringStep>& list) noexcept {
        for (const auto& st : list) {
            if (st.kind != AuthoringStep::Kind::SetNodeProperty || st.node_id != target_node) {
                return false;
            }
        }
        return true;
    };
    if (!all_same_node_props(steps) || !all_same_node_props(next.steps)) {
        return false;
    }

    for (const auto& nxt : next.steps) {
        bool merged_step = false;
        for (auto& cur : steps) {
            if (cur.property == nxt.property) {
                cur.new_value = nxt.new_value;
                cur.new_raw_key_index = nxt.new_raw_key_index;
                cur.new_raw_property = nxt.new_raw_property;
                merged_step = true;
                break;
            }
        }
        if (!merged_step) {
            steps.push_back(nxt);
        }
    }
    std::erase_if(steps, [](const AuthoringStep& st) {
        return st.old_value == st.new_value
            && st.old_raw_key_index == st.new_raw_key_index
            && (!st.old_raw_key_index.has_value() || st.old_raw_property == st.new_raw_property);
    });
    return true;
}

JsonValue AuthoringTransaction::to_json() const {
    JsonValue obj = JsonValue::make_object();
    if (coalesce_id != 0) {
        obj.set("coalesceId", static_cast<double>(coalesce_id));
    }
    JsonValue arr = JsonValue::make_array();
    arr.as_array().reserve(steps.size());
    for (const auto& step : steps) {
        arr.as_array().push_back(step.to_json());
    }
    obj.set("steps", std::move(arr));
    return obj;
}

std::optional<AuthoringTransaction> AuthoringTransaction::from_json(const JsonValue& json) {
    if (!json.is_object()) return std::nullopt;
    const JsonValue* steps_v = json.find("steps");
    if (!steps_v || !steps_v->is_array()) return std::nullopt;

    AuthoringTransaction tx;
    if (const JsonValue* cid = json.find("coalesceId"); is_finite_json_number(cid) && cid->as_number() >= 0.0) {
        tx.coalesce_id = static_cast<uint64_t>(cid->as_number());
    }
    tx.steps.reserve(steps_v->as_array().size());
    for (const auto& item : steps_v->as_array()) {
        auto parsed = AuthoringStep::from_json(item);
        if (!parsed.has_value()) return std::nullopt;
        tx.steps.push_back(std::move(*parsed));
    }
    return tx;
}

// ---------------------------------------------------------------------------
// Public execution entry points
// ---------------------------------------------------------------------------

void reconcile_dependent_dropdowns(
    std::span<NodeRecord> nodes,
    std::span<const size_t> candidates,
    const SchemaCatalog& catalog,
    ConnectionTypes& types,
    AuthoringTransaction* transaction
) {
    struct Correction {
        size_t node_index;
        int input_id;
        const JsonValue* value;
    };
    std::vector<Correction> corrections;
    std::unordered_set<size_t> checked;
    for (const size_t node_index : candidates) {
        if (candidates.size() > 1u && !checked.insert(node_index).second) continue;
        const auto& node = nodes[node_index];
        const auto* schema = catalog.find(node.schema_id);
        if (!schema || schema->dependent_dropdown_layouts.empty()) continue;

        const auto test_condition = [&](const InputCondition& condition) {
            return evaluate_input_condition_state(condition, *schema, node.input_data, types, node_index);
        };

        for (const size_t row : schema->dependent_dropdown_layouts) {
            const auto& layout = schema->cached_input_layout[row];
            const auto& input = schema->inputs[layout.input_index];
            const auto* value = resolve_effective_input_value(*schema, node.input_data, input.id);
            const auto* selected = value ? find_dropdown_option(input, *value) : nullptr;
            if (!selected || !selected->condition
                || test_condition(*selected->condition) != InputConditionState::Inactive) continue;

            // CollapsedNode keeps its input widgets mounted. Check the conditional ancestors.
            const auto groups = std::span(schema->flattened_conditions).subspan(layout.cond_begin, layout.cond_count);
            if (std::ranges::any_of(groups, [&](const auto& group) {
                return group.from_conditional_group
                    && test_condition(group.condition) != InputConditionState::Active;
            })) continue;

            // condition.ts fails a type condition only on disjoint types, and the run request's repair counts an
            // undecided option as available: the chain takes the same first option the run would.
            for (const auto& option : input.options) {
                const auto state = option.condition ? test_condition(*option.condition) : InputConditionState::Active;
                if (state != InputConditionState::Inactive) {
                    if (option.value != *value) corrections.push_back({node_index, input.id, &option.value});
                    break;
                }
            }
        }
    }
    for (const auto& correction : corrections) {
        auto& node = nodes[correction.node_index];
        auto step = make_set_input_step_from_record(node, correction.input_id, true, *correction.value);
        apply_set_node_input_to_record(node, step);
        if (transaction) transaction->steps.push_back(std::move(step));
    }
}

bool can_extract_input_value(const GraphStore& store, const SchemaCatalog& catalog,
                             std::string_view node_id, int input_id) {
    return store.envelope().can_edit_and_save()
        && find_input_value_extraction(store.nodes(), catalog, node_id, input_id).has_value()
        && !has_wire_to_input(store.edges(), node_id, input_id);
}

AuthoringApplyResult apply_authoring_edit(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringEdit& edit,
    const SchemaCatalog& catalog,
    const GraphStore* current_store
) {
    return apply_edit_impl(nodes, edges, edit, catalog, 0, ConnectionTypeBasis::Current, current_store);
}

AuthoringApplyResult apply_paste_clipboard_chain(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    std::string_view utf8_json,
    const ClipboardPastePlacement& placement,
    bool select_created,
    std::string_view deterministic_seed,
    const SchemaCatalog* catalog,
    bool complete_catalog
) {
    AuthoringApplyResult res;
    ParsedClipboardChain parsed = parse_clipboard_chain_json_impl(utf8_json, catalog, complete_catalog);
    if (!parsed.ok) {
        res.error = std::move(parsed.error);
        return res;
    }
    if (parsed.nodes.empty()) {
        res.ok = true;
        res.clipboard_warnings = std::move(parsed.warnings);
        return res;
    }

    auto [offset_x, offset_y] = placement.offset;
    if (placement.target_world_pos.has_value()) {
        double min_x = 0.0;
        double min_y = 0.0;
        double max_x = 0.0;
        double max_y = 0.0;
        compute_parsed_clipboard_bounds(parsed.nodes, nullptr, &nodes, min_x, min_y, max_x, max_y);
        offset_x = placement.target_world_pos->first - min_x;
        offset_y = placement.target_world_pos->second - min_y;
    }

    AuthoringApplyResult planned = plan_remap_and_insert_subgraph(
        nodes,
        edges,
        parsed.nodes,
        parsed.edges,
        {},
        offset_x,
        offset_y,
        select_created,
        deterministic_seed,
        /*edges_prevalidated=*/true
    );
    planned.clipboard_warnings = std::move(parsed.warnings);
    if (!planned.ok || !planned.changed) {
        return planned;
    }
    for (const auto& step : planned.transaction.steps) {
        execute_step_unchecked(nodes, edges, step);
    }
    return planned;
}

AuthoringApplyResult apply_authoring_transaction(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringTransaction& tx,
    TransactionReplayMode mode
) {
    AuthoringApplyResult res;
    if (tx.steps.empty()) {
        res.ok = true;
        res.changed = false;
        return res;
    }

    if (is_transaction_already_applied(nodes, edges, tx)) {
        res.ok = true;
        res.changed = false;
        res.transaction = tx;
        return res;
    }

    std::vector<AuthoringStep> executed;
    executed.reserve(tx.steps.size());

    for (const auto& step : tx.steps) {
        std::string err;
        size_t resolved_idx = step.index;
        if (!validate_step_for_forward_apply(nodes, edges, step, mode, err, resolved_idx)) {
            rollback_executed_steps(nodes, edges, executed);
            res.ok = false;
            res.changed = false;
            res.error = std::move(err);
            return res;
        }

        AuthoringStep applied_step = step;
        applied_step.index = resolved_idx;
        execute_step_unchecked(nodes, edges, applied_step);
        executed.push_back(std::move(applied_step));
    }

    res.ok = true;
    res.changed = true;
    res.transaction.coalesce_id = tx.coalesce_id;
    res.transaction.steps = std::move(executed);
    return res;
}

} // namespace cn::app
