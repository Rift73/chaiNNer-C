#include "core/editor_chain.hpp"

#include "authoring/graph_authoring.hpp"
#include "authoring/input_values.hpp"
#include "core/connection_types.hpp"
#include "core/migrations.hpp"
#include "core/save_file.hpp"
#include "core/schema_catalog.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <unordered_set>
#include <utility>

namespace cn::app {

// EditorChain's declared ports, first incoming edge, and saved-order cycle removal.
// Run may additionally scope the graph and replace connections with input overrides.
std::vector<ProjectedEditorEdge> project_editor_edges(
    std::span<const EdgeRecord> raw_edges,
    const std::unordered_map<std::string_view, size_t>& node_index_by_id,
    std::span<const NodeSchema* const> opt_schemas,
    std::vector<DroppedEditorEdge>& out_dropped,
    EdgeProjectionPurpose purpose,
    const InputOverridesByNode& overrides,
    const std::vector<uint8_t>* scope
) {
    out_dropped.clear();
    if (raw_edges.empty()) return {};

    constexpr int kFirstVapourSynthParameterInputId = 1000; // catalog.py FIRST_INPUT_ID
    std::vector<ProjectedEditorEdge> fitting;
    fitting.reserve(raw_edges.size());
    std::unordered_set<EditorPortKey, EditorPortKeyHash> connected_targets;
    connected_targets.reserve(raw_edges.size());

    auto schema_display = [&](size_t idx) -> std::string {
        const NodeSchema* s = opt_schemas[idx];
        if (!s) return "node";
        return s->name.empty() ? s->schema_id : s->name;
    };

    for (size_t record_index = 0; record_index < raw_edges.size(); ++record_index) {
        const EdgeRecord& e = raw_edges[record_index];
        const auto src_it = node_index_by_id.find(e.source);
        const auto tgt_it = node_index_by_id.find(e.target);
        const std::optional<size_t> src_opt = (src_it != node_index_by_id.end())
            ? std::optional<size_t>(src_it->second)
            : std::nullopt;
        const std::optional<size_t> tgt_opt = (tgt_it != node_index_by_id.end())
            ? std::optional<size_t>(tgt_it->second)
            : std::nullopt;
        if (scope && ((!src_opt && !tgt_opt)
            || (src_opt && !(*scope)[*src_opt]) || (tgt_opt && !(*scope)[*tgt_opt]))) continue;

        if (!src_opt.has_value() || !tgt_opt.has_value()) {
            out_dropped.push_back(DroppedEditorEdge{
                src_opt,
                tgt_opt,
                "connection endpoint node is missing from the chain",
            });
            continue;
        }
        if (e.source_handle.empty() || e.target_handle.empty()) {
            out_dropped.push_back(DroppedEditorEdge{
                src_opt,
                tgt_opt,
                "connection is missing a source or target handle",
            });
            continue;
        }
        const auto src_h = parse_edge_handle_view(e.source_handle);
        const auto tgt_h = parse_edge_handle_view(e.target_handle);
        if (!src_h.has_value() || !tgt_h.has_value()
            || src_h->node_id != e.source || tgt_h->node_id != e.target) {
            out_dropped.push_back(DroppedEditorEdge{
                src_opt,
                tgt_opt,
                "connection handle is malformed or names another node",
            });
            continue;
        }

        const size_t src_idx = *src_opt;
        const size_t tgt_idx = *tgt_opt;
        if (!overrides.empty()) {
            if (const auto node = overrides.find(tgt_idx);
                node != overrides.end() && node->second.contains(tgt_h->port_id)) continue;
        }
        // Match stock editorChain.ts:62-63 fitsNodes: check declared port IDs only (not has_handle).
        if (const NodeSchema* src_schema = opt_schemas[src_idx]) {
            if (!src_schema->find_output(src_h->port_id)) {
                out_dropped.push_back(DroppedEditorEdge{
                    src_opt,
                    tgt_opt,
                    "source output id " + std::to_string(src_h->port_id)
                        + " does not exist on " + schema_display(src_idx),
                });
                continue;
            }
        }
        if (const NodeSchema* tgt_schema = opt_schemas[tgt_idx];
            tgt_schema && !tgt_schema->find_input(tgt_h->port_id)) {
            if (tgt_h->port_id >= kFirstVapourSynthParameterInputId && tgt_schema->registry_method_input()) {
                // A saved parameter can belong to another catalog's method, even with no stored fallback.
                // Keep its wire in the document, but it has no destination in the executable schema.
                if (purpose == EdgeProjectionPurpose::Run) continue;
            } else {
                out_dropped.push_back(DroppedEditorEdge{
                    src_opt,
                    tgt_opt,
                    "target input id " + std::to_string(tgt_h->port_id)
                        + " does not exist on " + schema_display(tgt_idx),
                });
                continue;
            }
        }

        const EditorPortKey target_key{tgt_idx, tgt_h->port_id};
        if (!connected_targets.insert(target_key).second) {
            // An input takes one edge: the first fitting edge stays (editorChain.ts:187-196).
            out_dropped.push_back(DroppedEditorEdge{
                src_opt,
                tgt_opt,
                "competing duplicate connection into input id " + std::to_string(tgt_h->port_id)
                    + " (kept first fitting edge)",
            });
            continue;
        }

        fitting.push_back(ProjectedEditorEdge{src_idx, src_h->port_id, tgt_idx, tgt_h->port_id, record_index});
    }

    if (fitting.empty()) {
        return fitting;
    }

    // Iterative DFS cycle-closing edge removal (exact port of editorChain.ts:97-132 withoutCycles),
    // rooted in first outgoing-edge order matching JS Map insertion order.
    const size_t node_count = opt_schemas.size();
    std::vector<std::vector<size_t>> outgoing(node_count);
    std::vector<size_t> root_order;
    root_order.reserve(std::min(node_count, fitting.size()));
    for (size_t ei = 0; ei < fitting.size(); ++ei) {
        const size_t src = fitting[ei].source;
        if (outgoing[src].empty()) {
            root_order.push_back(src);
        }
        outgoing[src].push_back(ei);
    }

    // 0 = unvisited, 1 = open, 2 = done
    std::vector<uint8_t> state(node_count, 0u);
    std::vector<uint8_t> closing(fitting.size(), 0u);
    struct Frame {
        size_t node = 0;
        size_t next = 0;
    };
    std::vector<Frame> stack;

    for (size_t start : root_order) {
        if (state[start] != 0u) continue;
        state[start] = 1u;
        stack.push_back(Frame{start, 0u});
        while (!stack.empty()) {
            Frame& top = stack.back();
            const auto& out = outgoing[top.node];
            if (top.next == out.size()) {
                state[top.node] = 2u;
                stack.pop_back();
            } else {
                const size_t edge_idx = out[top.next++];
                const size_t tgt = fitting[edge_idx].target;
                if (state[tgt] == 1u) {
                    closing[edge_idx] = 1u;
                } else if (state[tgt] == 0u) {
                    state[tgt] = 1u;
                    stack.push_back(Frame{tgt, 0u});
                }
            }
        }
    }

    size_t kept = 0;
    for (size_t ei = 0; ei < fitting.size(); ++ei) {
        if (closing[ei]) {
            out_dropped.push_back(DroppedEditorEdge{
                fitting[ei].source,
                fitting[ei].target,
                "connection closes a cycle",
            });
        } else {
            if (kept != ei) fitting[kept] = fitting[ei];
            ++kept;
        }
    }
    fitting.resize(kept);
    return fitting;
}

namespace {

using ConnectedInputs = std::unordered_map<EditorPortKey, IndexedOutput, EditorPortKeyHash>;

bool accepts_stored_scalar(const InputSchema& input, const JsonValue& value) {
    const bool finite_number = value.is_number() && std::isfinite(value.as_number());
    if (!finite_number && !value.is_string()) return false;
    if (input.kind == "dropdown") return find_dropdown_option(input, value) != nullptr;
    if (input.kind == "number" || input.kind == "slider") return finite_number;
    // ColorInput.tsx resets a colour whose text is not JSON.
    if (input.kind == "color") return value.is_string() && parse_json(value.as_string()).ok;
    if (input.kind == "file" || input.kind == "directory" || input.kind == "text") return value.is_string();
    return true;
}

bool finite_coordinate(const JsonValue* value) {
    return value && value->is_number() && std::isfinite(value->as_number());
}

bool add_missing_editor_input_defaults(JsonValue& input_data, const NodeSchema& schema) {
    bool changed = false;
    for (const InputSchema& input : schema.inputs) {
        if (!input.has_default || input.default_value.is_null()) continue;
        const std::string key = std::to_string(input.id);
        if (!input_data.contains(key)) {
            input_data.set(key, input.default_value);
            changed = true;
        }
    }
    return changed;
}

void sync_editor_input_data(JsonValue& data, const JsonValue& input_data, bool changed) {
    const JsonValue* raw_inputs = data.find("inputData");
    if (!raw_inputs || raw_inputs->is_null() || (raw_inputs->is_object() && changed)) {
        data.set("inputData", input_data);
    }
}

void normalize_editor_node(
    NodeRecord& node,
    const NodeSchema& schema,
    size_t node_index,
    const ConnectedInputs& connected_inputs,
    std::vector<std::string>& replaced_values
) {
    bool inputs_changed = false;
    std::vector<std::string> unset_keys;
    std::vector<std::pair<int, std::string>> replacements;
    // Only declared inputs are interpreted. Extension data keeps its original JSON.
    for (auto& [key, value] : node.input_data.as_object()) {
        int id = 0;
        const char* end = key.data() + key.size();
        const auto parsed = std::from_chars(key.data(), end, id);
        if (parsed.ec != std::errc{} || parsed.ptr != end || std::to_string(id) != key) continue;
        const InputSchema* input = schema.find_input(id);
        if (!input || accepts_stored_scalar(*input, value)) continue;

        if (value.is_string() && (input->kind == "number" || input->kind == "slider")) {
            const std::string_view text = trim_ecmascript_whitespace(value.as_string());
            if (!text.empty()) {
                const double number = ecmascript_string_to_number(text);
                if (std::isfinite(number)) {
                    value = JsonValue(number == 0.0 ? 0.0 : number);
                    inputs_changed = true;
                    continue;
                }
            }
        }

        if (!value.is_null() && !connected_inputs.contains({node_index, id})) {
            replacements.emplace_back(id, schema.name + ": " + input->label + " held " + value.stringify_js());
        }
        if (!input->has_default || input->default_value.is_null()) {
            unset_keys.push_back(key);
        } else if (value != input->default_value) {
            value = input->default_value;
            inputs_changed = true;
        }
    }
    // Stock's undefined defaults serialize by omission, including repaired and explicit null inputs.
    for (const auto& key : unset_keys) node.input_data.erase(key);
    inputs_changed |= !unset_keys.empty();
    // Object.entries enumerates integer index keys before other keys in insertion order.
    std::stable_sort(replacements.begin(), replacements.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first >= 0 && (rhs.first < 0 || lhs.first < rhs.first);
    });
    for (auto& replacement : replacements) replaced_values.push_back(std::move(replacement.second));
    inputs_changed |= add_missing_editor_input_defaults(node.input_data, schema);

    if (!is_breakpoint_node(node)) {
        node.node_type = schema.kind;
        // A node made in the editor has no stored JSON and Save writes its fields; a lone "type" would replace them.
        const bool has_raw = node.raw_json.is_object() && !node.raw_json.as_object().empty();
        const JsonValue* raw_type = node.raw_json.find("type");
        if (has_raw && (!raw_type || !raw_type->is_string() || raw_type->as_string() != node.node_type)) {
            node.raw_json.set("type", node.node_type);
        }
    }
    const JsonValue* position = node.raw_json.find("position");
    if (!position || !finite_coordinate(position->find("x")) || !finite_coordinate(position->find("y"))) {
        node.x = 0.0;
        node.y = 0.0;
        node.position_dirty = true;
    }
    if (JsonValue* data = node.raw_json.find("data"); data && data->is_object()) {
        const JsonValue* data_id = data->find("id");
        if (!data_id || !data_id->is_string() || data_id->as_string() != node.id) data->set("id", node.id);
        sync_editor_input_data(*data, node.input_data, inputs_changed);
    }
}

DocumentOpenWarning counted_warning(DocumentOpenWarningKind kind, std::span<const std::string> labels) {
    std::unordered_map<std::string_view, size_t> counts;
    std::vector<std::string_view> order;
    for (const std::string& label : labels) {
        const auto [it, inserted] = counts.try_emplace(label, 0u);
        if (inserted) order.push_back(label);
        ++it->second;
    }
    DocumentOpenWarning warning{kind, labels.size(), {}};
    for (const std::string_view label : order) {
        const size_t count = counts.at(label);
        if (!warning.details.empty()) warning.details += '\n';
        warning.details += "- ";
        warning.details += label;
        warning.details += " (" + std::to_string(count) + (count == 1u ? " node)" : " nodes)");
    }
    return warning;
}

struct EditorDocumentProjection {
    std::vector<const NodeSchema*> repair_schemas;
    std::vector<ProjectedEditorEdge> paths;
    ConnectedInputs connected_inputs;
    size_t invalid_connections = 0;
    bool duplicate_node_ids = false;
    bool missing_editor_schemas = false;
};

EditorDocumentProjection project_editor_document(const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges, const SchemaCatalog& catalog, bool complete_catalog) {
    EditorDocumentProjection result;
    std::unordered_map<std::string_view, size_t> node_index;
    node_index.reserve(nodes.size());
    result.repair_schemas.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const NodeRecord& node = nodes[i];
        node_index.insert_or_assign(node.id, i);
        const NodeAvailability availability = catalog.availability(node.schema_id);
        result.missing_editor_schemas |= availability == NodeAvailability::Unknown;
        // The staged catalog may describe a different set of choices and ports.
        // A composed live catalog supplies authority only for its live-backed rows.
        const bool can_repair = complete_catalog && (availability == NodeAvailability::LiveAvailable
            || availability == NodeAvailability::OfflineBase);
        const auto* repair_schema = can_repair ? catalog.find(node.schema_id) : nullptr;
        if (const auto* method = repair_schema ? repair_schema->registry_method_input() : nullptr;
            method && is_unavailable_registry_method(*method, node.input_data.find(std::to_string(method->id)))) {
            // Another registered method cannot validate the authored method's values or ports.
            repair_schema = nullptr;
        }
        result.repair_schemas.push_back(repair_schema);
    }
    result.duplicate_node_ids = node_index.size() != nodes.size();
    std::vector<DroppedEditorEdge> dropped_edges;
    result.paths = project_editor_edges(
        edges, node_index, result.repair_schemas, dropped_edges, EdgeProjectionPurpose::Document
    );
    // Stock counts invalid links only between the nodes that reached the editor.
    result.invalid_connections = static_cast<size_t>(std::ranges::count_if(dropped_edges,
        [](const DroppedEditorEdge& drop) { return drop.source_node && drop.target_node; }));
    result.connected_inputs.reserve(result.paths.size());
    for (const auto& path : result.paths) {
        result.connected_inputs.emplace(EditorPortKey{path.target, path.target_input_id},
                                        IndexedOutput{path.source, path.source_output_id});
    }
    return result;
}

void prepare_editor_document(ChnDocument& document, const SchemaCatalog& catalog,
    bool complete_catalog, std::vector<DocumentOpenWarning>& warnings) {
    std::vector<std::string> dropped_nodes;
    std::erase_if(document.nodes, [&](const NodeRecord& node) {
        if (catalog.find(node.schema_id)) return false;
        dropped_nodes.push_back(node.schema_id);
        return true;
    });
    const auto projection = project_editor_document(document.nodes, document.edges, catalog, complete_catalog);
    std::vector<EdgeRecord> edges;
    edges.reserve(projection.paths.size());
    for (const ProjectedEditorEdge& path : projection.paths) {
        EdgeRecord& edge = document.edges[path.record_index];
        edge.source_output_id = path.source_output_id;
        edge.target_input_id = path.target_input_id;
        if (edge.animated) {
            edge.animated = false;
            edge.raw_json.set("animated", false);
        }
        edges.push_back(std::move(edge));
    }
    document.edges = std::move(edges);

    std::vector<std::string> replaced_values;
    std::vector<size_t> dependent_dropdown_nodes;
    for (size_t i = 0; i < document.nodes.size(); ++i) {
        NodeRecord& node = document.nodes[i];
        const NodeSchema* schema = projection.repair_schemas[i];
        if (!schema) {
            // Base defaults are also part of Save while the runtime catalog is loading.
            // The staged catalog has no authority to replace an authored value or registry choice.
            const auto* base = !complete_catalog && catalog.availability(node.schema_id) == NodeAvailability::OfflineBase
                ? catalog.find(node.schema_id) : nullptr;
            if (base && !base->registry_method_input() && add_missing_editor_input_defaults(node.input_data, *base)) {
                if (auto* data = node.raw_json.find("data"); data && data->is_object()) {
                    sync_editor_input_data(*data, node.input_data, true);
                }
            }
            continue;
        }
        normalize_editor_node(node, *schema, i, projection.connected_inputs, replaced_values);
        if (!schema->dependent_dropdown_layouts.empty()) dependent_dropdown_nodes.push_back(i);
    }
    if (!dependent_dropdown_nodes.empty()) {
        ConnectionTypes types(document.nodes, catalog, [&](size_t target, int input) -> std::optional<IndexedOutput> {
            const auto found = projection.connected_inputs.find({target, input});
            if (found == projection.connected_inputs.end()) return std::nullopt;
            return found->second;
        });
        reconcile_dependent_dropdowns(document.nodes, dependent_dropdown_nodes, catalog, types);
    }
    if (projection.invalid_connections > 0u) {
        warnings.push_back({DocumentOpenWarningKind::InvalidConnections, projection.invalid_connections, {}});
    }
    if (!dropped_nodes.empty()) {
        warnings.push_back(counted_warning(DocumentOpenWarningKind::UnknownNodes, dropped_nodes));
    }
    if (!replaced_values.empty()) {
        warnings.push_back(counted_warning(DocumentOpenWarningKind::InvalidInputs, replaced_values));
    }
    document.has_unsaved_repairs = !warnings.empty();
}

} // namespace

bool document_has_missing_editor_schemas(const ChnDocument& document, const SchemaCatalog& catalog) noexcept {
    return std::ranges::any_of(document.nodes, [&](const NodeRecord& node) {
        return catalog.find(node.schema_id) == nullptr;
    });
}

std::vector<DocumentOpenWarning> normalize_editor_document(
    ChnDocument& document, const SchemaCatalog& catalog, bool complete_catalog
) {
    std::vector<DocumentOpenWarning> warnings;
    const bool editable = document.envelope.can_run();
    if (editable && !catalog.empty() && (complete_catalog
        || !document_has_missing_editor_schemas(document, catalog))) {
        prepare_editor_document(document, catalog, complete_catalog, warnings);
    }
    if (document.envelope.tampered_with) warnings.push_back({DocumentOpenWarningKind::ModifiedChecksum, 0u, {}});
    if (!editable) return warnings;

    DocumentOpenWarning deprecated{DocumentOpenWarningKind::DeprecatedNodes, 0u, {}};
    std::unordered_set<std::string_view> seen;
    for (const NodeRecord& node : document.nodes) {
        const NodeSchema* schema = catalog.find(node.schema_id);
        if (!schema || !schema->deprecated || !seen.insert(node.schema_id).second) continue;
        if (deprecated.count++ > 0u) deprecated.details += '\n';
        deprecated.details += "- " + schema->category + " > " + schema->name;
    }
    if (deprecated.count > 0u) warnings.push_back(std::move(deprecated));
    return warnings;
}

std::vector<DocumentOpenWarning> prepare_editor_catalog_revalidation(
    const GraphStore& store, const SchemaCatalog& catalog, AuthoringTransaction& transition
) {
    if (!store.envelope().can_run() || catalog.empty() || store.nodes().empty()) return {};
    const auto projection = project_editor_document(store.nodes(), store.edges(), catalog, catalog.has_live_backend());
    // The composed catalog normally retains every staged schema. Preserve raw graphs opened
    // without authority, and avoid editing an ambiguous record by ID in a malformed chain.
    if (projection.duplicate_node_ids || projection.missing_editor_schemas) return {};

    const size_t dropped = store.edges().size() - projection.paths.size();
    if (dropped) {
        std::unordered_set<std::string_view> edge_ids;
        edge_ids.reserve(store.edges().size());
        for (const auto& edge : store.edges()) {
            if (!edge_ids.insert(edge.id).second) return {};
        }
    }
    size_t retained = projection.paths.size();
    for (size_t pos = store.edges().size(); pos > 0; --pos) {
        const size_t index = pos - 1;
        if (retained && projection.paths[retained - 1].record_index == index) {
            --retained;
            continue;
        }
        AuthoringStep removal;
        removal.kind = AuthoringStep::Kind::RemoveEdge;
        removal.index = index;
        removal.edge = store.edges()[index];
        transition.steps.push_back(std::move(removal));
    }

    std::vector<std::string> replaced;
    for (size_t i = 0; i < store.nodes().size(); ++i) {
        const NodeSchema* schema = projection.repair_schemas[i];
        if (!schema) continue;
        const auto& node = store.nodes()[i];
        NodeRecord normalized = node;
        normalize_editor_node(normalized, *schema, i, projection.connected_inputs, replaced);
        if (normalized.input_data != node.input_data || normalized.raw_json != node.raw_json) {
            append_node_property_difference(transition, node, normalized, NodeAuthoringProperty::Inputs);
        }
        const auto* old_type = node.raw_json.find("type");
        if (normalized.node_type != node.node_type || (!is_breakpoint_node(node)
            && (!old_type || !old_type->is_string() || old_type->as_string() != node.node_type))) {
            append_node_property_difference(transition, node, normalized, NodeAuthoringProperty::NodeType);
        }
    }

    std::vector<DocumentOpenWarning> warnings;
    if (dropped) {
        warnings.push_back({DocumentOpenWarningKind::InvalidatedConnections, dropped, {}});
    }
    if (!replaced.empty()) warnings.push_back(counted_warning(DocumentOpenWarningKind::InvalidatedInputs, replaced));
    return warnings;
}

} // namespace cn::app
