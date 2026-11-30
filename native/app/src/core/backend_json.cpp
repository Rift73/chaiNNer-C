#include "core/backend_json.hpp"
#include "core/frame_run.hpp"
#include "core/i18n.hpp"

#include "authoring/input_values.hpp"
#include "backend/execution_state.hpp"
#include "core/connection_types.hpp"
#include "core/editor_chain.hpp"
#include "core/migrations.hpp"
#include "core/save_file.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace cn::app {
namespace {

constexpr int kMaxConditionDepth = 64;
constexpr uint32_t kMaxPreviewSizePx = 65536u;

std::vector<uint32_t> normalize_preview_sizes(const std::optional<std::vector<uint32_t>>& raw) {
    if (!raw || raw->empty()) return {};
    std::vector<uint32_t> out;
    out.reserve(raw->size());
    for (const uint32_t width : *raw) {
        if (width == 0u) continue;
        out.push_back(std::min<uint32_t>(width, kMaxPreviewSizePx));
    }
    if (out.empty()) return out;
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

JsonValue make_preview_sizes_json(const std::vector<uint32_t>& sizes) {
    JsonValue arr = JsonValue::make_array();
    arr.as_array().reserve(sizes.size());
    for (const uint32_t width : sizes) {
        arr.as_array().push_back(JsonValue(static_cast<int64_t>(width)));
    }
    return arr;
}

void apply_seek_preview_options(const BackendRunOptions& options, BackendRunPayloadResult& result) {
    result.preview_mode = options.preview_mode;
    if (options.preview_mode == BackendPreviewMode::Ordinary) return;
    result.frame_preview = true;
    if (options.preview_mode != BackendPreviewMode::InterimSeek) return;
    const auto sizes = normalize_preview_sizes(options.preview_sizes);
    if (!sizes.empty()) result.request_json.set("previewSizes", make_preview_sizes_json(sizes));
    result.runtime_type_exclusions.insert(result.runnable_node_ids.begin(), result.runnable_node_ids.end());
}

using PortKey = EditorPortKey;
using PortKeyHash = EditorPortKeyHash;
using ProjEdge = ProjectedEditorEdge;

struct InputGroupConditions {
    std::vector<const InputCondition*> conditional_groups;
    std::vector<const InputCondition*> required_conditions; // enclosing conditional + required groups
    bool has_required_group = false;
};

using InputConditionsByPort = std::unordered_map<int, InputGroupConditions>;

struct ProjectedInputSlot {
    // Saved values, schema defaults and dropdown options are immutable for
    // this projection. Own only values the projection actually synthesizes.
    JsonValue generated_value;
    const JsonValue* borrowed_value = nullptr;
    std::string repair_reason;
    bool is_connected = false;
    bool has_value = false;
    bool repaired = false;

    const JsonValue& value() const noexcept {
        return borrowed_value ? *borrowed_value : generated_value;
    }

    void borrow(const JsonValue& input_value) noexcept {
        borrowed_value = &input_value;
        has_value = true;
    }

    void generate(JsonValue input_value) noexcept {
        generated_value = std::move(input_value);
        borrowed_value = nullptr;
        has_value = true;
    }
};

bool missing_required_value(const InputSchema& input, const ProjectedInputSlot& slot) {
    if (!slot.has_value) return true;
    const auto& value = slot.value();
    if (!value.is_string() || !value.as_string().empty()) return false;
    const auto kind = classify_input_kind(input.kind);
    return kind == InputEditorKind::File || kind == InputEditorKind::Directory
        || (kind == InputEditorKind::Text && !input.allow_empty_string);
}

std::optional<std::string> check_assigned_lineage(
    ConnectionTypes& types,
    size_t node,
    const NodeSchema& schema
) {
    for (const auto& input : schema.inputs) {
        const auto source = types.incoming_source(node, input.id);
        if (!source) continue;
        const bool expects_iterator = is_iterated_input(schema, input.id);
        if (types.output_is_iterated(source->node, source->port) != expects_iterator) {
            return "Input " + input.label + (expects_iterator
                ? " expects a sequence." : " cannot be connected to a sequence.");
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Small pure helpers honoring loaded-JSON boundaries vs authoring helpers
// ---------------------------------------------------------------------------
std::string path_to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::string utf8_prefix_codepoints(std::string_view text, size_t max_codepoints) {
    size_t count = 0;
    size_t i = 0;
    while (i < text.size()) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0u) != 0x80u) {
            if (count == max_codepoints) break;
            ++count;
        }
        ++i;
    }
    return std::string(text.substr(0, i));
}

// Stock checkFeatures (src/common/nodes/checkFeatures.ts): empty when every feature of the node is enabled,
// or when no feature states are given.
std::string missing_features_reason(const NodeSchema& schema, const BackendRunOptions& options) {
    if (options.feature_states == nullptr) return {};
    std::vector<std::string> names;
    for (const std::string& feature : schema.features) {
        const auto state = options.feature_states->find(feature);
        if (state != options.feature_states->end() && state->second.enabled) continue;
        std::string name = feature;
        if (options.packages != nullptr) {
            for (const DependencyPackage& package : *options.packages) {
                const auto found = std::ranges::find(package.features, feature, &PackageFeature::id);
                if (found != package.features.end()) {
                    name = found->name;
                    break;
                }
            }
        }
        names.push_back(std::move(name));
    }
    if (names.empty()) return {};
    const std::string prefix = names.size() == 1u ? "The feature " + names[0] + " is"
                                                  : "The features " + join_english(names) + " are";
    return prefix + " required to run this node. See the dependency manager for more details.";
}

bool validate_package_settings(const JsonValue& settings, std::string& out_error) {
    if (!settings.is_object()) {
        out_error = "Execution package settings ('options') must be a JSON object.";
        return false;
    }
    for (const auto& [pkg_id, pkg_val] : settings.as_object()) {
        if (!pkg_val.is_object()) {
            out_error = "Execution settings for package '" + pkg_id + "' must be a JSON object.";
            return false;
        }
        for (const auto& [key, val] : pkg_val.as_object()) {
            const bool scalar = val.is_bool()
                || val.is_string()
                || (val.is_number() && std::isfinite(val.as_number()));
            if (!scalar) {
                out_error = "Execution setting '" + pkg_id + "." + key
                    + "' must be a boolean, finite number, or string.";
                return false;
            }
        }
    }
    return true;
}

const NodeSchema* resolve_opt_schema(
    std::string_view schema_id,
    const SchemaCatalog& live_catalog,
    const SchemaCatalog* editor_catalog
) noexcept {
    if (const NodeSchema* live = live_catalog.find(schema_id)) {
        return live;
    }
    if (editor_catalog != nullptr) {
        return editor_catalog->find(schema_id);
    }
    return nullptr;
}

enum class PassthroughResolutionKind : uint8_t {
    VerifiedMapping,        // Explicit passthroughOf (all outputs) or exact manifest positive match
    VerifiedNotPassthrough, // Exact manifest negative match or structurally ineligible (PassthroughMap.ts)
    Unverifiable,           // Implicit candidate whose Navi compatibility is missing/shape-mismatched
};

struct PassthroughResolution {
    PassthroughResolutionKind kind = PassthroughResolutionKind::Unverifiable;
    std::vector<std::pair<int, int>> output_to_input;
    std::string unverifiable_reason;
};

PassthroughResolution resolve_passthrough_semantics(
    const NodeSchema& schema,
    const RunSemanticsManifest* opt_manifest,
    const SchemaCatalog& live_catalog,
    const SchemaCatalog* editor_catalog
) {
    // 1. Explicit `output.passthroughOf` (exact PassthroughMap.ts:101-118).
    std::vector<std::pair<int, int>> explicit_pairs;
    for (const auto& out : schema.outputs) {
        if (out.passthrough_of.has_value()) {
            explicit_pairs.emplace_back(out.id, *out.passthrough_of);
        }
    }
    if (!explicit_pairs.empty()) {
        if (explicit_pairs.size() != schema.outputs.size()) {
            // Partial explicit passthroughOf never invokes guessPassthroughInput in stock PassthroughMap.ts.
            return {PassthroughResolutionKind::VerifiedNotPassthrough, {}, {}};
        }
        for (const auto& [out_id, in_id] : explicit_pairs) {
            (void)out_id;
            if (!schema.find_input(in_id)) {
                return {
                    PassthroughResolutionKind::Unverifiable,
                    {},
                    "explicit passthroughOf references missing input id " + std::to_string(in_id)
                };
            }
        }
        return {PassthroughResolutionKind::VerifiedMapping, std::move(explicit_pairs), {}};
    }

    // 2. Build-time stock-Navi manifest (trusted ONLY on exact canonical ordered shape hash match).
    const std::array<const RunSemanticsManifest*, 3> manifests = {
        opt_manifest,
        live_catalog.run_semantics().empty() ? nullptr : &live_catalog.run_semantics(),
        (editor_catalog != nullptr && !editor_catalog->run_semantics().empty())
            ? &editor_catalog->run_semantics()
            : nullptr,
    };

    bool saw_any_manifest = false;
    bool saw_shape_mismatch = false;
    for (const RunSemanticsManifest* manifest : manifests) {
        if (manifest == nullptr || manifest->empty()) continue;
        saw_any_manifest = true;
        if (manifest->find(schema.schema_id) == nullptr) continue;
        const SchemaPassthroughSemantics* entry = manifest->find_matching(schema);
        if (entry == nullptr) {
            saw_shape_mismatch = true;
            continue;
        }

        if (!entry->can_passthrough) {
            return {PassthroughResolutionKind::VerifiedNotPassthrough, {}, {}};
        }
        if (schema.outputs.empty() || entry->output_to_input.size() != schema.outputs.size()) {
            return {
                PassthroughResolutionKind::Unverifiable,
                {},
                "run-semantics manifest passthrough mapping does not match the node's outputs"
            };
        }
        std::unordered_set<int> seen_outputs;
        seen_outputs.reserve(entry->output_to_input.size());
        for (const auto& [out_id, in_id] : entry->output_to_input) {
            if (!schema.find_output(out_id) || !schema.find_input(in_id)
                || !seen_outputs.insert(out_id).second) {
                return {
                    PassthroughResolutionKind::Unverifiable,
                    {},
                    "run-semantics manifest passthrough mapping references invalid port IDs"
                };
            }
        }
        return {PassthroughResolutionKind::VerifiedMapping, entry->output_to_input, {}};
    }

    // 3. Pure structural prerequisites of stock guessPassthroughInput (PassthroughMap.ts:44-73, 108):
    // nodes failing these checks cannot have an implicit bypass under any Navi types.
    const bool structurally_ineligible =
        schema.outputs.size() != 1u
        || schema.has_side_effects
        || !schema.outputs[0].has_handle
        || schema.kind != "regularNode"
        || schema.inputs.empty()
        || !schema.inputs[0].has_handle
        || schema.inputs[0].optional
        || (schema.inputs[0].fused_output_id.has_value()
            && *schema.inputs[0].fused_output_id == schema.outputs[0].id);
    if (structurally_ineligible) {
        return {PassthroughResolutionKind::VerifiedNotPassthrough, {}, {}};
    }

    // 4. Implicit bypass candidate whose Navi type compatibility could not be verified.
    if (saw_shape_mismatch) {
        return {
            PassthroughResolutionKind::Unverifiable,
            {},
            "implicit bypass mapping could not be verified because the run-semantics manifest shape hash differs from the schema"
        };
    }
    if (saw_any_manifest) {
        return {
            PassthroughResolutionKind::Unverifiable,
            {},
            "implicit bypass mapping could not be verified because the schema is missing from the run-semantics manifest"
        };
    }
    return {
        PassthroughResolutionKind::Unverifiable,
        {},
        "implicit bypass mapping could not be verified because no run-semantics manifest is loaded"
    };
}


// ---------------------------------------------------------------------------
// Zero-copy index-based optimization passes (exact optimize.ts semantics)
// ---------------------------------------------------------------------------
void trim_edges_in_place(const std::vector<uint8_t>& alive, std::vector<ProjEdge>& edges) {
    std::erase_if(edges, [&](const ProjEdge& e) {
        return !alive[e.source] || !alive[e.target];
    });
}

void keep_reachable(
    const std::vector<std::vector<size_t>>& adjacent, std::vector<size_t> pending, std::vector<uint8_t>& reachable
) {
    for (const auto start : pending) reachable[start] = 1u;
    while (!pending.empty()) {
        const size_t node = pending.back();
        pending.pop_back();
        for (const auto neighbor : adjacent[node]) {
            if (reachable[neighbor]) continue;
            reachable[neighbor] = 1u;
            pending.push_back(neighbor);
        }
    }
}

void retain_run_part(
    BackendRunPartKind kind, size_t target, const GraphStore& store, const InputOverridesByNode& overrides,
    std::vector<uint8_t>& retained
) {
    const size_t count = retained.size();
    std::vector<std::vector<size_t>> incoming(count);
    std::vector<std::vector<size_t>> outgoing;
    if (kind == BackendRunPartKind::Downstream) outgoing.resize(count);
    const auto& topology = store.topology_index();
    for (size_t i = 0; i < store.edges().size(); ++i) {
        const auto source = topology.edge_source_node[i];
        const auto endpoint = topology.edge_target_node[i];
        if (source == GraphTopologyIndex::kInvalidNodeIndex || endpoint == GraphTopologyIndex::kInvalidNodeIndex) continue;
        if (const auto values = overrides.find(endpoint);
            values != overrides.end() && values->second.contains(store.edges()[i].target_input_id)) continue;
        incoming[endpoint].push_back(source);
        if (!outgoing.empty()) outgoing[source].push_back(endpoint);
    }

    std::vector<size_t> roots{target};
    if (kind == BackendRunPartKind::Downstream) {
        std::vector<uint8_t> downstream(count, 0u);
        keep_reachable(outgoing, {target}, downstream);
        roots.clear();
        for (size_t i = 0; i < count; ++i) {
            if (downstream[i]) roots.push_back(i);
        }
    }
    std::fill(retained.begin(), retained.end(), uint8_t{0});
    keep_reachable(incoming, std::move(roots), retained);
}

size_t remove_disabled_in_place(
    const std::vector<NodeRecord>& raw_nodes,
    std::vector<uint8_t>& alive,
    std::vector<uint8_t>& removed_by_disabled,
    const std::vector<ProjEdge>& edges
) {
    const size_t n = raw_nodes.size();
    bool has_disabled_node = false;
    for (size_t i = 0; i < n; ++i) {
        if (alive[i] && raw_nodes[i].is_disabled) {
            has_disabled_node = true;
            break;
        }
    }
    if (!has_disabled_node) return 0;

    std::vector<std::vector<size_t>> incoming(n);
    for (const auto& e : edges) {
        if (alive[e.source] && alive[e.target]) {
            incoming[e.target].push_back(e.source);
        }
    }

    // 0 = unvisited, 1 = visiting (cycle guard), 2 = enabled, 3 = disabled
    std::vector<uint8_t> state(n, 0u);
    const auto is_disabled = [&](auto&& self, size_t idx) -> bool {
        if (state[idx] != 0u) return state[idx] == 3u;
        state[idx] = 1u;
        bool dis = raw_nodes[idx].is_disabled;
        if (!dis) {
            for (size_t src : incoming[idx]) {
                if (self(self, src)) {
                    dis = true;
                    break;
                }
            }
        }
        state[idx] = dis ? 3u : 2u;
        return dis;
    };

    size_t removed = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (alive[i] && is_disabled(is_disabled, i)) {
            alive[i] = 0u;
            removed_by_disabled[i] = 1u;
            ++removed;
        }
    }
    return removed;
}

bool bypass_passthroughs_in_place(
    const std::vector<NodeRecord>& raw_nodes,
    const std::vector<uint8_t>& alive,
    const std::vector<const NodeSchema*>& opt_schemas,
    std::vector<ProjEdge>& edges,
    const SchemaCatalog& live_catalog,
    const SchemaCatalog* editor_catalog,
    const RunSemanticsManifest* opt_manifest
) {
    std::unordered_map<PortKey, std::vector<PortKey>, PortKeyHash> input_to_outputs;
    for (size_t i = 0; i < raw_nodes.size(); ++i) {
        if (!alive[i] || !raw_nodes[i].is_passthrough) continue;
        const NodeSchema* schema = opt_schemas[i];
        if (!schema) continue;
        const PassthroughResolution resolved = resolve_passthrough_semantics(
            *schema, opt_manifest, live_catalog, editor_catalog
        );
        if (resolved.kind != PassthroughResolutionKind::VerifiedMapping) continue;
        for (const auto& [out_id, in_id] : resolved.output_to_input) {
            input_to_outputs[PortKey{i, in_id}].push_back(PortKey{i, out_id});
        }
    }
    if (input_to_outputs.empty()) {
        return false;
    }

    std::unordered_map<PortKey, PortKey, PortKeyHash> direct_remap;
    for (const auto& e : edges) {
        const auto it = input_to_outputs.find(PortKey{e.target, e.target_input_id});
        if (it == input_to_outputs.end()) continue;
        for (const PortKey& pt_out : it->second) {
            direct_remap.try_emplace(pt_out, PortKey{e.source, e.source_output_id});
        }
    }
    if (direct_remap.empty()) {
        return false;
    }

    auto resolve_final_source = [&](PortKey start) -> std::optional<PortKey> {
        auto it = direct_remap.find(start);
        if (it == direct_remap.end()) return std::nullopt;
        std::unordered_set<PortKey, PortKeyHash> visited;
        visited.insert(start);
        PortKey current = it->second;
        while (true) {
            if (!visited.insert(current).second) return std::nullopt;
            const auto next = direct_remap.find(current);
            if (next == direct_remap.end()) return current;
            current = next->second;
        }
    };

    bool rewired = false;
    for (auto& e : edges) {
        const PortKey src_key{e.source, e.source_output_id};
        const auto resolved = resolve_final_source(src_key);
        if (!resolved.has_value() || *resolved == src_key) continue;
        e.source = resolved->node_idx;
        e.source_output_id = resolved->port_id;
        rewired = true;
    }
    return rewired;
}

size_t remove_side_effect_free_in_place(
    std::vector<uint8_t>& alive,
    const std::vector<const NodeSchema*>& opt_schemas,
    const std::vector<ProjEdge>& edges
) {
    const size_t n = alive.size();
    std::vector<std::vector<size_t>> outgoing(n);
    for (const auto& e : edges) {
        if (alive[e.source] && alive[e.target]) {
            outgoing[e.source].push_back(e.target);
        }
    }

    // 0 = unvisited, 1 = visiting, 2 = no effect, 3 = has effect
    std::vector<uint8_t> state(n, 0u);
    const auto has_effect = [&](auto&& self, size_t idx) -> bool {
        if (state[idx] != 0u) return state[idx] == 3u;
        state[idx] = 1u;
        const NodeSchema* schema = opt_schemas[idx];
        // Unknown arbitrary nodes (absent from both live and editor catalogs) are NEVER assumed
        // side-effect-free so they cannot silently lose a required effect.
        bool eff = (schema == nullptr) || schema->has_side_effects;
        if (!eff) {
            for (size_t tgt : outgoing[idx]) {
                if (self(self, tgt)) {
                    eff = true;
                    break;
                }
            }
        }
        state[idx] = eff ? 3u : 2u;
        return eff;
    };

    size_t removed = 0u;
    for (size_t i = 0; i < n; ++i) {
        if (alive[i] && !has_effect(has_effect, i)) {
            alive[i] = 0u;
            ++removed;
        }
    }

    // Match removeUnusedSideEffectNodes in src/common/nodes/optimize.ts:29-58.
    std::vector<uint8_t> connected(n, 0u);
    for (const auto& e : edges) {
        if (alive[e.source] && alive[e.target]) {
            connected[e.source] = 1u;
            connected[e.target] = 1u;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        if (!alive[i] || connected[i]) continue;
        const NodeSchema* schema = opt_schemas[i];
        // Never prune unknown arbitrary nodes as unused.
        if (!schema || !schema->has_side_effects) continue;
        bool requires_conn = false;
        for (const auto& inp : schema->inputs) {
            if (!inp.optional && !inp.has_default) {
                requires_conn = true;
                break;
            }
        }
        if (requires_conn) {
            alive[i] = 0u;
            ++removed;
        }
    }

    return removed;
}

void collect_input_group_conditions(
    const std::vector<GroupLayoutItem>& items,
    std::vector<const InputCondition*>& cond_stack,
    std::vector<const InputCondition*>& req_stack,
    bool has_required_ancestor,
    InputConditionsByPort& out_map
) {
    for (const auto& item : items) {
        if (!item.is_group) {
            if (cond_stack.empty() && !has_required_ancestor) {
                // An unconditional leaf needs no entry. A later occurrence of
                // the same input still replaces its visibility conditions.
                if (const auto previous = out_map.find(item.id); previous != out_map.end()) {
                    if (previous->second.has_required_group) previous->second.conditional_groups.clear();
                    else out_map.erase(previous);
                }
                continue;
            }
            auto& entry = out_map[item.id];
            entry.conditional_groups = cond_stack;
            if (has_required_ancestor) {
                entry.has_required_group = true;
                entry.required_conditions = req_stack;
            }
            continue;
        }

        const bool is_cond = (item.kind == "conditional" && item.condition.has_value());
        const bool is_req = (item.kind == "required" && item.condition.has_value());
        if (is_cond) {
            cond_stack.push_back(&(*item.condition));
            req_stack.push_back(&(*item.condition));
        } else if (is_req) {
            req_stack.push_back(&(*item.condition));
        }

        collect_input_group_conditions(
            item.items, cond_stack, req_stack, has_required_ancestor || is_req, out_map
        );

        if (is_cond) {
            cond_stack.pop_back();
            req_stack.pop_back();
        } else if (is_req) {
            req_stack.pop_back();
        }
    }
}

struct NodeConditionEval {
    const NodeSchema* schema = nullptr;
    const std::unordered_map<int, ProjectedInputSlot>* slots = nullptr;
    const InputConditionsByPort* group_conds = nullptr;
    ConnectionTypes* types = nullptr;
    size_t node_index = 0;
    ConnectionTypes* editor_lineage = nullptr;

    bool eval(const InputCondition& root_cond) const {
        std::unordered_set<int> active_enum_guard;
        return eval_impl(root_cond, active_enum_guard, 0);
    }

    bool is_input_hidden(int input_id) const {
        const auto gc_it = group_conds->find(input_id);
        if (gc_it == group_conds->end()) return false;
        for (const InputCondition* c : gc_it->second.conditional_groups) {
            if (!eval(*c)) return true;
        }
        return false;
    }

    bool is_input_optional(const InputSchema& inp, bool hidden) const {
        if (hidden) return true;
        if (inp.kind != "generic" || !inp.optional) {
            return inp.optional;
        }
        const auto gc_it = group_conds->find(inp.id);
        if (gc_it == group_conds->end() || !gc_it->second.has_required_group) {
            return true;
        }
        for (const InputCondition* c : gc_it->second.required_conditions) {
            if (!eval(*c)) return true;
        }
        return false;
    }

private:
    bool eval_impl(
        const InputCondition& cond,
        std::unordered_set<int>& active_enum_guard,
        int depth
    ) const {
        if (depth > kMaxConditionDepth) return true;
        if (cond.kind == "and") {
            for (const auto& sub : cond.items) {
                if (!eval_impl(sub, active_enum_guard, depth + 1)) return false;
            }
            return true;
        }
        if (cond.kind == "or") {
            for (const auto& sub : cond.items) {
                if (eval_impl(sub, active_enum_guard, depth + 1)) return true;
            }
            return false;
        }
        if (cond.kind == "not") {
            if (cond.items.empty()) return true;
            return !eval_impl(cond.items[0], active_enum_guard, depth + 1);
        }
        if (cond.kind == "enum") {
            const auto slot_it = slots->find(cond.enum_input_id);
            if (slot_it == slots->end() || slot_it->second.is_connected || !slot_it->second.has_value) {
                return false;
            }
            bool matched = false;
            for (const auto& allowed : cond.enum_values) {
                if (slot_it->second.value() == allowed) {
                    matched = true;
                    break;
                }
            }
            if (!matched) return false;

            // Match condition.ts:79-82: enum value is only defined if its enclosing conditional groups hold.
            const auto gc_it = group_conds->find(cond.enum_input_id);
            if (gc_it != group_conds->end() && !gc_it->second.conditional_groups.empty()) {
                if (!active_enum_guard.insert(cond.enum_input_id).second) {
                    return false;
                }
                bool parent_ok = true;
                for (const InputCondition* parent_c : gc_it->second.conditional_groups) {
                    if (!eval_impl(*parent_c, active_enum_guard, depth + 1)) {
                        parent_ok = false;
                        break;
                    }
                }
                active_enum_guard.erase(cond.enum_input_id);
                return parent_ok;
            }
            return true;
        }
        if (cond.kind == "type") {
            const auto slot_it = slots->find(cond.target_input_id);
            const bool is_conn = (slot_it != slots->end() && slot_it->second.is_connected);
            const bool has_val = (slot_it != slots->end() && slot_it->second.has_value);
            if (!is_conn && !has_val) {
                return cond.if_not_connected;
            }
            if (is_conn && types != nullptr) {
                if (const auto source = types->incoming_source(node_index, cond.target_input_id)) {
                    const auto actual = types->output(source->node, source->port);
                    const auto overlaps = connection_type_overlaps_expr(
                        actual, cond.type_condition, schema, types, source
                    );
                    if (overlaps.has_value() && !*overlaps) {
                        return false;
                    }
                }
                return true;
            }
            if (!is_conn && has_val && types != nullptr) {
                const auto assigned = types->assigned_input(node_index, cond.target_input_id);
                if (!assigned.unavailable) {
                    const auto overlaps = connection_type_overlaps_expr(
                        assigned, cond.type_condition, schema
                    );
                    if (overlaps.has_value() && !*overlaps) {
                        return false;
                    }
                }
            }
            return true;
        }
        if (cond.kind == "iterated") {
            auto* lineage = editor_lineage ? editor_lineage : types;
            if (!lineage) return false;
            const auto origin = lineage->input_iterating_schema(node_index, cond.target_input_id);
            return origin && *origin == cond.iterated_source;
        }
        return true;
    }
};

std::string translate_run_message(const BackendRunOptions& options, std::string_view key, std::string_view fallback) {
    return options.translator ? options.translator->translate(key, fallback) : std::string(fallback);
}

std::string format_node_title(const SchemaCatalog& catalog, const NodeSchema& schema) {
    std::string category = schema.category;
    if (const CategoryInfo* cat = catalog.find_category(schema.category); cat && !cat->name.empty()) {
        category = cat->name;
    }
    const std::string& name = schema.name.empty() ? schema.schema_id : schema.name;
    return category.empty() ? name : (category + ": " + name);
}

std::optional<std::string> validate_supported_iterator_metadata(const NodeSchema& schema) {
    if (schema.kind == "generator") {
        if (!schema.iterator_inputs.empty()) {
            return "generator schema declares unsupported iteratorInputs";
        }
        if (schema.iterator_outputs.size() != 1u) {
            return "generator schema must declare exactly 1 iteratorOutputs group (found "
                + std::to_string(schema.iterator_outputs.size()) + ")";
        }
        if (schema.iterator_outputs[0].outputs.empty()) {
            return "generator iteratorOutputs group declares no output IDs";
        }
        for (int out_id : schema.iterator_outputs[0].outputs) {
            if (!schema.find_output(out_id)) {
                return "generator iteratorOutputs references missing output id "
                    + std::to_string(out_id);
            }
        }
        return std::nullopt;
    }
    if (schema.kind == "collector") {
        if (!schema.iterator_outputs.empty()) {
            return "collector schema declares unsupported iteratorOutputs";
        }
        if (schema.iterator_inputs.size() != 1u) {
            return "collector schema must declare exactly 1 iteratorInputs group (found "
                + std::to_string(schema.iterator_inputs.size()) + ")";
        }
        if (schema.iterator_inputs[0].inputs.empty()) {
            return "collector iteratorInputs group declares no input IDs";
        }
        for (int in_id : schema.iterator_inputs[0].inputs) {
            if (!schema.find_input(in_id)) {
                return "collector iteratorInputs references missing input id "
                    + std::to_string(in_id);
            }
        }
        return std::nullopt;
    }
    if (schema.kind == "regularNode") {
        if (!schema.iterator_inputs.empty() || !schema.iterator_outputs.empty()) {
            return "regularNode schema declares unsupported iterator groups";
        }
        return std::nullopt;
    }
    return "unsupported node kind '" + schema.kind + "'";
}

// Matches stock Navi parseColorJson (channel-count based) + Python Color.from_json / _norm
// (finite numeric components clamped to [0, 1], unlike authoring's strict [0, 1] rejection).
struct ColorProjectionCheck {
    bool ok = false;
    bool needs_normalization = false;
    int channels = 0;
    ColorValue normalized{};
};

ColorProjectionCheck parse_and_normalize_backend_color(std::string_view json_str) {
    ColorProjectionCheck out;
    const JsonParseResult parsed = parse_json(json_str);
    if (!parsed.ok || !parsed.value.is_object()) {
        return out;
    }
    const JsonValue* kind_v = parsed.value.find("kind");
    const JsonValue* vals_v = parsed.value.find("values");
    if (!kind_v || !kind_v->is_string() || !vals_v || !vals_v->is_array()) {
        return out;
    }

    size_t expected_len = 0u;
    const std::string& kind = kind_v->as_string();
    if (kind == "grayscale") {
        out.normalized.kind = ColorKind::Grayscale;
        expected_len = 1u;
    } else if (kind == "rgb") {
        out.normalized.kind = ColorKind::Rgb;
        expected_len = 3u;
    } else if (kind == "rgba") {
        out.normalized.kind = ColorKind::Rgba;
        expected_len = 4u;
    } else {
        return out;
    }

    const auto& arr = vals_v->as_array();
    if (arr.size() != expected_len) {
        return out;
    }

    for (size_t i = 0; i < expected_len; ++i) {
        if (!arr[i].is_number()) return out;
        const double raw_v = arr[i].as_number();
        if (!std::isfinite(raw_v)) return out;
        const double clamped = std::clamp(raw_v, 0.0, 1.0);
        if (clamped != raw_v) {
            out.needs_normalization = true;
        }
        out.normalized.values[i] = (clamped == 0.0) ? 0.0 : clamped;
    }
    if (expected_len == 1u) {
        out.normalized.values[1] = out.normalized.values[0];
        out.normalized.values[2] = out.normalized.values[0];
        out.normalized.values[3] = 1.0;
    } else if (expected_len == 3u) {
        out.normalized.values[3] = 1.0;
    }

    out.ok = true;
    out.channels = static_cast<int>(expected_len);
    return out;
}

// Projects one node's stored input_data without mutating NodeRecord, matching editorChain.ts:71-94, 154-171.
std::unordered_map<int, ProjectedInputSlot> project_node_inputs(
    const NodeRecord& raw_node,
    const NodeSchema& schema,
    const std::unordered_map<int, const ProjEdge*>* incoming_by_port,
    int exec_num,
    const InputOverridesByPort* overrides
) {
    std::unordered_map<int, ProjectedInputSlot> slots;
    slots.reserve(schema.inputs.size());

    for (size_t i = 0; i < schema.inputs.size(); ++i) {
        const InputSchema& inp = schema.inputs[i];
        const InputEditorKind kind = classify_input_kind(inp.kind);
        ProjectedInputSlot slot;

        if (incoming_by_port != nullptr && incoming_by_port->contains(inp.id)) {
            slot.is_connected = true;
            slots.insert_or_assign(inp.id, std::move(slot));
            continue;
        }

        if (kind == InputEditorKind::StaticValue && inp.static_value == "execution_number") {
            slot.generate(JsonValue(exec_num));
            slots.insert_or_assign(inp.id, std::move(slot));
            continue;
        }

        // Read declared defaults only for absent or repaired inputs.
        const auto apply_declared_default = [&]() {
            if (inp.has_default && !inp.default_value.is_null()) {
                slot.borrow(inp.default_value);
            } else if (kind == InputEditorKind::Text
                       && inp.allow_empty_string
                       && !inp.optional
                       && inp.min_length.value_or(0u) == 0u) {
                slot.generate(JsonValue(std::string{}));
            }
        };

        const std::string fallback_key = (i < schema.input_id_keys.size())
            ? std::string{}
            : std::to_string(inp.id);
        const std::string_view key = (i < schema.input_id_keys.size())
            ? std::string_view(schema.input_id_keys[i])
            : std::string_view(fallback_key);
        const JsonValue* raw = raw_node.input_data.find(key);
        if (overrides) {
            if (const auto value = overrides->find(inp.id); value != overrides->end()) {
                if (!value->second || value->second->is_null()) {
                    slots.insert_or_assign(inp.id, std::move(slot));
                    continue;
                }
                raw = &*value->second;
            }
        }

        if (raw == nullptr || raw->is_null()) {
            apply_declared_default();
            slots.insert_or_assign(inp.id, std::move(slot));
            continue;
        }

        // Match editorChain.ts:71-94 `toInputValue`: only finite numbers and strings are valid scalars.
        const bool is_valid_scalar = raw->is_string()
            || (raw->is_number() && std::isfinite(raw->as_number()));
        if (!is_valid_scalar) {
            slot.repaired = true;
            slot.repair_reason = "Held unsupported value " + raw->stringify_js() + "; replaced with default.";
            apply_declared_default();
            slots.insert_or_assign(inp.id, std::move(slot));
            continue;
        }

        switch (kind) {
            case InputEditorKind::Dropdown: {
                if (find_dropdown_option(inp, *raw) != nullptr) {
                    if (raw->is_number() && raw->as_number() == 0.0) slot.generate(JsonValue(0.0));
                    else slot.borrow(*raw);
                } else if (is_unavailable_registry_method(inp, raw)) {
                    // Keep the authored method for validation instead of projecting a different function.
                    slot.borrow(*raw);
                } else {
                    slot.repaired = true;
                    slot.repair_reason = "Held unknown dropdown option " + raw->stringify_js()
                        + "; replaced with default.";
                }
                break;
            }
            case InputEditorKind::Number:
            case InputEditorKind::Slider:
            case InputEditorKind::VideoSeek: {
                if (raw->is_number()) {
                    const double v = raw->as_number();
                    if (v == 0.0) slot.generate(JsonValue(0.0));
                    else slot.borrow(*raw);
                } else {
                    // Reuse shared ECMAScript conversion (hex/octal/binary + Unicode whitespace),
                    // matching editorChain.ts:82-83 (`value.trim() ? Number(value) : value`).
                    const std::string_view trimmed = trim_ecmascript_whitespace(raw->as_string());
                    const double parsed_num = trimmed.empty()
                        ? std::numeric_limits<double>::quiet_NaN()
                        : ecmascript_string_to_number(trimmed);
                    if (std::isfinite(parsed_num)) {
                        slot.generate(JsonValue(parsed_num == 0.0 ? 0.0 : parsed_num));
                    } else {
                        slot.repaired = true;
                        slot.repair_reason = "Held non-numeric value " + raw->stringify_js()
                            + "; replaced with default.";
                    }
                }
                break;
            }
            case InputEditorKind::File:
            case InputEditorKind::Directory: {
                if (raw->is_string()) {
                    if (!raw->as_string().empty() || !inp.optional) slot.borrow(*raw);
                } else {
                    slot.repaired = true;
                    slot.repair_reason = "Held non-string path value " + raw->stringify_js()
                        + "; replaced with default.";
                }
                break;
            }
            case InputEditorKind::Text: {
                if (raw->is_string()) {
                    if (!raw->as_string().empty() || !inp.optional || inp.allow_empty_string) slot.borrow(*raw);
                } else {
                    slot.repaired = true;
                    slot.repair_reason = "Held non-string text value " + raw->stringify_js()
                        + "; replaced with default.";
                }
                break;
            }
            case InputEditorKind::Color: {
                if (raw->is_string()) {
                    slot.borrow(*raw);
                } else {
                    slot.repaired = true;
                    slot.repair_reason = "Held non-string color value " + raw->stringify_js()
                        + "; replaced with default.";
                }
                break;
            }
            case InputEditorKind::Generic:
            case InputEditorKind::StaticValue: {
                slot.borrow(*raw);
                break;
            }
        }

        if (slot.repaired) apply_declared_default();
        slots.insert_or_assign(inp.id, std::move(slot));
    }

    return slots;
}

} // namespace

std::vector<std::pair<int, int>> resolve_passthrough_mapping(const NodeSchema& schema, const SchemaCatalog& catalog) {
    auto resolved = resolve_passthrough_semantics(schema, nullptr, catalog, nullptr);
    if (resolved.kind != PassthroughResolutionKind::VerifiedMapping) return {};
    return std::move(resolved.output_to_input);
}

std::filesystem::path default_run_semantics_path(const std::filesystem::path& exe_dir) {
    return exe_dir / L"resources" / L"editor" / L"run-semantics.json";
}

RunSemanticsLoadResult load_run_semantics_manifest_file(const std::filesystem::path& path) {
    RunSemanticsLoadResult res;
    res.path = path;

    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
        res.missing = true;
        res.error = "Run semantics manifest not found at " + path_to_utf8(path);
        return res;
    }

    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        res.error = "Failed to open run semantics manifest: " + path_to_utf8(path);
        return res;
    }

    std::ostringstream oss;
    oss << ifs.rdbuf();
    if (!ifs.good() && !ifs.eof()) {
        res.error = "Failed to read run semantics manifest: " + path_to_utf8(path);
        return res;
    }

    std::string raw = oss.str();
    std::string_view text = raw;
    if (text.size() >= 3u
        && static_cast<unsigned char>(text[0]) == 0xEFu
        && static_cast<unsigned char>(text[1]) == 0xBBu
        && static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.remove_prefix(3u);
    }

    const JsonParseResult parsed = parse_json(text);
    if (!parsed.ok) {
        res.error = "Invalid JSON in run semantics manifest: " + parsed.error;
        return res;
    }

    std::string manifest_error;
    if (!res.manifest.load_from_json(parsed.value, &manifest_error)) {
        res.error = std::move(manifest_error);
        return res;
    }

    res.ok = true;
    return res;
}

BackendRunPayloadResult build_backend_run_payload(
    const GraphStore& store,
    const SchemaCatalog& live_catalog,
    const BackendRunOptions& options
) {
    BackendRunPayloadResult res;
    const DocumentEnvelope& env = store.envelope();
    if (env.read_only) {
        res.error = !env.read_only_reason.empty()
            ? env.read_only_reason
            : "This chain is view-only and cannot be executed directly.";
        return res;
    }
    if (!env.has_envelope || env.is_legacy_elements || !env.migration.has_value()) {
        res.error = "This chain is from a legacy format and must be migrated before running.";
        return res;
    }
    if (*env.migration != kCurrentMigration) {
        res.error = "This chain uses migration " + std::to_string(*env.migration)
            + " (current is " + std::to_string(kCurrentMigration)
            + ") and must be migrated before running on the current backend.";
        return res;
    }

    if (store.nodes().empty()) {
        res.error = translate_run_message(options, "execution.noNodes", "There are no nodes to run.");
        return res;
    }
    if (live_catalog.empty()) {
        res.error = "Backend node catalog has not finished loading yet.";
        return res;
    }

    JsonValue options_json = JsonValue::make_object();
    if (options.package_settings.has_value()) {
        std::string settings_err;
        if (!validate_package_settings(*options.package_settings, settings_err)) {
            res.error = std::move(settings_err);
            return res;
        }
        options_json = *options.package_settings;
    }

    std::vector<NodeRecord> clip_projection;
    if (options.preview_clip_output) {
        if (!options.run_part || options.run_part->kind != BackendRunPartKind::UpTo) {
            res.error = "A clip preview requires a scoped source node.";
            return res;
        }
        const auto* viewer_schema = live_catalog.find(kClipPreviewSchemaId);
        const auto* viewer_input = viewer_schema ? viewer_schema->find_input(0) : nullptr;
        if (!viewer_input || !viewer_input->has_handle || !viewer_schema->has_side_effects) {
            res.error = "Preview Clips is not available in the running backend.";
            return res;
        }
        NodeRecord viewer;
        viewer.id = derive_unique_id(options.run_part->node_id + " clip viewer");
        viewer.schema_id = kClipPreviewSchemaId;
        // Match stock's stable viewer identity so repeating Preview reloads its existing window.
        // Keep the added node outside the editor store, history and document envelope.
        clip_projection = store.nodes();
        clip_projection.push_back(std::move(viewer));
    }
    const auto& raw_nodes = clip_projection.empty() ? store.nodes() : clip_projection;

    // 1. Index raw nodes and resolve the schemas for the execution projection.
    const size_t node_count = raw_nodes.size();
    std::unordered_map<std::string_view, size_t> node_index_by_id;
    node_index_by_id.reserve(node_count);
    std::vector<const NodeSchema*> opt_schemas(node_count, nullptr);

    for (size_t i = 0; i < node_count; ++i) {
        const NodeRecord& n = raw_nodes[i];
        if (n.id.empty()) {
            res.error = "Chain contains a node with an empty ID.";
            return res;
        }
        if (!node_index_by_id.try_emplace(n.id, i).second) {
            res.error = "Chain contains duplicate node ID '" + n.id + "'.";
            return res;
        }
        opt_schemas[i] = resolve_opt_schema(n.schema_id, live_catalog, options.editor_catalog);
    }

    InputOverridesByNode overrides;
    for (const auto& value : options.input_overrides) {
        const auto node = node_index_by_id.find(value.node_id);
        if (node == node_index_by_id.end() || !opt_schemas[node->second]
            || !opt_schemas[node->second]->find_input(value.input_id)) {
            res.error = "Run override refers to an unavailable node input.";
            return res;
        }
        overrides[node->second][value.input_id] = value.value;
    }

    std::optional<ProjEdge> clip_viewer_edge;
    std::vector<uint8_t> alive(node_count, 1u);
    size_t alive_count = node_count;
    if (options.run_part) {
        const auto root = node_index_by_id.find(options.run_part->node_id);
        if (root == node_index_by_id.end()) {
            res.error = "The scoped run target is unavailable.";
            return res;
        }
        retain_run_part(options.run_part->kind, root->second, store, overrides, alive);
        if (options.preview_clip_output) {
            const auto* root_schema = opt_schemas[root->second];
            const auto* output = root_schema ? root_schema->find_output(*options.preview_clip_output) : nullptr;
            if (!output || !output->has_handle) {
                res.error = "The selected clip output is unavailable.";
                return res;
            }
            const size_t viewer = node_count - 1u;
            alive[viewer] = 1u;
            clip_viewer_edge = ProjEdge{root->second, output->id, viewer, 0};
        }
        alive_count = static_cast<size_t>(std::count(alive.begin(), alive.end(), uint8_t{1}));
    }
    for (size_t i = 0; i < node_count; ++i) {
        if (!alive[i]) continue;
        const auto& type = raw_nodes[i].node_type;
        if (type == "iterator" || type == "iteratorHelper" || type == "newIterator") {
            res.error = "This chain uses legacy iterator nodes (migration "
                + std::to_string(env.migration.value_or(0)) + ") that must be migrated before running.";
            return res;
        }
    }

    // 2. Pre-pruning editorChain.ts edge projection (fitsNodes by declared ports + first edge
    // per target + iterative withoutCycles rooted in first outgoing-edge order).
    std::vector<DroppedEditorEdge> dropped_edge_infos;
    std::vector<ProjEdge> edges = project_editor_edges(
        store.edges(), node_index_by_id, opt_schemas, dropped_edge_infos,
        EdgeProjectionPurpose::Run, overrides, options.run_part ? &alive : nullptr
    );
    if (clip_viewer_edge) edges.push_back(*clip_viewer_edge);
    res.diagnostics.dropped_edges = dropped_edge_infos.size();

    auto format_node_ref = [&](std::optional<size_t> node_idx) -> std::string {
        if (!node_idx.has_value()) return "missing node";
        const size_t idx = *node_idx;
        const NodeSchema* s = opt_schemas[idx];
        const std::string label = (s && !s->name.empty()) ? s->name : raw_nodes[idx].schema_id;
        return label + " ('" + raw_nodes[idx].id + "')";
    };

    if (!dropped_edge_infos.empty()) {
        constexpr size_t kMaxDroppedWarnings = 8u;
        const size_t shown = std::min(dropped_edge_infos.size(), kMaxDroppedWarnings);
        for (size_t di = 0; di < shown; ++di) {
            const auto& d = dropped_edge_infos[di];
            res.diagnostics.warnings.push_back(
                "Dropped connection (" + format_node_ref(d.source_node) + " -> "
                + format_node_ref(d.target_node) + "): " + d.reason + "."
            );
        }
        if (dropped_edge_infos.size() > kMaxDroppedWarnings) {
            res.diagnostics.warnings.push_back(
                "Dropped " + std::to_string(dropped_edge_infos.size() - kMaxDroppedWarnings)
                + " additional invalid/competing/cyclic connection(s) during execution projection."
            );
        }
    }

    // 3. Up to 10 stock optimization passes (optimize.ts) on zero-copy index projection.
    std::vector<uint8_t> removed_by_disabled(node_count, 0u);
    size_t removed_disabled = 0u;
    size_t removed_side_effect_free = 0u;
    bool rewired_connections = false;

    for (int pass = 0; pass < 10; ++pass) {
        const size_t prev_alive = alive_count;
        const size_t prev_edges = edges.size();

        const size_t dis = remove_disabled_in_place(raw_nodes, alive, removed_by_disabled, edges);
        removed_disabled += dis;
        alive_count -= dis;
        trim_edges_in_place(alive, edges);

        const bool rewired = bypass_passthroughs_in_place(
            raw_nodes, alive, opt_schemas, edges, live_catalog, options.editor_catalog, options.semantics_manifest
        );
        rewired_connections |= rewired;

        const size_t sef = remove_side_effect_free_in_place(alive, opt_schemas, edges);
        removed_side_effect_free += sef;
        alive_count -= sef;
        trim_edges_in_place(alive, edges);

        if (alive_count == prev_alive && edges.size() == prev_edges && !rewired) {
            break;
        }
    }

    // 3b. Fail closed if discarding malformed/competing/cyclic edges disconnected an enabled
    // known effecting sink (e.g. Save/View) and caused it to disappear during optimization.
    // Intentionally disabled/dead branches and already-disconnected sinks are ignored.
    if (!dropped_edge_infos.empty()) {
        std::vector<std::string> lost_sinks;
        for (size_t i = 0; i < node_count; ++i) {
            if (alive[i] || removed_by_disabled[i] || raw_nodes[i].is_disabled) continue;
            const NodeSchema* s = opt_schemas[i];
            if (!s || !s->has_side_effects) continue;

            std::vector<std::string> reasons;
            for (const auto& d : dropped_edge_infos) {
                if (d.source_node == i || d.target_node == i) {
                    if (std::find(reasons.begin(), reasons.end(), d.reason) == reasons.end()) {
                        reasons.push_back(d.reason);
                    }
                }
            }
            if (reasons.empty()) {
                // Sink was already disconnected in the raw graph (no dropped edge touched it).
                continue;
            }

            const SchemaCatalog& title_cat = live_catalog.find(s->schema_id)
                ? live_catalog
                : (options.editor_catalog != nullptr ? *options.editor_catalog : live_catalog);
            std::string joined;
            for (size_t r = 0; r < reasons.size(); ++r) {
                if (r > 0u) joined += "; ";
                joined += reasons[r];
            }
            lost_sinks.push_back(
                format_node_title(title_cat, *s) + " (id '" + raw_nodes[i].id + "'): " + joined
            );
        }

        if (!lost_sinks.empty()) {
            if (lost_sinks.size() == 1u) {
                res.error = "Cannot run because discarding invalid connection(s) disconnected enabled output node "
                    + lost_sinks[0] + ".";
            } else {
                res.error = "Cannot run because discarding invalid connection(s) disconnected enabled output nodes:";
                for (const auto& item : lost_sinks) {
                    res.error += "\n- " + item;
                }
            }
            return res;
        }
    }

    if (alive_count == 0u) {
        if (removed_side_effect_free > 0u) {
            res.error = translate_run_message(
                options, "execution.noEffectiveNodes",
                "There are no nodes that have an effect. Try to view or output images/files.");
        } else if (removed_disabled > 0u) {
            res.error = translate_run_message(
                options, "execution.allNodesDisabled", "All nodes are disabled. There are no nodes to run.");
        } else {
            res.error = translate_run_message(options, "execution.noNodes", "There are no nodes to run.");
        }
        return res;
    }

    // 4. Verify every surviving executable node exists in live_catalog (unknown/active optional nodes fail here).
    std::vector<size_t> surviving_nodes;
    surviving_nodes.reserve(alive_count);
    std::vector<const NodeSchema*> live_schemas(node_count, nullptr);
    std::vector<std::string> missing_live_nodes;

    for (size_t i = 0; i < node_count; ++i) {
        if (!alive[i]) continue;
        const NodeRecord& n = raw_nodes[i];
        const NodeSchema* live_s = live_catalog.find(n.schema_id);
        if (!live_s) {
            std::string label = "'" + n.schema_id + "'";
            if (options.editor_catalog != nullptr) {
                if (const NodeSchema* ed = options.editor_catalog->find(n.schema_id)) {
                    if (!ed->name.empty()) {
                        label = ed->name + " ('" + n.schema_id + "')";
                    }
                    if (n.is_passthrough) {
                        const PassthroughResolution pt = resolve_passthrough_semantics(
                            *ed, options.semantics_manifest, live_catalog, options.editor_catalog
                        );
                        if (pt.kind == PassthroughResolutionKind::Unverifiable) {
                            label += " [marked passthrough, but " + pt.unverifiable_reason + "]";
                        }
                    }
                }
            }
            missing_live_nodes.push_back(std::move(label));
            continue;
        }
        live_schemas[i] = live_s;
        surviving_nodes.push_back(i);
    }

    if (!missing_live_nodes.empty()) {
        if (missing_live_nodes.size() == 1u) {
            res.error = "The node " + missing_live_nodes[0] + " is not available in the running backend.";
        } else {
            res.error = "The following nodes are not available in the running backend:";
            for (const auto& item : missing_live_nodes) {
                res.error += "\n- " + item;
            }
        }
        return res;
    }

    // 4b. Fail closed if any surviving flagged passthrough node has an unverifiable implicit bypass
    // mapping (missing manifest/entry or shape mismatch), rather than running its original transform.
    // Exact negative manifest entries, structural non-passthroughs, valid explicit mappings, and
    // unflagged Pass Through nodes are unaffected.
    {
        std::vector<std::string> unverifiable_bypasses;
        for (size_t idx : surviving_nodes) {
            const NodeRecord& n = raw_nodes[idx];
            if (!n.is_passthrough) continue;
            const NodeSchema& schema = *live_schemas[idx];
            const PassthroughResolution pt = resolve_passthrough_semantics(
                schema, options.semantics_manifest, live_catalog, options.editor_catalog
            );
            if (pt.kind == PassthroughResolutionKind::Unverifiable) {
                unverifiable_bypasses.push_back(
                    format_node_title(live_catalog, schema) + " (id '" + n.id
                    + "', schema '" + schema.schema_id + "'): " + pt.unverifiable_reason
                );
            }
        }
        if (!unverifiable_bypasses.empty()) {
            res.error = "Cannot run because passthrough/bypass semantics could not be verified "
                        "(refusing to execute the original transform):";
            for (const auto& item : unverifiable_bypasses) {
                res.error += "\n- " + item;
            }
            return res;
        }
    }

    // 4c. Verify surviving nodes carry exact supported iterator group metadata before lineage checks.
    {
        std::vector<std::string> iterator_meta_errors;
        for (size_t idx : surviving_nodes) {
            const NodeSchema& schema = *live_schemas[idx];
            if (const auto err = validate_supported_iterator_metadata(schema); err.has_value()) {
                iterator_meta_errors.push_back(
                    format_node_title(live_catalog, schema) + " (id '" + raw_nodes[idx].id
                    + "', schema '" + schema.schema_id + "'): " + *err
                );
            }
        }
        if (!iterator_meta_errors.empty()) {
            res.error = "Cannot run because surviving node schema(s) have unsupported iterator metadata:";
            for (const auto& item : iterator_meta_errors) {
                res.error += "\n- " + item;
            }
            return res;
        }
    }

    // 5. Index surviving edges and find a topological order. The ordered incoming edges
    // also provide lineage for the normalized graph below.
    std::unordered_map<size_t, std::unordered_map<int, const ProjEdge*>> incoming_by_port;
    std::vector<std::vector<const ProjEdge*>> incoming_in_order(node_count);
    std::vector<std::vector<const ProjEdge*>> outgoing(node_count);
    std::vector<size_t> in_degree(node_count, 0u);

    for (const auto& e : edges) {
        const NodeSchema* src_s = live_schemas[e.source];
        const NodeSchema* tgt_s = live_schemas[e.target];
        const OutputSchema* src_out = src_s->find_output(e.source_output_id);
        const InputSchema* tgt_inp = tgt_s->find_input(e.target_input_id);
        if (!src_out) {
            res.error = "Invalid handle: There is no output with id "
                + std::to_string(e.source_output_id) + " in " + src_s->name + ".";
            return res;
        }
        if (!tgt_inp) {
            res.error = "Invalid handle: There is no input with id "
                + std::to_string(e.target_input_id) + " in " + tgt_s->name + ".";
            return res;
        }
        incoming_by_port[e.target][e.target_input_id] = &e;
        incoming_in_order[e.target].push_back(&e);
        outgoing[e.source].push_back(&e);
        ++in_degree[e.target];
    }

    std::vector<size_t> topo_order;
    topo_order.reserve(surviving_nodes.size());
    for (size_t idx : surviving_nodes) {
        if (in_degree[idx] == 0u) topo_order.push_back(idx);
    }
    for (size_t cursor = 0; cursor < topo_order.size(); ++cursor) {
        const size_t src = topo_order[cursor];
        for (const ProjEdge* e : outgoing[src]) {
            const size_t tgt = e->target;
            if (--in_degree[tgt] == 0u) {
                topo_order.push_back(tgt);
            }
        }
    }

    if (topo_order.size() != surviving_nodes.size()) {
        res.error = "The chain's connections form a cycle and cannot run.";
        return res;
    }

    // 6. Project surviving node inputs (editorChain.ts toInputValue + defaults, zero NodeRecord mutation).
    const int exec_num = std::max(1, options.execution_number);
    std::unordered_map<size_t, std::unordered_map<int, ProjectedInputSlot>> projected_inputs;
    projected_inputs.reserve(surviving_nodes.size());

    for (size_t idx : surviving_nodes) {
        const auto inc_it = incoming_by_port.find(idx);
        const auto* inc_ptr = (inc_it != incoming_by_port.end()) ? &inc_it->second : nullptr;
        const auto change = overrides.find(idx);
        projected_inputs.emplace(
            idx,
            project_node_inputs(raw_nodes[idx], *live_schemas[idx], inc_ptr, exec_num,
                change == overrides.end() ? nullptr : &change->second)
        );
    }

    // 7. Build per-node condition contexts, normalize dependent active dropdowns across ALL
    // surviving nodes FIRST (Dropdown.tsx:462-474), then validate (checkNodeValidity.ts) so
    // cross-node null_unless checks always observe finalized upstream dropdown values.
    // Group ancestry is immutable for the run and shared by instances of the same live schema.
    std::unordered_map<const NodeSchema*, InputConditionsByPort> all_group_conds;
    const InputConditionsByPort no_group_conditions;
    for (size_t idx : surviving_nodes) {
        const NodeSchema* schema = live_schemas[idx];
        if (schema->group_layout.empty()) continue;
        auto [entry, inserted] = all_group_conds.try_emplace(schema);
        if (!inserted) continue;
        std::vector<const InputCondition*> cond_stack;
        std::vector<const InputCondition*> req_stack;
        collect_input_group_conditions(schema->group_layout, cond_stack, req_stack, false, entry->second);
    }

    // A live output fact belongs to the editor inputs. Frames/ranges, repaired values,
    // and dropped connections derive results from other inputs, including downstream.
    std::vector<uint8_t> projected_type_inputs(node_count);
    for (const auto& [node, _] : overrides) projected_type_inputs[node] = true;
    for (const auto& edge : dropped_edge_infos) {
        if (edge.target_node) projected_type_inputs[*edge.target_node] = true;
    }

    ConnectionTypes types(raw_nodes, live_catalog,
        [&](size_t node, int input) -> std::optional<IndexedOutput> {
            const auto found = incoming_by_port.find(node);
            if (found == incoming_by_port.end()) return std::nullopt;
            const auto edge = found->second.find(input);
            if (edge == found->second.end()) return std::nullopt;
            return IndexedOutput{edge->second->source, edge->second->source_output_id};
        },
        options.semantics_manifest,
        [&](size_t node, const InputSchema& input) -> const JsonValue* {
            const auto found = projected_inputs.find(node);
            if (found == projected_inputs.end()) return nullptr;
            const auto value = found->second.find(input.id);
            if (value == found->second.end() || !value->second.has_value || value->second.is_connected) return nullptr;
            return &value->second.value();
        },
        [&](size_t node) -> const RuntimeOutputTypes* {
            return projected_type_inputs[node] ? nullptr : store.runtime_output_types(raw_nodes[node].id);
        },
        [&](size_t node, size_t& cursor) -> std::optional<IndexedOutput> {
            const auto& incoming = incoming_in_order[node];
            if (cursor == incoming.size()) return std::nullopt;
            const auto& edge = *incoming[cursor++];
            return IndexedOutput{edge.source, edge.source_output_id};
        });

    // Scope and pruning retain the sources of surviving inputs. Rewiring, overrides and edge
    // repair may change those inputs, which stock still checks against the editor's lineage.
    const size_t editor_node_count = store.nodes().size();
    bool check_editor_lineage = rewired_connections && std::ranges::any_of(edges, [&](const ProjEdge& edge) {
        if (edge.target >= editor_node_count) return false;
        const auto& original = store.edges()[edge.record_index];
        return original.source != raw_nodes[edge.source].id || original.source_output_id != edge.source_output_id;
    });
    if (!check_editor_lineage && (!overrides.empty() || !dropped_edge_infos.empty())) {
        const auto& topology = store.topology_index();
        check_editor_lineage = std::ranges::any_of(surviving_nodes, [&](size_t node) {
            if (node >= editor_node_count) return false;
            return incoming_in_order[node].size() != topology.in_offset[node + 1u] - topology.in_offset[node];
        });
    }

    // Reuse the execution resolver when surviving wires match, otherwise use the store's own index.
    std::optional<ConnectionTypes> editor_lineage;
    if (check_editor_lineage) {
        editor_lineage.emplace(store, options.editor_catalog ? *options.editor_catalog : live_catalog);
    }

    auto make_cond_eval = [&](size_t idx) -> NodeConditionEval {
        const auto group_conds = all_group_conds.find(live_schemas[idx]);
        return NodeConditionEval{
            live_schemas[idx],
            &projected_inputs.at(idx),
            group_conds != all_group_conds.end() ? &group_conds->second : &no_group_conditions,
            &types,
            idx,
        };
    };

    // 7a. Normalize dependent active invalid dropdowns to first allowed option (Dropdown.tsx:462-474).
    // Fixed-point per node because changing one dropdown (e.g. Save Video Encoder) can affect
    // downstream conditional groups/dropdowns on the same node.
    for (size_t idx : topo_order) {
        const NodeSchema& schema = *live_schemas[idx];
        auto& slots = projected_inputs.at(idx);
        const NodeConditionEval cond_eval = make_cond_eval(idx);

        const size_t max_dd_passes = schema.inputs.size() + 1u;
        for (size_t dd_pass = 0; dd_pass < max_dd_passes; ++dd_pass) {
            bool changed = false;
            for (const auto& inp : schema.inputs) {
                if (classify_input_kind(inp.kind) != InputEditorKind::Dropdown) continue;
                auto& slot = slots.at(inp.id);
                if (slot.is_connected || !slot.has_value || cond_eval.is_input_hidden(inp.id)) continue;

                const DropdownOption* chosen = find_dropdown_option(inp, slot.value());
                if (!chosen || !chosen->condition.has_value() || cond_eval.eval(*chosen->condition)) {
                    continue;
                }

                const DropdownOption* first_avail = nullptr;
                for (const auto& cand : inp.options) {
                    if (!cand.condition.has_value() || cond_eval.eval(*cand.condition)) {
                        first_avail = &cand;
                        break;
                    }
                }
                if (first_avail != nullptr && first_avail->value != slot.value()) {
                    const std::string prev_label = chosen->label.empty()
                        ? slot.value().stringify_js()
                        : chosen->label;
                    const std::string next_label = first_avail->label.empty()
                        ? first_avail->value.stringify_js()
                        : first_avail->label;
                    slot.borrow(first_avail->value);
                    slot.repaired = true;
                    slot.repair_reason = "Option '" + prev_label
                        + "' is unavailable with the current settings; normalized to '"
                        + next_label + "'.";
                    changed = true;
                }
            }
            if (!changed) break;
        }

        projected_type_inputs[idx] |= std::ranges::any_of(slots, [](const auto& slot) {
            return slot.second.repaired;
        }) || std::ranges::any_of(schema.inputs, [](const InputSchema& input) { return input.kind == "static"; });
        if (projected_type_inputs[idx]) {
            res.runtime_type_exclusions.insert(raw_nodes[idx].id);
            for (const auto* edge : outgoing[idx]) projected_type_inputs[edge->target] = true;
        }
    }

    // 7b/7c. Collect active repair diagnostics/warnings and run pre-POST validation (checkNodeValidity.ts).
    std::vector<std::string> validation_errors;
    std::optional<ConnectionTypes> editor_type_diagnostics;

    for (size_t idx : surviving_nodes) {
        const NodeRecord& raw_node = raw_nodes[idx];
        const NodeSchema& schema = *live_schemas[idx];
        auto& slots = projected_inputs.at(idx);
        const NodeConditionEval cond_eval = make_cond_eval(idx);
        const auto inc_it = incoming_by_port.find(idx);
        const auto* inc_map = inc_it != incoming_by_port.end() ? &inc_it->second : nullptr;

        std::vector<std::string> missing_labels;
        std::string node_reason;

        for (const auto& inp : schema.inputs) {
            auto& slot = slots.at(inp.id);
            if (slot.is_connected) continue;
            const bool hidden = cond_eval.is_input_hidden(inp.id);

            if (!hidden && slot.repaired) {
                const std::string node_name = schema.name.empty() ? schema.schema_id : schema.name;
                res.diagnostics.repaired_inputs.push_back(RepairedInputDiagnostic{
                    raw_node.id,
                    node_name,
                    inp.id,
                    inp.label,
                    slot.repair_reason,
                });
                res.diagnostics.warnings.push_back(
                    format_node_title(live_catalog, schema) + " ('" + raw_node.id + "') > "
                    + inp.label + ": " + slot.repair_reason
                );
            }

            if (missing_required_value(inp, slot)) {
                bool required = !cond_eval.is_input_optional(inp, hidden);
                if (!required && editor_lineage) {
                    auto editor_conditions = cond_eval;
                    editor_conditions.editor_lineage = &*editor_lineage;
                    required = !editor_conditions.is_input_optional(inp, editor_conditions.is_input_hidden(inp.id));
                }
                if (required) {
                    missing_labels.push_back(inp.label);
                    continue;
                }
            }

            if (!slot.has_value) continue;
            const InputEditorKind kind = classify_input_kind(inp.kind);
            // A hidden input's value still has its type: stock refuses a number out of its range and a
            // colour of channels its input does not take (checkNodeValidity's inputErrors).
            if (hidden && kind != InputEditorKind::Number && kind != InputEditorKind::Slider
                && kind != InputEditorKind::Color) continue;

            switch (kind) {
                case InputEditorKind::Dropdown: {
                    const DropdownOption* chosen = find_dropdown_option(inp, slot.value());
                    if (!chosen && is_unavailable_registry_method(inp, &slot.value())) {
                        if (node_reason.empty()) {
                            node_reason = "Method " + slot.value().stringify_js()
                                + " is unavailable in the running VapourSynth function registry."
                                  " Restore the function or choose a different Method.";
                        }
                    } else if (chosen && chosen->condition.has_value() && !cond_eval.eval(*chosen->condition)) {
                        // Every option's condition was false (no available option to normalize to).
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label
                                + " has no available option under the node's current settings.";
                        }
                    }
                    break;
                }
                case InputEditorKind::Number:
                case InputEditorKind::Slider:
                case InputEditorKind::VideoSeek: {
                    const double raw_num = slot.value().as_number();
                    const double rounded = round_half_up_to_precision(raw_num, inp.precision);
                    if (inp.min_value.has_value() && std::isfinite(*inp.min_value) && rounded < *inp.min_value) {
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label + " value " + format_js_number(raw_num)
                                + " is below the minimum " + format_js_number(*inp.min_value) + ".";
                        }
                    } else if (inp.max_value.has_value() && std::isfinite(*inp.max_value) && rounded > *inp.max_value) {
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label + " value " + format_js_number(raw_num)
                                + " exceeds the maximum " + format_js_number(*inp.max_value) + ".";
                        }
                    } else if (kind == InputEditorKind::VideoSeek && !inp.min_value.has_value() && rounded < 0.0) {
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label + " frame number cannot be negative.";
                        }
                    }
                    break;
                }
                case InputEditorKind::Text: {
                    // Reuse authoring/input_values.hpp validation (UTF-8, minLength, invalidPattern),
                    // honoring Python TextInput.enforce's truncation boundary for maxLength.
                    const std::string& text = slot.value().as_string();
                    const std::optional<JsonValue> to_check = (inp.max_length.has_value()
                        && is_valid_utf8(text)
                        && utf8_codepoint_count(text) > *inp.max_length)
                        ? JsonValue(utf8_prefix_codepoints(text, *inp.max_length))
                        : slot.value();
                    const InputValueValidation check = validate_and_canonicalize_input_value(inp, to_check);
                    if (!check.ok && node_reason.empty()) {
                        node_reason = check.error;
                    }
                    break;
                }
                case InputEditorKind::Color: {
                    const ColorProjectionCheck color_check = parse_and_normalize_backend_color(
                        slot.value().as_string()
                    );
                    if (!color_check.ok) {
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label + " holds an invalid color value.";
                        }
                    } else if (!is_color_channel_count_allowed(inp, color_check.channels)) {
                        if (node_reason.empty()) {
                            node_reason = "Input " + inp.label + " does not support "
                                + std::to_string(color_check.channels) + "-channel colors.";
                        }
                    } else if (color_check.needs_normalization) {
                        // Mirror Python Color._norm component clamping in execution projection only.
                        slot.generate(JsonValue(color_check.normalized.to_color_json_string()));
                    }
                    break;
                }
                case InputEditorKind::File:
                case InputEditorKind::Directory:
                case InputEditorKind::Generic:
                case InputEditorKind::StaticValue:
                    break;
            }
        }

        // Stock bothValid(checkFeatures, checkNodeValidity): a feature that is not enabled is the node's reason.
        if (std::string features = missing_features_reason(schema, options); !features.empty()) {
            validation_errors.push_back("\xe2\x80\xa2 " + format_node_title(live_catalog, schema) + ": " + features);
            continue;
        }

        if (!missing_labels.empty()) {
            std::string joined;
            for (size_t i = 0; i < missing_labels.size(); ++i) {
                if (i > 0u) joined += ", ";
                joined += missing_labels[i];
            }
            validation_errors.push_back(
                "- " + format_node_title(live_catalog, schema)
                + ": Missing required input data: " + joined
            );
            continue;
        }

        // 7c. Validate effective output availability and the same assignments used while editing.
        if (node_reason.empty()) {
            for (const auto& output : schema.outputs) {
                if (const auto type = types.output(idx, output.id); type.never) {
                    node_reason = !type.never_error.empty() ? std::string(type.never_error)
                        : output.never_reason.empty() ? "Output " + output.label + " has no value with the current inputs."
                        : output.never_reason;
                    break;
                }
            }

            // Once Run rejects an output type, the editor's input errors take precedence.
            const auto& ordered_inputs = incoming_in_order[idx];
            if (!node_reason.empty() && !ordered_inputs.empty() && idx < editor_node_count && !overrides.contains(idx)) {
                const auto& editor_catalog = options.editor_catalog ? *options.editor_catalog : live_catalog;
                if (const auto* editor_schema = editor_catalog.find(raw_node.schema_id)) {
                    auto& editor_types = editor_lineage ? editor_lineage : editor_type_diagnostics;
                    if (!editor_types) editor_types.emplace(store, editor_catalog);

                    std::vector<int> connected_inputs;
                    connected_inputs.reserve(ordered_inputs.size());
                    for (const auto* edge : ordered_inputs) connected_inputs.push_back(edge->target_input_id);
                    if (auto issue = editor_types->input_validity_issue(idx, *editor_schema, connected_inputs);
                        issue && !issue->empty()) {
                        node_reason = std::move(*issue);
                    }
                }
            }
        }
        if (node_reason.empty() && inc_map != nullptr) {
            for (const auto& inp : schema.inputs) {
                const auto e_it = inc_map->find(inp.id);
                if (e_it == inc_map->end()) continue;
                const ProjEdge* e = e_it->second;
                const NodeSchema* src_schema = live_schemas[e->source];
                const OutputSchema* src_out = src_schema->find_output(e->source_output_id);
                if (!src_out) continue;

                if (!types.check(e->source, e->source_output_id, idx, inp, node_reason, false,
                        ConnectionTypeBasis::Current, ConnectionCheckContext::Existing)) break;
            }
        }
        if (node_reason.empty() && schema.kind != "regularNode") {
            auto issue = editor_lineage ? check_assigned_lineage(*editor_lineage, idx, schema) : std::nullopt;
            // Validate the iterator inputs of the actual payload as well.
            if (!issue) issue = check_assigned_lineage(types, idx, schema);
            if (issue) node_reason = std::move(*issue);
        }

        if (!node_reason.empty()) {
            validation_errors.push_back(
                "\xe2\x80\xa2 " + format_node_title(live_catalog, schema) + ": " + node_reason
            );
        }
    }

    if (!validation_errors.empty()) {
        res.error = translate_run_message(
            options, "execution.invalidNodes",
            "There are invalid nodes in the editor. Please fix them before running.");
        for (const auto& line : validation_errors) {
            res.error += "\n" + line;
        }
        return res;
    }

    // 8. Serialize surviving executable graph to exact POST /run JSON (toBackendJson.ts).
    // All inputs (including wired hidden inputs) serialize in exact live schema.inputs order.
    JsonValue data_arr = JsonValue::make_array();
    data_arr.as_array().reserve(surviving_nodes.size());
    res.runnable_node_ids.reserve(surviving_nodes.size());

    for (size_t idx : surviving_nodes) {
        const NodeRecord& raw_node = raw_nodes[idx];
        const NodeSchema& schema = *live_schemas[idx];
        const std::string_view node_type = (raw_node.node_type == "breakPoint" && schema.kind == "regularNode")
            ? "breakPoint"
            : std::string_view(schema.kind);
        if (node_type.empty()) {
            res.error = "Expected all nodes to have a node type, but " + schema.name + " did not.";
            return res;
        }

        JsonValue inputs_arr = JsonValue::make_array();
        inputs_arr.as_array().reserve(schema.inputs.size());

        const auto inc_it = incoming_by_port.find(idx);
        const auto* inc_map = (inc_it != incoming_by_port.end()) ? &inc_it->second : nullptr;
        const auto& slots = projected_inputs.at(idx);

        for (const auto& inp : schema.inputs) {
            if (inc_map != nullptr) {
                const auto e_it = inc_map->find(inp.id);
                if (e_it != inc_map->end()) {
                    const ProjEdge* e = e_it->second;
                    const auto out_idx = live_schemas[e->source]->find_output_index(e->source_output_id);
                    if (!out_idx.has_value()) {
                        res.error = "Invalid handle: There is no output with id "
                            + std::to_string(e->source_output_id) + " in "
                            + live_schemas[e->source]->name + ".";
                        return res;
                    }
                    JsonValue edge_in = JsonValue::make_object();
                    edge_in.as_object().reserve(3u);
                    edge_in.set("type", "edge");
                    edge_in.set("id", raw_nodes[e->source].id);
                    edge_in.set("index", static_cast<int64_t>(*out_idx));
                    inputs_arr.as_array().push_back(std::move(edge_in));
                    continue;
                }
            }

            JsonValue val(nullptr);
            if (const auto slot_it = slots.find(inp.id); slot_it != slots.end() && slot_it->second.has_value) {
                val = slot_it->second.value();
            }
            JsonValue val_in = JsonValue::make_object();
            val_in.as_object().reserve(2u);
            val_in.set("type", "value");
            val_in.set("value", std::move(val));
            inputs_arr.as_array().push_back(std::move(val_in));
        }

        JsonValue node_obj = JsonValue::make_object();
        node_obj.as_object().reserve(4u);
        node_obj.set("id", raw_node.id);
        node_obj.set("schemaId", raw_node.schema_id);
        node_obj.set("inputs", std::move(inputs_arr));
        node_obj.set("nodeType", node_type);
        data_arr.as_array().push_back(std::move(node_obj));

        res.runnable_node_ids.push_back(raw_node.id);
        if (schema.kind == "generator") {
            res.generator_node_ids.insert(raw_node.id);
        }
        if (const auto* seek = find_video_seek_input(schema)) {
            std::optional<std::string> source_file;
            if (const auto* file = find_source_file_input(schema)) {
                const auto typed = types.assigned_input(idx, file->id);
                const auto path = typed.string_literal();
                source_file = path ? std::string(*path) : std::string{};
            }
            res.seek_outputs.emplace(raw_node.id, BackendRunPayloadResult::SeekOutputs{
                *seek->seek_frame_count_output_id, *seek->seek_fps_output_id, std::move(source_file)});
        }
    }

    JsonValue req = JsonValue::make_object();
    req.as_object().reserve(3u);
    req.set("data", std::move(data_arr));
    req.set("options", std::move(options_json));
    req.set("sendBroadcastData", true);
    res.ok = true;
    res.request_json = std::move(req);
    apply_seek_preview_options(options, res);
    return res;
}

static BackendRunPayloadResult build_individual_source_preview_payload(
    const GraphStore& store,
    const SchemaCatalog& live_catalog,
    std::string_view node_id,
    const BackendRunOptions& options, bool automatic
) {
    BackendRunPayloadResult result;
    if (!store.envelope().can_run()) {
        result.error = "This chain must be editable and current before previewing a source.";
        return result;
    }
    const auto index = store.find_node_index(node_id);
    if (!index) {
        result.error = "The source node was removed.";
        return result;
    }
    const auto& node = store.nodes()[*index];
    const auto* schema = live_catalog.find(node.schema_id);
    const auto* seek = schema ? find_video_seek_input(*schema) : nullptr;
    if (!schema || (automatic ? !can_automatically_preview_source(store, *schema, *index)
                              : !seek || schema->kind != "generator" || !schema->has_side_effects)) {
        result.error = "This source is unavailable for individual preview.";
        return result;
    }
    const auto& topology = store.topology_index();
    if ((!automatic && node.is_disabled) || topology.in_offset[*index] != topology.in_offset[*index + 1]) {
        result.error = "Previewing a video source directly requires an enabled source with no input connections.";
        return result;
    }
    JsonValue settings = JsonValue::make_object();
    if (options.package_settings) {
        if (!validate_package_settings(*options.package_settings, result.error)) return result;
        settings = *options.package_settings;
    }
    InputOverridesByPort seek_override;
    for (const auto& override : options.input_overrides) {
        if (seek && override.node_id == node.id && override.input_id == seek->id) {
            seek_override.emplace(seek->id, override.value);
        }
    }
    const auto slots = project_node_inputs(node, *schema, nullptr, std::max(1, options.execution_number), &seek_override);
    InputConditionsByPort group_conditions;
    if (automatic) {
        std::vector<const InputCondition*> conditional, required;
        collect_input_group_conditions(schema->group_layout, conditional, required, false, group_conditions);
    }
    const NodeConditionEval conditions{schema, &slots, &group_conditions};
    JsonValue inputs = JsonValue::make_array();
    inputs.as_array().reserve(schema->inputs.size());
    for (const auto& input : schema->inputs) {
        const auto& slot = slots.at(input.id);
        if (!automatic && input.kind == "file" && !input.optional && missing_required_value(input, slot)) {
            result.error = "Choose a file in " + input.label + " before previewing this source.";
            return result;
        }
        if (automatic && !conditions.is_input_optional(input, conditions.is_input_hidden(input.id))
            && missing_required_value(input, slot)) {
            result.error = "Missing required input data: " + input.label;
            return result;
        }
        if (slot.repaired || input.kind == "static") result.runtime_type_exclusions.insert(node.id);
        inputs.as_array().push_back(slot.has_value ? slot.value() : JsonValue(nullptr));
    }
    result.request_json = JsonValue::make_object();
    result.request_json.as_object().reserve(4u);
    result.request_json.set("id", node.id);
    result.request_json.set("schemaId", node.schema_id);
    result.request_json.set("inputs", std::move(inputs));
    result.request_json.set("options", std::move(settings));
    result.runnable_node_ids.push_back(node.id);
    if (seek) {
        std::optional<std::string> source_file;
        if (const auto* file = find_source_file_input(*schema)) source_file = slots.at(file->id).value().as_string();
        result.seek_outputs.emplace(node.id, BackendRunPayloadResult::SeekOutputs{
            *seek->seek_frame_count_output_id, *seek->seek_fps_output_id, std::move(source_file)});
    }
    result.individual_preview_node = node.id;
    result.frame_preview = true;
    result.ok = true;
    if (!automatic) apply_seek_preview_options(options, result);
    return result;
}

BackendRunPayloadResult build_video_source_preview_payload(
    const GraphStore& store, const SchemaCatalog& live_catalog, std::string_view node_id,
    const BackendRunOptions& options
) {
    return build_individual_source_preview_payload(store, live_catalog, node_id, options, false);
}

BackendRunPayloadResult build_automatic_source_preview_payload(
    const GraphStore& store, const SchemaCatalog& live_catalog, std::string_view node_id,
    const BackendRunOptions& options
) {
    return build_individual_source_preview_payload(store, live_catalog, node_id, options, true);
}

BackendRunPayloadResult build_backend_run_payload(
    const GraphStore& store,
    const SchemaCatalog& catalog
) {
    return build_backend_run_payload(store, catalog, BackendRunOptions{});
}


namespace {

std::string_view execution_source_field(const JsonValue& obj, std::string_view key) noexcept {
    const auto* field = obj.find(key);
    return field && field->is_string() ? std::string_view(field->as_string()) : std::string_view{};
}

std::string format_execution_input(const InputSchema& input, const JsonValue* reported) {
    if (!reported) return "*unknown*";
    const auto type = execution_source_field(*reported, "type");
    if (type == "formatted") return std::string(execution_source_field(*reported, "formatString"));
    if (type == "unknown") {
        return "Value of type '" + std::string(execution_source_field(*reported, "typeModule"))
            + "." + std::string(execution_source_field(*reported, "typeName")) + "'";
    }
    if (type == "pending") return "Pending. The value hasn't been computed.";
    const auto* value = reported->find("value");
    if (!value) return "*unknown*";
    if (input.kind == "dropdown") {
        const auto option = std::ranges::find(input.options, *value, &DropdownOption::value);
        if (option != input.options.end()) return option->label;
    }
    if (value->is_null()) return "None";
    std::string result = value->stringify_js();
    if (value->is_number() && (input.kind == "number" || input.kind == "slider")) result += input.unit;
    return result;
}

} // namespace

NodeListFailureText node_list_failure_text(const I18nTranslator& translator, std::string_view error, bool fetch_failed) {
    NodeListFailureText text;
    text.title = fetch_failed
        ? std::string("Critical Error")
        : translator.translate("error.title.unableToProcessNodes", "Unable to process backend nodes.");
    text.message = translator.translate("error.message.criticalBackend",
        "A critical error occurred while processing the node data returned by the backend.");
    text.message += "\n\n";
    if (fetch_failed) {
        text.message += translator.translate("error.error", "Error");
        text.message += ": ";
    }
    text.message += error;
    return text;
}

std::string format_execution_failure(
    const ExecutionFailure& failure, const SchemaCatalog& catalog, const GraphStore& store, ExecutionFailureForm form
) {
    const auto* schema = catalog.find(execution_source_field(failure.source, "schemaId"));
    if (!schema) return failure.message;
    const bool shared_name = std::ranges::any_of(catalog.schema_order(), [&](const auto& id) {
        const auto* other = catalog.find(id);
        return other && other != schema && other->name == schema->name;
    });
    std::string name = shared_name ? schema->category + " " + schema->name : schema->name;
    name += " node";
    if (const auto* node = store.find_node(execution_source_field(failure.source, "nodeId"));
        node && !node->node_name.empty()) name += " (called " + node->node_name + ")";
    std::string message = "An error occurred in a " + name + ":\n\n";
    const auto first = failure.message.find_first_not_of(" \t\r\n");
    if (first != std::string::npos) {
        const auto last = failure.message.find_last_not_of(" \t\r\n");
        message.append(failure.message, first, last - first + 1);
    }
    if (schema->inputs.empty()) return message;
    message += "\n\nInput values:";
    const auto* inputs = failure.source.find("inputs");
    const std::string_view bullet = form == ExecutionFailureForm::CommandLine ? "- " : "\xe2\x80\xa2 ";
    for (const auto& input : schema->inputs) {
        const auto* value = inputs ? inputs->find(std::to_string(input.id)) : nullptr;
        message += "\n";
        message += bullet;
        message += input.label + ": " + format_execution_input(input, value);
    }
    return message;
}

} // namespace cn::app
