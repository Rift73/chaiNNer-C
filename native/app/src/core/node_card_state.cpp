#include "core/node_card_state.hpp"

#include "authoring/input_values.hpp"
#include "core/backend_json.hpp"
#include "core/navi/catalog_functions.hpp"
#include "core/navi/graph_types.hpp"
#include "core/navi/type_tags.hpp"
#include "render/text_shaper.hpp"

#include "chainner_hir.h"
extern "C" {
#include "unicode_tables.h"
}

#include <algorithm>
#include <cmath>
#include <span>

namespace cn::app {

namespace {

bool is_required(const NodeSchema& schema, size_t input_index, const NodeRecord& node,
                 size_t node_index, ConnectionTypes& types) {
    const auto& input = schema.inputs[input_index];
    const bool required = !input.optional;
    if (input_index >= schema.input_to_layout_index.size() || schema.input_to_layout_index[input_index] < 0) return required;

    const auto& layout = schema.cached_input_layout[schema.input_to_layout_index[input_index]];
    bool required_group = false;
    for (uint32_t i = layout.cond_begin; i < layout.cond_begin + layout.cond_count; ++i) {
        const auto& condition = schema.flattened_conditions[i];
        if (!condition.from_conditional_group) {
            if (required || input.kind != "generic") continue;
            required_group = true;
        }
        if (evaluate_input_condition_state(condition.condition, schema, node.input_data,
                types, node_index) != InputConditionState::Active) return false;
    }
    return required || required_group;
}

std::string invalid_reason(const NodeSchema& schema, const NodeRecord& node, size_t index,
                           ConnectionTypes& types, std::span<const int> connected,
                           int& sole_missing_required_input_id) {

    std::string missing;
    size_t missing_count = 0;
    int last_missing_input_id = -1;
    for (size_t i = 0; i < schema.inputs.size(); ++i) {
        const auto& input = schema.inputs[i];
        if (std::ranges::find(connected, input.id) != connected.end() || !is_required(schema, i, node, index, types)) continue;
        const auto* value = resolve_effective_input_value(schema, node.input_data, input.id);
        if (value && !value->is_null()) {
            const auto kind = classify_input_kind(input.kind);
            const bool must_have_text = kind == InputEditorKind::File || kind == InputEditorKind::Directory
                || (kind == InputEditorKind::Text && !input.allow_empty_string);
            if (!must_have_text || !value->is_string() || !value->as_string().empty()) continue;
        }
        ++missing_count;
        last_missing_input_id = input.id;
        if (!missing.empty()) missing += ", ";
        missing += input.label;
    }
    if (!missing.empty()) {
        if (missing_count == 1u) sole_missing_required_input_id = last_missing_input_id;
        return "Missing required input data: " + missing;
    }

    if (auto issue = types.type_validity_issue(index, schema, connected)) return *issue;
    if (is_auto_iterable(schema)) return {};
    for (const auto& input : schema.inputs) {
        const auto wire = types.incoming_source(index, input.id);
        if (!wire) continue;
        const bool iterated = types.output_is_iterated(wire->node, wire->port);
        const bool expected = is_iterated_input(schema, input.id);
        if (expected && !iterated) return "Input " + input.label + " expects a sequence.";
        if (!expected && iterated) return "Input " + input.label + " cannot be connected to a sequence.";
    }
    return {};
}

std::optional<size_t> connected_viewer(const GraphStore& store, const GraphTopologyIndex& graph,
                                       size_t node, int output_id) {
    const EdgeRecord* first = nullptr;
    std::optional<size_t> viewer;
    for (uint32_t i = graph.out_offset[node]; i < graph.out_offset[node + 1u]; ++i) {
        const auto edge = graph.out_edges[i];
        const auto& wire = store.edges()[edge];
        if (wire.source_output_id != output_id || (first && wire.id >= first->id)) continue;
        const auto target = graph.edge_target_node[edge];
        if (target == GraphTopologyIndex::kInvalidNodeIndex || store.nodes()[target].schema_id != kImageViewerSchemaId) continue;
        // React Flow supplies the stock eye handler with edges sorted by ID.
        first = &wire;
        viewer = target;
    }
    return viewer;
}

std::string_view channel_text(uint8_t channels) {
    if (channels == kChannel1) return "Gray";
    if (channels == kChannel3) return "RGB";
    if (channels == kChannel4) return "RGBA";
    return {};
}

std::string_view declared_input_type_tag(const ConnectionType& definition) {
    if (definition.domains == kTypeImage) return channel_text(definition.image_channels);
    if (definition.domains == kTypeColor) return channel_text(definition.color_channels);
    if (definition.domains == (kTypeImage | kTypeColor)
        && definition.image_channels == definition.color_channels) return channel_text(definition.image_channels);
    return {};
}

bool has_unbounded_input_sequence(const NodeSchema& schema, int input_id) {
    return std::ranges::any_of(schema.iterator_inputs, [&](const auto& iterator) {
        if (std::ranges::find(iterator.inputs, input_id) == iterator.inputs.end()) return false;
        const auto& type = iterator.sequence_type;
        if (type.is_string()) return type.as_string() == "Sequence";
        const auto* name = type.find("name");
        const auto* fields = type.find("fields");
        const auto* length = fields ? fields->find("length") : nullptr;
        return name && name->as_string() == "Sequence" && (!length || length->as_string() == "uint");
    });
}

bool is_input_label_inactive(const NodeSchema& schema, const NodeRecord& node, size_t node_index,
                             size_t input_index, ConnectionTypes& types) {
    if (!schema.has_any_conditions || input_index >= schema.input_to_layout_index.size()) return false;
    const int32_t row = schema.input_to_layout_index[input_index];
    if (row < 0) return false;
    const auto& layout = schema.cached_input_layout[static_cast<size_t>(row)];
    const auto conditions = std::span(schema.flattened_conditions).subspan(layout.cond_begin, layout.cond_count);
    return std::ranges::any_of(conditions, [&](const auto& condition) {
        return condition.from_conditional_group && evaluate_input_condition_state(
            condition.condition, schema, node.input_data, types, node_index) == InputConditionState::Inactive;
    });
}

bool path_tag_word_endpoint(std::string_view text) {
    const auto first = static_cast<unsigned char>(text.front());
    if (first < 0x80u) {
        return first == '_' || (first >= '0' && first <= '9')
            || (first >= 'A' && first <= 'Z') || (first >= 'a' && first <= 'z');
    }
    const auto units = decode_utf8_to_utf16_checked(text.substr(0, 4), false, 2).utf16;
    if (units.empty()) return false;
    auto cp = static_cast<uint32_t>(units.front());
    if (cp >= 0xD800u && cp <= 0xDBFFu && units.size() == 2u) {
        cp = 0x10000u + ((cp - 0xD800u) << 10u) + (static_cast<uint32_t>(units.back()) - 0xDC00u);
    }
    const std::span categories(chn_ut_general_category_by_name, chn_ut_general_category_by_name_len);
    for (const std::string_view name : {"Letter", "Number"}) {
        const auto category = std::ranges::lower_bound(categories, name, {},
            [](const auto& entry) { return std::string_view(entry.name); });
        if (category == categories.end() || std::string_view(category->name) != name) continue;
        const std::span ranges(category->ranges, category->len);
        const auto range = std::ranges::lower_bound(ranges, cp, {}, &chn_hir_class_unicode_range::end);
        if (range != ranges.end() && range->start <= cp) return true;
    }
    return false;
}

bool path_tag_keeps_suffix(std::string_view path) {
    if (path.empty() || !path_tag_word_endpoint(path)) return false;
    size_t last = path.size() - 1u;
    while (last > 0 && (static_cast<unsigned char>(path[last]) & 0xC0u) == 0x80u) --last;
    return path_tag_word_endpoint(path.substr(last));
}

void collect_inactive_groups(std::span<const GroupLayoutItem> items, const NodeSchema& schema,
    const NodeRecord& node, size_t node_index, ConnectionTypes& types, std::vector<int>& inactive) {
    for (const auto& item : items) {
        if (!item.is_group) continue;
        if (item.kind == "conditional" && item.condition
            && !evaluate_input_condition(*item.condition, schema, node.input_data, types, node_index)) {
            inactive.push_back(item.id);
        }
        collect_inactive_groups(item.items, schema, node, node_index, types, inactive);
    }
}

std::optional<std::string> compact_output_tag(std::string_view value, bool path) {
    const size_t limit = path ? 14u : 16u;
    if (value.size() <= limit) return std::nullopt;
    // Keep enough complete UTF-8 to take the same UTF-16 slice as JavaScript.
    const size_t edge_bytes = (limit + 1u) * 3u;
    auto edge = value;
    if (value.size() > edge_bytes) {
        edge = path ? value.substr(utf8_snap_to_boundary(value, value.size() - edge_bytes))
            : value.substr(0u, utf8_snap_to_boundary(value, edge_bytes));
    }
    const auto decoded = decode_utf8_to_utf16_checked(edge, false, edge.size()).utf16;
    if (edge.size() == value.size() && decoded.size() <= limit) return std::nullopt;
    const std::wstring_view units(decoded);
    const size_t take = std::min(limit, units.size());
    // If the stock code-unit slice bisects a surrogate pair, render the orphan
    // as a replacement character without changing the value in the tooltip.
    return encode_utf16_to_utf8(units.substr(path ? units.size() - take : 0u, take));
}

void project_output_tags(NodeCardState::Output& row, ConnectionTypes& types, size_t node,
                         const OutputSchema& output, const navi::Scope& scope) {
    const auto* instance = types.evaluated().node(node);
    if (!instance) return;
    const auto value = instance->outputs.find(output.id);
    if (value == instance->outputs.end()) return;
    const auto sequence = instance->output_sequence.find(output.id);
    const auto sequence_type = sequence == instance->output_sequence.end()
        ? std::nullopt : std::optional(sequence->second);
    using Tag = NodeCardState::Output::Tag;
    for (auto& value_tag : navi::type_tags(value->second, sequence_type, scope)) {
        if (value_tag.kind == navi::TypeTag::Kind::Literal) {
            row.tags.emplace_back(std::move(value_tag.value), std::move(value_tag.tooltip));
            continue;
        }
        const bool path = value_tag.kind == navi::TypeTag::Kind::Path;
        auto& tag = row.tags.emplace_back(value_tag.value, path ? Tag::Kind::Path : Tag::Kind::String);
        if (output.kind == "generic") {
            if (path && path_tag_keeps_suffix(tag.text)) tag.presentation = Tag::Presentation::PathSuffix;
        } else if (auto compact = compact_output_tag(tag.text, path)) {
            tag.presentation = Tag::Presentation::Compact;
            tag.hint = std::move(tag.text);
            tag.text = std::move(*compact);
        }
    }
}

} // namespace

std::string documentation_example_invalid_reason(
    const NodeSchema& schema, const JsonValue& input_data, const SchemaCatalog& catalog
) {
    NodeRecord example;
    example.schema_id = schema.schema_id;
    example.node_type = schema.kind;
    example.input_data = input_data;
    ConnectionTypes types(std::span<const NodeRecord>(&example, 1), catalog,
        [](size_t, int) -> std::optional<IndexedOutput> { return std::nullopt; });
    std::vector<int> connected;
    // Documentation examples treat their required generic inputs as supplied.
    for (const auto& input : schema.inputs) {
        if (input.kind == "generic" && !input.optional) connected.push_back(input.id);
    }
    int sole_missing_input = -1;
    return invalid_reason(schema, example, 0u, types, connected, sole_missing_input);
}

bool is_nameable_image_input(const NodeSchema& schema, int input_id) noexcept {
    const auto* output = schema.find_output(input_id);
    return output && output->kind == "large-image" && std::ranges::count_if(schema.outputs,
        [](const auto& port) { return port.kind == "large-image"; }) >= 2;
}

std::string_view generic_input_label(const NodeSchema& schema, const NodeRecord& node, const InputSchema& input) {
    const auto* names = node.image_compare.find("names");
    if (!names || !is_nameable_image_input(schema, input.id)) return input.label;
    const auto* name = names->find(std::to_string(input.id));
    if (!name || !name->is_string()) return input.label;
    const std::string_view text = name->as_string();
    constexpr std::string_view spaces = " \t\r\n\f\v";
    const size_t start = text.find_first_not_of(spaces);
    return start == std::string_view::npos ? std::string_view{input.label}
        : text.substr(start, text.find_last_not_of(spaces) - start + 1u);
}

bool can_view_image_output(ConnectionTypes& types, const NodeSchema& schema, const OutputSchema& output,
                           const ConnectionType& current) {
    if (output.kind != "generic" || !output.has_handle) return false;
    const auto definition = types.default_output(schema, output);
    if (definition.domains == kTypeImage && !definition.nullable) return true;
    if (definition.domains != kTypeUnknown && !(definition.domains & (kTypeImage | kTypeAny))) return false;
    return current.domains == kTypeImage && !current.nullable && !current.unavailable;
}

bool image_viewer_available(const SchemaCatalog& catalog) noexcept {
    const auto* viewer = catalog.find(kImageViewerSchemaId);
    const auto* first = viewer && !viewer->deprecated ? viewer->find_input(0) : nullptr;
    return first && first->has_handle;
}

NodeModeState node_mode_state(const NodeRecord& node, const NodeSchema* schema, const SchemaCatalog& catalog) {
    NodeModeState state;
    if (is_note_schema(node.schema_id) || is_breakpoint_node(node)) return state;
    if (schema) {
        state.can_disable = schema->has_side_effects || !schema->outputs.empty();
        const auto* semantics = catalog.run_semantics().find_matching(*schema);
        state.can_skip = semantics && semantics->can_passthrough;
    }
    if (node.is_disabled) state.mode = NodeMode::Disabled;
    else if (node.is_passthrough && state.can_skip) state.mode = NodeMode::Skipped;
    return state;
}

NodeMode next_node_mode(NodeModeState state) noexcept {
    if (state.mode == NodeMode::Enabled && state.can_disable) return NodeMode::Disabled;
    if (state.mode != NodeMode::Skipped && state.can_skip) return NodeMode::Skipped;
    return NodeMode::Enabled;
}

void NodeCardStates::clear() noexcept {
    instance_ = document_ = content_ = topology_ = catalog_ = runtime_output_ = 0;
    states_.clear();
    layout_candidates_.clear();
}

std::string_view NodeCardState::connected_value_display(size_t schema_index) const noexcept {
    if (schema_index >= input_sockets.size()) return {};
    const uint32_t slot = input_sockets[schema_index].connected_value_slot;
    const auto* text = slot ? std::get_if<std::string>(&connected_values[slot - 1u]) : nullptr;
    return text ? std::string_view(*text) : std::string_view{};
}

std::optional<double> NodeCardState::connected_number(size_t schema_index) const noexcept {
    if (schema_index >= input_sockets.size()) return std::nullopt;
    const uint32_t slot = input_sockets[schema_index].connected_value_slot;
    const auto* value = slot ? std::get_if<double>(&connected_values[slot - 1u]) : nullptr;
    return value ? std::optional{*value} : std::nullopt;
}

bool NodeCardState::conditional_group_active(int group_id) const noexcept {
    return !std::ranges::binary_search(inactive_group_ids, group_id);
}

std::span<const uint8_t> NodeCardState::option_flags_for(size_t schema_index, size_t count) const noexcept {
    if (schema_index >= input_sockets.size()) return {};
    const uint32_t slot = input_sockets[schema_index].option_flags_slot;
    if (slot == 0u) return {};
    return std::span(option_flags).subspan(slot - 1u, count);
}

std::span<const size_t> NodeCardStates::sync(const GraphStore& store, const SchemaCatalog& catalog) {
    if (instance_ == store.instance_id() && document_ == store.document_id() && content_ == store.content_revision()
        && topology_ == store.topology_revision() && catalog_ == catalog.generation()
        && runtime_output_ == store.runtime_output_revision()) return {};
    instance_ = store.instance_id();
    document_ = store.document_id();
    content_ = store.content_revision();
    topology_ = store.topology_revision();
    catalog_ = catalog.generation();
    runtime_output_ = store.runtime_output_revision();
    states_.resize(store.nodes().size());
    layout_candidates_.clear();

    ConnectionTypes types(store, catalog);
    const auto& topology = store.topology_index();
    std::vector<int> connected;
    std::vector<int> inactive_groups;
    std::vector<int> dangling_inputs;
    std::vector<size_t> disabled;
    std::string converted_text;
    for (size_t i = 0; i < states_.size(); ++i) {
        const auto& node = store.nodes()[i];
        const auto* schema = catalog.find(node.schema_id);
        const bool note = is_note_schema(node.schema_id);
        const bool breakpoint = is_breakpoint_node(node);
        auto& state = states_[i];
        state.mode = node_mode_state(node, schema, catalog);
        state.output_sockets.clear();
        state.connected_values.clear();
        state.option_flags.clear();
        if (!schema || note || breakpoint) {
            if (!state.key_info.empty()) {
                state.key_info.clear();
                layout_candidates_.push_back(i);
            }
            state.input_sockets.clear();
            state.inactive_group_ids.clear();
        }
        state.sole_missing_required_input_id = -1;
        if (note) {
            state.invalid_reason.clear();
            continue;
        }
        if (schema) {
            connected.clear();
            for (auto edge = topology.in_offset[i]; edge < topology.in_offset[i + 1u]; ++edge) {
                const auto wire = topology.in_edges[edge];
                if (topology.edge_source_node[wire] == GraphTopologyIndex::kInvalidNodeIndex) continue;
                const auto input = store.edges()[wire].target_input_id;
                if (schema->find_input(input)) connected.push_back(input);
            }
            state.invalid_reason = invalid_reason(*schema, node, i, types, connected,
                                                  state.sole_missing_required_input_id);
        } else {
            state.invalid_reason = "Node schema is unavailable.";
        }
        if (node.is_disabled) disabled.push_back(i);
        state.breakpoint_type_mask = kTypeUnknown;
        if (breakpoint) {
            state.invalid_reason.clear();
            state.sole_missing_required_input_id = -1;
            uint32_t mask = kTypeUnknown;
            if (const auto wire = types.incoming_source(i, 0)) {
                mask = types.output(wire->node, wire->port).domains;
            }
            if (mask == kTypeUnknown || (mask & kTypeAny) != 0u) {
                size_t cur = i;
                for (unsigned hop = 0; hop < 64u; ++hop) {
                    const uint32_t in_begin = topology.in_offset[cur];
                    const uint32_t in_end = topology.in_offset[cur + 1u];
                    if (in_begin >= in_end) break;
                    const uint32_t edge_idx = topology.in_edges[in_begin];
                    const uint32_t src_node = topology.edge_source_node[edge_idx];
                    if (src_node == GraphTopologyIndex::kInvalidNodeIndex || src_node >= store.nodes().size()) break;
                    if (is_breakpoint_node(store.nodes()[src_node])) {
                        cur = src_node;
                        continue;
                    }
                    const int out_port = store.edges()[edge_idx].source_output_id;
                    const uint32_t resolved = types.output(src_node, out_port).domains;
                    if (resolved != kTypeUnknown) {
                        mask = resolved;
                    } else if (const NodeSchema* src_schema = catalog.find(store.nodes()[src_node].schema_id)) {
                        if (const OutputSchema* out_schema = src_schema->find_output(out_port)) {
                            mask = src_schema->precomputed_ready
                                ? out_schema->resolved_type_mask
                                : infer_output_port_type_mask(*out_schema, src_schema);
                        }
                    }
                    break;
                }
            }
            state.breakpoint_type_mask = mask;
            continue;
        }
        if (!schema) continue;
        auto key_info = node.is_collapsed ? resolve_node_key_info(*schema, node, i, types) : std::string{};
        const bool key_info_changed = state.key_info != key_info;
        if (key_info_changed) state.key_info = std::move(key_info);
        const bool recursive_layout = schema->uses_recursive_input_layout();
        inactive_groups.clear();
        if (!node.is_collapsed && recursive_layout && (schema->has_any_conditions || !schema->precomputed_ready)) {
            collect_inactive_groups(schema->group_layout, *schema, node, i, types, inactive_groups);
            std::ranges::sort(inactive_groups);
        }
        bool conditions_changed = state.inactive_group_ids != inactive_groups;
        if (conditions_changed) state.inactive_group_ids.swap(inactive_groups);

        dangling_inputs.clear();
        if (!node.is_collapsed) {
            for (uint32_t k = topology.in_offset[i]; k < topology.in_offset[i + 1u]; ++k) {
                const uint32_t edge = topology.in_edges[k];
                if (topology.edge_source_node[edge] == GraphTopologyIndex::kInvalidNodeIndex) {
                    dangling_inputs.push_back(store.edges()[edge].target_input_id);
                }
            }
        }
        state.input_sockets.resize(schema->inputs.size());
        state.output_sockets.resize(schema->outputs.size());
        size_t input_index = 0;
        for (const auto& input : schema->inputs) {
            auto& socket = state.input_sockets[input_index];
            const bool was_inactive = socket.conditionally_inactive;
            socket = {};
            if (!node.is_collapsed) {
                if (input.kind == "generic" || input.kind == "color") {
                    socket.declared_tag = declared_input_type_tag(types.default_input(*schema, input));
                    socket.unbounded_sequence = has_unbounded_input_sequence(*schema, input.id);
                    socket.conditionally_required = input.kind == "generic" && input.optional
                        && is_required(*schema, input_index, node, i, types);
                }
                socket.conditionally_inactive = is_input_label_inactive(*schema, node, i, input_index, types);
                if (!recursive_layout && socket.conditionally_inactive != was_inactive) conditions_changed = true;

                const bool conditional_options = schema->precomputed_ready ? input.has_option_conditions
                    : std::ranges::any_of(input.options, [](const auto& option) { return option.condition.has_value(); });
                if (conditional_options) {
                    socket.option_flags_slot = static_cast<uint32_t>(state.option_flags.size()) + 1u;
                    for (const auto& option : input.options) {
                        state.option_flags.push_back(static_cast<uint8_t>(!option.condition
                            || evaluate_input_condition(*option.condition, *schema, node.input_data, types, i)));
                    }
                }
            }
            ++input_index;
            const bool project_number = !node.is_collapsed && (input.kind == "number" || input.kind == "slider");
            if (!input.has_handle && !project_number) continue;
            const auto wire = types.incoming_source(i, input.id);
            if (project_number && (wire || std::ranges::find(dangling_inputs, input.id) != dangling_inputs.end())) {
                std::optional<double> number;
                if (wire && input.kind == "number") {
                    // NumberInput displays the assigned literal after its schema conversion and bounds.
                    number = types.numeric_input_value(i, input.id);
                } else {
                    const auto assigned = types.assigned_input(i, input.id);
                    if (const auto* literal = std::get_if<double>(&assigned.literal)) number = *literal;
                }
                if (number) {
                    state.connected_values.emplace_back(*number);
                    socket.connected_value_slot = static_cast<uint32_t>(state.connected_values.size());
                }
            }
            if (!input.has_handle) continue;
            // Stock unconnected inputs show their convertible defaults, while a
            // connected input shows the actual producer's type before conversion.
            socket.type = schema->precomputed_ready
                ? input.resolved_type_mask : infer_input_port_type_mask(input, schema);
            if (!wire && input.follows_inputs && (socket.type & kTypeAny) != 0u
                && input.conversions.empty() && input.conversion_types.empty()) {
                // The manifest can resolve dependent definitions such as the Clip match that the raw mask cannot.
                socket.type = types.default_input(*schema, input).domains;
            }
            if (wire) {
                const auto& producer = store.nodes()[wire->node];
                if (catalog.find(producer.schema_id) || is_breakpoint_node(producer)) {
                    const auto source = types.output(wire->node, wire->port);
                    socket.type = source.unavailable ? kTypeUnknown : source.domains;
                    if (!node.is_collapsed && input.kind == "text") {
                        const auto text = types.connected_text(i, input.id, converted_text);
                        if (!text.empty()) {
                            const auto length = utf8_snap_to_boundary(text, kInlineTextDisplayBytes);
                            state.connected_values.emplace_back(std::in_place_type<std::string>, text.substr(0, length));
                            socket.connected_value_slot = static_cast<uint32_t>(state.connected_values.size());
                        }
                    } else if (!node.is_collapsed && input.kind == "directory") {
                        if (auto dir = types.connected_directory(i, input.id); !dir.empty()) {
                            state.connected_values.push_back(std::move(dir));
                            socket.connected_value_slot = static_cast<uint32_t>(state.connected_values.size());
                        }
                    }
                } else if (node.is_collapsed) {
                    socket.type = kTypeUnknown;
                }
            }
            socket.iterated = is_auto_iterable(*schema)
                ? wire && types.output_is_iterated(wire->node, wire->port) : is_iterated_input(*schema, input.id);
        }
        if (conditions_changed || key_info_changed) layout_candidates_.push_back(i);
        size_t output_index = 0;
        for (const auto& output : schema->outputs) {
            auto& socket = state.output_sockets[output_index++];
            const bool generic = output.kind == "generic";
            const bool has_type_tags = generic || output.kind == "large-image" || output.kind == "tagged";
            if (!output.has_handle && !has_type_tags) continue;
            const auto type = types.output(i, output.id);
            socket.type = type.unavailable ? kTypeUnknown : type.domains;
            socket.iterated = types.output_is_iterated(i, output.id);
            if (has_type_tags && !node.is_collapsed) {
                socket.image_eye = generic && can_view_image_output(types, *schema, output, type);
                if (socket.image_eye) socket.viewer = connected_viewer(store, topology, i, output.id);
                project_output_tags(socket, types, i, output, catalog.type_functions().scope());
            }
        }
    }

    for (size_t current = 0; current < disabled.size(); ++current) {
        const size_t source = disabled[current];
        for (uint32_t i = topology.out_offset[source]; i < topology.out_offset[source + 1]; ++i) {
            const auto target = topology.edge_target_node[topology.out_edges[i]];
            if (target == GraphTopologyIndex::kInvalidNodeIndex || states_[target].mode.effectively_disabled()) continue;
            states_[target].mode.inherited_disabled = true;
            disabled.push_back(target);
        }
    }
    return layout_candidates_;
}

} // namespace cn::app
