#include "core/connection_types.hpp"

#include "core/navi/builtin.hpp"
#include "core/navi/catalog_functions.hpp"
#include "core/navi/graph_types.hpp"
#include "core/navi/port_presentation.hpp"
#include "core/navi/refusal.hpp"
#include "core/navi/validity.hpp"

#include <algorithm>
#include <utility>

namespace cn::app {
namespace {

std::string unavailable_output_reason(const InputSchema& input) {
    return "Input " + input.label + " is connected to an output that is not available with its node's current settings.";
}

} // namespace

bool is_auto_iterable(const NodeSchema& schema) noexcept {
    return schema.kind == "regularNode" && std::ranges::any_of(schema.inputs, &InputSchema::has_handle);
}

bool is_iterated_input(const NodeSchema& schema, int input) noexcept {
    return std::ranges::any_of(schema.iterator_inputs, [input](const auto& group) {
        return std::ranges::find(group.inputs, input) != group.inputs.end();
    });
}

bool is_iterated_output(const NodeSchema& schema, int output) noexcept {
    return std::ranges::any_of(schema.iterator_outputs, [output](const auto& group) {
        return std::ranges::find(group.outputs, output) != group.outputs.end();
    });
}

bool accepts_sequence_length(const ConnectionType&, const NodeSchema&, int) noexcept {
    // Inferred length describes the sequence. Connection eligibility uses its lineage.
    return true;
}

std::optional<bool> connection_type_overlaps_expr(
    const ConnectionType& actual, const JsonValue& expected_expr, const NodeSchema*,
    ConnectionTypes*, std::optional<IndexedOutput>
) {
    if (!actual.evaluated_type || !actual.evaluated_scope) return std::nullopt;
    const auto expected = navi::evaluate(navi::parse_json_expression(expected_expr), *actual.evaluated_scope);
    return navi::intersect(*actual.evaluated_type, expected).kind() != navi::Kind::Never;
}

ConnectionTypes::ConnectionTypes(const GraphStore& store, const SchemaCatalog& catalog)
    : ConnectionTypes(store.nodes(), catalog, [&store](size_t target, int input) -> std::optional<IndexedOutput> {
          const auto& topology = store.topology_index();
          for (auto i = topology.in_offset[target + 1u]; i != topology.in_offset[target];) {
              const uint32_t idx = topology.in_edges[--i];
              const auto& edge = store.edges()[idx];
              const uint32_t source = topology.edge_source_node[idx];
              if (edge.target_input_id == input && source != GraphTopologyIndex::kInvalidNodeIndex) {
                  return IndexedOutput{source, edge.source_output_id};
              }
          }
          return std::nullopt;
      }, nullptr, {}, [&store](size_t node) { return store.runtime_output_types(store.nodes()[node].id); },
      [&store](size_t target, size_t& cursor) -> std::optional<IndexedOutput> {
          const auto& topology = store.topology_index();
          const size_t begin = topology.in_offset[target];
          const size_t end = topology.in_offset[target + 1u];
          while (cursor < end - begin) {
              const uint32_t edge = topology.in_edges[begin + cursor++];
              const uint32_t source = topology.edge_source_node[edge];
              if (source != GraphTopologyIndex::kInvalidNodeIndex) {
                  return IndexedOutput{source, store.edges()[edge].source_output_id};
              }
          }
          return std::nullopt;
      }) {
    graph_store_ = &store;
}

ConnectionTypes::ConnectionTypes(const std::vector<NodeRecord>& nodes, const std::vector<EdgeRecord>& edges,
                                 const SchemaCatalog& catalog)
    : ConnectionTypes(nodes, catalog, [&nodes, &edges](size_t target, int input) -> std::optional<IndexedOutput> {
          const auto edge = std::find_if(edges.rbegin(), edges.rend(), [&](const EdgeRecord& item) {
              return item.target == nodes[target].id && item.target_input_id == input;
          });
          if (edge == edges.rend()) return std::nullopt;
          const auto source = std::ranges::find(nodes, edge->source, &NodeRecord::id);
          if (source == nodes.end()) return std::nullopt;
          return IndexedOutput{static_cast<size_t>(source - nodes.begin()), edge->source_output_id};
      }, nullptr, {}, {}, [&nodes, &edges](size_t target, size_t& cursor) -> std::optional<IndexedOutput> {
          while (cursor < edges.size()) {
              const auto& edge = edges[cursor++];
              if (edge.target != nodes[target].id) continue;
              const auto source = std::ranges::find(nodes, edge.source, &NodeRecord::id);
              if (source != nodes.end()) {
                  return IndexedOutput{static_cast<size_t>(source - nodes.begin()), edge.source_output_id};
              }
          }
          return std::nullopt;
      }) {}

ConnectionTypes::ConnectionTypes(std::span<const NodeRecord> nodes, const SchemaCatalog& catalog,
                                 Incoming incoming, const RunSemanticsManifest* fallback, LocalValue local_value,
                                 LiveOutputs live_outputs, NextIncoming next_incoming)
    : nodes_(nodes), catalog_(catalog), incoming_(std::move(incoming)), fallback_(fallback),
      local_value_(std::move(local_value)), live_outputs_(std::move(live_outputs)),
      next_incoming_(std::move(next_incoming)) {}

ConnectionTypes::~ConnectionTypes() = default;

navi::GraphTypes& ConnectionTypes::evaluated() {
    if (!evaluated_) {
        auto passthrough = [this](const NodeSchema& schema) -> std::optional<navi::NodeFunction::Passthrough> {
            const auto* mapping = semantics(schema);
            if (!mapping || !mapping->can_passthrough) return std::nullopt;
            return mapping->output_to_input;
        };
        evaluated_ = std::make_unique<navi::GraphTypes>(nodes_, catalog_, incoming_, local_value_, live_outputs_,
                                                        std::move(passthrough), graph_store_);
    }
    return *evaluated_;
}

std::optional<std::string> ConnectionTypes::input_validity_issue(size_t node, const NodeSchema& schema,
                                                                 std::span<const int> connected_inputs) {
    const auto* instance = evaluated().node(node);
    if (!instance) return std::nullopt;
    return navi::first_input_validity_issue(schema, *instance, connected_inputs, catalog_.type_functions().scope());
}

std::optional<std::string> ConnectionTypes::type_validity_issue(size_t node, const NodeSchema& schema,
                                                                std::span<const int> connected_inputs) {
    auto& graph = evaluated();
    if (const auto* instance = graph.node(node)) {
        return navi::first_type_validity_issue(schema, *instance, connected_inputs,
                                               catalog_.type_functions().scope());
    }
    if (const auto* error = graph.evaluation_error(node)) return std::string(error->what());
    return std::nullopt;
}

size_t ConnectionTypes::KeyHash::operator()(const Key& key) const noexcept {
    return key.node * size_t{16777619u} ^ std::hash<int>{}(key.port);
}

const SchemaPassthroughSemantics* ConnectionTypes::semantics(const NodeSchema& schema) const {
    if (const auto* value = catalog_.run_semantics().find_matching(schema)) return value;
    return fallback_ ? fallback_->find_matching(schema) : nullptr;
}

const navi::Type& ConnectionTypes::port_null_type() const {
    if (!null_type_) null_type_ = navi::resolve_type("null", catalog_.type_functions().scope());
    return *null_type_;
}

void ConnectionTypes::apply_evaluated_value(ConnectionType& result, const navi::Type& value,
                                            const navi::NodeFunction* input_function) const {
    result.evaluated_type = value;
    result.evaluated_scope = &catalog_.type_functions().scope();
    result.input_function = input_function;
    navi::project_port_presentation(result, value, port_null_type());
}

ConnectionType ConnectionTypes::default_input(const NodeSchema& schema, const InputSchema& input) const {
    ConnectionType result;
    if (const auto* function = catalog_.type_functions().find(schema.schema_id)) {
        const auto& inputs = function->defaults().input_expectations;
        if (const auto expected = inputs.find(input.id); expected != inputs.end()) {
            apply_evaluated_value(result, expected->second, function);
        }
    }
    return result;
}

ConnectionType ConnectionTypes::default_output(const NodeSchema& schema, const OutputSchema& output) const {
    ConnectionType result;
    if (const auto* function = catalog_.type_functions().find(schema.schema_id)) {
        const auto& defaults = function->defaults();
        if (const auto value = defaults.outputs.find(output.id); value != defaults.outputs.end()) {
            apply_evaluated_value(result, value->second);
        }
    }
    return result;
}

ConnectionType ConnectionTypes::expected_input(size_t node, const InputSchema& input) {
    ConnectionType result;
    if (node >= nodes_.size()) return result;
    if (const auto* function = catalog_.type_functions().find(nodes_[node].schema_id)) {
        if (const auto value = evaluated().input_expectation(node, input.id)) {
            apply_evaluated_value(result, *value, function);
        }
    }
    return result;
}

std::optional<navi::Type> ConnectionTypes::evaluated_input(size_t node, int port) {
    return evaluated().input(node, port);
}

ConnectionType ConnectionTypes::assigned_input(size_t node, int port) {
    ConnectionType result;
    if (const auto value = evaluated_input(node, port)) apply_evaluated_value(result, *value);
    return result;
}

std::string_view ConnectionTypes::connected_text(size_t node, int port, std::string& converted) {
    if (!incoming_source(node, port)) return {};
    auto type = evaluated_input(node, port);
    if (!type) return {};
    if (navi::is_numeric(*type)) {
        type = navi::call_builtin("toString", std::span<const navi::Type>(&*type, 1),
                                  catalog_.type_functions().scope());
    }
    if (!type || type->kind() != navi::Kind::StringLiteral) return {};
    converted = (*type)->text;
    return converted;
}

std::string ConnectionTypes::connected_directory(size_t node, int port) {
    if (!incoming_source(node, port)) return {};
    const auto type = evaluated_input(node, port);
    if (!type || type->kind() != navi::Kind::Instance || (*type)->descriptor->name != "Directory") return {};
    const auto path = navi::field(*type, "path");
    return path && path->kind() == navi::Kind::StringLiteral ? (*path)->text : std::string{};
}

std::optional<IndexedOutput> ConnectionTypes::incoming_source(size_t node, int input) const {
    return incoming_ && node < nodes_.size() ? incoming_(node, input) : std::nullopt;
}

ConnectionType ConnectionTypes::output(size_t node, int port) {
    if (node >= nodes_.size()) return {};
    const Key key{node, port};
    if (const auto found = evaluated_outputs_.find(key); found != evaluated_outputs_.end()) return found->second;
    const auto* instance = evaluated().node(node);
    if (!instance) return {};
    const auto value = instance->outputs.find(port);
    if (value == instance->outputs.end()) return {};

    ConnectionType result;
    apply_evaluated_value(result, value->second);
    // Breakpoint outputs borrow the type and runtime status of the wire through them.
    auto origin = IndexedOutput{node, port};
    while (origin.port == 0 && is_breakpoint_node(nodes_[origin.node]) &&
           !catalog_.find(nodes_[origin.node].schema_id)) {
        const auto wire = incoming_source(origin.node, 0);
        if (!wire || wire->node >= nodes_.size()) break;
        origin = *wire;
    }
    const auto* metadata = origin.node == node ? instance : evaluated().node(origin.node);
    if (!metadata) metadata = instance;
    const auto& errors = metadata->output_errors;
    const auto error = std::ranges::find(errors, origin.port, &navi::NodeOutputError::output_id);
    if (error != errors.end()) {
        result.never = true;
        if (error->message) result.never_error = *error->message;
    }
    return evaluated_outputs_.emplace(key, std::move(result)).first->second;
}

std::optional<IndexedOutput> ConnectionTypes::next_lineage_input(LineageFrame& frame) const {
    if (!frame.schema) {
        if (frame.cursor != 0u) return std::nullopt;
        ++frame.cursor;
        return incoming_(frame.node, 0);
    }
    if (next_incoming_) return next_incoming_(frame.node, frame.cursor);

    // Synthetic connection probes can supply just the wire at each port.
    const auto& inputs = frame.schema->inputs;
    while (frame.cursor < inputs.size()) {
        if (const auto wire = incoming_(frame.node, inputs[frame.cursor++].id)) return wire;
    }
    return std::nullopt;
}

std::optional<size_t> ConnectionTypes::output_lineage(size_t node, int port) {
    const auto enter = [&](IndexedOutput output) -> std::optional<size_t> {
        if (output.node >= nodes_.size()) return std::nullopt;
        const auto& record = nodes_[output.node];
        const auto* schema = catalog_.find(record.schema_id);
        if (schema) {
            if (schema->kind == "generator") {
                if (schema->iterator_outputs.size() == 1u && is_iterated_output(*schema, output.port)) {
                    return output.node;
                }
                return std::nullopt;
            }
            if (schema->kind != "regularNode") return std::nullopt;
        } else if (!is_breakpoint_node(record) || output.port != 0) {
            return std::nullopt;
        }

        // A provisional empty entry also stops traversal of a cycle in an unnormalized graph.
        const auto [entry, inserted] = lineage_cache_.try_emplace(output.node, std::nullopt);
        if (inserted) lineage_stack_.push_back({output.node, schema, 0u});
        return entry->second;
    };

    if (const auto origin = enter({node, port})) return origin;
    while (!lineage_stack_.empty()) {
        const auto wire = next_lineage_input(lineage_stack_.back());
        if (!wire) {
            lineage_stack_.pop_back();
            continue;
        }
        if (const auto origin = enter(*wire)) {
            // Each open frame is waiting for its first iterated input in wire order.
            for (const auto& frame : lineage_stack_) lineage_cache_.at(frame.node) = origin;
            lineage_stack_.clear();
            return origin;
        }
    }
    return std::nullopt;
}

std::optional<std::string_view> ConnectionTypes::input_iterating_schema(size_t node, int port) {
    if (const auto wire = incoming_source(node, port)) {
        if (const auto origin = output_lineage(wire->node, wire->port)) {
            return std::string_view(nodes_[*origin].schema_id);
        }
    }
    return std::nullopt;
}

bool ConnectionTypes::output_is_iterated(size_t node, int port) { return output_lineage(node, port).has_value(); }

bool ConnectionTypes::assignable(const ConnectionType& source, const ConnectionType& destination,
                                 const InputSchema& input, bool declared_source) const {
    if (source.unavailable && !(declared_source && source.evaluated_type && destination.evaluated_type)) return false;
    if (!source.evaluated_type || !destination.evaluated_type || !destination.input_function) return true;
    const auto converted = destination.input_function->convert_input(input.id, *source.evaluated_type);
    return navi::assign_port_type(converted, *destination.evaluated_type).ok;
}

bool ConnectionTypes::check(size_t source_node, int source_port, size_t destination_node, const InputSchema& input,
                            std::string& reason, bool check_iteration, ConnectionTypeBasis basis,
                            ConnectionCheckContext context) {
    if (source_node >= nodes_.size() || destination_node >= nodes_.size()) {
        reason = "Invalid connection data.";
        return false;
    }
    const auto* source_schema = catalog_.find(nodes_[source_node].schema_id);
    const auto* port = source_schema ? source_schema->find_output(source_port) : nullptr;
    const bool proposed = context == ConnectionCheckContext::Proposed;

    ConnectionType source;
    if (basis == ConnectionTypeBasis::NewSource) {
        if (port) source = default_output(*source_schema, *port);
    } else {
        source = output(source_node, source_port);
    }
    if (source.unavailable && proposed) {
        reason = port ? "Output " + port->label + " is not available with its node's current settings."
                      : unavailable_output_reason(input);
        return false;
    }

    const auto* schema = catalog_.find(nodes_[destination_node].schema_id);
    const auto destination = basis == ConnectionTypeBasis::NewTarget && schema
        ? default_input(*schema, input) : expected_input(destination_node, input);
    if (source.evaluated_type && destination.evaluated_type && destination.input_function) {
        const auto& scope = catalog_.type_functions().scope();
        const auto& actual = *source.evaluated_type;
        const auto refusal_context = proposed ? navi::RefusalContext::Proposed : navi::RefusalContext::Existing;
        const navi::Type* expected = &*destination.evaluated_type;

        if (!proposed && basis == ConnectionTypeBasis::Current) {
            const auto incoming = incoming_source(destination_node, input.id);
            if (incoming && incoming->node == source_node && incoming->port == source_port) {
                if (const auto* instance = evaluated().node(destination_node)) {
                    const auto assigned = instance->inputs.find(input.id);
                    if (assigned != instance->inputs.end() && navi::equal(assigned->second, port_null_type())) {
                        reason = unavailable_output_reason(input);
                        return false;
                    }
                    // An existing wire is checked against the input type evaluated with its peers.
                    const auto error = std::ranges::find(instance->input_errors, input.id,
                                                         &navi::NodeInputAssignmentError::input_id);
                    if (error != instance->input_errors.end()) expected = &error->input_type;
                }
            }
        }
        const auto converted = destination.input_function->convert_input(input.id, actual);
        if (auto refusal = navi::connection_type_refusal(actual, converted, *expected, input.label,
                                                         port_null_type(), scope, refusal_context)) {
            reason = std::move(*refusal);
            return false;
        }
    } else if (!assignable(source, destination, input, basis == ConnectionTypeBasis::NewSource)) {
        reason = unavailable_output_reason(input);
        return false;
    }
    if (check_iteration && schema && schema->kind != "regularNode") {
        const bool requires_iterator = schema->kind == "collector" && is_iterated_input(*schema, input.id);
        if (auto refusal = navi::sequence_refusal(input.label, requires_iterator, output_is_iterated(source_node, source_port))) {
            reason = std::move(*refusal);
            return false;
        }
    }
    return true;
}

ConnectionType ConnectionTypes::connectable_output(size_t node, int port) {
    auto source = output(node, port);
    if (source.evaluated_type) source.unavailable = false;
    return source;
}

} // namespace cn::app
