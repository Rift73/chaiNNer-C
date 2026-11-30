#include "graph_types.hpp"

#include "catalog_functions.hpp"
#include "authoring/input_values.hpp"
#include "core/runtime_output_types.hpp"

#include <algorithm>
#include <list>
#include <mutex>
#include <tuple>

namespace cn::app::navi {
namespace {

std::optional<Type> find_port(const PortTypes& ports, int id) {
    const auto found = ports.find(id);
    return found == ports.end() ? std::nullopt : std::optional<Type>(found->second);
}

struct SnapshotRevision {
    std::uint64_t catalog;
    std::uint64_t document;
    std::uint64_t content;
    std::uint64_t topology;
    std::uint64_t runtime;

    auto order() const { return std::tie(catalog, document, content, topology, runtime); }
    bool operator==(const SnapshotRevision&) const = default;
};

struct NodeIndices {
    std::unordered_map<std::string, std::size_t, CatalogStringHash, std::equal_to<>> by_id;

    explicit NodeIndices(std::span<const NodeRecord> nodes) {
        by_id.reserve(nodes.size());
        for (std::size_t i = 0; i < nodes.size(); ++i) {
            auto [found, inserted] = by_id.try_emplace(nodes[i].id, i);
            if (!inserted) found->second = nodes.size();
        }
    }
};

} // namespace

struct GraphTypes::Memo {
    struct Dependency {
        int input;
        std::optional<Type> source;
        std::optional<JsonValue> saved_value;

        bool matches(const std::optional<Type>& type, const JsonValue* value) const {
            if (type) return source && source->operator->() == type->operator->();
            if (source) return false;
            return value ? saved_value && *saved_value == *value : !saved_value;
        }
    };

    struct Narrowing {
        int port;
        bool sequence;
        JsonValue expression;

        bool operator==(const Narrowing&) const = default;
    };

    std::string schema_id;
    bool has_definition = false;
    bool breakpoint = false;
    bool disabled = false;
    bool passthrough_mode = false;
    bool shareable = true;
    std::optional<std::vector<std::pair<int, int>>> mapping;
    std::vector<Narrowing> narrowing;
    std::vector<Dependency> inputs;
    std::optional<NodeFunctionInstance> inferred;
    std::optional<EvaluationError> error;
    std::optional<EvaluationError> runtime_error;

    bool same_context(const Memo& other) const {
        return schema_id == other.schema_id && has_definition == other.has_definition
            && breakpoint == other.breakpoint && disabled == other.disabled
            && passthrough_mode == other.passthrough_mode && mapping == other.mapping && narrowing == other.narrowing;
    }
};

struct GraphTypes::Snapshot {
    const SnapshotRevision revision;
    const std::shared_ptr<const NodeIndices> node_indices;
    std::vector<std::shared_ptr<const Memo>> results;
    mutable std::mutex mutex;

    Snapshot(SnapshotRevision stamp, std::span<const NodeRecord> nodes, std::shared_ptr<const NodeIndices> indices)
        : revision(stamp), node_indices(indices ? std::move(indices) : std::make_shared<NodeIndices>(nodes)),
          results(nodes.size()) {}

    const Memo* lookup(std::size_t index) const {
        const std::scoped_lock lock(mutex);
        return results[index].get();
    }

    std::shared_ptr<const Memo> previous(std::size_t index, const NodeRecord& at, const Snapshot& current) const {
        if (node_indices != current.node_indices) {
            const auto found = node_indices->by_id.find(at.id);
            const auto current_found = current.node_indices->by_id.find(at.id);
            if (found == node_indices->by_id.end() || found->second >= results.size()
                || current_found == current.node_indices->by_id.end() || current_found->second != index) {
                return {};
            }
            index = found->second;
        }
        const std::scoped_lock lock(mutex);
        return results[index];
    }

    std::shared_ptr<const Memo> publish(std::size_t index, std::shared_ptr<const Memo> memo) {
        const std::scoped_lock lock(mutex);
        auto& slot = results[index];
        if (!slot) slot = std::move(memo);
        return slot;
    }
};

struct GraphTypeCache::Storage {
    struct Document {
        std::uint64_t store;
        std::shared_ptr<GraphTypes::Snapshot> current;
        std::shared_ptr<GraphTypes::Snapshot> previous;
    };

    // The catalog can be shared by the editor and short-lived previews. Keep
    // only the last two snapshots of each recent store, with no parent chain.
    static constexpr std::size_t retained_stores = 4;
    std::mutex mutex;
    std::list<Document> recent;
};

GraphTypeCache::GraphTypeCache() : storage_(std::make_unique<Storage>()) {}
GraphTypeCache::~GraphTypeCache() = default;

GraphTypes::GraphTypes(std::span<const NodeRecord> nodes, const SchemaCatalog& catalog,
                       ConnectionTypes::Incoming incoming, ConnectionTypes::LocalValue local_value,
                       ConnectionTypes::LiveOutputs live_outputs, Passthrough passthrough_provider,
                       const GraphStore* persistent_store)
    : nodes_(nodes), catalog_(catalog), incoming_(std::move(incoming)), local_value_(std::move(local_value)),
      live_outputs_(std::move(live_outputs)), passthrough_(std::move(passthrough_provider)) {
    if (persistent_store) acquire_snapshot(*persistent_store);
}

void GraphTypes::acquire_snapshot(const GraphStore& store) {
    if (nodes_.data() != store.nodes().data() || nodes_.size() != store.nodes().size())
        throw std::invalid_argument("Graph type reuse requires the editor store's node view");
    const SnapshotRevision stamp{
        catalog_.generation(), store.document_id(), store.content_revision(), store.topology_revision(),
        store.runtime_output_revision(),
    };

    auto& cache = *catalog_.type_functions().graph_cache_->storage_;
    const std::scoped_lock lock(cache.mutex);
    auto stored = std::ranges::find(cache.recent, store.instance_id(), &GraphTypeCache::Storage::Document::store);
    if (stored == cache.recent.end()) {
        current_ = std::make_shared<Snapshot>(stamp, nodes_, nullptr);
        cache.recent.push_front({store.instance_id(), current_, {}});
        if (cache.recent.size() > GraphTypeCache::Storage::retained_stores) cache.recent.pop_back();
        return;
    }

    const auto& newest = stored->current->revision;
    if (stamp == newest) {
        current_ = stored->current;
        previous_ = stored->previous;
    } else if (stored->previous && stamp == stored->previous->revision) {
        current_ = stored->previous;
    } else if (stamp.order() > newest.order()) {
        const auto same_document = stamp.catalog == newest.catalog && stamp.document == newest.document;
        const auto indices = same_document && stamp.topology == newest.topology
            ? stored->current->node_indices : nullptr;
        current_ = std::make_shared<Snapshot>(stamp, nodes_, indices);
        stored->previous = same_document ? std::move(stored->current) : nullptr;
        previous_ = stored->previous;
        stored->current = current_;
    }
    cache.recent.splice(cache.recent.begin(), cache.recent, stored);
}

const GraphTypes::Memo* GraphTypes::cached(std::size_t index) const {
    if (current_) {
        if (const auto* memo = current_->lookup(index)) return memo;
    }
    const auto found = entries_.find(index);
    return found == entries_.end() ? nullptr : found->second.memo.get();
}

const NodeFunctionInstance* GraphTypes::instance(std::size_t index, const Memo& memo) const {
    if (memo.inferred) return &*memo.inferred;
    if (!memo.has_definition) return nullptr;
    const auto* function = catalog_.type_functions().find(nodes_[index].schema_id);
    return function ? &function->defaults() : nullptr;
}

std::optional<NodeFunction::Passthrough> GraphTypes::passthrough(const NodeSchema& schema) const {
    if (passthrough_) return passthrough_(schema);
    const auto* mapping = catalog_.run_semantics().find_matching(schema);
    if (!mapping || !mapping->can_passthrough) return std::nullopt;
    return NodeFunction::Passthrough(mapping->output_to_input);
}

const JsonValue* GraphTypes::local_value(std::size_t index, const Entry& entry, int port) const {
    if (!entry.schema) return nullptr;
    const auto* input = entry.schema->find_input(port);
    if (!input) return nullptr;
    const auto* value = local_value_ ? local_value_(index, *input)
        : resolve_effective_input_value(*entry.schema, nodes_[index].input_data, port);
    return value && !value->is_null() ? value : nullptr;
}

void GraphTypes::capture_context(std::size_t index, const Entry& entry, Memo& memo) const {
    const auto& record = nodes_[index];
    if (current_) memo.schema_id = record.schema_id;
    memo.has_definition = entry.function != nullptr;
    memo.breakpoint = !entry.schema && is_breakpoint_node(record);
    memo.disabled = record.is_disabled;
    memo.passthrough_mode = record.is_passthrough;
    if (!entry.function || memo.disabled) return;
    if (memo.passthrough_mode) {
        if (const auto mapping = passthrough(*entry.schema))
            memo.mapping.emplace(mapping->begin(), mapping->end());
        return;
    }
    if (!live_outputs_) return;
    const auto* live = live_outputs_(index);
    if (!live) return;

    for (const auto& port : live->ports) {
        if (entry.schema->find_output(port.port) && !port.type_expression.is_null())
            memo.narrowing.push_back({port.port, false, port.type_expression});
    }
    for (const auto& sequence : live->sequences) {
        const auto found = std::ranges::find(entry.schema->iterator_outputs, sequence.group, &IteratorOutputSchema::id);
        if (found != entry.schema->iterator_outputs.end() && !sequence.type_expression.is_null())
            memo.narrowing.push_back({sequence.group, true, sequence.type_expression});
    }
}

void GraphTypes::read_narrowing(std::size_t index, Memo& memo, PortTypes& outputs, PortTypes& sequences) const {
    if (memo.narrowing.empty()) return;
    const auto& scope = catalog_.type_functions().scope();
    for (const auto& item : memo.narrowing) {
        const auto remember_error = [&](std::string_view detail) {
            if (!memo.runtime_error) {
                const auto name = item.sequence ? "Iterator output " : "Output ";
                memo.runtime_error.emplace("Invalid runtime type", name + std::to_string(item.port) + " of "
                    + nodes_[index].id + ": " + std::string(detail));
            }
        };
        try {
            auto& target = item.sequence ? sequences : outputs;
            target.insert_or_assign(item.port, evaluate(parse_json_expression(item.expression), scope));
        } catch (const ParseError& error) {
            remember_error(error.what());
        } catch (const EvaluationError& error) {
            remember_error(error.what());
        }
    }
}

void GraphTypes::resolve(std::size_t initial) {
    struct Frame {
        std::size_t index;
        std::shared_ptr<Memo> memo;
        std::shared_ptr<const Memo> previous;
        std::size_t checked = 0;
        std::optional<NodeFunction::Inference> inference;
    };
    std::vector<Frame> stack;
    const auto visit = [&](std::size_t index) {
        auto memo = std::make_shared<Memo>();
        stack.push_back({index, memo, {}, 0, std::nullopt});
        auto& entry = entries_.try_emplace(index).first->second;
        entry.schema = catalog_.find(nodes_[index].schema_id);
        if (entry.schema) entry.function = catalog_.type_functions().find(entry.schema->schema_id);
        capture_context(index, entry, *memo);
        if (previous_) {
            auto prior = previous_->previous(index, nodes_[index], *current_);
            if (prior && memo->same_context(*prior)) stack.back().previous = std::move(prior);
        }
    };
    const auto finish = [&](std::size_t index, std::shared_ptr<const Memo> result) {
        if (current_ && result->shareable) result = current_->publish(index, std::move(result));
        entries_.at(index).memo = std::move(result);
        stack.pop_back();
    };

    try {
        visit(initial);
        while (!stack.empty()) {
            auto& frame = stack.back();
            const auto index = frame.index;
            auto& entry = entries_.at(index);
            auto& memo = *frame.memo;
            if (frame.previous && frame.checked == frame.previous->inputs.size()) {
                finish(index, frame.previous);
                continue;
            }
            try {
                std::optional<int> requested;
                if (frame.previous) {
                    requested = frame.previous->inputs[frame.checked].input;
                } else if (entry.function) {
                    if (!frame.inference) frame.inference.emplace(*entry.function);
                    requested = frame.inference->next_input();
                } else if (memo.breakpoint) {
                    requested = 0;
                }

                if (requested) {
                    std::optional<Type> assigned;
                    const auto wire = incoming_ ? incoming_(index, *requested) : std::nullopt;
                    if (wire && wire->node < nodes_.size()) {
                        const auto* upstream = cached(wire->node);
                        if (!upstream && entries_.contains(wire->node)) {
                            const auto cycle_start = std::ranges::find(stack, wire->node, &Frame::index);
                            if (cycle_start == stack.end()) throw std::logic_error("Invalid active graph traversal");
                            for (auto member = cycle_start; member != stack.end(); ++member) {
                                member->memo->shareable = false;
                                member->memo->error.emplace("Cyclic graph dependency",
                                    "Node " + nodes_[member->index].id + " participates in a type dependency cycle.");
                                entries_.at(member->index).memo = std::move(member->memo);
                            }
                            stack.erase(cycle_start, stack.end());
                            continue;
                        }
                        if (!upstream) {
                            visit(wire->node);
                            continue;
                        }
                        if (!upstream->shareable) memo.shareable = false;
                        if (const auto* resolved = instance(wire->node, *upstream))
                            assigned = find_port(resolved->outputs, wire->port);
                    }

                    const auto* value = assigned ? nullptr : local_value(index, entry, *requested);
                    if (frame.previous) {
                        const auto& before = frame.previous->inputs[frame.checked];
                        if (memo.shareable && before.matches(assigned, value)) {
                            ++frame.checked;
                        } else {
                            frame.previous.reset();
                        }
                        continue;
                    }
                    if (current_) {
                        memo.inputs.push_back({*requested, assigned, value ? std::optional(*value) : std::nullopt});
                    }
                    if (frame.inference) {
                        if (!assigned) assigned = entry.function->input_from_data(*requested, value);
                        frame.inference->provide_input(std::move(assigned));
                        continue;
                    }
                    if (assigned) {
                        memo.inferred.emplace();
                        memo.inferred->outputs.emplace(0, std::move(*assigned));
                    }
                } else if (frame.inference) {
                    PortTypes output_narrowing;
                    PortTypes sequence_narrowing;
                    std::optional<NodeFunction::Passthrough> mapping;
                    if (memo.mapping) mapping.emplace(*memo.mapping);
                    read_narrowing(index, memo, output_narrowing, sequence_narrowing);
                    memo.inferred = frame.inference->finish(output_narrowing, sequence_narrowing, mapping);
                }
            } catch (const EvaluationError& error) {
                memo.error = error;
            }
            finish(index, std::move(frame.memo));
        }
    } catch (...) {
        for (const auto& pending : stack) {
            const auto found = entries_.find(pending.index);
            if (found != entries_.end() && !found->second.memo) entries_.erase(found);
        }
        throw;
    }
}

const GraphTypes::Memo* GraphTypes::evaluate_node(std::size_t index) {
    if (index >= nodes_.size()) return nullptr;
    if (const auto* memo = cached(index)) return memo;
    resolve(index);
    return entries_.at(index).memo.get();
}

const NodeFunctionInstance* GraphTypes::node(std::size_t index) {
    const auto* memo = evaluate_node(index);
    return memo ? instance(index, *memo) : nullptr;
}

std::optional<Type> GraphTypes::output(std::size_t index, int port) {
    const auto* instance = node(index);
    return instance ? find_port(instance->outputs, port) : std::nullopt;
}

std::optional<Type> GraphTypes::input(std::size_t index, int port) {
    const auto* instance = node(index);
    return instance ? find_port(instance->inputs, port) : std::nullopt;
}

std::optional<Type> GraphTypes::input_expectation(std::size_t index, int port) {
    const auto* instance = node(index);
    return instance ? find_port(instance->input_expectations, port) : std::nullopt;
}

const NodeOutputError* GraphTypes::output_error(std::size_t index, int port) {
    const auto* instance = node(index);
    if (!instance) return nullptr;
    const auto error = std::ranges::find(instance->output_errors, port, &NodeOutputError::output_id);
    return error == instance->output_errors.end() ? nullptr : &*error;
}

const EvaluationError* GraphTypes::evaluation_error(std::size_t index) {
    const auto* memo = evaluate_node(index);
    return memo && memo->error ? &*memo->error : nullptr;
}

const EvaluationError* GraphTypes::runtime_type_error(std::size_t index) {
    const auto* memo = evaluate_node(index);
    return memo && memo->runtime_error ? &*memo->runtime_error : nullptr;
}

} // namespace cn::app::navi
