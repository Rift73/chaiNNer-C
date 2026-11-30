#pragma once

#include "node_function.hpp"
#include "core/connection_types.hpp"

#include <memory>
#include <unordered_map>

namespace cn::app::navi {

class GraphTypeCache {
public:
    GraphTypeCache();
    ~GraphTypeCache();

private:
    friend class GraphTypes;
    struct Storage;
    std::unique_ptr<Storage> storage_;
};

// Borrows the graph, catalog and callbacks for one immutable snapshot. The
// optional store shares data only with views using the same editor topology,
// local values and runtime results. Projected graphs use private inference.
class GraphTypes {
public:
    using Passthrough = std::function<std::optional<NodeFunction::Passthrough>(const NodeSchema&)>;

    GraphTypes(std::span<const NodeRecord> nodes, const SchemaCatalog& catalog,
               ConnectionTypes::Incoming incoming, ConnectionTypes::LocalValue local_value = {},
               ConnectionTypes::LiveOutputs live_outputs = {}, Passthrough passthrough = {},
               const GraphStore* persistent_store = nullptr);
    GraphTypes(const GraphTypes&) = delete;
    GraphTypes& operator=(const GraphTypes&) = delete;

    const NodeFunctionInstance* node(std::size_t index);
    std::optional<Type> output(std::size_t index, int port);
    std::optional<Type> input(std::size_t index, int port);
    std::optional<Type> input_expectation(std::size_t index, int port);
    const NodeOutputError* output_error(std::size_t index, int port);
    const EvaluationError* evaluation_error(std::size_t index);
    const EvaluationError* runtime_type_error(std::size_t index);

private:
    friend class GraphTypeCache;
    struct Memo;
    struct Snapshot;

    struct Entry {
        const NodeSchema* schema = nullptr;
        const NodeFunction* function = nullptr;
        std::shared_ptr<const Memo> memo;
    };

    void acquire_snapshot(const GraphStore& store);
    const Memo* cached(std::size_t index) const;
    const Memo* evaluate_node(std::size_t index);
    const NodeFunctionInstance* instance(std::size_t index, const Memo& memo) const;
    std::optional<NodeFunction::Passthrough> passthrough(const NodeSchema&) const;
    const JsonValue* local_value(std::size_t index, const Entry& entry, int port) const;
    void capture_context(std::size_t index, const Entry& entry, Memo& memo) const;
    void read_narrowing(std::size_t index, Memo& memo, PortTypes& outputs, PortTypes& sequences) const;
    void resolve(std::size_t index);

    std::span<const NodeRecord> nodes_;
    const SchemaCatalog& catalog_;
    ConnectionTypes::Incoming incoming_;
    ConnectionTypes::LocalValue local_value_;
    ConnectionTypes::LiveOutputs live_outputs_;
    Passthrough passthrough_;
    std::shared_ptr<Snapshot> current_;
    std::shared_ptr<const Snapshot> previous_;
    std::unordered_map<std::size_t, Entry> entries_;
};

} // namespace cn::app::navi
