#pragma once

#include "core/graph_store.hpp"
#include "core/navi/type.hpp"
#include "core/schema_catalog.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace cn::app {

namespace navi { class GraphTypes; class NodeFunction; class Scope; }

struct IndexedOutput {
    size_t node;
    int port;
};

enum class ConnectionTypeBasis : uint8_t { Current, NewSource, NewTarget };
enum class ConnectionCheckContext : uint8_t { Proposed, Existing };

struct ConnectionType {
    using OwnedString = std::shared_ptr<const std::string>;
    uint32_t domains = kTypeUnknown;
    uint8_t image_channels = kChannelsAny;
    uint8_t color_channels = kChannelsAny;
    bool unavailable = false;
    // Navi retains the default output type on a never result, but the producer is invalid for Run.
    bool never = false;
    // Own the diagnostic so a port projection can outlive the graph view that inferred it.
    std::string never_error;
    std::variant<std::monostate, double, bool, OwnedString> literal;
    std::optional<std::string_view> string_literal() const noexcept {
        if (const auto* owned = std::get_if<OwnedString>(&literal); owned && *owned) return std::string_view(**owned);
        return std::nullopt;
    }
    bool nullable = false;
    std::optional<navi::Type> evaluated_type;
    const navi::Scope* evaluated_scope = nullptr;
    const navi::NodeFunction* input_function = nullptr;
};

bool is_auto_iterable(const NodeSchema& schema) noexcept;
bool is_iterated_input(const NodeSchema& schema, int input) noexcept;
bool is_iterated_output(const NodeSchema& schema, int output) noexcept;
bool accepts_sequence_length(const ConnectionType& source, const NodeSchema& schema, int input) noexcept;

class ConnectionTypes;

// A missing evaluated port type leaves the condition unresolved.
std::optional<bool> connection_type_overlaps_expr(
    const ConnectionType& actual,
    const JsonValue& expected_expr,
    const NodeSchema* owner_schema,
    ConnectionTypes* types = nullptr,
    std::optional<IndexedOutput> source = std::nullopt
);

// One short-lived immutable graph view for a connection gesture, palette request or run projection.
// Incoming can point at the editor graph or the optimized run graph after disabled-node bypass.
class ConnectionTypes {
public:
    using Incoming = std::function<std::optional<IndexedOutput>(size_t, int)>;
    using LocalValue = std::function<const JsonValue*(size_t, const InputSchema&)>;
    using LiveOutputs = std::function<const RuntimeOutputTypes*(size_t)>;
    // Advances a zero-initialized cursor through one node's incoming wires in graph order.
    using NextIncoming = std::function<std::optional<IndexedOutput>(size_t, size_t&)>;

    ConnectionTypes(const GraphStore& store, const SchemaCatalog& catalog);
    ~ConnectionTypes();
    navi::GraphTypes& evaluated();
    ConnectionTypes(const std::vector<NodeRecord>& nodes, const std::vector<EdgeRecord>& edges,
                    const SchemaCatalog& catalog);
    ConnectionTypes(std::span<const NodeRecord> nodes, const SchemaCatalog& catalog, Incoming incoming,
                    const RunSemanticsManifest* fallback = nullptr, LocalValue local_value = {},
                    LiveOutputs live_outputs = {}, NextIncoming next_incoming = {});

    ConnectionType default_input(const NodeSchema& schema, const InputSchema& input) const;
    ConnectionType default_output(const NodeSchema& schema, const OutputSchema& output) const;
    std::optional<std::string> input_validity_issue(size_t node, const NodeSchema& schema,
                                                    std::span<const int> connected_inputs);
    std::optional<std::string> type_validity_issue(size_t node, const NodeSchema& schema,
                                                   std::span<const int> connected_inputs);
    ConnectionType expected_input(size_t node, const InputSchema& input);
    ConnectionType assigned_input(size_t node, int port);
    // A wire can supply a definite text literal. The view borrows the graph, this projection, or converted.
    std::string_view connected_text(size_t node, int port, std::string& converted);
    // A wire can supply a concrete Directory struct with a literal path (matching stock DirectoryInput.tsx).
    std::string connected_directory(size_t node, int port);
    std::optional<IndexedOutput> incoming_source(size_t node, int input) const;
    ConnectionType output(size_t node, int port);
    std::optional<std::string_view> input_iterating_schema(size_t node, int port);
    bool output_is_iterated(size_t node, int port);
    std::optional<double> pytorch_upscale_scale(size_t node);
    std::optional<double> numeric_input_value(size_t node, int port);

    // The pane menu compares a new source's declared type, including null for an optional input.
    bool assignable(const ConnectionType& source, const ConnectionType& destination,
                    const InputSchema& input, bool declared_source = false) const;
    // Pane search compares the raw output type, even when the port is unavailable for a live wire.
    ConnectionType connectable_output(size_t node, int port);
    bool check(size_t source_node, int source_port, size_t destination_node, const InputSchema& input,
               std::string& reason, bool check_iteration = true,
               ConnectionTypeBasis basis = ConnectionTypeBasis::Current,
               ConnectionCheckContext context = ConnectionCheckContext::Proposed);

private:
    struct Key {
        size_t node;
        int port;
        bool operator==(const Key&) const noexcept = default;
    };
    struct KeyHash {
        size_t operator()(const Key& key) const noexcept;
    };

    const SchemaPassthroughSemantics* semantics(const NodeSchema& schema) const;
    const navi::Type& port_null_type() const;
    void apply_evaluated_value(ConnectionType& result, const navi::Type& value,
                               const navi::NodeFunction* input_function = nullptr) const;
    std::optional<navi::Type> evaluated_input(size_t node, int port);
    struct LineageFrame {
        size_t node;
        const NodeSchema* schema;
        size_t cursor = 0;
    };
    std::optional<IndexedOutput> next_lineage_input(LineageFrame& frame) const;
    std::optional<size_t> output_lineage(size_t node, int port);
    std::unique_ptr<navi::GraphTypes> evaluated_;
    const GraphStore* graph_store_ = nullptr;
    mutable std::optional<navi::Type> null_type_;
    std::span<const NodeRecord> nodes_;
    const SchemaCatalog& catalog_;
    Incoming incoming_;
    const RunSemanticsManifest* fallback_;
    LocalValue local_value_;
    LiveOutputs live_outputs_;
    NextIncoming next_incoming_;
    std::unordered_map<Key, ConnectionType, KeyHash> evaluated_outputs_;
    std::unordered_map<size_t, std::optional<size_t>> lineage_cache_;
    std::vector<LineageFrame> lineage_stack_;
};

} // namespace cn::app
