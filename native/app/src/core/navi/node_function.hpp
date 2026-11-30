#pragma once

#include "evaluate.hpp"
#include "core/json.hpp"

#include <functional>
#include <map>
#include <span>
#include <utility>

namespace cn::app::navi {

using PortTypes = std::map<int, Type>;

struct PortAssignment {
    bool ok;
    Type assigned_type;
    Type error_type;
};

PortAssignment assign_port_type(const Type& candidate, const Type& expected);

struct NodeInputAssignmentError {
    int input_id;
    Type input_type;
    Type assigned_type;
};

struct NodeOutputError {
    int output_id;
    std::optional<std::string> message;
};

struct NodeFunctionInstance {
    PortTypes inputs;
    PortTypes input_expectations;
    PortTypes outputs;
    PortTypes input_sequence;
    PortTypes output_sequence;
    std::vector<NodeInputAssignmentError> input_errors;
    std::vector<NodeOutputError> output_errors;
};

// Creates the catalog scope shared by the node functions. `schemas` contains
// the raw node objects returned by /nodes. `base` is the chaiNNer scope.
ScopePtr node_function_scope(std::span<const JsonValue> schemas, ScopePtr base);

class NodeFunction {
public:
    using PartialInputs = std::function<std::optional<Type>(int input_id)>;
    using Passthrough = std::span<const std::pair<int, int>>; // output ID, input ID

    static NodeFunction from_schema(const JsonValue& schema, ScopePtr scope);

    const NodeFunctionInstance& defaults() const noexcept;
    const PortTypes& input_convertible_defaults() const noexcept;
    bool has_input(int id) const noexcept;
    bool input_nullable(int id) const noexcept;
    std::optional<Type> adapt_input(int id, const JsonValue& value) const;
    // `value == nullptr` represents absent input data.
    std::optional<Type> input_from_data(int id, const JsonValue* value) const;

    Type convert_input(int id, Type value) const;
    bool can_assign_input(int id, const Type& value) const;
    bool can_assign_input(const NodeFunctionInstance& instance, int id, const Type& value) const;

    NodeFunctionInstance infer(const PartialInputs& inputs = {},
                               const PortTypes& output_narrowing = {},
                               const PortTypes& sequence_output_narrowing = {},
                               std::optional<Passthrough> passthrough = std::nullopt) const;

private:
    friend class GraphTypes;

    // A graph traversal can suspend at a connected input while resolving its
    // source. The standalone infer() entry point supplies inputs synchronously.
    class Inference {
    public:
        explicit Inference(const NodeFunction& function);
        std::optional<int> next_input();
        void provide_input(std::optional<Type> assigned);
        NodeFunctionInstance finish(const PortTypes& output_narrowing,
                                    const PortTypes& sequence_output_narrowing,
                                    std::optional<Passthrough> passthrough);

    private:
        void finish_input(Type type);

        const NodeFunction* function_;
        ScopePtr scope_;
        std::size_t input_index_ = 0;
        std::optional<Type> requested_input_;
        NodeFunctionInstance result_;
    };

    struct Data;
    explicit NodeFunction(std::shared_ptr<const Data> data);

    std::shared_ptr<const Data> data_;
};

} // namespace cn::app::navi
