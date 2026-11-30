#include "node_function.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace cn::app::navi {
namespace {

bool is_struct(const Type& type) {
    const auto kind = type.kind();
    return kind == Kind::Instance || kind == Kind::ExceptStructs || kind == Kind::Struct;
}

// Assignment keeps the numeric and string members together. An instance
// disjoint from the input invalidates an otherwise compatible mixed union.
std::vector<Type> assignment_parts(const Type& type) {
    if (type.kind() != Kind::Union) return {};
    const auto& items = type->items;
    const auto specific = std::ranges::any_of(items, [](const Type& item) { return item.kind() == Kind::Instance; });
    if (!specific && std::ranges::any_of(items, is_struct)) return {};

    std::vector<Type> numbers;
    std::vector<Type> strings;
    std::vector<Type> parts;
    for (const auto& item : items) {
        if (is_numeric(item)) numbers.push_back(item);
        else if (is_string(item)) strings.push_back(item);
        else parts.push_back(item);
    }
    if (!numbers.empty()) parts.push_back(unite(std::move(numbers)));
    if (!strings.empty()) parts.push_back(unite(std::move(strings)));
    return parts;
}

const JsonValue& required(const JsonValue& object, std::string_view field) {
    if (const auto* value = object.find(field)) return *value;
    throw std::runtime_error("Missing schema property '" + std::string(field) + "'");
}

std::string_view text(const JsonValue& value) {
    if (!value.is_string()) throw std::runtime_error("Expected schema string");
    return value.as_string();
}

std::span<const JsonValue> array_property(const JsonValue& object, std::string_view name, bool optional = false) {
    const auto* value = object.find(name);
    if (optional && !value) return {};
    if (!value || !value->is_array()) throw std::runtime_error("Expected schema array '" + std::string(name) + "'");
    return value->as_array();
}

int port_id(const JsonValue& id) {
    const auto value = id.as_number(std::numeric_limits<double>::quiet_NaN());
    if (!(value >= std::numeric_limits<int>::min() && value <= std::numeric_limits<int>::max())
        || std::trunc(value) != value) {
        throw std::runtime_error("Expected integer schema port ID");
    }
    return static_cast<int>(value);
}

bool flag(const JsonValue& object, std::string_view name) {
    const auto* value = object.find(name);
    return value && value->as_bool();
}

std::string node_label(const JsonValue& schema) {
    return std::string(text(required(schema, "name"))) + " (id: " +
           std::string(text(required(schema, "schemaId"))) + ")";
}

std::string port_label(std::string_view node, const JsonValue& port, int id) {
    return std::string(node) + " > " + std::string(text(required(port, "label"))) + " (id: " + std::to_string(id) + ")";
}

[[noreturn]] void fail_schema(std::string_view message, std::string_view label, std::string_view detail) {
    throw std::runtime_error(std::string(message) + " of " + std::string(label) + ": " + std::string(detail));
}

Expr schema_expression(const JsonValue& value, std::string_view label) {
    try {
        return parse_json_expression(value);
    } catch (const ParseError& error) {
        fail_schema("Unable to parse type", label, error.what());
    }
}

struct References {
    std::vector<std::string_view> names;

    void read(const Expr& expression) {
        std::visit([this](const auto& node) { read(node); }, expression->value);
    }

    void read(const Type&) {}
    void read(const BuiltinBoolean&) {}
    void read(const NamedExpression& expression) { names.push_back(expression.name); }
    void read(const FieldAccessExpression& expression) { read(expression.of); }
    void read(const CallExpression& expression) { read(expression.args); }
    void read(const UnionExpression& expression) { read(expression.items); }
    void read(const IntersectionExpression& expression) { read(expression.items); }
    void read(const VariableDefinition& definition) { read(definition.value); }
    void read(const StructDefinition& definition) { read_fields(definition.fields); }
    void read(const FunctionDefinition& definition) { read_fields(definition.parameters); }
    void read(const IntrinsicDeclaration& declaration) { read_fields(declaration.parameters); }

    void read(const StructExpression& expression) {
        names.push_back(expression.name);
        read_fields(expression.fields);
    }

    void read(const MatchExpression& expression) {
        read(expression.of);
        for (const auto& arm : expression.arms) {
            read(arm.pattern);
            read(arm.to);
        }
    }

    void read(const ScopeExpression& expression) {
        for (const auto& definition : expression.definitions)
            std::visit([this](const auto& node) { read(node); }, definition);
        read(expression.result);
    }

private:
    void read(const std::vector<Expr>& expressions) {
        for (const auto& expression : expressions) read(expression);
    }

    void read_fields(const std::vector<TypedBinding>& fields) {
        for (const auto& field : fields) read(field.type);
    }
};

enum class Family { Input, IterInput, Output, IterOutput };

std::string_view prefix(Family family) {
    switch (family) {
    case Family::Input: return "Input";
    case Family::IterInput: return "IterInput";
    case Family::Output: return "Output";
    case Family::IterOutput: return "IterOutput";
    }
    throw std::logic_error("Unknown node port family");
}

struct Port {
    Family family;
    int id;
    std::string param;
    std::string label;
    Expr expression;
    bool dependent = false;
    Type default_type;
    std::vector<int> sequence_ports;
    bool follows_inputs = false;
    std::optional<std::string> never_reason;
};

Port read_port(const JsonValue& raw, Family family, std::string_view node) {
    const auto id = port_id(required(raw, "id"));
    const auto iterated = family == Family::IterInput || family == Family::IterOutput;
    auto label = iterated
        ? std::string(node) + " > Iterator " + (family == Family::IterInput ? "input " : "output ") + std::to_string(id)
        : port_label(node, raw, id);
    auto expression = schema_expression(required(raw, iterated ? "sequenceType" : "type"), label);
    Port result{family, id, std::string(prefix(family)) + std::to_string(id), std::move(label), std::move(expression),
                false, {}, {}, false, std::nullopt};
    if (iterated) {
        const auto member = family == Family::IterInput ? "inputs" : "outputs";
        for (const auto& child : array_property(raw, member)) result.sequence_ports.push_back(port_id(child));
    }
    if (family == Family::Input) result.follows_inputs = flag(raw, "followsInputs");
    if (family == Family::Output) {
        if (const auto* reason = raw.find("neverReason"); reason && !reason->is_null())
            result.never_reason = text(*reason);
    }
    return result;
}

std::vector<Port> evaluation_order(std::vector<Port> ports, std::span<const Port> known_inputs,
                                   std::string_view node, std::string_view direction) {
    std::map<std::string_view, std::size_t> local;
    for (std::size_t i = 0; i < ports.size(); ++i) {
        if (!local.try_emplace(ports[i].param, i).second)
            fail_schema("Duplicate port ID in types", node, ports[i].param);
    }
    std::set<std::string_view> external;
    for (const auto& input : known_inputs) external.insert(input.param);

    enum class Mark { Unseen, Visiting, Complete };
    std::vector<Mark> marks(ports.size(), Mark::Unseen);
    std::vector<std::size_t> order;
    order.reserve(ports.size());
    const auto visit = [&](const auto& self, std::size_t i) -> void {
        if (marks[i] == Mark::Complete) return;
        if (marks[i] == Mark::Visiting) {
            throw std::runtime_error("Cyclic " + std::string(direction) + " type dependency in " +
                                     std::string(node) + " at " + ports[i].param);
        }
        marks[i] = Mark::Visiting;
        References refs;
        auto& port = ports[i];
        refs.read(port.expression);
        for (const auto ref : refs.names) {
            if (const auto item = local.find(ref); item != local.end()) {
                port.dependent = true;
                self(self, item->second);
            } else if (external.contains(ref)) {
                port.dependent = true;
            }
        }
        marks[i] = Mark::Complete;
        order.push_back(i);
    };
    for (std::size_t i = 0; i < ports.size(); ++i) visit(visit, i);
    std::vector<Port> result;
    result.reserve(ports.size());
    for (const auto i : order) result.push_back(std::move(ports[i]));
    return result;
}

void add_parameters(ScopeBuilder& scope, std::span<const Port> ports, bool use_defaults) {
    for (const auto& port : ports) scope.bind(port.param, use_defaults ? port.default_type : any());
}

ScopePtr parameter_scope(ScopePtr parent, std::string_view name, Type value) {
    ScopeBuilder scope("Node parameters", std::move(parent));
    scope.bind(std::string(name), std::move(value));
    return std::move(scope).finish();
}

void evaluate_defaults(std::vector<Port>& ports, ScopePtr scope, PortTypes& result,
                       const Type* error_type = nullptr) {
    for (auto& port : ports) {
        Type type;
        try {
            type = evaluate(port.expression, *scope);
        } catch (const EvaluationError& error) {
            fail_schema("Unable to evaluate type", port.label, error.what());
        }
        if (error_type) type = without(type, *error_type);
        if (type.kind() == Kind::Never) fail_schema("Invalid default type", port.label, "Type is always 'never'");
        if (!port.dependent) port.expression.reset();
        port.default_type = type;
        if (port.family == Family::Input || port.family == Family::Output) result.emplace(port.id, type);
        scope = parameter_scope(std::move(scope), port.param, std::move(type));
    }
}

struct Conversion {
    Type source;
    Expr expression;
};

struct InputRules {
    bool nullable = false;
    bool scalar_adapter = false;
    Expr adapter;
    std::vector<std::pair<JsonValue, Type>> options;
    std::vector<Conversion> conversions;
};

Type evaluate_conversion(const Expr& expression, const ScopePtr& scope, Type source) {
    return evaluate(expression, *parameter_scope(scope, "Input", std::move(source)));
}

std::vector<Conversion> read_conversions(const JsonValue& input, std::string_view label, const ScopePtr& scope) {
    std::vector<Conversion> result;
    for (const auto& raw : array_property(input, "conversions", true)) {
        try {
            auto source = evaluate(parse_json_expression(required(raw, "type")), *scope);
            if (source.kind() == Kind::Never)
                throw std::runtime_error("Conversion type cannot be 'never'");
            auto expression = parse_json_expression(required(raw, "convert"));
            evaluate_conversion(expression, scope, source);
            result.push_back({std::move(source), std::move(expression)});
        } catch (const std::runtime_error& error) {
            fail_schema("Invalid conversion", label, error.what());
        }
    }
    return result;
}

void read_adapter(InputRules& rules, const JsonValue& input, std::string_view label, const ScopePtr& scope) {
    if (const auto* adapt = input.find("adapt"); adapt && !adapt->is_null()) {
        rules.adapter = schema_expression(*adapt, label);
        try {
            evaluate_conversion(rules.adapter, scope, unite(number(), string()));
        } catch (const EvaluationError& error) {
            fail_schema("Invalid input data adapter", label, error.what());
        }
        return;
    }

    const auto kind = text(required(input, "kind"));
    if (kind == "number" || kind == "slider" || kind == "video-seek" || kind == "text" || kind == "static") {
        rules.scalar_adapter = true;
        return;
    }
    if (kind != "dropdown") return;
    for (const auto& option : array_property(input, "options")) {
        const auto* type = option.find("type");
        if (!type) continue;
        const auto& value = required(option, "value");
        const auto name = std::string(text(required(option, "option"))) + "=" + value.stringify_js() +
                          " in " + std::string(label);
        Type result;
        try {
            result = evaluate(schema_expression(*type, name), *scope);
        } catch (const EvaluationError& error) {
            fail_schema("Unable to evaluate option type", name, error.what());
        }
        if (result.kind() == Kind::Never) fail_schema("Invalid option type", name, "Type cannot be 'never'");
        rules.options.emplace_back(value, std::move(result));
    }
}

std::optional<Type> literal_input(const JsonValue& value) {
    if (value.is_number()) return literal(value.as_number());
    if (value.is_string()) return literal(value.as_string());
    return std::nullopt;
}

std::pair<Type, std::optional<std::string>> split_output_error(const Type& value, const Type& error_type) {
    const auto error = intersect(value, error_type);
    if (error.kind() == Kind::Never) return {value, std::nullopt};

    const auto error_message = field(error, "message");
    if (!error_message) throw std::logic_error("Error type has no message field");
    std::string message;
    bool found = false;
    const auto append = [&](const Type& item) {
        if (item.kind() != Kind::StringLiteral) return;
        if (found) message += ' ';
        message += item->text;
        found = true;
    };
    if (error_message->kind() == Kind::Union) {
        for (const auto& item : (*error_message)->items) append(item);
    } else {
        append(*error_message);
    }
    return {without(value, error_type), found ? std::move(message) : "Unknown error"};
}

void assign_sequence(PortTypes& result, const Port& port, const Type& length) {
    for (const auto id : port.sequence_ports) result.insert_or_assign(id, length);
}

} // namespace

PortAssignment assign_port_type(const Type& candidate, const Type& expected) {
    auto parts = assignment_parts(candidate);
    if (parts.size() > 1) {
        for (const auto& item : parts) {
            if (intersect(item, expected).kind() == Kind::Never) return {false, {}, item};
        }
    }
    auto narrowed = intersect(candidate, expected);
    if (narrowed.kind() == Kind::Never) return {false, {}, candidate};
    return {true, std::move(narrowed), {}};
}

ScopePtr node_function_scope(std::span<const JsonValue> schemas, ScopePtr base) {
    if (!base) throw std::invalid_argument("Node functions require a chaiNNer scope");
    ScopeBuilder builder("Node type definitions", base);
    std::set<std::string_view> registered;
    std::string errors;
    const auto record = [&](std::string_view label, std::string_view error) {
        if (!errors.empty()) errors += '\n';
        errors += "Unable to add type definitions of " + std::string(label) + ": " + std::string(error);
    };
    for (const auto& schema : schemas) {
        for (const auto& input : array_property(schema, "inputs")) {
            const auto* definitions = input.find("typeDefinitions");
            if (!definitions || definitions->is_null()) continue;
            const auto code = text(*definitions);
            if (code.empty() || !registered.insert(code).second) continue;
            const auto label = port_label(node_label(schema), input, port_id(required(input, "id")));
            try {
                for (auto definition : parse_definitions(code)) {
                    const auto& name = std::visit([](const auto& node) -> const std::string& { return node.name; }, definition);
                    if (std::holds_alternative<IntrinsicDeclaration>(definition)) {
                        record(label, "Intrinsic declarations are unavailable in node schemas");
                    } else if (base->contains(name)) {
                        record(label, "Name '" + name + "' is already defined in the chaiNNer scope");
                    } else {
                        builder.add(std::move(definition));
                    }
                }
            } catch (const ParseError& error) {
                record(label, error.what());
            } catch (const EvaluationError& error) {
                record(label, error.what());
            }
        }
    }
    if (!errors.empty()) throw std::runtime_error(std::move(errors));
    return std::move(builder).finish();
}

struct NodeFunction::Data {
    ScopePtr scope;
    Type error_type;
    std::vector<Port> inputs;
    std::vector<Port> outputs;
    std::map<int, InputRules> rules;
    NodeFunctionInstance default_instance;
    PortTypes input_convertible_defaults;
};

NodeFunction::NodeFunction(std::shared_ptr<const Data> data) : data_(std::move(data)) {}

NodeFunction NodeFunction::from_schema(const JsonValue& schema, ScopePtr scope) {
    if (!scope) throw std::invalid_argument("Node functions require a schema scope");
    auto data = std::make_shared<Data>();
    data->scope = std::move(scope);
    data->error_type = resolve_type("Error", *data->scope);
    const auto label = node_label(schema);
    const auto inputs = array_property(schema, "inputs");
    const auto input_iterators = array_property(schema, "iteratorInputs", true);
    std::vector<Port> input_ports;
    for (const auto& raw : inputs) input_ports.push_back(read_port(raw, Family::Input, label));
    for (const auto& raw : input_iterators) input_ports.push_back(read_port(raw, Family::IterInput, label));
    data->inputs = evaluation_order(std::move(input_ports), {}, label, "input");
    {
        ScopeBuilder defaults("Default node inputs", data->scope);
        add_parameters(defaults, data->inputs, false);
        evaluate_defaults(data->inputs, std::move(defaults).finish(), data->default_instance.inputs);
    }
    data->default_instance.input_expectations = data->default_instance.inputs;
    for (const auto& input : inputs) {
        const auto id = port_id(required(input, "id"));
        auto& rules = data->rules[id];
        rules.nullable = flag(input, "optional");
        rules.conversions = read_conversions(input, port_label(label, input, id), data->scope);
        std::vector<Type> convertible;
        convertible.push_back(data->default_instance.inputs.at(id));
        for (const auto& conversion : rules.conversions) convertible.push_back(conversion.source);
        data->input_convertible_defaults.emplace(id, unite(std::move(convertible)));
    }
    {
        std::vector<Port> output_ports;
        for (const auto& raw : array_property(schema, "outputs"))
            output_ports.push_back(read_port(raw, Family::Output, label));
        for (const auto& raw : array_property(schema, "iteratorOutputs", true))
            output_ports.push_back(read_port(raw, Family::IterOutput, label));
        data->outputs = evaluation_order(std::move(output_ports), data->inputs, label, "output");
        ScopeBuilder defaults("Default node outputs", data->scope);
        add_parameters(defaults, data->inputs, true);
        add_parameters(defaults, data->outputs, false);
        evaluate_defaults(data->outputs, std::move(defaults).finish(), data->default_instance.outputs, &data->error_type);
    }
    for (const auto& input : inputs) {
        const auto id = port_id(required(input, "id"));
        read_adapter(data->rules.at(id), input, port_label(label, input, id), data->scope);
    }
    return NodeFunction(std::move(data));
}

const NodeFunctionInstance& NodeFunction::defaults() const noexcept { return data_->default_instance; }
const PortTypes& NodeFunction::input_convertible_defaults() const noexcept { return data_->input_convertible_defaults; }
bool NodeFunction::has_input(int id) const noexcept { return data_->rules.contains(id); }

bool NodeFunction::input_nullable(int id) const noexcept {
    const auto input = data_->rules.find(id);
    return input != data_->rules.end() && input->second.nullable;
}

std::optional<Type> NodeFunction::adapt_input(int id, const JsonValue& value) const {
    const auto input = data_->rules.find(id);
    if (input == data_->rules.end()) return std::nullopt;
    const auto& rules = input->second;
    if (rules.adapter) {
        const auto source = literal_input(value);
        if (!source) return std::nullopt;
        auto result = evaluate_conversion(rules.adapter, data_->scope, *source);
        if (result.kind() == Kind::Never) return std::nullopt;
        return result;
    }
    if (rules.scalar_adapter) return literal_input(value);
    for (auto item = rules.options.rbegin(); item != rules.options.rend(); ++item) {
        if (item->first == value) return item->second;
    }
    return std::nullopt;
}

std::optional<Type> NodeFunction::input_from_data(int id, const JsonValue* value) const {
    if (value) return adapt_input(id, *value);
    if (input_nullable(id)) return resolve_type("null", *data_->scope);
    return std::nullopt;
}

Type NodeFunction::convert_input(int id, Type value) const {
    const auto input = data_->rules.find(id);
    if (input == data_->rules.end() || input->second.conversions.empty()) return value;
    std::vector<Type> parts(1);
    for (const auto& conversion : input->second.conversions) {
        auto matched = intersect(conversion.source, value);
        if (matched.kind() == Kind::Never) continue;
        parts.push_back(evaluate_conversion(conversion.expression, data_->scope, std::move(matched)));
        value = without(value, conversion.source);
    }
    parts.front() = std::move(value);
    return unite(std::move(parts));
}

bool NodeFunction::can_assign_input(int id, const Type& value) const {
    return can_assign_input(defaults(), id, value);
}

bool NodeFunction::can_assign_input(const NodeFunctionInstance& instance, int id, const Type& value) const {
    const auto expected = instance.input_expectations.find(id);
    if (expected == instance.input_expectations.end()) throw std::invalid_argument("Invalid input ID " + std::to_string(id));
    return assign_port_type(convert_input(id, value), expected->second).ok;
}

NodeFunctionInstance NodeFunction::infer(const PartialInputs& inputs, const PortTypes& output_narrowing,
                                         const PortTypes& sequence_output_narrowing,
                                         std::optional<Passthrough> passthrough) const {
    Inference inference(*this);
    while (const auto id = inference.next_input()) {
        inference.provide_input(inputs ? inputs(*id) : std::nullopt);
    }
    return inference.finish(output_narrowing, sequence_output_narrowing, passthrough);
}

NodeFunction::Inference::Inference(const NodeFunction& function) : function_(&function) {
    const auto& data = *function_->data_;
    ScopeBuilder builder("Node instance", data.scope);
    add_parameters(builder, data.inputs, true);
    add_parameters(builder, data.outputs, true);
    scope_ = std::move(builder).finish();
}

std::optional<int> NodeFunction::Inference::next_input() {
    const auto& ports = function_->data_->inputs;
    if (requested_input_) return ports[input_index_].id;
    while (input_index_ < ports.size()) {
        const auto& port = ports[input_index_];
        auto type = port.expression ? evaluate(port.expression, *scope_) : port.default_type;
        if (port.family == Family::Input) {
            const auto expected = port.follows_inputs && type.kind() != Kind::Never ? type : port.default_type;
            result_.input_expectations.emplace(port.id, expected);
            if (type.kind() != Kind::Never) {
                requested_input_ = std::move(type);
                return port.id;
            }
        }
        finish_input(std::move(type));
    }
    return std::nullopt;
}

void NodeFunction::Inference::provide_input(std::optional<Type> assigned) {
    if (!requested_input_) throw std::logic_error("No node input is awaiting assignment");
    const auto& port = function_->data_->inputs[input_index_];
    auto type = *requested_input_;
    if (assigned) {
        auto assignment = assign_port_type(function_->convert_input(port.id, *assigned), type);
        if (!assignment.ok) result_.input_errors.push_back({port.id, type, *assigned});
        type = std::move(assignment.assigned_type);
    }
    finish_input(std::move(type));
}

void NodeFunction::Inference::finish_input(Type type) {
    const auto& port = function_->data_->inputs[input_index_];
    if (type.kind() == Kind::Never) type = port.default_type;
    if (port.family == Family::Input) result_.inputs.emplace(port.id, type);
    else assign_sequence(result_.input_sequence, port, type);
    scope_ = parameter_scope(std::move(scope_), port.param, std::move(type));
    ++input_index_;
    requested_input_.reset();
}

NodeFunctionInstance NodeFunction::Inference::finish(const PortTypes& output_narrowing,
                                                      const PortTypes& sequence_output_narrowing,
                                                      std::optional<Passthrough> passthrough) {
    const auto& data = *function_->data_;
    if (input_index_ != data.inputs.size()) throw std::logic_error("Node inference still has pending inputs");

    if (passthrough) {
        std::map<int, int> mapping(passthrough->begin(), passthrough->end());
        if (mapping.size() != passthrough->size() || mapping.size() != data.default_instance.outputs.size())
            throw std::invalid_argument("Missing or duplicate output IDs in passthrough mapping");
        for (const auto& [output, input] : mapping) {
            const auto source = result_.inputs.find(input);
            if (source == result_.inputs.end() || !data.default_instance.outputs.contains(output))
                throw std::invalid_argument("Unknown port in passthrough mapping");
            result_.outputs.emplace(output, source->second);
            if (const auto sequence = result_.input_sequence.find(input); sequence != result_.input_sequence.end())
                result_.output_sequence.emplace(output, sequence->second);
        }
        return std::move(result_);
    }

    for (const auto& port : data.outputs) {
        const auto regular_output = port.family == Family::Output;
        auto type = port.expression ? evaluate(port.expression, *scope_) : port.default_type;
        if (port.expression && regular_output) {
            if (type.kind() == Kind::Never) {
                result_.output_errors.push_back({port.id, port.never_reason});
            } else {
                auto [pure, message] = split_output_error(type, data.error_type);
                if (pure.kind() == Kind::Never) result_.output_errors.push_back({port.id, std::move(message)});
                type = std::move(pure);
            }
        }
        const auto& narrow = regular_output ? output_narrowing : sequence_output_narrowing;
        if (const auto narrowed = narrow.find(port.id); narrowed != narrow.end()) type = intersect(type, narrowed->second);
        if (type.kind() == Kind::Never) type = port.default_type;
        if (regular_output) result_.outputs.emplace(port.id, type);
        else assign_sequence(result_.output_sequence, port, type);
        scope_ = parameter_scope(std::move(scope_), port.param, std::move(type));
    }
    return std::move(result_);
}

} // namespace cn::app::navi
