#include "evaluate.hpp"

#include "builtin.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace cn::app::navi {

EvaluationError::EvaluationError(std::string error_category, std::string message,
                                 std::vector<std::string> suggestions)
    : std::runtime_error(error_category + ": " + message), category(std::move(error_category)),
      similar_names(std::move(suggestions)) {}

Scope::Entry::Entry(EntryValue definition, Intrinsic implementation)
    : value(std::move(definition)), intrinsic(std::move(implementation)) {}

std::string_view Scope::Entry::kind() const {
    if (std::holds_alternative<Type>(value)) return "parameter";
    if (std::holds_alternative<StructDefinition>(value)) return "struct";
    if (std::holds_alternative<VariableDefinition>(value)) return "variable";
    if (std::holds_alternative<FunctionDefinition>(value)) return "function";
    return "intrinsic-function";
}

Scope::Scope(ScopePtr parent, Entries entries, std::vector<std::string> names)
    : parent_(std::move(parent)), entries_(std::move(entries)), names_(std::move(names)) {}

bool Scope::contains(std::string_view name) const {
    for (auto scope = this; scope; scope = scope->parent_.get()) {
        if (scope->entries_.contains(name)) return true;
    }
    return false;
}

ScopeBuilder::ScopeBuilder(std::string name, ScopePtr parent)
    : name_(std::move(name)), parent_(std::move(parent)) {}

void ScopeBuilder::add_entry(std::string name, Scope::Entry entry) {
    const auto [found, inserted] = entries_.try_emplace(name, std::move(entry));
    if (!inserted) {
        throw EvaluationError("Duplicate name", "The name \"" + name + "\" is already defined by a " +
                              std::string(found->second.kind()) + " in " + name_ + ".");
    }
    names_.push_back(std::move(name));
}

void ScopeBuilder::add(Definition definition, DescriptorPtr descriptor) {
    if (const auto* declaration = std::get_if<IntrinsicDeclaration>(&definition)) {
        throw EvaluationError("Unknown intrinsic", "No implementation for " + declaration->name + ".");
    }
    if (descriptor) {
        const auto* structure = std::get_if<StructDefinition>(&definition);
        if (!structure || structure->name != descriptor->name ||
            !std::equal(structure->fields.begin(), structure->fields.end(),
                        descriptor->fields.begin(), descriptor->fields.end(),
                        [](const TypedBinding& binding, const Field& field) {
                            return binding.name == field.name;
                        })) {
            throw EvaluationError("Incompatible descriptor", "The descriptor for " + descriptor->name +
                                  " is incompatible with its definition in " + name_ + ".");
        }
    }
    std::visit([&](auto&& declaration) {
        auto name = declaration.name;
        Scope::Entry entry(std::move(declaration));
        if (descriptor) entry.cache.descriptor = std::move(descriptor);
        add_entry(std::move(name), std::move(entry));
    }, std::move(definition));
}

void ScopeBuilder::bind(std::string name, Type value) {
    add_entry(std::move(name), Scope::Entry(std::move(value)));
}

void ScopeBuilder::add_intrinsic(Definition declaration, Intrinsic implementation) {
    auto* signature = std::get_if<IntrinsicDeclaration>(&declaration);
    if (!signature) throw std::invalid_argument("Expected an intrinsic function declaration.");
    if (!implementation) {
        throw EvaluationError("Unknown intrinsic", "No implementation for " + signature->name + ".");
    }
    auto name = signature->name;
    add_entry(std::move(name), Scope::Entry(std::move(*signature), std::move(implementation)));
}

ScopePtr ScopeBuilder::finish() const & {
    return ScopePtr(new Scope(parent_, entries_, names_));
}

ScopePtr ScopeBuilder::finish() && {
    return ScopePtr(new Scope(std::move(parent_), std::move(entries_), std::move(names_)));
}

Type builtin_boolean(bool value) {
    static const Type true_type = instance(std::make_shared<const Descriptor>(Descriptor{"true", {}}));
    static const Type false_type = instance(std::make_shared<const Descriptor>(Descriptor{"false", {}}));
    return value ? true_type : false_type;
}

namespace {

constexpr std::string_view global_declarations = R"navi(
let int = int(..);
let uint = int(0..);

intrinsic def number::neg(a: number): number;
intrinsic def number::add(...values: number): number;
intrinsic def number::sub(a: number, b: number): number;
intrinsic def number::mul(...values: number): number;
intrinsic def number::div(a: number, b: number): number;
intrinsic def number::rec(a: number): number;
intrinsic def number::mod(a: number, b: number): number;

intrinsic def number::lte(a: number, b: number): bool;
intrinsic def number::lt(a: number, b: number): bool;
def number::gte(a: number, b: number): bool {
    number::lte(b, a)
}
def number::gt(a: number, b: number): bool {
    number::lt(b, a)
}

intrinsic def min(...values: number): number;
intrinsic def max(...values: number): number;

def abs(a: number): 0..inf | nan {
    match a {
        -inf..0 => -a,
        _ => a,
    }
}

intrinsic def round(a: number): int | nan | inf | -inf;
intrinsic def floor(a: number): int | nan | inf | -inf;
intrinsic def ceil(a: number): int | nan | inf | -inf;

intrinsic def number::sin(a: number): -1..1 | nan;
intrinsic def number::cos(a: number): -1..1 | nan;
def number::tan(a: number): number {
    number::sin(a) / number::cos(a)
}

intrinsic def number::exp(a: number): 0..inf | nan;
intrinsic def number::log(a: number): number;
intrinsic def number::pow(a: number, b: number): number;

def number::sqrt(x: number): 0..inf | nan {
    number::pow(x & (0..inf | nan), 0.5)
}

let number::PI = 3.141592653589793;
let number::E = 2.718281828459045;

def number::degToRad(deg: number): number {
    deg * (number::PI / 180)
}
def number::radToDeg(rad: number): number {
    rad / (number::PI * 180)
}

intrinsic def number::parseInt(s: string, base: int(2..36)): int | nan;

intrinsic def string::len(s: string): uint;
intrinsic def string::concat(...values: string): string;
intrinsic def string::indexOf(s: string, needle: string): nan | uint;
intrinsic def string::slice(s: string, start: int, length: uint | inf): string;
intrinsic def string::repeat(s: string, count: uint): string;
intrinsic def string::replace(s: string, old: string, new: string, count: uint | inf): string;

def string::includes(s: string, needle: string): bool {
    string::indexOf(s, needle) != nan
}
def string::startsWith(s: string, needle: string): bool {
    string::indexOf(s, needle) == 0
}
def string::endsWith(s: string, needle: string): bool {
    let l = string::len(needle);
    string::slice(s, -l, l) == needle
}

intrinsic def toString(value: string | number): string;

def invStrSet(set: string) {
    match string {
        set => never,
        _ as inv => inv
    }
}

intrinsic def any::eq(a: any, b: any): bool;
def any::neq(a: any, b: any): bool {
    bool::not(any::eq(a, b))
}

struct true;
struct false;
let bool = true | false;

def bool::not(value: bool): bool {
    match value {
        true => false,
        false => true
    }
}
intrinsic def bool::and(...values: bool): bool;
intrinsic def bool::or(...values: bool): bool;

def notStructs(structs: anyStruct): anyStruct {
    match anyStruct {
        structs => never,
        _ as inv => inv
    }
}
)navi";

std::set<std::string_view> bigrams(std::string_view name) {
    std::set<std::string_view> result;
    for (std::size_t i = 1; i < name.size(); ++i) result.insert(name.substr(i - 1, 2));
    return result;
}

double similarity(std::string_view name, const std::set<std::string_view>& target) {
    const auto grams = bigrams(name);
    if (grams.empty() || target.empty()) return 0;
    const auto common = std::count_if(grams.begin(), grams.end(), [&](std::string_view gram) {
        return target.contains(gram);
    });
    return (2.0 * static_cast<double>(common)) / static_cast<double>(grams.size() + target.size());
}

std::span<const Type> members(const Type& type) {
    if (type.kind() == Kind::Union) return type->items;
    return {&type, 1};
}

template<class T>
class ActiveFrame {
public:
    ActiveFrame(std::vector<T>& stack, T value) : stack_(stack) {
        stack_.push_back(std::move(value));
    }

    ActiveFrame(const ActiveFrame&) = delete;
    ActiveFrame& operator=(const ActiveFrame&) = delete;
    ~ActiveFrame() { stack_.pop_back(); }

private:
    std::vector<T>& stack_;
};

class EvaluationDepth {
public:
    explicit EvaluationDepth(std::size_t& depth) : depth_(depth) {
        // Recursion that continually changes its argument types has no repeating call to detect.
        constexpr std::size_t maximum_depth = 256;
        if (depth_ >= maximum_depth) {
            throw EvaluationError("Evaluation depth limit", "Navi evaluation exceeded its expression depth limit.");
        }
        ++depth_;
    }

    EvaluationDepth(const EvaluationDepth&) = delete;
    EvaluationDepth& operator=(const EvaluationDepth&) = delete;
    ~EvaluationDepth() { --depth_; }

private:
    std::size_t& depth_;
};

} // namespace

ScopePtr global_scope() {
    static const auto definitions = parse_definitions(global_declarations);
    ScopeBuilder scope("Global scope");
    scope.bind("any", any());
    scope.bind("never", Type{});
    scope.bind("number", number());
    scope.bind("string", string());
    scope.bind("anyStruct", any_struct());
    for (const auto& definition : definitions) {
        if (const auto* intrinsic = std::get_if<IntrinsicDeclaration>(&definition)) {
            scope.add_intrinsic(definition, [name = intrinsic->name](const Scope& declaring_scope, std::span<const Type> args) {
                auto result = call_builtin(name, args, declaring_scope);
                if (!result) throw EvaluationError("Unknown intrinsic", "No implementation for " + name + ".");
                return *result;
            });
        } else if (const auto* structure = std::get_if<StructDefinition>(&definition);
                   structure && (structure->name == "true" || structure->name == "false")) {
            scope.add(definition, builtin_boolean(structure->name == "true")->descriptor);
        } else {
            scope.add(definition);
        }
    }
    return std::move(scope).finish();
}

class Evaluator {
public:
    Type run(const Expr& expression, const Scope& scope) {
        if (!expression) throw EvaluationError("Invalid expression", "Expected a Navi expression.");
        const EvaluationDepth depth(depth_);
        return std::visit([&](const auto& node) { return evaluate_node(node, scope); }, expression->value);
    }

    Type named(std::string_view name, const Scope& scope) {
        const auto resolved = lookup(name, scope, "Unknown named");
        if (const auto* bound = std::get_if<Type>(&resolved.entry.value)) return *bound;
        if (const auto* variable = std::get_if<VariableDefinition>(&resolved.entry.value)) {
            return materialize(resolved, &Scope::Cache::result, Part::Value, name, [&] {
                const auto value = run(variable->value, resolved.scope);
                const auto allowed = constraint(variable->constraint, resolved.scope);
                if (!is_subset(value, allowed)) {
                    throw EvaluationError("Incompatible variable type", "The type " + type_id(value) +
                                          " is incompatible with " + type_id(allowed) + " for " + variable->name + ".");
                }
                return value;
            });
        }
        if (const auto* structure = std::get_if<StructDefinition>(&resolved.entry.value)) {
            return instance(descriptor(*structure, resolved));
        }
        throw EvaluationError("Cannot reference function", "The name " + std::string(name) +
                              " refers to a " + std::string(resolved.entry.kind()) + ".");
    }

private:
    struct ResolvedName {
        const Scope& scope;
        const Scope::Entry& entry;
    };

    enum class Part { Value, Descriptor, Signature, ReturnConstraint };

    struct ActiveDefinition {
        const Scope::Entry* entry;
        Part part;
        bool operator==(const ActiveDefinition&) const = default;
    };

    struct ActiveCall {
        const Scope::Entry* entry;
        std::span<const Type> args;
    };

    ResolvedName lookup(std::string_view name, const Scope& scope, std::string_view category) const {
        for (auto current = &scope; current; current = current->parent_.get()) {
            auto found = current->entries_.find(name);
            if (found != current->entries_.end()) return {*current, found->second};
        }

        std::set<std::string_view> seen;
        std::vector<std::pair<double, std::string_view>> scored;
        const auto target = bigrams(name);
        for (auto current = &scope; current; current = current->parent_.get()) {
            for (const auto& candidate : current->names_) {
                if (seen.insert(candidate).second) scored.emplace_back(similarity(candidate, target), candidate);
            }
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto& left, const auto& right) {
            return left.first < right.first;
        });

        std::string message = "Unable to resolve name '" + std::string(name) + "'.";
        std::vector<std::string> suggestions;
        for (auto candidate = scored.rbegin(); candidate != scored.rend() && suggestions.size() < 3; ++candidate) {
            message += suggestions.empty() ? " Did you mean: " : ", ";
            message += candidate->second;
            suggestions.emplace_back(candidate->second);
        }
        if (!suggestions.empty()) message += '?';
        throw EvaluationError(std::string(category), std::move(message), std::move(suggestions));
    }

    template<class T, class Compute>
    const T& materialize(ResolvedName resolved, std::optional<T> Scope::Cache::*slot,
                         Part part, std::string_view name, Compute compute) {
        auto& cached = resolved.entry.cache.*slot;
        {
            const std::lock_guard lock(resolved.scope.cache_mutex_);
            if (cached) return *cached;
        }
        const ActiveDefinition key{&resolved.entry, part};
        if (std::find(active_definitions_.begin(), active_definitions_.end(), key) != active_definitions_.end()) {
            throw EvaluationError("Cyclic definition", "The definition of " + std::string(name) + " refers to itself.");
        }
        const ActiveFrame frame(active_definitions_, key);
        T value = compute();

        // Publish one canonical result without holding a lock while evaluating dependencies.
        const std::lock_guard lock(resolved.scope.cache_mutex_);
        if (!cached) cached.emplace(std::move(value));
        return *cached;
    }

    Type constraint(const Expr& expression, const Scope& scope) {
        return expression ? run(expression, scope) : any();
    }

    DescriptorPtr descriptor(const StructDefinition& structure, ResolvedName resolved) {
        return materialize(resolved, &Scope::Cache::descriptor, Part::Descriptor, structure.name, [&] {
            std::vector<Field> fields;
            fields.reserve(structure.fields.size());
            for (const auto& binding : structure.fields) {
                Type type;
                try {
                    type = run(binding.type, resolved.scope);
                } catch (const EvaluationError& error) {
                    if (error.category == "Cyclic definition") throw;
                    throw EvaluationError("Invalid structure definition", "The field " + structure.name + "." +
                                          binding.name + " could not be evaluated. " + error.what());
                }
                if (type.kind() == Kind::Never) {
                    throw EvaluationError("Invalid structure definition field", "The field " + structure.name + "." +
                                          binding.name + " is always `never`.");
                }
                fields.push_back({binding.name, std::move(type)});
            }
            return std::make_shared<const Descriptor>(Descriptor{structure.name, std::move(fields)});
        });
    }

    void validate_spread(const Type& spread, const Descriptor& target) const {
        if (target.fields.empty()) {
            throw EvaluationError("Invalid struct spread", "The struct " + target.name + " has no fields to spread into.");
        }
        if (spread.kind() == Kind::Never) return;
        for (const Type& member : members(spread)) {
            if (member.kind() != Kind::Instance) {
                throw EvaluationError("Invalid struct spread", "The type " + type_id(member) +
                                      " has no guaranteed fields to spread into " + target.name + ".");
            }
            const auto overlaps = std::any_of(target.fields.begin(), target.fields.end(), [&](const Field& target_field) {
                return field(member, target_field.name).has_value();
            });
            if (!overlaps) {
                throw EvaluationError("Invalid struct spread", "The fields of " + member->descriptor->name +
                                      " do not overlap the fields of " + target.name + ".");
            }
        }
    }

    Type spread_field(const Field& target, const std::vector<Type>& spreads) const {
        Type value;
        for (auto spread = spreads.rbegin(); spread != spreads.rend(); ++spread) {
            std::vector<Type> fields;
            bool partial = false;
            for (const Type& part : members(*spread)) {
                if (auto item = field(part, target.name)) fields.push_back(std::move(*item));
                else partial = true;
            }
            auto found = unite(std::move(fields));
            if (!is_subset(found, target.type)) {
                throw EvaluationError("Invalid struct spread", "The type " + type_id(found) + " of the spread field " +
                                      target.name + " is incompatible with " + type_id(target.type) + ".");
            }
            value = unite(value, found);
            if (!partial) return value;
        }
        return unite(value, target.type);
    }

    Type evaluate_node(const Type& value, const Scope&) { return value; }
    Type evaluate_node(const BuiltinBoolean& value, const Scope&) { return builtin_boolean(value.value); }
    Type evaluate_node(const NamedExpression& expression, const Scope& scope) {
        return named(expression.name, scope);
    }

    Type evaluate_node(const StructExpression& expression, const Scope& scope) {
        const auto resolved = lookup(expression.name, scope, "Unknown struct");
        const auto* structure = std::get_if<StructDefinition>(&resolved.entry.value);
        if (!structure) {
            if (std::holds_alternative<FunctionDefinition>(resolved.entry.value) || resolved.entry.intrinsic) {
                throw EvaluationError("Cannot reference function", "The name " + expression.name +
                                      " refers to a " + std::string(resolved.entry.kind()) + ".");
            }
            throw EvaluationError("Not a struct", expression.name + " is a " + std::string(resolved.entry.kind()) +
                                  " and does not support struct fields.");
        }
        const auto target = descriptor(*structure, resolved);
        if (expression.spreads.empty() && expression.fields.empty()) return instance(target);

        for (const auto& binding : expression.fields) {
            const auto found = std::any_of(target->fields.begin(), target->fields.end(), [&](const Field& target_field) {
                return binding.name == target_field.name;
            });
            if (!found) throw EvaluationError("Unknown struct field", target->name + " has no field " + binding.name + ".");
        }

        std::vector<Type> spreads;
        spreads.reserve(expression.spreads.size());
        bool has_never_spread = false;
        for (const auto& spread : expression.spreads) {
            auto value = run(spread, scope);
            validate_spread(value, *target);
            has_never_spread |= value.kind() == Kind::Never;
            spreads.push_back(std::move(value));
        }
        if (has_never_spread) return {};

        std::vector<Type> fields;
        fields.reserve(target->fields.size());
        for (const auto& target_field : target->fields) {
            const auto explicit_field = std::find_if(expression.fields.rbegin(), expression.fields.rend(),
                [&](const TypedBinding& binding) { return binding.name == target_field.name; });
            if (explicit_field == expression.fields.rend()) {
                fields.push_back(spreads.empty() ? target_field.type : spread_field(target_field, spreads));
                continue;
            }
            auto value = run(explicit_field->type, scope);
            if (value.kind() == Kind::Never) return {};
            if (!is_subset(value, target_field.type)) {
                throw EvaluationError("Incompatible field type", "The type " + type_id(value) + " of the " +
                                      target_field.name + " field is incompatible with " + type_id(target_field.type) + ".");
            }
            fields.push_back(std::move(value));
        }
        return instance(target, std::move(fields));
    }

    Type evaluate_node(const FieldAccessExpression& expression, const Scope& scope) {
        const auto value = run(expression.of, scope);
        if (value.kind() == Kind::Never) return {};

        std::vector<Type> fields;
        for (const auto& member : members(value)) {
            if (auto accessed = field(member, expression.field)) {
                fields.push_back(std::move(*accessed));
            } else if (member.kind() == Kind::Instance) {
                throw EvaluationError("Invalid field access", "The " + member->descriptor->name +
                                      " structure has no field `" + expression.field + "`.");
            } else if (is_string(member) || is_numeric(member)) {
                throw EvaluationError("Invalid field access", "Primitive types do not have fields.");
            } else {
                throw EvaluationError("Invalid field access", "The type `" + type_id(member) +
                                      "` has no guaranteed field `" + expression.field + "`.");
            }
        }
        return unite(std::move(fields));
    }

    Type evaluate_node(const CallExpression& expression, const Scope& scope) {
        const auto resolved = lookup(expression.name, scope, "Unknown function");
        const auto* function = std::get_if<FunctionDefinition>(&resolved.entry.value);
        const auto* intrinsic = std::get_if<IntrinsicDeclaration>(&resolved.entry.value);
        if (!function && !intrinsic) {
            throw EvaluationError("Not a function", "The name " + expression.name +
                                  " refers to a " + std::string(resolved.entry.kind()) + ".");
        }
        const auto& parameters = function ? function->parameters : intrinsic->parameters;
        const auto* varargs = intrinsic && intrinsic->varargs ? &*intrinsic->varargs : nullptr;
        if (varargs ? expression.args.size() < parameters.size() : expression.args.size() != parameters.size()) {
            throw EvaluationError("Incorrect function argument count", expression.name + " expected " +
                                  (varargs ? "at least " : "") + std::to_string(parameters.size()) +
                                  " arguments but got " + std::to_string(expression.args.size()) + ".");
        }

        const auto& signature = materialize(resolved, &Scope::Cache::signature, Part::Signature, expression.name, [&] {
            Scope::Signature result;
            result.parameters.reserve(parameters.size());
            for (const auto& parameter : parameters) result.parameters.push_back(run(parameter.type, resolved.scope));
            if (varargs) result.varargs = run(varargs->type, resolved.scope);
            return result;
        });
        std::vector<Type> args;
        args.reserve(expression.args.size());
        for (const auto& arg : expression.args) args.push_back(run(arg, scope));
        for (std::size_t i = 0; i < args.size(); ++i) {
            const auto& allowed = i < signature.parameters.size() ? signature.parameters[i] : *signature.varargs;
            if (!is_subset(args[i], allowed)) {
                throw EvaluationError("Incompatible argument type", "Argument " + std::to_string(i + 1) + " of " +
                                      expression.name + " has type " + type_id(args[i]) + " and requires " + type_id(allowed) + ".");
            }
        }
        // Intrinsic implementations own their result contract as in the Navi reference.
        if (intrinsic) return resolved.entry.intrinsic(resolved.scope, args);

        ScopeBuilder body_scope("function scope", resolved.scope.shared_from_this());
        for (std::size_t i = 0; i < parameters.size(); ++i) body_scope.bind(parameters[i].name, args[i]);
        const auto& allowed = materialize(resolved, &Scope::Cache::result, Part::ReturnConstraint, expression.name, [&] {
            return constraint(function->constraint, resolved.scope);
        });

        const auto repeats = std::any_of(active_calls_.begin(), active_calls_.end(), [&](const ActiveCall& call) {
            return call.entry == &resolved.entry && std::equal(call.args.begin(), call.args.end(),
                args.begin(), args.end(), [](const Type& lhs, const Type& rhs) { return equal(lhs, rhs); });
        });
        if (repeats) {
            throw EvaluationError("Cyclic definition", "The function " + expression.name + " recurs with the same arguments.");
        }
        const ActiveFrame frame(active_calls_, ActiveCall{&resolved.entry, args});
        const auto body = std::move(body_scope).finish();
        auto value = run(function->body, *body);
        if (!is_subset(value, allowed)) {
            throw EvaluationError("Incompatible return type", "The result " + type_id(value) + " of " + expression.name +
                                  " is incompatible with the declared return type " + type_id(allowed) + ".");
        }
        return value;
    }

    Type evaluate_node(const UnionExpression& expression, const Scope& scope) {
        std::vector<Type> values;
        values.reserve(expression.items.size());
        for (const auto& item : expression.items) values.push_back(run(item, scope));
        return unite(std::move(values));
    }

    Type evaluate_node(const IntersectionExpression& expression, const Scope& scope) {
        auto result = any();
        for (const auto& item : expression.items) result = intersect(result, run(item, scope));
        return result;
    }

    Type evaluate_node(const MatchExpression& expression, const Scope& scope) {
        auto remaining = run(expression.of, scope);
        if (remaining.kind() == Kind::Never) return {};
        std::vector<Type> values;
        for (const auto& arm : expression.arms) {
            const auto pattern = run(arm.pattern, scope);
            const auto matched = intersect(pattern, remaining);
            if (matched.kind() == Kind::Never) continue;
            if (arm.binding) {
                ScopeBuilder arm_scope("match arm", scope.shared_from_this());
                arm_scope.bind(*arm.binding, matched);
                const auto bound = std::move(arm_scope).finish();
                values.push_back(run(arm.to, *bound));
            } else {
                values.push_back(run(arm.to, scope));
            }
            remaining = without(remaining, pattern);
        }
        if (remaining.kind() != Kind::Never) {
            throw EvaluationError("Non-exhaustive match", "No match arm covers `" + type_id(remaining) + "`.");
        }
        return unite(std::move(values));
    }

    Type evaluate_node(const ScopeExpression& expression, const Scope& parent) {
        ScopeBuilder scope("scope expression", parent.shared_from_this());
        for (const auto& declaration : expression.definitions) scope.add(declaration);
        const auto child = std::move(scope).finish();
        return run(expression.result, *child);
    }

    std::size_t depth_ = 0;
    std::vector<ActiveDefinition> active_definitions_;
    std::vector<ActiveCall> active_calls_;
};

Type evaluate(const Expr& expression, const Scope& scope) {
    return Evaluator{}.run(expression, scope);
}

Type evaluate(std::string_view source, const Scope& scope) {
    return evaluate(parse_expression(source), scope);
}

Type resolve_type(std::string_view name, const Scope& scope) {
    return Evaluator{}.named(name, scope);
}

} // namespace cn::app::navi
