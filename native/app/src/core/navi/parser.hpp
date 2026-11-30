#pragma once

#include "type.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace cn::app {
class JsonValue;
}

namespace cn::app::navi {

struct Expression;
using Expr = std::shared_ptr<const Expression>;

struct TypedBinding {
    std::string name;
    Expr type;
};

struct StructDefinition {
    std::string name;
    std::vector<TypedBinding> fields;
};

struct VariableDefinition {
    std::string name;
    Expr value;
    Expr constraint;
};

struct FunctionDefinition {
    std::string name;
    std::vector<TypedBinding> parameters;
    Expr body;
    Expr constraint;
};

struct IntrinsicDeclaration {
    std::string name;
    std::vector<TypedBinding> parameters;
    std::optional<TypedBinding> varargs;
    Expr constraint;
};

// A missing constraint is equivalent to any. Enum declarations expand to a
// variable for the union and one struct definition for each variant.
using Definition = std::variant<StructDefinition, VariableDefinition, FunctionDefinition, IntrinsicDeclaration>;

struct NamedExpression { std::string name; };
struct FieldAccessExpression { Expr of; std::string field; };
struct CallExpression { std::string name; std::vector<Expr> args; };
struct UnionExpression { std::vector<Expr> items; };
struct IntersectionExpression { std::vector<Expr> items; };

// The patterns of an `if` refer to the built-in boolean types even in a scope
// where a variable shadows `true` or `false`.
struct BuiltinBoolean { bool value; };

struct StructExpression {
    std::string name;
    std::vector<Expr> spreads;
    std::vector<TypedBinding> fields;
};

struct MatchArm {
    Expr pattern;
    std::optional<std::string> binding;
    Expr to;
};

struct MatchExpression { Expr of; std::vector<MatchArm> arms; };
struct ScopeExpression { std::vector<Definition> definitions; Expr result; };

struct Expression {
    std::variant<Type, BuiltinBoolean, NamedExpression, StructExpression, FieldAccessExpression,
                 CallExpression, UnionExpression, IntersectionExpression, MatchExpression, ScopeExpression> value;
};

struct ParseError : std::runtime_error {
    ParseError(std::size_t position, std::string message);
    std::size_t offset;
};

Expr parse_expression(std::string_view source);
std::vector<Definition> parse_definitions(std::string_view source);
Expr parse_json_expression(const JsonValue& value);

} // namespace cn::app::navi
