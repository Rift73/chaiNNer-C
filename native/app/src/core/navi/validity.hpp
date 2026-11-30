#pragma once

#include <optional>
#include <span>
#include <string>

namespace cn::app {

struct NodeSchema;

namespace navi {

class Scope;
struct NodeFunctionInstance;

std::optional<std::string> first_input_validity_issue(
    const NodeSchema& schema, const NodeFunctionInstance& instance,
    std::span<const int> connected_inputs, const Scope& scope);

// The first type error after required inputs are checked, before sequence lineage.
std::optional<std::string> first_type_validity_issue(
    const NodeSchema& schema, const NodeFunctionInstance& instance,
    std::span<const int> connected_inputs, const Scope& scope);

} // namespace navi
} // namespace cn::app
