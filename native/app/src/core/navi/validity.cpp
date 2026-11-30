#include "core/navi/validity.hpp"

#include "core/navi/mismatch.hpp"
#include "core/navi/node_function.hpp"
#include "core/schema_catalog.hpp"

namespace cn::app::navi {

std::optional<std::string> first_input_validity_issue(
    const NodeSchema& schema, const NodeFunctionInstance& instance,
    std::span<const int> connected_inputs, const Scope& scope)
{
    if (!connected_inputs.empty()) {
        const auto null = resolve_type("null", scope);
        for (const auto id : connected_inputs) {
            const auto assigned = instance.inputs.find(id);
            const auto* input = schema.find_input(id);
            if (input && assigned != instance.inputs.end() && equal(assigned->second, null)) {
                return "Input " + input->label +
                    " is connected to an output that is not available with its node's current settings.";
            }
        }
    }

    // Prefer a concise error even when an earlier error has only a detailed trace.
    for (const auto& error : instance.input_errors) {
        if (const auto* input = schema.find_input(error.input_id)) {
            if (auto message = friendly_type_mismatch(error.assigned_type, error.input_type,
                    input->label, scope, RefusalContext::Existing)) return message;
        }
    }
    if (!instance.input_errors.empty()) {
        const auto& error = instance.input_errors.front();
        if (const auto* input = schema.find_input(error.input_id)) {
            return detailed_type_mismatch(error.assigned_type, error.assigned_type, error.input_type,
                                          input->label, scope, RefusalContext::Existing);
        }
    }

    return std::nullopt;
}

std::optional<std::string> first_type_validity_issue(
    const NodeSchema& schema, const NodeFunctionInstance& instance,
    std::span<const int> connected_inputs, const Scope& scope)
{
    if (auto issue = first_input_validity_issue(schema, instance, connected_inputs, scope)) return issue;
    if (!instance.output_errors.empty()) {
        const auto& message = instance.output_errors.front().message;
        return "Some inputs are incompatible with each other. " + message.value_or(std::string{});
    }
    return std::nullopt;
}

} // namespace cn::app::navi
