#include "refusal.hpp"

#include "node_function.hpp"

namespace cn::app::navi {

std::optional<std::string> connection_type_refusal(const Type& source, const Type& converted_source,
                                                   const Type& expected, std::string_view input_label,
                                                   const Type& null_type, const Scope& scope,
                                                   RefusalContext context) {
    if (const auto assignment = assign_port_type(converted_source, expected); assignment.ok) {
        if (context == RefusalContext::Existing && equal(assignment.assigned_type, null_type)) {
            return "Input " + std::string(input_label) +
                   " is connected to an output that is not available with its node's current settings.";
        }
        return std::nullopt;
    }
    if (auto friendly = friendly_type_mismatch(source, expected, input_label, scope, context)) return friendly;
    return detailed_type_mismatch(source, converted_source, expected, input_label, scope, context);
}

std::optional<std::string> sequence_refusal(std::string_view input_label, bool expects_sequence,
                                            bool source_is_sequence) {
    if (expects_sequence == source_is_sequence) return std::nullopt;
    return "Input " + std::string(input_label) +
        (expects_sequence ? " expects a sequence." : " cannot be connected to a sequence.");
}

} // namespace cn::app::navi
