#pragma once

#include "mismatch.hpp"

namespace cn::app::navi {

// Assignment uses the converted source and the complete expected type, including null for optional ports.
std::optional<std::string> connection_type_refusal(const Type& source, const Type& converted_source,
                                                   const Type& expected, std::string_view input_label,
                                                   const Type& null_type, const Scope& scope,
                                                   RefusalContext context = RefusalContext::Proposed);

// Lineage is checked after value assignment. Regular nodes accept either lineage.
std::optional<std::string> sequence_refusal(std::string_view input_label, bool expects_sequence,
                                            bool source_is_sequence);

} // namespace cn::app::navi
