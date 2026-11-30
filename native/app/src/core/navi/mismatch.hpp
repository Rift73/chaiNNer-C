#pragma once

#include "type.hpp"

namespace cn::app::navi {

class Scope;

enum class RefusalContext { Proposed, Existing };

// Existing input errors are checked for friendly explanations before displaying a detailed trace.
std::optional<std::string> friendly_type_mismatch(const Type& source, const Type& expected,
                                                 std::string_view input_label, const Scope& scope,
                                                 RefusalContext context);
std::string detailed_type_mismatch(const Type& source, const Type& converted_source,
                                   const Type& expected, std::string_view input_label,
                                   const Scope& scope, RefusalContext context);

} // namespace cn::app::navi
