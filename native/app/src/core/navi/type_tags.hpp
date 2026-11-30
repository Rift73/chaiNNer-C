#pragma once

#include "type.hpp"

namespace cn::app::navi {

class Scope;

struct TypeTag {
    enum class Kind { Literal, String, Path };
    Kind kind;
    std::string value;
    std::string tooltip;
};

std::vector<TypeTag> type_tags(const Type& type, const std::optional<Type>& sequence,
                               const Scope& scope);

} // namespace cn::app::navi
