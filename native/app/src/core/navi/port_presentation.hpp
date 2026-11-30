#pragma once

#include "type.hpp"

namespace cn::app {

struct ConnectionType;

namespace navi {

void project_port_presentation(ConnectionType& output, const Type& value, const Type& null_type);
std::optional<double> finite_number(const Type& value) noexcept;

} // namespace navi
} // namespace cn::app
