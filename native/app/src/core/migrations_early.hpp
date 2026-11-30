#pragma once

#include "core/json.hpp"

#include <string>

namespace cn::app::migration_detail {

double number(const JsonValue* value) noexcept;
std::string scalar_string(const JsonValue* value);

// Stock React Flow migrations after schema IDs were introduced, through Surface Blur.
bool migrate_early_modern_chain(JsonValue::Array& nodes, JsonValue::Array& edges, int from_migration, std::string& error);

} // namespace cn::app::migration_detail
