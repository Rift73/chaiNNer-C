#pragma once

#include "core/json.hpp"

#include <string>

namespace cn::app::migration_detail {

// Applies stock array entries 0 through 4 to the caller's already staged copy.
bool migrate_pre_schema_chain(JsonValue& content, int from_migration, std::string& error);

} // namespace cn::app::migration_detail
