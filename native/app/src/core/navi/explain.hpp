#pragma once

#include "type.hpp"

namespace cn::app::navi {

struct ExplainOptions {
    bool strict_union = false;
    bool detailed = false;
};

std::optional<std::string> explain_type(const Type& value, ExplainOptions options = {});
std::optional<std::string> format_channel_number(const Type& channels, std::string_view subject);
std::string pretty_print_type(const Type& value, bool omit_default_fields = false);

} // namespace cn::app::navi
