#include "core/connection_types.hpp"

#include "core/navi/catalog_functions.hpp"
#include "core/navi/graph_types.hpp"
#include "core/navi/port_presentation.hpp"

#include <charconv>
#include <cmath>

namespace cn::app {

std::optional<double> ConnectionTypes::numeric_input_value(size_t node, int port) {
    const auto type = evaluated_input(node, port);
    return type ? navi::finite_number(*type) : std::nullopt;
}

std::optional<double> ConnectionTypes::pytorch_upscale_scale(size_t node) {
    if (node >= nodes_.size()) return std::nullopt;
    const auto* schema = catalog_.find(nodes_[node].schema_id);
    if (!schema || !schema->key_info || schema->key_info->kind != NodeKeyInfo::Kind::Type) return std::nullopt;
    const auto* instance = evaluated().node(node);
    if (!instance) return std::nullopt;

    navi::ScopeBuilder key_info("Key info", catalog_.type_functions().scope().shared_from_this());
    for (const auto& [id, type] : instance->inputs) key_info.bind("Input" + std::to_string(id), type);
    for (const auto& [id, type] : instance->outputs) key_info.bind("Output" + std::to_string(id), type);
    const auto value = navi::evaluate(navi::parse_json_expression(schema->key_info->expression),
                                      *std::move(key_info).finish());
    if (value.kind() != navi::Kind::StringLiteral || !value->text.ends_with('x')) return std::nullopt;
    const std::string_view number(value->text.data(), value->text.size() - 1);
    double scale = 0.0;
    const auto [end, status] = std::from_chars(number.data(), number.data() + number.size(), scale);
    if (status != std::errc{} || end != number.data() + number.size()
        || !std::isfinite(scale) || scale < 1.0 || std::trunc(scale) != scale) return std::nullopt;
    return scale;
}

} // namespace cn::app
