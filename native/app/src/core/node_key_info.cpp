#include "authoring/input_values.hpp"
#include "core/node_card_state.hpp"

#include <cmath>
#include <utility>

namespace cn::app {
namespace {

const DropdownOption* local_option(const NodeSchema& schema, const NodeRecord& node, int id) {
    const auto* input = schema.find_input(id);
    const auto* value = input ? resolve_effective_input_value(schema, node.input_data, id) : nullptr;
    return value ? find_dropdown_option(*input, *value) : nullptr;
}

std::string_view enum_type(const NodeSchema& schema, const NodeRecord& node,
                           size_t index, ConnectionTypes& types, int id) {
    if (types.incoming_source(index, id)) return {};
    const auto* option = local_option(schema, node, id);
    return option ? std::string_view(option->type_expr.as_string()) : std::string_view{};
}

std::optional<double> assigned_number(ConnectionTypes& types, size_t node, int port) {
    const auto input = types.assigned_input(node, port);
    if (const auto* value = std::get_if<double>(&input.literal); value && std::isfinite(*value)) return *value;
    return std::nullopt;
}

std::optional<bool> assigned_boolean(ConnectionTypes& types, size_t node, int port) {
    const auto input = types.assigned_input(node, port);
    if (const auto* value = std::get_if<bool>(&input.literal)) return *value;
    return std::nullopt;
}

std::string dimensions(ConnectionTypes& types, size_t node, int x, int y) {
    const auto width = assigned_number(types, node, x);
    const auto height = assigned_number(types, node, y);
    if (!width || !height) return {};
    return format_js_number(*width) + "x" + format_js_number(*height);
}

std::string_view transfer_label(std::string_view type) noexcept {
    if (type == "LightTransfer::Gamma24") return "Gamma 2.4";
    if (type == "LightTransfer::Srgb") return "sRGB";
    if (type == "LightTransfer::Gamma22") return "Gamma 2.2";
    if (type == "LightTransfer::Bt709Camera") return "BT.709 camera";
    return {};
}

// Project the bundled formulas whose inputs the native type resolver can determine.
// Other Navi expressions can depend on runtime struct fields or unsupported operations.
std::string expression_summary(const JsonValue& expression, const NodeSchema& schema,
                               const NodeRecord& node, size_t index, ConnectionTypes& types) {
    if (const auto* kind = expression.find("type"); kind && kind->as_string() == "string-literal") {
        const auto* value = expression.find("value");
        return value && value->is_string() ? value->as_string() : std::string{};
    }
    if (!expression.is_string()) return {};
    const auto& source = expression.as_string();
    const auto option = [&](int port) { return enum_type(schema, node, index, types, port); };
    if (schema.schema_id == "chainner:utility:color" && source.find("Input0.channels") != std::string::npos) {
        const auto type = types.assigned_input(index, 0);
        if (type.color_channels == kChannel1) return "Gray";
        if (type.color_channels == kChannel3) return "RGB";
        if (type.color_channels == kChannel4) return "RGBA";
        return {};
    }
    if (schema.schema_id == "chainner:utility:range"
        && source.find("string::concat(toString(start), \"..\", toString(stop))") != std::string::npos) {
        const auto start = assigned_number(types, index, 0);
        const auto start_inclusive = assigned_boolean(types, index, 1);
        const auto stop = assigned_number(types, index, 2);
        const auto stop_inclusive = assigned_boolean(types, index, 3);
        if (!start || !stop || !start_inclusive || !stop_inclusive) return {};
        return format_js_number(*start_inclusive ? *start : *start + 1.0)
            + ".." + format_js_number(*stop_inclusive ? *stop : *stop - 1.0);
    }
    const auto with_transfer = [&](std::string size, int enabled, int transfer) {
        if (size.empty()) return size;
        const auto linear = assigned_boolean(types, index, enabled);
        if (!linear) return std::string{};
        if (!*linear) return size;
        const auto curve = transfer_label(option(transfer));
        if (curve.empty()) return std::string{};
        return size + " · " + std::string(curve);
    };
    if (schema.schema_id == "chainner:image:resize" && source.find("ImageResizeMode::Percentage") != std::string::npos
        && source.find("LightTransfer::label(Input9)") != std::string::npos) {
        std::string size;
        const auto mode = option(1);
        if (mode == "ImageResizeMode::Percentage") {
            if (const auto scale = assigned_number(types, index, 2)) size = format_js_number(*scale) + "%";
        } else if (mode == "ImageResizeMode::Absolute") {
            size = dimensions(types, index, 3, 4);
        }
        const auto filter = option(5);
        if (filter.empty()) return {};
        return filter == "ResizeFilter::Nearest" ? size : with_transfer(std::move(size), 8, 9);
    }
    if (schema.schema_id == "chainner:image:descale" && source.find("LightTransfer::label(Input14)") != std::string::npos) {
        return with_transfer(dimensions(types, index, 1, 2), 13, 14);
    }
    if (schema.schema_id == "chainner:pytorch:upscale_image"
        && source.find("model.inputChannels == model.outputChannels") != std::string::npos) {
        const auto scale = types.pytorch_upscale_scale(index);
        return scale ? format_js_number(*scale) + "x" : std::string{};
    }
    return {};
}

} // namespace

std::string resolve_node_key_info(const NodeSchema& schema, const NodeRecord& node,
                                  size_t index, ConnectionTypes& types) {
    if (!schema.key_info) return {};
    const auto& info = *schema.key_info;
    if (info.kind == NodeKeyInfo::Kind::Type) {
        return expression_summary(info.expression, schema, node, index, types);
    }

    const int id = info.input_id;
    const auto* input = schema.find_input(id);
    if (!input) return {};
    if (info.kind == NodeKeyInfo::Kind::Enum) {
        const auto* option = local_option(schema, node, id);
        return option ? option->label : std::string{};
    }
    if (const auto number = assigned_number(types, index, id)) return format_js_number(*number) + input->unit;
    const auto* fallback = resolve_effective_input_value(schema, node.input_data, id);
    return fallback && fallback->is_number() ? format_js_number(fallback->as_number()) + input->unit : std::string{};
}

} // namespace cn::app
