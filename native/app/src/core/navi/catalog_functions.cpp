#include "core/navi/catalog_functions.hpp"

#include "core/navi/chainner_scope.hpp"
#include "core/navi/graph_types.hpp"
#include "core/schema_catalog.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace cn::app::navi {
namespace {

JsonValue kind_expression(const InputSchema& input) {
    if (input.kind == "number" || input.kind == "slider" || input.kind == "video-seek") {
        const bool integers = input.precision == 0;
        if (!integers && !input.min_value && !input.max_value) return "number";
        const auto min = input.min_value ? JsonValue(integers ? std::ceil(*input.min_value) : *input.min_value) : JsonValue("-inf");
        const auto max = input.max_value ? JsonValue(integers ? std::floor(*input.max_value) : *input.max_value) : JsonValue("inf");
        return JsonValue::Object{{"type", integers ? "int-interval" : "interval"}, {"min", min}, {"max", max}};
    }
    if (input.kind == "text" || input.kind == "static") return "string";
    if (input.kind == "directory") return "Directory";
    if (input.kind == "file") {
        if (input.file_kind.empty()) return "File";
        JsonValue kind(JsonValue::Object{{"type", "string-literal"}, {"value", input.file_kind}});
        return JsonValue::Object{{"type", "named"}, {"name", "File"},
                                 {"fields", JsonValue::Object{{"kind", std::move(kind)}}}};
    }
    if (input.kind == "color") {
        if (input.color_channels.empty()) return "Color";
        JsonValue::Array channels;
        for (int count : input.color_channels) channels.emplace_back(count);
        return JsonValue::Object{{"type", "named"}, {"name", "Color"},
                                 {"fields", JsonValue::Object{{"channels", std::move(channels)}}}};
    }
    return "any";
}

JsonValue input_expression(const InputSchema& input) {
    if (!input.type_expr.is_null()) return input.type_expr;
    // Schemas registered directly by editor clients can omit the backend type expression.
    auto expression = kind_expression(input);
    if (input.optional) return JsonValue::Array{std::move(expression), "null"};
    return expression;
}

std::string_view kind_adapter(const InputSchema& input) {
    if (!input.type_expr.is_null()) return {};
    if (input.kind == "directory") return "match Input { string as path => Directory { path }, _ => never }";
    if (input.kind == "file") return "match Input { string as path => File { path }, _ => never }";
    if (input.kind == "color") return "match Input { string => parseColorJson(Input), _ => never }";
    return {};
}

JsonValue output_expression(const NodeSchema& schema, const OutputSchema& output) {
    if (!output.type_expr.is_null()) return output.type_expr;
    if (output.passthrough_of) return "Input" + std::to_string(*output.passthrough_of);
    const auto fused = std::ranges::find(schema.inputs, std::optional(output.id), &InputSchema::fused_output_id);
    if (fused != schema.inputs.end()) return "Input" + std::to_string(fused->id);
    if (output.kind == "large-image") return "Image";
    return "any";
}

JsonValue expression_schema(const NodeSchema& schema) {
    JsonValue::Array inputs, outputs, iter_inputs, iter_outputs;
    for (const auto& input : schema.inputs) {
        JsonValue raw(JsonValue::Object{
            {"id", input.id}, {"label", input.label}, {"kind", input.kind},
            {"type", input_expression(input)}, {"optional", input.optional}, {"followsInputs", input.follows_inputs}
        });
        if (!input.adapt_expr.is_null()) raw.set("adapt", input.adapt_expr);
        else if (const auto adapter = kind_adapter(input); !adapter.empty()) raw.set("adapt", adapter);
        if (!input.type_definitions.empty()) raw.set("typeDefinitions", input.type_definitions);
        if (input.kind == "dropdown") {
            JsonValue::Array choices;
            for (const auto& opt : input.options) {
                JsonValue choice(JsonValue::Object{{"value", opt.value}, {"option", opt.label}});
                if (!opt.type_expr.is_null()) choice.set("type", opt.type_expr);
                choices.push_back(std::move(choice));
            }
            raw.set("options", std::move(choices));
        }
        JsonValue::Array conversions;
        for (const auto& c : input.conversions)
            conversions.emplace_back(JsonValue::Object{{"type", c.type_expr}, {"convert", c.convert_expr}});
        raw.set("conversions", std::move(conversions));
        inputs.push_back(std::move(raw));
    }
    for (const auto& output : schema.outputs) {
        JsonValue raw(JsonValue::Object{{"id", output.id}, {"label", output.label},
                                       {"type", output_expression(schema, output)}});
        if (!output.never_reason.empty()) raw.set("neverReason", output.never_reason);
        outputs.push_back(std::move(raw));
    }
    const auto iterator = [](int id, std::string key, const std::vector<int>& ports, const JsonValue& type) {
        JsonValue::Array ids;
        for (const int port : ports) ids.emplace_back(port);
        return JsonValue(JsonValue::Object{{"id", id}, {std::move(key), JsonValue(std::move(ids))},
            {"sequenceType", type.is_null() ? JsonValue("Sequence") : type}});
    };
    for (const auto& g : schema.iterator_inputs) iter_inputs.push_back(iterator(g.id, "inputs", g.inputs, g.sequence_type));
    for (const auto& g : schema.iterator_outputs) iter_outputs.push_back(iterator(g.id, "outputs", g.outputs, g.sequence_type));
    return JsonValue::Object{{"schemaId", schema.schema_id}, {"name", schema.name}, {"inputs", JsonValue(std::move(inputs))},
        {"outputs", JsonValue(std::move(outputs))}, {"iteratorInputs", JsonValue(std::move(iter_inputs))},
        {"iteratorOutputs", JsonValue(std::move(iter_outputs))}};
}

} // namespace

CatalogFunctions::CatalogFunctions(const SchemaCatalog& catalog)
    : graph_cache_(std::make_shared<GraphTypeCache>()) {
    std::vector<JsonValue> raw;
    raw.reserve(catalog.node_count());
    for (const auto& id : catalog.schema_order()) raw.push_back(expression_schema(*catalog.find(id)));
    scope_ = node_function_scope(raw, chainner_scope());
    for (const auto& schema : raw) {
        const auto& id = schema.find("schemaId")->as_string();
        functions_.emplace(id, NodeFunction::from_schema(schema, scope_));
    }
}

const NodeFunction* CatalogFunctions::find(std::string_view id) const {
    const auto found = functions_.find(id);
    return found == functions_.end() ? nullptr : &found->second;
}

} // namespace cn::app::navi
