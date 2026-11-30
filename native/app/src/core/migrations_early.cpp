#include "core/migrations_early.hpp"

#include "core/migrations.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iterator>
#include <initializer_list>
#include <limits>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace cn::app::migration_detail {
namespace {

using Array = JsonValue::Array;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::string_view field(const JsonValue& obj, std::string_view key) noexcept {
    const auto* value = obj.find(key);
    return value && value->is_string() ? std::string_view(value->as_string()) : std::string_view{};
}

std::string_view schema(const JsonValue& node) noexcept { return field(*node.find("data"), "schemaId"); }
std::string_view id_of(const JsonValue& node) noexcept { return field(node, "id"); }

JsonValue* input_data(JsonValue& node, std::string& error) {
    auto* inputs = node.find("data")->find("inputData");
    if (inputs && inputs->is_object()) return inputs;
    error = "node '" + std::string(schema(node)) + "' has no input map for this migration";
    return nullptr;
}

void assign(JsonValue& object, std::string_view key, const JsonValue* value) {
    if (value) object.set(std::string(key), *value);
    else object.erase(key);
}

double number_or(const JsonValue* value, double fallback) noexcept {
    return value && !value->is_null() ? number(value) : fallback;
}

std::string number_string(double value) {
    if (std::isnan(value)) return "NaN";
    if (std::isinf(value)) return value < 0.0 ? "-Infinity" : "Infinity";
    return format_js_number(value);
}

std::string fixed_tenth(double value) {
    if (!std::isfinite(value) || std::abs(value) >= 1e21) return number_string(value);
    // The exactly representable halfway values at one fractional digit end in .25 or .75.
    const double fractional = std::abs(value) - std::floor(std::abs(value));
    if (fractional == 0.25 || fractional == 0.75) {
        value = std::nextafter(value, std::copysign(std::numeric_limits<double>::infinity(), value));
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value == 0.0 ? 0.0 : value,
        std::chars_format::fixed, 1);
    return std::string(buffer, result.ptr);
}

std::string handle(std::string_view node, std::string_view port) {
    return std::string(node) + "-" + std::string(port);
}

std::string_view handle_port(std::string_view text) noexcept {
    const auto dash = text.rfind('-');
    return dash == std::string_view::npos ? text : text.substr(dash + 1);
}

void retarget(JsonValue& edge, std::string_view node, std::string_view port) {
    auto target = handle(node, port);
    edge.set("target", node);
    edge.set("targetHandle", std::move(target));
}

void resource_edge(JsonValue& edge, std::string_view node, std::string_view port) {
    auto source = handle(node, port);
    edge.set("source", node);
    edge.set("sourceHandle", std::move(source));
}

JsonValue make_edge(std::string id, std::string_view source, std::string_view from,
    std::string_view target, std::string_view to, bool edge_data = true
) {
    auto edge = JsonValue::make_object();
    edge.set("id", std::move(id));
    resource_edge(edge, source, from);
    retarget(edge, target, to);
    edge.set("type", "main");
    edge.set("animated", false);
    if (edge_data) edge.set("data", JsonValue::make_object());
    return edge;
}

bool make_node(JsonValue& output, const JsonValue& source, std::string_view id, std::string_view new_schema,
    JsonValue inputs, double dx, double dy, std::string& error
) {
    const auto* pos = source.find("position");
    const auto* x = pos ? pos->find("x") : nullptr;
    const auto* y = pos ? pos->find("y") : nullptr;
    if (!x || !x->is_number() || !std::isfinite(x->as_number()) || !y || !y->is_number() || !std::isfinite(y->as_number())) {
        error = "node '" + std::string(schema(source)) + "' has no valid position for migration";
        return false;
    }
    auto position = JsonValue::make_object();
    position.set("x", x->as_number() + dx);
    position.set("y", y->as_number() + dy);
    auto data = JsonValue::make_object();
    data.set("schemaId", new_schema);
    data.set("inputData", std::move(inputs));
    data.set("id", id);
    output = JsonValue::make_object();
    output.set("data", std::move(data));
    output.set("id", id);
    output.set("position", std::move(position));
    output.set("type", "regularNode");
    output.set("selected", false);
    return true;
}

void copy_placement(JsonValue& replacement, const JsonValue& original, bool parent_in_data, bool dimensions) {
    assign(replacement, "parentNode", original.find("parentNode"));
    assign(replacement, "zIndex", original.find("zIndex"));
    if (parent_in_data) assign(*replacement.find("data"), "parentNode", original.find("parentNode"));
    if (dimensions) {
        assign(replacement, "width", original.find("width"));
        assign(replacement, "height", original.find("height"));
    }
}

bool append_generated(Array& old, Array& created, std::string& error) {
    if (created.empty()) return true;
    std::unordered_set<std::string_view> ids;
    ids.reserve(old.size() + created.size());
    for (const auto& item : old) ids.insert(id_of(item));
    for (const auto& item : created) {
        if (!ids.insert(id_of(item)).second) {
            error = "a deterministic migration ID already belongs to another graph item";
            return false;
        }
    }
    old.insert(old.end(), std::make_move_iterator(created.begin()), std::make_move_iterator(created.end()));
    return true;
}

bool blend_graph(Array& nodes, Array& edges, std::string& error) {
    Array created, wires;
    for (auto& node : nodes) {
        const auto type = schema(node);
        if (type != "chainner:image:difference" && type != "chainner:image:overlay") continue;
        auto* input = input_data(node, error);
        if (!input) return false;
        if (type == "chainner:image:difference") {
            input->set("2", 100);
            input->set("3", 100);
            input->set("4", 10);
        } else {
            const std::string id(id_of(node));
            JsonValue* second = nullptr;
            JsonValue* output = nullptr;
            for (auto& edge : edges) {
                if (field(edge, "target") == id && handle_port(field(edge, "targetHandle")) == "3") second = &edge;
                else if (field(edge, "source") == id) output = &edge;
            }
            if (second) {
                const std::string replacement = derive_unique_id(id + scalar_string(input->find("4")));
                auto settings = JsonValue::make_object();
                settings.set("2", 100);
                assign(settings, "3", input->find("4"));
                JsonValue next;
                if (!make_node(next, node, replacement, "chainner:image:blend", std::move(settings), 300, -100, error)) return false;
                copy_placement(next, node, true, true);
                created.push_back(std::move(next));
                retarget(*second, replacement, "1");
                if (output) resource_edge(*output, replacement, "0");
                auto edge = make_edge(derive_unique_id(id + replacement), id, "0", replacement, "0");
                edge.set("zIndex", number(node.find("zIndex")) - 1.0);
                wires.push_back(std::move(edge));
            }
            assign(*input, "3", input->find("2"));
            if (const auto* held = input->find("5")) input->set("2", *held);
            else input->set("2", 100);
            input->set("4", 0);
        }
        node.find("data")->set("schemaId", "chainner:image:blend");
    }
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

bool opacity_graph(Array& nodes, Array& edges, std::string& error) {
    Array created, wires;
    for (auto& node : nodes) {
        if (schema(node) != "chainner:image:blend") continue;
        auto* input = input_data(node, error);
        if (!input) return false;
        const std::string id(id_of(node));
        for (int side = 0; side < 2; ++side) {
            const auto port = std::to_string(side);
            const auto* opacity = input->find(std::to_string(side + 2));
            if (opacity && opacity->as_number(kNaN) == 100.0) continue;
            const std::string replacement = derive_unique_id(id + (side == 0 ? "-1" : "1"));
            auto settings = JsonValue::make_object();
            assign(settings, "1", opacity);
            JsonValue next;
            if (!make_node(next, node, replacement, "chainner:image:opacity", std::move(settings),
                -260, side == 0 ? -150 : 150, error)) return false;
            copy_placement(next, node, true, true);
            created.push_back(std::move(next));
            JsonValue* found = nullptr;
            for (auto& edge : edges) {
                if (field(edge, "target") == id && handle_port(field(edge, "targetHandle")) == port) found = &edge;
            }
            if (found) retarget(*found, replacement, "0");
            auto edge = make_edge(derive_unique_id(replacement + id + port), replacement, "0", id, port);
            edge.set("zIndex", number(node.find("zIndex")) - 1.0);
            wires.push_back(std::move(edge));
        }
        assign(*input, "2", input->find("4"));
    }
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

bool brightness_graph(Array& nodes, Array& edges, std::string& error) {
    Array created, wires;
    for (auto& node : nodes) {
        if (schema(node) != "chainner:image:brightness_and_contrast") continue;
        auto* input = input_data(node, error);
        if (!input) return false;
        const auto* brightness = input->find("1");
        if (!brightness || brightness->is_null() || brightness->as_number(kNaN) == 0.0) continue;
        auto settings = JsonValue::make_object();
        settings.set("1", 0);
        settings.set("2", 0);
        settings.set("3", *brightness);
        input->set("1", 0);
        const std::string id(id_of(node));
        const std::string adjustment = derive_unique_id(id);
        JsonValue next;
        if (!make_node(next, node, adjustment, "chainner:image:hue_and_saturation",
            std::move(settings), -280, -20, error)) return false;
        next.set("width", 242);
        next.set("height", 356);
        next.set("zIndex", 50);
        created.push_back(std::move(next));
        const auto target = handle(id, "0");
        for (auto& edge : edges) {
            if (field(edge, "targetHandle") == target) retarget(edge, adjustment, "0");
        }
        auto edge = make_edge(derive_unique_id(adjustment), adjustment, "0", id, "0");
        edge.set("zIndex", 49);
        wires.push_back(std::move(edge));
    }
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

bool onnx_conversion(Array& nodes, Array& edges, std::string& error) {
    Array added_nodes, added_edges;
    std::unordered_set<std::string> remove_nodes;
    std::unordered_set<size_t> remove_edges;
    for (auto& node : nodes) {
        if (schema(node) != "chainner:pytorch:convert_to_onnx") continue;
        auto* inputs = input_data(node, error);
        if (!inputs) return false;
        const std::string id(id_of(node));
        JsonValue* name_edge = nullptr;
        std::unordered_set<std::string_view> downstream;
        for (auto& edge : edges) {
            if (field(edge, "targetHandle") == handle(id, "2") && !name_edge) name_edge = &edge;
            if (field(edge, "source") == id) downstream.insert(field(edge, "target"));
        }
        for (const auto& load : nodes) {
            const std::string load_id(id_of(load));
            if (schema(load) != "chainner:onnx:load_model" || !downstream.contains(load_id)) continue;
            if (!remove_nodes.insert(load_id).second) {
                error = "an old ONNX loader is shared by more than one converter";
                return false;
            }
            for (size_t index = 0; index < edges.size(); ++index) {
                auto& edge = edges[index];
                if (field(edge, "target") == load_id) {
                    remove_edges.insert(index);
                } else if (field(edge, "source") == load_id) {
                    if (field(edge, "sourceHandle") == handle(load_id, "0")) {
                        resource_edge(edge, id, "0");
                    } else if (field(edge, "sourceHandle") == handle(load_id, "1")) {
                        const std::string target(field(edge, "target"));
                        const std::string slot(handle_port(field(edge, "targetHandle")));
                        const auto receiver = std::ranges::find_if(nodes, [&](const auto& candidate) {
                            return id_of(candidate) == target;
                        });
                        if (receiver != nodes.end()) {
                            if (slot.empty()) {
                                error = "an old ONNX model-name connection has no input handle";
                                return false;
                            }
                            auto* receiver_inputs = input_data(*receiver, error);
                            if (!receiver_inputs) return false;
                            assign(*receiver_inputs, slot, inputs->find("2"));
                            if (name_edge) {
                                auto replacement = *name_edge;
                                retarget(replacement, target, slot);
                                replacement.set("id", derive_unique_id(handle(target, slot)));
                                added_edges.push_back(std::move(replacement));
                            }
                        }
                        remove_edges.insert(index);
                    } else {
                        error = "an old ONNX loader has an unsupported output connection";
                        return false;
                    }
                }
            }
        }
        const std::string saver = derive_unique_id(id + scalar_string(inputs->find("1")) + scalar_string(inputs->find("2")));
        auto settings = JsonValue::make_object();
        assign(settings, "1", inputs->find("1"));
        assign(settings, "2", inputs->find("2"));
        JsonValue next;
        if (!make_node(next, node, saver, "chainner:onnx:save_model", std::move(settings), 300, 200, error)) return false;
        copy_placement(next, node, true, true);
        added_nodes.push_back(std::move(next));
        auto edge = make_edge(derive_unique_id(id + saver), id, "0", saver, "0");
        edge.set("zIndex", number(node.find("zIndex")) - 1.0);
        added_edges.push_back(std::move(edge));
        if (name_edge) retarget(*name_edge, saver, "2");
    }

    std::erase_if(nodes, [&](const auto& node) { return remove_nodes.contains(std::string(id_of(node))); });
    Array retained;
    retained.reserve(edges.size() - remove_edges.size());
    for (size_t i = 0; i < edges.size(); ++i) if (!remove_edges.contains(i)) retained.push_back(std::move(edges[i]));
    edges = std::move(retained);
    return append_generated(nodes, added_nodes, error) && append_generated(edges, added_edges, error);
}

constexpr std::string_view kNumericDropdowns[] = {
    "chainner:image:resize_factor/2", "chainner:image:resize_resolution/3", "chainner:image:threshold/3",
    "chainner:image:threshold_adaptive/2", "chainner:image:threshold_adaptive/3",
    "chainner:image:color_transfer/3", "chainner:image:color_transfer/4", "chainner:image:blend/2",
    "chainner:image:change_colorspace/1", "chainner:image:create_border/1",
    "chainner:image:rotate/2", "chainner:image:rotate/3", "chainner:image:rotate/4",
    "chainner:image:flip/1", "chainner:image:fill_alpha/1",
};

struct NumericInputs {
    std::string_view schema_id;
    std::initializer_list<const char*> ports;
};

constexpr NumericInputs kNumericInputs[] = {
    {"chainner:image:save", {"5"}},
    {"chainner:image:spritesheet_iterator", {"1", "2"}},
    {"chainner:image:simple_video_frame_iterator_save", {"5"}},
    {"chainner:image:crop_border", {"1"}},
    {"chainner:image:crop_content", {"1"}},
    {"chainner:image:crop_edges", {"1", "2", "3", "4"}},
    {"chainner:image:crop_offsets", {"1", "2", "3", "4"}},
    {"chainner:image:resize_factor", {"1"}},
    {"chainner:image:resize_resolution", {"1", "2"}},
    {"chainner:image:resize_to_side", {"1"}},
    {"chainner:image:tile_fill", {"1", "2"}},
    {"chainner:image:brightness_and_contrast", {"1", "2"}},
    {"chainner:image:gamma", {"1"}},
    {"chainner:image:hue_and_saturation", {"1", "2", "3"}},
    {"chainner:image:opacity", {"1"}},
    {"chainner:image:threshold", {"1", "2"}},
    {"chainner:image:threshold_adaptive", {"1", "4", "5"}},
    {"chainner:image:add_noise", {"3"}},
    {"chainner:image:average_color_fix", {"2"}},
    {"chainner:image:bilateral_blur", {"1", "2", "3"}},
    {"chainner:image:blur", {"1", "2"}},
    {"chainner:image:gaussian_blur", {"1", "2"}},
    {"chainner:image:median_blur", {"1"}},
    {"chainner:image:sharpen_hbf", {"2"}},
    {"chainner:image:add_normals", {"1", "3"}},
    {"chainner:image:normal_generator", {"2", "3", "4"}},
    {"chainner:image:sharpen", {"1", "2", "3"}},
    {"chainner:image:canny_edge_detection", {"1", "2"}},
    {"chainner:image:caption", {"2"}},
    {"chainner:image:create_border", {"2"}},
    {"chainner:image:create_color_gray", {"0", "1", "2"}},
    {"chainner:image:create_color_rgb", {"0", "1", "2", "3", "4"}},
    {"chainner:image:create_color_rgba", {"0", "1", "2", "3", "4", "5"}},
    {"chainner:image:create_edges", {"2", "3", "4", "5"}},
    {"chainner:image:rotate", {"1"}},
    {"chainner:image:shift", {"1", "2"}},
    {"chainner:utility:math", {"0", "2"}},
    {"chainner:utility:text_padding", {"1"}},
    {"chainner:pytorch:interpolate_models", {"2"}},
    {"chainner:pytorch:upscale_face", {"3"}},
    {"chainner:ncnn:interpolate_models", {"2"}},
    {"chainner:onnx:interpolate_models", {"2"}},
};

int option_number(const JsonValue* value) {
    const auto key = scalar_string(value);
    int converted = 0;
    const auto result = std::from_chars(key.data(), key.data() + key.size(), converted);
    return result.ec == std::errc{} && result.ptr == key.data() + key.size() && std::to_string(converted) == key
        ? converted : -1;
}

bool scalar_migration(JsonValue& node, int step, std::string& error) {
    const std::string_view type = schema(node);
    const auto edit = [&](bool applies, auto&& update) {
        if (!applies) return true;
        auto* input = input_data(node, error);
        if (!input) return false;
        update(*input);
        return true;
    };
    const bool adaptive = type == "chainner:image:threshold_adaptive";
    const bool colorspace = type == "chainner:image:change_colorspace";
    const bool onnx_or_ncnn = type == "chainner:ncnn:upscale_image" || type == "chainner:onnx:upscale_image";
    switch (step) {
        case 5: // toV080
            return edit(type == "chainner:image:resize_factor", [&](auto& input) {
                input.set("1", number(input.find("1")) * 100.0);
            }) && edit(type == "chainner:image:average_color_fix", [&](auto& input) {
                input.set("2", number(input.find("2")) * 100.0);
            }) && edit(type == "chainner:pytorch:interpolate_models" || type == "chainner:ncnn:interpolate_models",
                [&](auto& input) { input.set("2", 100.0 - number(input.find("2"))); });
        case 6: // updateAdjustmentScale
            return edit(type == "chainner:image:hue_and_saturation" || type == "chainner:image:brightness_and_contrast",
                [&](auto& input) {
                    if (type == "chainner:image:brightness_and_contrast") {
                        input.set("1", fixed_tenth(number(input.find("1")) / 255.0 * 100.0));
                    }
                    input.set("2", fixed_tenth(number(input.find("2")) / 255.0 * 100.0));
                });
        case 7: // fixBlurNode
            return edit(type == "chainner:image:blur", [&](auto& input) {
                for (const auto* port : {"1", "2"}) {
                    const double sigma = 1.16531 * number(input.find(port)) - 0.153601;
                    input.set(port, std::floor(sigma * 10.0 + 0.5) / 10.0);
                }
                node.find("data")->set("schemaId", "chainner:image:gaussian_blur");
            });
        case 9: // updateRotateNode: the old middle option was the string "1".
            return edit(type == "chainner:image:rotate", [&](auto& input) {
                const auto* angle = input.find("1");
                input.set("1", angle && angle->as_number(kNaN) == 0.0 ? 90
                    : angle && angle->is_string() && angle->as_string() == "1" ? 180 : 270);
            });
        case 11: // fixDropDownNumberValues
            return edit(true, [&](auto& input) {
                for (auto& [port, value] : input.as_object()) {
                    if (value.is_string() && std::ranges::find(kNumericDropdowns, std::string(type) + "/" + port)
                        != std::end(kNumericDropdowns)) value = JsonValue(number(&value));
                }
            });
        case 13: // removeEmptyStrings
            return edit(true, [&](auto& input) {
                std::erase_if(input.as_object(), [](const auto& entry) {
                    return entry.second.is_string() && entry.second.as_string().empty();
                });
            });
        case 14: // blockSizeToRadius
            return edit(adaptive, [&](auto& input) {
                input.set("4", std::floor((number_or(input.find("4"), 3.0) - 1.0) / 2.0));
            });
        case 15: // removeTargetTileSize
            return edit(onnx_or_ncnn, [&](auto& input) { input.erase("2"); });
        case 16: // addTargetTileSizeAgain
            return edit(onnx_or_ncnn || type == "chainner:pytorch:upscale_image", [&](auto& input) { input.set("2", 0); });
        case 18: // convertColorSpaceFromTo
            return edit(colorspace, [&](auto& input) {
                constexpr int remaps[][3] = {{6, 1, 0}, {8, 0, 1}, {0, 1, 2}, {1, 2, 1}, {10, 2, 0},
                    {9, 0, 2}, {82, 1, 3}, {84, 3, 1}, {40, 1, 4}, {54, 4, 1}};
                const auto old = option_number(input.find("1"));
                int from = 1, to = 1;
                for (const auto& mapping : remaps) if (old == mapping[0]) {
                    from = mapping[1];
                    to = mapping[2];
                    break;
                }
                input.set("1", from);
                input.set("2", to);
            });
        case 19: // convertColorRGBLikeDetector
            return edit(colorspace, [&](auto& input) {
                const auto from = option_number(input.find("1"));
                if (from >= 0 && from <= 2) input.set("1", 1000);
            });
        case 20: // convertNormalGenerator
            return edit(type == "chainner:image:normal_generator", [&](auto& input) {
                const auto original = input;
                input.set("1", 0);
                assign(input, "2", original.find("1"));
                input.set("3", 0);
                input.set("4", 1);
                assign(input, "5", original.find("3"));
                assign(input, "6", original.find("4"));
                input.set("7", "none");
            });
        case 21: // convertColorSpaceFromDetectors
            return edit(colorspace, [&](auto& input) {
                const auto from = option_number(input.find("1"));
                if (from >= 3 && from <= 5) input.set("1", 998 + from);
            });
        case 22: { // fixNumbers
            const auto found = std::ranges::find(kNumericInputs, type, &NumericInputs::schema_id);
            return edit(found != std::end(kNumericInputs), [&](auto& input) {
                for (const auto* port : found->ports) {
                    const double value = number_or(input.find(port), kNaN);
                    if (std::isnan(value)) input.erase(port);
                    else input.set(port, value);
                }
            });
        }
        case 24: // gammaCheckbox
            return edit(type == "chainner:image:gamma", [&](auto& input) {
                input.set("2", field(input, "2") == "invert" ? 1 : 0);
            });
        case 25: // changeColorSpaceAlpha
            return edit(colorspace, [&](auto& input) {
                constexpr int remaps[][2] = {{2, 1}, {7, 3}, {8, 4}, {9, 5}, {11, 10}, {13, 12}};
                const auto target = option_number(input.find("2"));
                for (const auto& mapping : remaps) if (target == mapping[0]) {
                    input.set("2", mapping[1]);
                    input.set("3", 1);
                    return;
                }
                input.set("3", 0);
            });
        case 30: // surfaceBlurRadius
            return edit(type == "chainner:image:bilateral_blur", [&](auto& input) {
                const auto* diameter = input.find("1");
                if (diameter && diameter->is_number()) {
                    const auto rounded = std::floor(diameter->as_number() + 0.5);
                    input.set("1", rounded <= 0.0 ? 0.0 : rounded <= 3.0 ? 1.0
                        : std::min(std::ceil((rounded - 1.0) / 2.0), 100.0));
                }
            });
        default:
            return true;
    }
}

JsonValue* first_target(Array& edges, std::string_view node, std::string_view port) {
    const auto expected = handle(node, port);
    const auto found = std::ranges::find_if(edges, [&](const auto& edge) {
        return field(edge, "targetHandle") == expected;
    });
    return found != edges.end() ? &*found : nullptr;
}

bool seed_nodes(Array& nodes, Array& edges, bool random_number, std::string& error) {
    constexpr std::pair<std::string_view, std::string_view> seed_inputs[] = {
        {"chainner:external_stable_diffusion:img2img", "4"},
        {"chainner:external_stable_diffusion:img2img_inpainting", "5"},
        {"chainner:external_stable_diffusion:img2img_outpainting", "4"},
        {"chainner:external_stable_diffusion:txt2img", "2"},
        {"chainner:image:create_noise", "2"},
        {"chainner:image:add_noise", "4"},
    };
    Array created, wires;
    for (auto& node : nodes) {
        std::string_view port;
        if (random_number) {
            if (schema(node) != "chainner:utility:random_number") continue;
            port = "3";
        } else {
            const auto changed = std::ranges::find_if(seed_inputs, [&](const auto& entry) { return entry.first == schema(node); });
            if (changed == std::end(seed_inputs)) continue;
            port = changed->second;
        }
        const std::string id(id_of(node));
        auto* connection = first_target(edges, id, port);
        if (!connection) continue;

        auto inputs = JsonValue::make_object();
        if (random_number) {
            if (first_target(edges, id, "2")) {
                // Stock 26 overwrites the new target of the source edge in this case and
                // leaves both the old and newly created edges on Random Number's seed.
                error = "an old Random Number has both a wired seed and a wired source; the stock migration drops a connection";
                return false;
            }
            const auto* held = input_data(node, error);
            if (!held) return false;
            assign(inputs, "0", held->find("2"));
        } else {
            inputs.set("0", 0);
        }
        const std::string seed = derive_unique_id(random_number ? id : id + "seedInput");
        JsonValue next;
        if (!make_node(next, node, seed, "chainner:utility:derive_seed", std::move(inputs), -280, -20, error)) return false;
        copy_placement(next, node, false, false);
        next.set("height", 356);
        next.set("width", 242);
        created.push_back(std::move(next));
        retarget(*connection, seed, "1");
        auto wire = make_edge(derive_unique_id(id + seed), seed, "0", id, random_number ? "2" : port);
        assign(wire, "zIndex", connection->find("zIndex"));
        wires.push_back(std::move(wire));
    }
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

bool create_color_nodes(Array& nodes, Array& edges, std::string& error) {
    constexpr std::string_view kColor = "chainner:image:create_color";
    constexpr std::string_view kFrom = "chainner:utility:color_from_channels";
    Array created, wires;
    std::unordered_set<std::string> retired;
    for (auto& node : nodes) {
        const auto type = schema(node);
        const bool gray = type == "chainner:image:create_color_gray";
        const bool rgba = type == "chainner:image:create_color_rgba";
        if (!gray && !rgba && type != "chainner:image:create_color_rgb") continue;
        const auto* old = input_data(node, error);
        if (!old) return false;
        const std::string id(id_of(node));
        const int end = gray ? 3 : rgba ? 6 : 5;
        Array values;
        auto channel_inputs = JsonValue::make_object();
        channel_inputs.set("0", gray ? 0 : rgba ? 2 : 1);
        for (int i = 2; i < end; ++i) {
            const auto slot = std::to_string(i);
            const double component = number_or(old->find(slot), 126.0) / 255.0;
            if (!std::isfinite(component)) {
                error = "an old Create Color channel cannot be converted to a finite value";
                return false;
            }
            values.emplace_back(component);
            channel_inputs.set(gray ? "1" : slot, i == 5
                ? ecmascript_string_to_number(fixed_tenth(component * 100.0)) : std::floor(component * 255.0 + 0.5));
        }
        const double width = number_or(old->find("0"), 1.0);
        const double height = number_or(old->find("1"), 1.0);
        if (!std::isfinite(width) || !std::isfinite(height)) {
            error = "an old Create Color has invalid dimensions";
            return false;
        }
        auto color = JsonValue::make_object();
        color.set("kind", gray ? "grayscale" : rgba ? "rgba" : "rgb");
        color.set("values", JsonValue(std::move(values)));
        auto settings = *old;
        for (int i = 0; i < end; ++i) settings.erase(std::to_string(i));
        settings.set("0", color.stringify_js());
        settings.set("1", width);
        settings.set("2", height);

        const std::string replacement = derive_unique_id(std::string(kColor) + "/" + id);
        auto next = node;
        next.set("id", replacement);
        next.set("type", "regularNode");
        next.set("selected", false);
        next.erase("width");
        next.erase("height");
        auto* next_data = next.find("data");
        next_data->set("id", replacement);
        next_data->set("schemaId", kColor);
        next_data->set("inputData", std::move(settings));
        created.push_back(std::move(next));
        retired.insert(id);
        const auto old_output = handle(id, "0");
        for (auto& edge : edges) {
            if (field(edge, "sourceHandle") == old_output) resource_edge(edge, replacement, "0");
        }
        if (auto* edge = first_target(edges, id, "0")) retarget(*edge, replacement, "1");
        if (auto* edge = first_target(edges, id, "1")) retarget(*edge, replacement, "2");

        bool wired_channels = false;
        for (int i = 2; i <= 5; ++i) wired_channels |= first_target(edges, id, std::to_string(i)) != nullptr;
        if (wired_channels) {
            const std::string channels = derive_unique_id(std::string(kFrom) + "/" + id);
            JsonValue from;
            if (!make_node(from, node, channels, kFrom, std::move(channel_inputs), -260, 0, error)) return false;
            copy_placement(from, node, false, false);
            created.push_back(std::move(from));
            wires.push_back(make_edge(derive_unique_id(handle(channels, "0") + handle(replacement, "0")),
                channels, "0", replacement, "0", false));
            for (int i = 2; i < std::min(end, 5); ++i) {
                const auto slot = std::to_string(i);
                if (auto* edge = first_target(edges, id, slot)) retarget(*edge, channels, gray ? "1" : slot);
            }
            if (auto* alpha = rgba ? first_target(edges, id, "5") : nullptr) {
                const std::string math = derive_unique_id("math/" + id);
                auto args = JsonValue::make_object();
                args.set("0", 0);
                args.set("1", "div");
                args.set("2", 2.55);
                JsonValue scale;
                if (!make_node(scale, node, math, "chainner:utility:math", std::move(args), -540, 0, error)) return false;
                copy_placement(scale, node, false, false);
                created.push_back(std::move(scale));
                retarget(*alpha, math, "0");
                wires.push_back(make_edge(derive_unique_id(handle(math, "0") + handle(channels, "5")),
                    math, "0", channels, "5", false));
            }
        }
        if (std::ranges::any_of(edges, [&](const auto& edge) {
            return field(edge, "target") == id || field(edge, "source") == id;
        })) {
            error = "an old Create Color has a connection that cannot be migrated safely";
            return false;
        }
    }
    std::erase_if(nodes, [&](const auto& node) { return retired.contains(std::string(id_of(node))); });
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

bool empty_string_inputs(Array& nodes, Array& edges, std::string& error) {
    constexpr std::string_view allowed[] = {
        "chainner:utility:regex_replace/2", "chainner:utility:text_append/0",
        "chainner:utility:text_replace/2", "chainner:utility:text/0",
    };
    constexpr std::string_view directories[] = {
        "chainner:image:save/1", "chainner:image:file_iterator/0", "chainner:image:paired_image_file_iterator/0",
        "chainner:image:paired_image_file_iterator/1", "chainner:image:simple_video_frame_iterator_save/1",
        "chainner:utility:directory/0", "chainner:pytorch:save_model/1", "chainner:pytorch:model_file_iterator/0",
        "chainner:ncnn:save_model/1", "chainner:ncnn:model_file_iterator/0",
        "chainner:onnx:save_model/1", "chainner:onnx:model_file_iterator/0",
    };
    std::unordered_set<std::string_view> wired;
    for (const auto& edge : edges) wired.insert(field(edge, "targetHandle"));
    std::string empty_node_id;
    Array created, wires;
    for (auto& node : nodes) {
        auto* input = input_data(node, error);
        if (!input) return false;
        const auto id = id_of(node);
        std::vector<std::string> remove;
        for (const auto& [port, value] : input->as_object()) {
            if (!value.is_string() || !value.as_string().empty()) continue;
            const auto key = std::string(schema(node)) + "/" + port;
            if (std::ranges::find(allowed, key) != std::end(allowed)) continue;
            remove.push_back(port);
            if (std::ranges::find(directories, key) != std::end(directories) || wired.contains(handle(id, port))) continue;
            if (empty_node_id.empty()) {
                empty_node_id = derive_unique_id("emptyString");
                auto args = JsonValue::make_object();
                args.set("0", "");
                JsonValue text;
                if (!make_node(text, node, empty_node_id, "chainner:utility:text", std::move(args), -280, -20, error)) return false;
                created.push_back(std::move(text));
            }
            wires.push_back(make_edge(derive_unique_id(handle(id, port) + "-" + empty_node_id),
                empty_node_id, "0", id, port));
        }
        for (const auto& port : remove) input->erase(port);
    }
    return append_generated(nodes, created, error) && append_generated(edges, wires, error);
}

} // namespace

bool migrate_early_modern_chain(Array& nodes, Array& edges, int from_migration, std::string& error) {
    constexpr int first_schema_migration = 5;
    constexpr int next_migration = 31;
    for (int step = std::max(from_migration, first_schema_migration); step < next_migration; ++step) {
        bool ok = true;
        switch (step) {
            case 8: ok = blend_graph(nodes, edges, error); break;
            case 10: ok = opacity_graph(nodes, edges, error); break;
            case 12: ok = onnx_conversion(nodes, edges, error); break;
            case 17: ok = brightness_graph(nodes, edges, error); break;
            case 23: for (auto& edge : edges) edge.set("data", JsonValue::make_object()); break;
            case 26: ok = seed_nodes(nodes, edges, true, error); break;
            case 27: ok = seed_nodes(nodes, edges, false, error); break;
            case 28: ok = create_color_nodes(nodes, edges, error); break;
            case 29: ok = empty_string_inputs(nodes, edges, error); break;
            default:
                for (auto& node : nodes) if (!(ok = scalar_migration(node, step, error))) break;
                break;
        }
        if (!ok) {
            error = "migration " + std::to_string(step) + ": " + error;
            return false;
        }
    }
    return true;
}

} // namespace cn::app::migration_detail
