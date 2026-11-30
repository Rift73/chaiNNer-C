#include "core/migrations_legacy.hpp"

#include "core/migrations.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iterator>
#include <unordered_map>

namespace cn::app {
namespace {

constexpr int kFirstSchemaMigration = 5;

struct VersionNumber {
    std::array<uint64_t, 3> parts{};
    bool prerelease = false;
};

bool valid_version_ids(std::string_view text, bool prerelease) noexcept {
    while (!text.empty()) {
        const size_t dot = text.find('.');
        const auto id = text.substr(0, dot);
        bool number = true;
        for (const char ch : id) {
            const bool digit = ch >= '0' && ch <= '9';
            if (!(digit || (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || ch == '-')) return false;
            number &= digit;
        }
        if (id.empty() || (prerelease && number && id.size() > 1 && id.front() == '0')) return false;
        if (dot == std::string_view::npos) return true;
        text.remove_prefix(dot + 1);
    }
    return false;
}

std::optional<VersionNumber> legacy_version(std::string_view text) noexcept {
    if (text.size() > 256) return std::nullopt;
    text = trim_ecmascript_whitespace(text);
    if (text.starts_with('v')) text.remove_prefix(1);
    if (const auto plus = text.find('+'); plus != std::string_view::npos) {
        if (!valid_version_ids(text.substr(plus + 1), false)) return std::nullopt;
        text = text.substr(0, plus);
    }
    VersionNumber version;
    if (const auto dash = text.find('-'); dash != std::string_view::npos) {
        if (!valid_version_ids(text.substr(dash + 1), true)) return std::nullopt;
        version.prerelease = true;
        text = text.substr(0, dash);
    }
    for (size_t i = 0; i < version.parts.size(); ++i) {
        const size_t dot = text.find('.');
        if ((dot == std::string_view::npos) != (i + 1 == version.parts.size())) return std::nullopt;
        const auto component = text.substr(0, dot);
        if (component.empty() || (component.size() > 1 && component.front() == '0')) return std::nullopt;
        const auto end = component.data() + component.size();
        const auto parsed = std::from_chars(component.data(), end, version.parts[i]);
        if (parsed.ec != std::errc{} || parsed.ptr != end || version.parts[i] > 9'007'199'254'740'991ULL) {
            return std::nullopt;
        }
        if (dot != std::string_view::npos) text.remove_prefix(dot + 1);
    }
    return version;
}

std::string_view field(const JsonValue& value, std::string_view key) noexcept {
    const auto* entry = value.find(key);
    return entry && entry->is_string() ? std::string_view(entry->as_string()) : std::string_view{};
}

bool legacy_node(const JsonValue& element) noexcept {
    return element.contains("id") && !element.contains("source") && !element.contains("target");
}

bool legacy_edge(const JsonValue& element) noexcept {
    return element.contains("id") && element.contains("source") && element.contains("target");
}

void assign_slot(JsonValue& inputs, std::string_view from, const char* to) {
    if (const auto* value = inputs.find(from)) inputs.set(to, *value);
    else inputs.erase(to);
}

struct LegacyType {
    std::string_view old_type;
    std::string_view category;
    std::string_view type;
};

constexpr LegacyType kV03Types[] = {
    {"Adjust::Blur", "Image (Effect)", "Blur"},
    {"Adjust::Brightness", "Image (Effect)", "Brightness & Contrast"},
    {"Adjust::Contrast", "Image (Effect)", "Brightness & Contrast"},
    {"Adjust::Shift", "Image (Effect)", "Shift"},
    {"Border::Make", "Image (Utility)", "Create Border"},
    {"Color::Convert", "Image (Utility)", "Change Colorspace"},
    {"Concat::Horizontal", "Image (Utility)", "Stack Images"},
    {"Concat::Vertical", "Image (Utility)", "Stack Images"},
    {"Image::Read", "Image", "Load Image"},
    {"Image::Show", "Image", "Preview Image"},
    {"Image::Write", "Image", "Save Image"},
    {"Resize::Factor", "Image (Utility)", "Resize (Factor)"},
    {"Resize::Resolution", "Image (Utility)", "Resize (Resolution)"},
    {"Threshold::Adaptive", "Image (Effect)", "Threshold (Adaptive)"},
    {"Threshold::Standard", "Image (Effect)", "Threshold"},
    {"Crop::Border", "Image (Utility)", "Crop (Border)"},
    {"Crop::Offsets", "Image (Utility)", "Crop (Offsets)"},
    {"Img::Channel::Merge", "Image (Utility)", "Merge Channels"},
    {"Img::Channel::Split", "Image (Utility)", "Split Channels"},
    {"Image::Upscale", "PyTorch", "Upscale Image"},
    {"Model::AutoLoad", "PyTorch", "Load Model"},
    {"Model::Interpolate", "PyTorch", "Interpolate Models"},
    {"Model::Read", "PyTorch", "Load Model"},
    {"Model::Save", "PyTorch", "Save Model"},
};

constexpr std::pair<std::string_view, std::string_view> kV07Schemas[] = {
    {"Image:Load Image", "chainner:image:load"},
    {"Image:Read Image", "chainner:image:load"},
    {"Image:Save Image", "chainner:image:save"},
    {"Image:Preview Image", "chainner:image:preview"},
    {"Image:Image File Iterator", "chainner:image:file_iterator"},
    {"Image:Load Image (Iterator)", "chainner:image:file_iterator_load"},
    {"Image (Utility):Add Caption", "chainner:image:caption"},
    {"Image (Utility):Average Color Fix", "chainner:image:average_color_fix"},
    {"Image (Utility):Change Colorspace", "chainner:image:change_colorspace"},
    {"Image (Utility):Color Transfer", "chainner:image:color_transfer"},
    {"Image (Utility):Create Border", "chainner:image:create_border"},
    {"Image (Utility):Fill Alpha", "chainner:image:fill_alpha"},
    {"Image (Utility):Overlay Images", "chainner:image:overlay"},
    {"Image (Utility):Stack Images", "chainner:image:stack"},
    {"Image (Utility):Add Normals", "chainner:image:add_normals"},
    {"Image (Utility):Normalize", "chainner:image:normalize_normal_map"},
    {"Image (Utility):Crop (Border)", "chainner:image:crop_border"},
    {"Image (Utility):Crop (Edges)", "chainner:image:crop_edges"},
    {"Image (Utility):Crop (Offsets)", "chainner:image:crop_offsets"},
    {"Image (Utility):Resize (Factor)", "chainner:image:resize_factor"},
    {"Image (Utility):Resize (Resolution)", "chainner:image:resize_resolution"},
    {"Image (Utility):Merge Channels", "chainner:image:merge_channels"},
    {"Image (Utility):Merge Transparency", "chainner:image:merge_transparency"},
    {"Image (Utility):Split Channels", "chainner:image:split_channels"},
    {"Image (Utility):Split Transparency", "chainner:image:split_transparency"},
    {"Image (Effect):Blur", "chainner:image:blur"},
    {"Image (Effect):Brightness & Contrast", "chainner:image:brightness_and_contrast"},
    {"Image (Effect):Gaussian Blur", "chainner:image:gaussian_blur"},
    {"Image (Effect):Hue & Saturation", "chainner:image:hue_and_saturation"},
    {"Image (Effect):Sharpen", "chainner:image:sharpen"},
    {"Image (Effect):Shift", "chainner:image:shift"},
    {"Image (Effect):Threshold", "chainner:image:threshold"},
    {"Image (Effect):Threshold (Adaptive)", "chainner:image:threshold_adaptive"},
    {"PyTorch:Load Model", "chainner:pytorch:load_model"},
    {"PyTorch:Save Model", "chainner:pytorch:save_model"},
    {"PyTorch:Upscale Image", "chainner:pytorch:upscale_image"},
    {"PyTorch:Convert To ONNX", "chainner:pytorch:convert_to_onnx"},
    {"PyTorch:Interpolate Models", "chainner:pytorch:interpolate_models"},
    {"NCNN:Load Model", "chainner:ncnn:load_model"},
    {"NCNN:Save Model", "chainner:ncnn:save_model"},
    {"NCNN:Upscale Image", "chainner:ncnn:upscale_image"},
    {"NCNN:Interpolate Models", "chainner:ncnn:interpolate_models"},
    {"Utility:Note", "chainner:utility:note"},
    {"Utility:Text Append", "chainner:utility:text_append"},
};

bool to_v03(JsonValue::Array& elements, std::string& error) {
    std::unordered_map<std::string, std::string> model_inputs;
    std::unordered_map<std::string_view, std::string_view> types;
    for (const auto& item : elements) {
        if (legacy_node(item)) {
            const auto* data = item.find("data");
            if (!data || !data->is_object()) { error = "a legacy node has no data"; return false; }
            const auto id = field(item, "id");
            if (id.empty() || !types.emplace(id, field(*data, "type")).second) {
                error = "a legacy node ID is missing or repeated";
                return false;
            }
        }
    }
    for (const auto& edge : elements) {
        if (!legacy_edge(edge)) continue;
        const auto target = types.find(field(edge, "target"));
        if (target == types.end() || target->second != "Model::AutoLoad") continue;
        const auto source = types.find(field(edge, "source"));
        if (source == types.end() || (source->second != "Model::Read" && source->second != "Model::Interpolate")
            || !model_inputs.emplace(target->first, source->first).second) {
            error = "a legacy Model AutoLoad has an unsupported model source";
            return false;
        }
    }
    // Resolve all wrappers before mutating the underlying elements or their IDs.
    for (const auto& [id, type] : types) {
        if (type == "Model::AutoLoad" && !model_inputs.contains(std::string(id))) {
            error = "a legacy Model AutoLoad cannot be replaced without its model source";
            return false;
        }
    }
    for (auto& edge : elements) {
        if (!legacy_edge(edge)) continue;
        if (const auto upstream = model_inputs.find(std::string(field(edge, "source"))); upstream != model_inputs.end()) {
            edge.set("source", upstream->second);
            edge.set("sourceHandle", upstream->second + "-0");
        }
    }
    // The old editor dropped the obsolete incoming connections when it opened the migrated nodes.
    std::erase_if(elements, [&](const auto& item) {
        if (legacy_node(item)) return model_inputs.contains(std::string(field(item, "id")));
        return legacy_edge(item) && model_inputs.contains(std::string(field(item, "target")));
    });
    for (auto& item : elements) {
        if (!legacy_node(item)) continue;
        item.set("type", "regularNode");
        auto& data = *item.find("data");
        const std::string type(field(data, "type"));
        for (const auto* key : {"inputs", "outputs", "icon", "subcategory"}) data.erase(key);
        if (type == "Adjust::Contrast") {
            auto* inputs = data.find("inputData");
            if (!inputs || !inputs->is_object()) { error = "a legacy Contrast has no inputs"; return false; }
            assign_slot(*inputs, "0", "1");
            inputs->erase("0");
        } else if (type.find("Concat") != std::string::npos) {
            auto inputs = JsonValue::make_object();
            inputs.set("4", type == "Concat::Horizontal" ? "horizontal" : "vertical");
            data.set("inputData", std::move(inputs));
        }
        if (const auto shifted = std::ranges::find(kV03Types, type, &LegacyType::old_type);
            shifted != std::end(kV03Types)) {
            data.set("type", shifted->type);
            data.set("category", shifted->category);
        }
    }
    return true;
}

bool to_v05(JsonValue& content, JsonValue::Array& elements, std::string& error) {
    const auto* position = content.find("position");
    if (!position || !position->is_array()) { error = "the legacy chain has no canvas position"; return false; }
    auto viewport = JsonValue::make_object();
    if (!position->as_array().empty()) viewport.set("x", position->as_array()[0]);
    if (position->as_array().size() >= 2) viewport.set("y", position->as_array()[1]);
    if (const auto* zoom = content.find("zoom")) viewport.set("zoom", *zoom);

    JsonValue::Array nodes, edges;
    for (auto& item : elements) {
        if (legacy_node(item)) nodes.push_back(std::move(item));
        else if (legacy_edge(item)) {
            item.erase("style");
            item.set("data", JsonValue::make_object());
            edges.push_back(std::move(item));
        } else {
            error = "an old chain element cannot be distinguished as a node or connection";
            return false;
        }
    }
    content.erase("elements");
    content.erase("position");
    content.erase("zoom");
    content.set("nodes", JsonValue(std::move(nodes)));
    content.set("edges", JsonValue(std::move(edges)));
    content.set("viewport", std::move(viewport));
    return true;
}

bool to_v052(JsonValue::Array& nodes, JsonValue::Array& edges, std::string& error) {
    for (auto& node : nodes) {
        auto* data = node.find("data");
        if (!data || !data->is_object()) { error = "a legacy node has no data"; return false; }
        const auto type = field(*data, "type");
        const auto id = field(node, "id");
        if (type == "Load Image" || type == "Load Image (Iterator)") {
            for (auto& edge : edges) {
                if (field(edge, "source") != id) continue;
                if (field(edge, "sourceHandle").empty()) {
                    error = "a legacy Load Image connection has no output handle";
                    return false;
                }
                if (field(edge, "sourceHandle").ends_with("-1")) {
                    edge.set("sourceHandle", std::string(id) + (type == "Load Image" ? "-2" : "-3"));
                }
            }
        } else if (type == "Save Image") {
            auto* inputs = data->find("inputData");
            if (!inputs || !inputs->is_object()) { error = "a legacy Save Image has no inputs"; return false; }
            assign_slot(*inputs, "3", "4");
            assign_slot(*inputs, "2", "3");
            inputs->set("2", "");
            for (auto& edge : edges) {
                if (field(edge, "target") != id) continue;
                if (field(edge, "targetHandle").empty()) {
                    error = "a legacy Save Image connection has no input handle";
                    return false;
                }
                if (field(edge, "targetHandle").ends_with("-2")) {
                    edge.set("targetHandle", std::string(id) + "-3");
                }
            }
        }
    }
    return true;
}

bool to_v070(JsonValue::Array& nodes, std::string& error) {
    for (auto& node : nodes) {
        auto* data = node.find("data");
        if (!data || !data->is_object()) { error = "a legacy node has no data"; return false; }
        const std::string type = std::string(field(*data, "category")) + ":" + std::string(field(*data, "type"));
        const auto schema = std::ranges::find(kV07Schemas, type, &std::pair<std::string_view, std::string_view>::first);
        if (schema == std::end(kV07Schemas)) {
            if (!field(*data, "schemaId").empty()) continue;
            error = "a legacy node category and type do not have a stock schema mapping";
            return false;
        }
        data->set("schemaId", schema->second);
        for (const auto* key : {"category", "type", "icon", "subcategory"}) data->erase(key);
    }
    return true;
}

} // namespace

std::optional<int> stock_migration_for_version(std::string_view version) noexcept {
    const auto parsed = legacy_version(version);
    if (!parsed) return std::nullopt;
    constexpr std::array<std::array<uint64_t, 3>, 6> thresholds{{
        {0, 1, 0}, {0, 3, 0}, {0, 5, 0}, {0, 5, 2}, {0, 7, 0}, {0, 8, 0},
    }};
    for (size_t i = 0; i < thresholds.size(); ++i) {
        if (parsed->parts < thresholds[i] || (parsed->parts == thresholds[i] && parsed->prerelease)) {
            return static_cast<int>(i);
        }
    }
    return static_cast<int>(thresholds.size());
}

namespace migration_detail {

bool migrate_pre_schema_chain(JsonValue& content, int from_migration, std::string& error) {
    if (from_migration >= kFirstSchemaMigration) return true;
    if (from_migration <= 2) {
        auto* elements = content.find("elements");
        if (!elements || !elements->is_array()) { error = "it has no list of legacy elements"; return false; }
        auto& items = elements->as_array();
        if (from_migration == 0) {
            for (auto& item : items) {
                const auto type = field(item, "type");
                const char* renamed = type == "ESRGAN::Load" ? "Model::AutoLoad"
                    : type == "ESRGAN::Run" ? "Image::Upscale" : nullptr;
                if (renamed) {
                    item.set("type", renamed);
                    auto* data = item.find("data");
                    if (!data || !data->is_object()) { error = "a pre-alpha ESRGAN node has no data"; return false; }
                    data->set("type", renamed);
                }
            }
        }
        if (from_migration <= 1 && !to_v03(items, error)) return false;
        if (!to_v05(content, items, error)) return false;
    }
    auto* nodes = content.find("nodes");
    auto* edges = content.find("edges");
    if (!nodes || !nodes->is_array()) { error = "it has no list of nodes"; return false; }
    if (!edges || !edges->is_array()) { error = "it has no list of connections"; return false; }
    if (from_migration <= 3 && !to_v052(nodes->as_array(), edges->as_array(), error)) return false;
    return to_v070(nodes->as_array(), error);
}

} // namespace migration_detail
} // namespace cn::app
