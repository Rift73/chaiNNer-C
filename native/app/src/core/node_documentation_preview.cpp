#include "core/node_documentation_preview.hpp"

#include "core/save_file.hpp"
#include "render/inline_node_fields.hpp"

#include <cmath>
#include <stdexcept>

namespace cn::app {

void DocNodePreview::reset() {
    geometry.clear();
    store_.load_document({});
}

void DocNodePreview::sync(const SchemaCatalog& catalog, const NodeSchema& schema, const JsonValue& inputs, float scale) {
    const auto* previous = store_.nodes().empty() ? nullptr : &store_.nodes().front();
    const bool same_schema = previous && previous->schema_id == schema.schema_id;
    if (!same_schema) {
        geometry.clear();
        NodeRecord node;
        node.id = schema.schema_id;
        node.schema_id = schema.schema_id;
        node.input_data = inputs;
        auto doc = make_empty_document();
        doc.nodes.push_back(std::move(node));
        store_.load_document(std::move(doc));
    } else if (previous->input_data != inputs) {
        std::vector<AuthoringEdit> edits;
        for (const auto& input : schema.inputs) {
            const auto key = std::to_string(input.id);
            const auto* old_value = previous->input_data.find(key);
            const auto* new_value = inputs.find(key);
            if (new_value && (!old_value || *old_value != *new_value))
                edits.push_back(AuthoringEdit::make_set_node_input(previous->id, input.id, *new_value));
            else if (old_value && !new_value)
                edits.push_back(AuthoringEdit::make_clear_node_input(previous->id, input.id));
        }
        const auto changed = store_.apply_authoring(AuthoringEdit::make_batch(std::move(edits)), catalog, false);
        if (!changed.ok) throw std::runtime_error(changed.error);
    }
    geometry.sync(store_, catalog, 0, {}, scale);
}

void DocNodePreview::resize(const SchemaCatalog& catalog, NodeWidgetKind kind, int id, NodeWidgetSize size) {
    const auto& node = store_.nodes().at(0);
    const bool output = kind == NodeWidgetKind::LargeImageOutput;
    auto heights = output ? node.output_height : node.input_height;
    heights.set(std::to_string(id), JsonValue(size.height));
    const auto changed = store_.apply_authoring(AuthoringEdit::make_batch({
        AuthoringEdit::make_set_node_property(node.id, NodeAuthoringProperty::NodeWidth, JsonValue(size.width)),
        AuthoringEdit::make_set_node_property(node.id, output ? NodeAuthoringProperty::OutputHeight : NodeAuthoringProperty::InputHeight,
            std::move(heights))
    }), catalog, false);
    if (!changed.ok) throw std::runtime_error(changed.error);
}

std::vector<DocPreviewRow> DocNodePreview::rows(const NodeSchema& schema, const Viewport& view) const {
    std::vector<DocPreviewRow> result;
    const auto& entry = card();
    const auto& node = store_.nodes().front();
    const auto& facts = geometry.card_state(0);
    for (const auto& port : geometry.input_ports()) {
        const auto& input = schema.inputs.at(port.schema_port_index);
        const auto layout = project_node_input_layout(entry, port, view);
        const auto caption = node_input_caption(schema, node, port, layout);
        result.push_back({port, layout, caption.text, input.kind, input.unit, false, caption.hint, {}});
    }
    for (const auto& port : geometry.output_ports()) {
        const auto& output = schema.outputs.at(port.schema_port_index);
        result.push_back({port, project_node_input_layout(entry, port, view), output.label,
            output.kind, {}, true, false, facts.output_sockets.at(port.schema_port_index).tags});
    }
    return result;
}

FrameScene DocNodePreview::paint(const SchemaCatalog& catalog, const UiChromeState& chrome, const FontAtlas& font,
                                 float scale) const {
    const auto& box = card().box;
    return build_frame_scene(geometry, store_, {0.0, 0.0, scale}, catalog, {}, chrome, font,
        static_cast<uint32_t>(std::ceil(box.width * scale)), static_cast<uint32_t>(std::ceil(box.height * scale)));
}

} // namespace cn::app
