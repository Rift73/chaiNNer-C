#include "platform/win32_app.hpp"

#include <algorithm>

namespace cn::app {

void Win32App::bind_runtime_output_types(BackendRunPayloadResult& payload) {
    const auto* catalog = live_catalog();
    if (!catalog && !payload.individual_preview_node.empty()) catalog = &editor_catalog();
    if (!catalog) return;
    for (const auto& id : payload.runnable_node_ids) {
        const auto* node = controller_.store().find_node(id);
        const auto* schema = node ? catalog->find(node->schema_id) : nullptr;
        if (!schema || node->is_disabled || node->is_passthrough
            || payload.runtime_type_exclusions.contains(id)
            || (schema->outputs.empty() && schema->iterator_outputs.empty())) continue;
        const bool temporary = !schema->has_side_effects;
        if (temporary && schema->kind != "generator") continue;
        payload.runtime_type_generations.emplace(id, controller_.bind_runtime_output_types(id, temporary));
    }
}

void Win32App::drain_runtime_output_types() {
    const auto revision = controller_.store().runtime_output_revision();
    const auto document = preview_host_.document_revision();
    const auto run = backend_.active_run_revision();
    for (auto& [node, update] : backend_.take_runtime_output_types()) {
        if (update.document != document) continue;
        const auto source = automatic_sources_.find(node);
        if (update.source_ticket) {
            if (source == automatic_sources_.end() || source->second.ticket != update.source_ticket) continue;
        } else if (update.run_revision != run || (source != automatic_sources_.end()
            && update.run_revision < source->second.minimum_run_revision)) {
            continue;
        }
        controller_.update_runtime_output_types(node, update.generation, std::move(update.types));
    }
    if (cached_exec_snap_.exec_status == ExecutionStatus::Ready) controller_.clear_runtime_output_types(true);
    const bool corrected = controller_.reconcile_runtime_dropdowns(editor_catalog());
    if (corrected) on_graph_mutated(false);
    else if (authoring_panel_.visible_inspector_needs_runtime_sync(controller_.store().runtime_output_revision())) {
        sync_authoring_panel_if_visible();
    }
    if (corrected || controller_.store().runtime_output_revision() != revision) force_present_ = true;
}

} // namespace cn::app
