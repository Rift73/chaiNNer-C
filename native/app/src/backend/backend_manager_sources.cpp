#include "backend/backend_manager.hpp"

#include <algorithm>
#include <system_error>
#include <utility>

namespace cn::app {
namespace {

constexpr std::string_view kAutomaticSourcePrefix = "cnapp-source-";

bool can_verify_source_files(const NodeSchema& schema, const JsonValue& request) {
    const auto* inputs = request.find("inputs");
    if (schema.kind != "regularNode" || !inputs || !inputs->is_array()
        || inputs->as_array().size() != schema.inputs.size()) return false;
    bool has_file = false;
    for (size_t i = 0; i < schema.inputs.size(); ++i) {
        const auto& kind = schema.inputs[i].kind;
        const auto& value = inputs->as_array()[i];
        if (value.is_null()) continue;
        if (kind == "directory" && (!value.is_string() || !value.as_string().empty())) return false;
        if (kind != "file") continue;
        if (!value.is_string() || value.as_string().empty()) return false;
        has_file = true;
    }
    return has_file;
}

bool matches_source_inputs(const JsonValue& individual, const JsonValue& node, const JsonValue& options) {
    const auto* schema = node.find("schemaId");
    const auto* inputs = node.find("inputs");
    const auto* source_schema = individual.find("schemaId");
    const auto* source_inputs = individual.find("inputs");
    const auto* source_options = individual.find("options");
    if (!schema || !source_schema || *schema != *source_schema || !source_options || *source_options != options
        || !inputs || !inputs->is_array() || !source_inputs || !source_inputs->is_array()) return false;
    const auto& projected = inputs->as_array();
    const auto& previous = source_inputs->as_array();
    if (projected.size() != previous.size()) return false;
    for (size_t i = 0; i < projected.size(); ++i) {
        const auto& input = projected[i];
        const auto* type = input.find("type");
        const auto* value = input.find("value");
        if (!type || type->as_string() != "value" || !value || *value != previous[i]) return false;
    }
    return true;
}

} // namespace

bool BackendManager::can_start_automatic_source_locked(const std::string& node, const std::string& schema) const {
    if (source_shutdown_ || !state_.owned_backend || !state_.port || !state_.preview_stream_connected
        || state_.exec_status != ExecutionStatus::Ready || dep_state_.mutation_in_progress
        || pending_source_clears_.contains(node)) return false;
    const bool registered = state_.lifecycle == BackendLifecycle::Ready
        ? live_catalog_ && live_catalog_->find(schema)
        : state_.lifecycle == BackendLifecycle::LoadingNodes && state_.startup.registered_schemata
            && state_.startup.registered_schemata->contains(schema);
    return registered && std::ranges::none_of(source_workers_, [&](const auto& w) { return w.node == node; })
        && std::ranges::any_of(source_workers_, [](const auto& w) { return w.node.empty(); });
}

bool BackendManager::can_start_automatic_source(const std::string& node, const std::string& schema) const {
    std::lock_guard lock(state_mutex_);
    return can_start_automatic_source_locked(node, schema);
}

bool BackendManager::automatic_sources_idle() const {
    std::lock_guard lock(state_mutex_);
    return std::ranges::all_of(source_workers_, [](const auto& w) { return w.node.empty(); });
}

bool BackendManager::start_automatic_source(BackendRunPayloadResult payload, const NodeSchema& schema,
                                            uint64_t document, uint64_t ticket) {
    if (!payload.ok || payload.preview_mode != BackendPreviewMode::Ordinary
        || payload.individual_preview_node.empty() || ticket == 0) return false;
    const auto* schema_id = payload.request_json.find("schemaId");
    if (!schema_id || schema_id->as_string() != schema.schema_id) return false;
    const auto& node = payload.individual_preview_node;
    AutomaticSourceBinding binding;
    binding.document = document;
    binding.ticket = ticket;
    binding.token = std::string(kAutomaticSourcePrefix) + std::to_string(document) + "-" + std::to_string(ticket);
    if (const auto seek = payload.seek_outputs.find(node); seek != payload.seek_outputs.end()) {
        binding.seek = std::move(seek->second);
    }
    if (const auto type = payload.runtime_type_generations.find(node); type != payload.runtime_type_generations.end()) {
        binding.type_generation = type->second;
    }
    if (const auto signature = payload.preview_input_signatures.find(node); signature != payload.preview_input_signatures.end()) {
        binding.input_signature = signature->second;
    }
    payload.request_json.set("token", binding.token);
    payload.request_json.set("verifyCacheFiles", true);
    auto body = payload.request_json.stringify_js();
    if (!binding.seek && !payload.runtime_type_exclusions.contains(node)
        && can_verify_source_files(schema, payload.request_json)) {
        binding.cache_request = std::move(payload.request_json);
    }
    // A finished worker no longer owns its socket. Join it outside the state lock.
    std::jthread retired;
    {
        std::lock_guard lock(state_mutex_);
        if (!can_start_automatic_source_locked(node, schema.schema_id)) return false;
        auto& worker = *std::ranges::find_if(source_workers_, [](const auto& w) { return w.node.empty(); });
        retired = std::move(worker.thread);
        binding.after_run_revision = active_run_.run_revision;
        automatic_sources_.insert_or_assign(node, std::move(binding));
        worker.cancel.reset();
        worker.node = node;
        try {
            worker.thread = std::jthread([this, &worker, port = state_.port, node, document, ticket, body = std::move(body)] {
                run_automatic_source(worker, port, node, document, ticket, body);
            });
            return true;
        } catch (const std::system_error& error) {
            worker.node.clear();
            automatic_sources_.erase(node);
            automatic_source_results_.push_back({document, ticket, node, error.what()});
        }
    }
    notify();
    return true;
}

void BackendManager::run_automatic_source(AutomaticSourceWorker& worker, uint16_t port, const std::string& node,
                                          uint64_t document, uint64_t ticket, const std::string& body) {
    bool dispatch = false;
    {
        std::lock_guard lock(state_mutex_);
        const auto source = automatic_sources_.find(node);
        dispatch = source != automatic_sources_.end() && source->second.ticket == ticket;
        if (dispatch) source->second.request_status = AutomaticSourceBinding::RequestStatus::Dispatching;
        else worker.node.clear();
    }
    if (!dispatch) {
        notify();
        return;
    }
    const auto reply = loopback_http_request(port, "POST", "/run/individual", body, 5'000, 120'000, &worker.cancel);
    std::string error;
    bool rejected = false;
    if (!reply.cancelled) {
        const auto parsed = reply.ok ? parse_json(reply.body) : JsonParseResult{};
        const auto* success = parsed.ok ? parsed.value.find("success") : nullptr;
        const bool has_result = reply.status_code == 200 && success && success->is_bool();
        if (!has_result || !success->as_bool()) {
            rejected = has_result;
            const auto* message = parsed.ok ? parsed.value.find("error") : nullptr;
            error = message && message->is_string() ? message->as_string() : reply.error;
            if (error.empty()) {
                error = rejected ? "Preview failed to load, probably unsupported file type." : "Source preview failed.";
            }
        }
    }
    {
        std::lock_guard lock(state_mutex_);
        const auto binding = automatic_sources_.find(node);
        if (binding != automatic_sources_.end() && binding->second.ticket == ticket) {
            using Status = AutomaticSourceBinding::RequestStatus;
            binding->second.request_status = !reply.cancelled && error.empty() ? Status::Succeeded : Status::Failed;
            if (rejected) {
                automatic_source_results_.push_back({document, ticket, node,
                    AutomaticSourceResult::Rejection{std::move(error)}});
            } else if (!reply.cancelled) {
                automatic_source_results_.push_back({document, ticket, node, std::move(error)});
            }
        }
        worker.node.clear();
        source_cv_.notify_all();
    }
    notify();
}

AutomaticSourceTickets BackendManager::match_automatic_sources_locked(const BackendRunPayloadResult& payload,
                                                                      uint64_t document) const {
    using Status = AutomaticSourceBinding::RequestStatus;
    const auto eligible = [document](const AutomaticSourceBinding& source) {
        // HTTP success can beat the corresponding SSE events to the editor.
        return source.document == document && source.deliver_broadcasts && source.cache_request.is_object()
            && (source.request_status == Status::Dispatching || source.request_status == Status::Succeeded);
    };
    AutomaticSourceTickets adopted;
    const auto* nodes = payload.request_json.find("data");
    const auto* options = payload.request_json.find("options");
    if (!nodes || !options || std::ranges::none_of(automatic_sources_, [&](const auto& entry) {
        return eligible(entry.second);
    })) return adopted;

    for (const auto& node : nodes->as_array()) {
        const auto* id = node.find("id");
        if (!id || !id->is_string()) continue;
        const auto& name = id->as_string();
        const auto source = automatic_sources_.find(name);
        if (source != automatic_sources_.end() && eligible(source->second)
            && !payload.generator_node_ids.contains(name) && !payload.runtime_type_exclusions.contains(name)
            && matches_source_inputs(source->second.cache_request, node, *options)) {
            adopted.emplace(name, source->second.ticket);
        }
    }
    return adopted;
}

std::optional<std::string> BackendManager::prepare_run_with_adopted_sources(const AutomaticSourceTickets& adopted,
    uint16_t port, uint64_t session, uint64_t generation, JsonValue request) {
    using Status = AutomaticSourceBinding::RequestStatus;
    std::unique_lock lock(state_mutex_);
    const auto owns_run = [&] {
        return active_run_.valid && generation == run_generation_ && active_run_.run_revision == generation
            && state_.lifecycle == BackendLifecycle::Ready && state_.port == port && dep_state_.session_id == session
            && !source_shutdown_ && !run_cancel_.is_cancelled()
            && (state_.exec_status == ExecutionStatus::Running || state_.exec_status == ExecutionStatus::Paused);
    };
    const auto current_source = [&](const auto& entry) -> const AutomaticSourceBinding* {
        const auto found = automatic_sources_.find(entry.first);
        return found != automatic_sources_.end() && found->second.ticket == entry.second
            && found->second.document == active_run_.document_revision ? &found->second : nullptr;
    };
    // Separate loopback connections can reach the worker out of order. Wait off the UI
    // and control threads for these already dispatched previews, or their revocation.
    source_cv_.wait(lock, [&] {
        return !owns_run() || (state_.exec_status == ExecutionStatus::Running
            && std::ranges::none_of(adopted, [&](const auto& entry) {
                const auto* source = current_source(entry);
                return source && source->request_status == Status::Dispatching;
            }));
    });
    if (!owns_run()) return std::nullopt;

    auto& tokens = *request.find("individualCacheTokens");
    for (const auto& entry : adopted) {
        const auto* source = current_source(entry);
        if (source && source->request_status == Status::Succeeded) tokens.set(entry.first, source->token);
    }
    for (;;) {
        lock.unlock();
        auto body = request.stringify_js();
        lock.lock();
        source_cv_.wait(lock, [&] { return !owns_run() || state_.exec_status == ExecutionStatus::Running; });
        if (!owns_run()) return std::nullopt;
        // A file edit can revoke a ticket during serialization or while locally paused.
        // Settled tickets cannot become eligible again, so each rebuild removes a token.
        bool revoked = false;
        for (const auto& entry : adopted) {
            if (!current_source(entry) && tokens.erase(entry.first)) revoked = true;
        }
        if (!revoked) {
            active_run_.waiting_for_sources = false;
            return body;
        }
    }
}

bool BackendManager::is_adopted_source_locked(const std::string& node, uint64_t ticket) const {
    if (!active_run_.adopted_sources) return false;
    const auto adopted = active_run_.adopted_sources->find(node);
    return adopted != active_run_.adopted_sources->end() && adopted->second == ticket;
}

void BackendManager::revoke_automatic_source(std::string_view node, bool keep_completed_cache) {
    std::lock_guard lock(state_mutex_);
    revoke_automatic_source_locked(std::string(node), keep_completed_cache);
}

void BackendManager::revoke_automatic_source_locked(const std::string& node, bool keep_completed_cache) {
    const auto source = automatic_sources_.find(node);
    if (source != automatic_sources_.end()) {
        if (keep_completed_cache && source->second.request_status == AutomaticSourceBinding::RequestStatus::Succeeded) {
            source->second.deliver_broadcasts = false;
            source->second.cache_request = JsonValue{};
        } else {
            automatic_sources_.erase(source);
        }
    }
    const auto pending = runtime_output_updates_.find(node);
    if (pending != runtime_output_updates_.end() && pending->second.source_ticket) runtime_output_updates_.erase(pending);
    for (auto& worker : source_workers_) {
        if (worker.node == node) worker.cancel.cancel();
    }
    source_cv_.notify_all();
}

bool BackendManager::revoke_adopted_source_locked(const std::string& node, bool keep_completed_cache) {
    const auto source = automatic_sources_.find(node);
    if (source == automatic_sources_.end() || !source->second.deliver_broadcasts
        || !is_adopted_source_locked(node, source->second.ticket)) return false;
    std::erase_if(automatic_source_results_, [&](const auto& result) {
        return result.node_id == node && result.ticket == source->second.ticket;
    });
    automatic_source_results_.push_back({source->second.document, source->second.ticket, node, std::monostate{}});
    revoke_automatic_source_locked(node, keep_completed_cache);
    return true;
}

std::vector<AutomaticSourceResult> BackendManager::take_automatic_source_results() {
    std::lock_guard lock(state_mutex_);
    auto results = std::exchange(automatic_source_results_, {});
    for (auto& result : results) {
        // Full Run owns retry and errors for a source it inherited.
        const auto* error = std::get_if<std::string>(&result.outcome);
        if ((std::holds_alternative<AutomaticSourceResult::Rejection>(result.outcome) || (error && !error->empty()))
            && is_adopted_source_locked(result.node_id, result.ticket)) result.outcome = std::string{};
    }
    return results;
}

void BackendManager::cancel_automatic_sources_locked() {
    automatic_sources_.clear();
    automatic_source_results_.clear();
    active_run_.adopted_sources.reset();
    active_run_.waiting_for_sources = false;
    for (auto& worker : source_workers_) worker.cancel.cancel();
    source_cv_.notify_all();
}

void BackendManager::stop_automatic_sources() {
    std::array<std::jthread, kSourceConcurrency> stopped;
    {
        std::lock_guard lock(state_mutex_);
        cancel_automatic_sources_locked();
        for (size_t i = 0; i < source_workers_.size(); ++i) stopped[i] = std::move(source_workers_[i].thread);
    }
}

bool BackendManager::dispatch_automatic_source_event(std::string_view event, const JsonValue& data, uint16_t port) {
    const auto* token = data.find("token");
    if (!token || !std::string_view(token->as_string()).starts_with(kAutomaticSourcePrefix)) return false;
    const auto* node = data.find("nodeId");
    if ((event != "node-broadcast" && event != "node-finish") || !node || !node->is_string()) return true;

    NodeBroadcastEventView view;
    bool updated_video = false;
    bool updated_types = false;
    {
        std::unique_lock lock(state_mutex_);
        const auto bound = automatic_sources_.find(node->as_string());
        if (state_.port != port || bound == automatic_sources_.end() || !bound->second.deliver_broadcasts
            || bound->second.token != token->as_string()) return true;
        const auto& source = bound->second;
        if (event == "node-finish") {
            if (const auto seconds = read_execution_time(data)) {
                automatic_source_results_.push_back({source.document, source.ticket, bound->first, *seconds});
                lock.unlock();
                notify();
            }
            return true;
        }
        view.document_revision = source.document;
        view.source_ticket = source.ticket;
        view.backend_port = port;
        view.payload = &data;
        view.input_signature = source.input_signature;
        if (is_adopted_source_locked(bound->first, source.ticket) || !active_run_.valid
            || active_run_.run_revision <= source.after_run_revision
            || !active_run_.runtime_type_generations.contains(bound->first)) {
            updated_types = queue_runtime_output_types_locked(bound->first, data, source.document, 0,
                source.ticket, source.type_generation);
        }
        if (source.seek) {
            if (seek_update_document_revision_ != source.document) {
                seek_update_document_revision_ = source.document;
                seek_updates_.clear();
            }
            auto video = read_seek_video(data, source.seek->count, source.seek->fps,
                seek_frame_times_[bound->first]);
            if (video) video->source_file = source.seek->source_file;
            seek_updates_[bound->first] = {std::move(video), source.seek->source_file, 0, source.ticket};
            updated_video = true;
        }
    }
    std::shared_ptr<NodeBroadcastListener> listener;
    {
        std::lock_guard lock(listener_mutex_);
        listener = broadcast_listener_.lock();
    }
    if (listener) listener->on_node_broadcast(view);
    if (updated_video || updated_types) notify();
    return true;
}

} // namespace cn::app
