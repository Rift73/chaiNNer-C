#include "platform/win32_app.hpp"

#include <algorithm>
#include <limits>
#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kAutomaticSourceTimer = 0x7413;
constexpr uint64_t kSourceSettleMs = 50;

std::wstring source_watch_path(std::string_view utf8) {
    if (utf8.empty() || utf8.size() > static_cast<size_t>(std::numeric_limits<int>::max())
        || utf8.find('\0') != std::string_view::npos) return {};
    const int length = static_cast<int>(utf8.size());
    const int wide_length = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), length, nullptr, 0);
    if (wide_length <= 0 || wide_length > 32767) return {};
    std::wstring wide(static_cast<size_t>(wide_length), L'\0');
    if (::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8.data(), length, wide.data(), wide_length)
        != wide_length) return {};
    std::filesystem::path path(std::move(wide));
    if (!path.native().starts_with(L"\\\\?\\")) path = path.lexically_normal();
    if (!path.is_absolute() || !path.has_filename() || !path.has_parent_path()) return {};
    return path.make_preferred().native();
}

} // namespace

void Win32App::sync_automatic_source_previews() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    const auto& store = controller_.store();
    const auto& catalog = editor_catalog();
    const auto* live = live_catalog();
    if (source_document_ == store.document_id() && source_content_ == store.content_revision()
        && source_topology_ == store.topology_revision() && source_catalog_ == catalog.generation()
        && source_backend_catalog_ == live_backend_catalog_rev_) {
        schedule_automatic_source_previews();
        return;
    }
    if (source_document_ != store.document_id()) clear_automatic_source_previews(/*release_cache=*/true);
    const bool refreshed_backend = source_backend_catalog_ != live_backend_catalog_rev_ && live;
    source_document_ = store.document_id();
    source_content_ = store.content_revision();
    source_topology_ = store.topology_revision();
    source_catalog_ = catalog.generation();
    source_backend_catalog_ = live_backend_catalog_rev_;
    const uint64_t due = ::GetTickCount64() + kSourceSettleMs;
    const auto& geometry = synced_scene_geometry();
    const auto& topology = store.topology_index();
    std::unordered_map<std::string, AutomaticSource> updated;
    decltype(watched_source_files_) watched;
    for (size_t i = 0; i < store.nodes().size(); ++i) {
        const auto& node = store.nodes()[i];
        const auto* schema = catalog.find(node.schema_id);
        if (!schema || !supports_automatic_source_preview(*schema)) continue;
        auto previous = automatic_sources_.extract(node.id);
        AutomaticSource source = previous ? std::move(previous.mapped()) : AutomaticSource{};
        auto inputs = source_preview_inputs(*schema, node);
        const bool source_allowed = (!live || live->find(node.schema_id))
            && can_automatically_preview_source(store, *schema, i);
        const auto& card_state = geometry.card_state(i);
        const bool eligible = source_allowed && card_state.invalid_reason.empty();
        const bool still_image_source = source_allowed && has_large_image_output(*schema) && !find_video_seek_input(*schema);
        const auto* file = still_image_source ? find_source_file_input(*schema) : nullptr;
        const auto* image_path = file ? resolve_effective_input_value(*schema, node.input_data, file->id) : nullptr;
        const bool has_path = image_path && image_path->is_string() && !image_path->as_string().empty();
        const bool can_keep_committed_image = file
            && (has_path ? eligible : card_state.sole_missing_required_input_id == file->id);
        const bool early = refreshed_backend && source.early_attempt != 0;
        const bool confirmed = early && source.early_attempt == cached_exec_snap_.startup.attempt_id
            && !source.early_shape.empty() && source.early_shape == schema->passthrough_shape_hash;
        const bool inputs_changed = source.inputs != inputs;
        const bool changed = inputs_changed || source.eligible != eligible
            || source.can_keep_committed_image != can_keep_committed_image || (early && !confirmed);
        if (refreshed_backend) {
            source.early_attempt = 0;
            source.early_shape.clear();
        }
        if (previous && changed) {
            const bool keep_committed = inputs_changed && source.can_keep_committed_image
                && can_keep_committed_image && (!early || confirmed);
            revoke_automatic_source_preview(node.id, source,
                keep_committed ? SourcePreviewInvalidation::KeepImage : SourcePreviewInvalidation::Clear);
            source.due = 0;
        }
        if (source.ran_individually && topology.in_offset[i] != topology.in_offset[i + 1u]) {
            backend_.clear_node_cache(node.id);
            source.ran_individually = false;
        }
        if (eligible && (changed || (refreshed_backend && !confirmed))) source.due = due;
        source.inputs = std::move(inputs);
        source.eligible = eligible;
        source.can_keep_committed_image = can_keep_committed_image;
        source.retain_presentation_on_refresh = eligible && schema->kind == "regularNode" && file
            && file->file_kind == "image" && has_path;
        source.watched_files.clear();
        if (eligible) {
            for (const auto& input : schema->inputs) {
                if (input.kind != "file") continue;
                const auto* value = resolve_effective_input_value(*schema, node.input_data, input.id);
                if (!value || !value->is_string()) continue;
                auto path = source_watch_path(value->as_string());
                if (path.empty()) continue;
                const auto [watch, inserted] = watched.try_emplace(std::move(path), 0);
                if (inserted) {
                    const auto old = watched_source_files_.find(watch->first);
                    watch->second = old == watched_source_files_.end() ? ++next_watched_source_file_ : old->second;
                }
                source.watched_files.push_back(watch->second);
            }
        }
        updated.emplace(node.id, std::move(source));
    }
    for (const auto& [node, source] : automatic_sources_) {
        if (source.ran_individually) backend_.clear_node_cache(node);
        else backend_.revoke_automatic_source(node);
        set_individual_output_loading(node, false);
        preview_host_.invalidate_source_preview(node);
        if (chrome_.erase_preview_failure(node)) force_present_ = true;
    }
    automatic_sources_ = std::move(updated);
    if (watched != watched_source_files_) {
        std::vector<WatchedSourceFile> files;
        files.reserve(watched.size());
        std::unordered_set<uint64_t> still_settling;
        for (const auto& [path, id] : watched) {
            files.push_back({id, path});
            if (settling_source_files_.contains(id)) still_settling.insert(id);
        }
        watched_source_files_ = std::move(watched);
        settling_source_files_ = std::move(still_settling);
        source_file_watcher_.set_files(hwnd_, std::move(files));
    }
    schedule_automatic_source_previews();
}

bool Win32App::automatic_source_window_visible() const {
    return hwnd_ && client_w_ > 0 && client_h_ > 0 && ::IsWindowVisible(hwnd_) && !::IsIconic(hwnd_);
}

bool Win32App::source_file_is_settling(const AutomaticSource& source) const {
    return std::ranges::any_of(source.watched_files, [this](uint64_t file) {
        return settling_source_files_.contains(file);
    });
}

void Win32App::schedule_automatic_source_previews() {
    if (!hwnd_) return;
    uint64_t earliest = 0;
    if (!closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
        && !cached_dep_snap_.mutation_in_progress && automatic_source_window_visible()
        && !isolated_settings_load_pending_ && isolated_settings_error_.empty()
        && cached_exec_snap_.preview_stream_connected && cached_exec_snap_.exec_status == ExecutionStatus::Ready
        && !pending_run_.active) {
        const auto& store = controller_.store();
        for (const auto& [id, source] : automatic_sources_) {
            if (!source.due || (earliest && source.due >= earliest) || source_file_is_settling(source)) continue;
            const auto* node = store.find_node(id);
            if (node && backend_.can_start_automatic_source(id, node->schema_id)) earliest = source.due;
        }
    }
    if (earliest == armed_source_deadline_) return;
    if (std::exchange(armed_source_deadline_, 0) != 0) ::KillTimer(hwnd_, kAutomaticSourceTimer);
    if (!earliest) return;
    const uint64_t now = ::GetTickCount64();
    const auto delay = static_cast<UINT>(earliest > now ? std::min(earliest - now, kSourceSettleMs) : 1u);
    if (::SetTimer(hwnd_, kAutomaticSourceTimer, delay, nullptr)) armed_source_deadline_ = earliest;
}

void Win32App::dispatch_automatic_source_preview() {
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_
        || cached_dep_snap_.mutation_in_progress || !automatic_source_window_visible()
        || isolated_settings_load_pending_ || !isolated_settings_error_.empty()
        || cached_exec_snap_.exec_status != ExecutionStatus::Ready || pending_run_.active) return;
    const auto& catalog = editor_catalog();
    const auto& store = controller_.store();
    if (source_document_ != store.document_id()) return;
    const uint64_t now = ::GetTickCount64();
    for (const auto& node : store.nodes()) {
        const auto found = automatic_sources_.find(node.id);
        if (found == automatic_sources_.end() || found->second.due == 0 || found->second.due > now
            || source_file_is_settling(found->second) || !backend_.can_start_automatic_source(node.id, node.schema_id)) continue;
        const auto* schema = catalog.find(node.schema_id);
        if (!schema) continue;
        auto& source = found->second;
        BackendRunOptions options;
        options.package_settings = settings_.package_settings;
        options.execution_number = execution_number_;
        auto payload = build_automatic_source_preview_payload(store, catalog, node.id, options);
        if (!payload.ok) {
            source.due = 0;
            set_preview_failure(node.id, std::move(payload.error));
            continue;
        }
        const uint64_t ticket = ++next_source_ticket_;
        bind_runtime_output_types(payload);
        bind_preview_input_signatures(payload);
        preview_host_.expect_automatic_source(node.id, ticket);
        if (backend_.start_automatic_source(std::move(payload), *schema, preview_host_.document_revision(), ticket)) {
            source.ran_individually = true;
            if (chrome_.erase_preview_failure(node.id)) force_present_ = true;
            source.ticket = ticket;
            source.due = 0;
            if (!live_catalog()) {
                source.early_attempt = cached_exec_snap_.startup.attempt_id;
                source.early_shape = schema->passthrough_shape_hash;
            }
            if (has_tagged_output(*schema) || has_large_image_output(*schema)) {
                set_individual_output_loading(node.id, true);
                update_chain_animation_timer();
            }
        }
    }
    schedule_automatic_source_previews();
}

bool Win32App::on_automatic_source_timer(UINT_PTR timer) {
    if (timer != kAutomaticSourceTimer) return false;
    ::KillTimer(hwnd_, kAutomaticSourceTimer);
    armed_source_deadline_ = 0;
    dispatch_automatic_source_preview();
    return true;
}

void Win32App::clear_automatic_source_previews(bool release_cache) {
    if (std::exchange(armed_source_deadline_, 0) != 0 && hwnd_) ::KillTimer(hwnd_, kAutomaticSourceTimer);
    for (const auto& [node, source] : automatic_sources_) {
        if (release_cache && source.ran_individually) {
            backend_.clear_node_cache(node);
            if (chrome_.erase_seek_video(node)) force_present_ = true;
        } else {
            backend_.revoke_automatic_source(node);
        }
        if (chrome_.erase_preview_failure(node)) force_present_ = true;
    }
    automatic_sources_.clear();
    if (!chrome_.individual_output_sources.empty()) {
        chrome_.individual_output_sources.clear();
        force_present_ = true;
    }
    watched_source_files_.clear();
    settling_source_files_.clear();
    source_file_watcher_.set_files(hwnd_, {});
    source_document_ = source_content_ = source_topology_ = source_catalog_ = source_backend_catalog_ = 0;
}

void Win32App::on_automatic_source_files_changed() {
    const auto changes = source_file_watcher_.take_changes();
    if (closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    if (changes.empty()) {
        schedule_automatic_source_previews();
        return;
    }
    const uint64_t due = ::GetTickCount64() + kSourceSettleMs;
    bool invalidated = false;
    for (auto& [node, source] : automatic_sources_) {
        bool affected = false;
        bool started = false;
        for (const auto file : source.watched_files) {
            const auto change = changes.find(file);
            if (change == changes.end()) continue;
            if (change->second.settling) settling_source_files_.insert(file);
            else settling_source_files_.erase(file);
            started |= change->second.started;
            affected = true;
        }
        if (!affected) continue;
        if (started) {
            revoke_automatic_source_preview(node, source, source.retain_presentation_on_refresh
                ? SourcePreviewInvalidation::KeepPresentation : SourcePreviewInvalidation::Clear);
            invalidated = true;
        }
        source.due = due;
    }
    if (invalidated) {
        poll_preview_updates_for_render();
        force_present_ = true;
    }
    schedule_automatic_source_previews();
}

bool Win32App::is_automatic_source(std::string_view node) const {
    const auto found = automatic_sources_.find(std::string(node));
    return found != automatic_sources_.end() && found->second.eligible;
}

void Win32App::reload_automatic_source(const std::string& node) {
    const auto found = automatic_sources_.find(node);
    if (found == automatic_sources_.end() || !found->second.eligible) return;
    auto& source = found->second;
    revoke_automatic_source_preview(node, source, source.retain_presentation_on_refresh
        ? SourcePreviewInvalidation::KeepPresentation : SourcePreviewInvalidation::Clear);
    source.due = ::GetTickCount64() + kSourceSettleMs;
    schedule_automatic_source_previews();
}

void Win32App::revoke_automatic_source_preview(const std::string& node, AutomaticSource& source,
                                               SourcePreviewInvalidation invalidation) {
    const bool keep_presentation = invalidation == SourcePreviewInvalidation::KeepPresentation;
    if (!keep_presentation) controller_.invalidate_runtime_output_types(node);
    // A file can change without an authored input edit. Keep the last presentation
    // during retries, but always revoke the independent request and its cache token.
    backend_.revoke_automatic_source(node);
    source.ticket = 0;
    source.early_attempt = 0;
    source.early_shape.clear();
    set_individual_output_loading(node, false);
    source.minimum_run_revision = preview_host_.invalidate_source_preview(
        node, invalidation != SourcePreviewInvalidation::Clear) + 1u;
    discard_changed_connected_previews(node);
    cancel_seeks_for_source_change(node);
    if (chrome_.erase_seek_video(node)) force_present_ = true;
    if (chrome_.erase_preview_failure(node)) force_present_ = true;
}

void Win32App::consume_automatic_source(const std::string& node) {
    const auto found = automatic_sources_.find(node);
    if (found == automatic_sources_.end()) return;
    found->second.due = 0;
    found->second.ticket = 0;
    set_individual_output_loading(node, false);
    backend_.revoke_automatic_source(node, /*keep_completed_cache=*/true);
}

} // namespace cn::app
