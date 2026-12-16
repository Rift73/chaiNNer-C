#include "platform/win32_app.hpp"
#include "authoring/number_draft.hpp"
#include "authoring/uuid.hpp"
#include "platform/clipboard_text.hpp"
#include "platform/stock_context_menu.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr UINT_PTR kFrameSeekStepTimer = 0x7418;
constexpr UINT kFrameSeekStepEndDelayMs = 400;

int64_t frame_after_control(const FrameSeekTarget& target, int64_t frame, FrameSeekControl control, bool wide) {
    switch (control) {
        case FrameSeekControl::First: return 0;
        case FrameSeekControl::Last: return target.video->frame_count - 1;
        case FrameSeekControl::BackSecond:
            frame = wide ? frame - 10 : seek_second_step(*target.video, frame, false);
            break;
        case FrameSeekControl::Prev: --frame; break;
        case FrameSeekControl::Next: ++frame; break;
        case FrameSeekControl::ForwardSecond:
            frame = wide ? frame + 10 : seek_second_step(*target.video, frame, true);
            break;
        default: break;
    }
    return clamp_seek_frame(frame, target.video);
}

bool same_seek_sources(std::span<const std::pair<std::string, int>> saved, const GraphStore& store,
                       const FrameSeekTarget& current) {
    return std::ranges::equal(saved, current.sources, [&](const auto& before, const FrameSeekSource& after) {
        return before.first == store.nodes()[after.node_index].id && before.second == after.input->id;
    });
}

std::vector<std::pair<std::string, int>> seek_source_ids(const GraphStore& store, const FrameSeekTarget& target) {
    std::vector<std::pair<std::string, int>> sources;
    sources.reserve(target.sources.size());
    for (const auto& source : target.sources) {
        sources.emplace_back(store.nodes()[source.node_index].id, source.input->id);
    }
    return sources;
}

std::optional<int64_t> pasted_frame_number(HWND owner) {
    const auto text = read_clipboard_utf8_text(owner);
    if (!text) return std::nullopt;
    const auto number = parse_pasted_number(InputSchema{}, *text);
    if (!number) return std::nullopt;
    return round_seek_frame(*number);
}

} // namespace

std::optional<std::vector<int>> Win32App::interim_viewer_omissions(const SchemaCatalog& catalog, size_t viewer,
                                                                  const NodeSchema& schema) const {
    const auto& store = controller_.store();
    std::vector<int> images;
    std::vector<int> connected_images;
    std::vector<int> names;
    for (const auto& output : schema.outputs) {
        if (output.kind == "large-image") {
            images.push_back(output.id);
            if (has_connected_input(store, viewer, output.id)) connected_images.push_back(output.id);
        } else if (output.kind == "generic" && !output.has_handle) {
            names.push_back(output.id);
        }
    }
    if (connected_images.empty()) return std::nullopt;
    std::ranges::sort(connected_images);

    const auto& comparison = store.nodes()[viewer].image_compare;
    const auto* a = comparison.find("a");
    const auto* b = comparison.find("b");
    const auto matches = [](const JsonValue* value, int id) { return value && value->is_number() && value->as_number() == id; };
    auto side = std::ranges::find_if(connected_images, [&](int id) { return matches(a, id); });
    if (side == connected_images.end()) {
        side = std::ranges::find_if(connected_images, [&](int id) { return !matches(b, id); });
        if (side == connected_images.end()) side = connected_images.begin();
    }

    std::vector<int> except_side_a;
    std::vector<int> omitted;
    for (size_t i = 0; i < images.size(); ++i) {
        const int id = images[i];
        if (id == *side) continue;
        const auto add_image_and_name = [&](std::vector<int>& inputs) {
            inputs.push_back(id);
            if (i < names.size() && schema.find_input(names[i])) inputs.push_back(names[i]);
        };
        add_image_and_name(except_side_a);
        const auto* input = schema.find_input(id);
        if (input && input->optional) add_image_and_name(omitted);
    }

    // Only a moving source on side A warrants an interim render. Required images can stay,
    // but a full-loop generator anywhere in the retained inputs makes this render ineligible.
    const auto& graph = store.topology_index();
    const auto& edges = store.edges();
    std::vector<uint8_t> visited(store.nodes().size(), 0u);
    visited[viewer] = 1u;
    std::vector<uint32_t> pending;
    bool movable = false;
    const auto walk = [&](const std::vector<int>& excluded) {
        for (uint32_t at = graph.in_offset[viewer]; at < graph.in_offset[viewer + 1u]; ++at) {
            const auto edge = graph.in_edges[at];
            if (std::ranges::find(excluded, edges[edge].target_input_id) == excluded.end()) {
                pending.push_back(graph.edge_source_node[edge]);
            }
        }
        while (!pending.empty()) {
            const uint32_t index = pending.back();
            pending.pop_back();
            if (index == GraphTopologyIndex::kInvalidNodeIndex || visited[index]) continue;
            visited[index] = 1u;
            const auto& node = store.nodes()[index];
            if (const auto* source = catalog.find(node.schema_id)) {
                const auto* seek = find_video_seek_input(*source);
                const bool owns_frame = seek && !has_connected_input(store, index, seek->id);
                if (source->kind == "generator" && !owns_frame) return false;
                movable |= owns_frame && !node.is_locked;
            }
            for (uint32_t at = graph.in_offset[index]; at < graph.in_offset[index + 1u]; ++at) {
                pending.push_back(graph.edge_source_node[graph.in_edges[at]]);
            }
        }
        return true;
    };
    if (!walk(except_side_a) || !movable || !walk(omitted)) return std::nullopt;
    return omitted;
}

bool Win32App::can_read_video_source(size_t index) const {
    const auto& store = controller_.store();
    if (index >= store.nodes().size() || !store.envelope().can_run()) return false;
    const auto& node = store.nodes()[index];
    const auto* schema = editor_catalog().find(node.schema_id);
    return schema && (can_preview_video_source(store, *schema, index) || can_preview_connected_clip(store, *schema, index));
}

bool Win32App::set_frame_seek(std::string_view node_id, int64_t frame,
                             std::span<const std::pair<std::string, int>> expected_sources) {
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_seek()) return false;
    if (!expected_sources.empty() && !same_seek_sources(expected_sources, store, *target)) return false;
    if (frame_seek_steps_ && frame_seek_steps_->node == node_id) drop_frame_seek_steps();
    const int64_t requested = clamp_seek_frame(frame, target->video);
    std::vector<AuthoringEdit> edits;
    edits.reserve(target->sources.size());
    for (const auto& seek : target->sources) {
        const auto& source = store.nodes()[seek.node_index];
        const auto& videos = chrome_.seek_videos();
        const auto video = videos.find(source.id);
        const int64_t next = clamp_seek_frame(requested, video == videos.end()
            ? std::nullopt : std::optional<SeekVideo>{video->second});
        const auto* saved = source.input_data.find(std::to_string(seek.input->id));
        if (!saved || !saved->is_number() || saved->as_number() != static_cast<double>(next)) {
            edits.push_back(AuthoringEdit::make_set_node_input(source.id, seek.input->id, JsonValue(next)));
        }
    }
    if (edits.empty()) return true;
    const auto result = controller_.apply_authoring(AuthoringEdit::make_batch(std::move(edits)), editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not change the frame." : result.error, true);
        return false;
    }
    if (result.changed) on_graph_mutated(false);
    return true;
}

bool Win32App::set_frame_seek_range_end(std::string_view node_id, int64_t frame, bool start) {
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_seek() || target->part != BackendRunPartKind::Downstream) return false;
    const auto& node = store.nodes()[*index];
    const auto& seek = *target->sources.front().input;
    const int selected_bound_id = start ? *seek.seek_in_input_id : *seek.seek_out_input_id;
    const int opposite_bound_id = start ? *seek.seek_out_input_id : *seek.seek_in_input_id;
    const int64_t next = clamp_seek_frame(frame, target->video);
    std::vector<AuthoringEdit> edits{
        AuthoringEdit::make_set_node_input(node.id, *seek.seek_frames_input_id, JsonValue("range")),
        AuthoringEdit::make_set_node_input(node.id, selected_bound_id, JsonValue(next)),
    };
    const auto* held = node.input_data.find(std::to_string(opposite_bound_id));
    const double end = static_cast<double>(next);
    if (held && held->is_number() && (start ? held->as_number() < end : held->as_number() > end)) {
        edits.push_back(AuthoringEdit::make_set_node_input(node.id, opposite_bound_id, JsonValue(next)));
    }
    const auto result = controller_.apply_authoring(AuthoringEdit::make_batch(std::move(edits)), editor_catalog(), true);
    if (!result.ok) {
        set_notice(result.error.empty() ? "Could not set the frame range." : result.error, true);
        return false;
    }
    if (result.changed) on_graph_mutated(false);
    return true;
}

void Win32App::run_this_frame(std::string_view node_id, int64_t frame) {
    if (!inline_node_editor_.finish_for_command(*this)) return;
    refresh_backend_state();
    const auto& exec = cached_exec_snap_;
    if (exec.lifecycle != BackendLifecycle::Ready
        || (exec.exec_status != ExecutionStatus::Ready && !(exec.exec_status == ExecutionStatus::Running && exec.frame_preview))
        || (pending_run_.active && (!pending_run_.scoped || !pending_run_.scoped->frame_preview()))) return;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_run() || !set_frame_seek(node_id, frame)) return;
    const uint64_t ticket = maximized_preview_ && maximized_preview_->node_id == node_id ? maximized_view_ticket_ : 0;
    action_run(ScopedRunRequest{{target->part, std::string(node_id)}, false, ticket});
}

void Win32App::read_video_source(std::string_view node_id) {
    if (!inline_node_editor_.finish_for_command(*this)) return;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    if (!index || !can_read_video_source(*index)) return;
    const auto& node = store.nodes()[*index];
    const auto* schema = editor_catalog().find(node.schema_id);
    if (!schema) return;
    const bool own = can_preview_video_source(store, *schema, *index);
    const uint64_t ticket = maximized_preview_ && maximized_preview_->node_id == node_id ? maximized_view_ticket_ : 0;
    action_run(ScopedRunRequest{{BackendRunPartKind::UpTo, node.id}, own, ticket,
        own ? std::nullopt : std::optional<int64_t>{0}});
}

void Win32App::preview_frame_seek(std::string_view node_id, bool preserve_focused_edit) {
    request_frame_seek_preview(node_id, std::nullopt, preserve_focused_edit);
}

bool Win32App::request_frame_seek_preview(std::string_view node_id, std::optional<int64_t> frame,
                                         bool preserve_focused_edit, uint64_t gesture, bool leaving_view) {
    if (cached_exec_snap_.lifecycle != BackendLifecycle::Ready) return false;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(node_id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_seek()) return false;
    if ((!frame || target->part == BackendRunPartKind::Downstream) && !target->can_run()) return false;
    const auto* schema = live_catalog() ? live_catalog()->find(store.nodes()[*index].schema_id) : nullptr;
    if (!schema) return false;
    const bool own = target->part == BackendRunPartKind::Downstream && can_preview_video_source(store, *schema, *index);
    if (target->part == BackendRunPartKind::Downstream && !own && !can_preview_connected_clip(store, *schema, *index)) return false;
    // A leaving source also needs its complete frame because the automatic source key ignores seek values.
    const uint64_t ticket = !leaving_view && maximized_preview_ && maximized_preview_->node_id == node_id
        ? maximized_view_ticket_ : 0;
    const int64_t requested = clamp_seek_frame(frame.value_or(target->frame), target->video);
    ScopedRunRequest request{{BackendRunPartKind::UpTo, std::string(node_id)}, own, ticket, requested};
    request.preserve_focused_edit = preserve_focused_edit;
    request.seek_gesture = gesture != 0 ? gesture : begin_frame_seek_gesture(node_id, ticket, *target);
    request.preview_mode = frame ? BackendPreviewMode::InterimSeek : BackendPreviewMode::TerminalSeek;
    if (!frame && !leaving_view && target->part == BackendRunPartKind::UpTo) {
        request.seek_order = SeekPreviewOrder::TryInterimFirst;
        request.seek_sources = seek_source_ids(store, *target);
    }
    action_run(std::move(request));
    return true;
}

uint64_t Win32App::begin_frame_seek_gesture(std::string_view node_id, uint64_t view_ticket,
                                            const FrameSeekTarget& target) {
    const uint64_t gesture = ++next_frame_seek_gesture_;
    if (pending_run_.active && pending_run_.scoped && pending_run_.scoped->seek_order != SeekPreviewOrder::Single) {
        const auto& release = *pending_run_.scoped;
        const auto& store = controller_.store();
        const uint64_t prior = release.seek_gesture;
        const bool keep_picture = frame_preview_owner_
            && frame_preview_owner_->mode == BackendPreviewMode::InterimSeek
            && frame_preview_owner_->seek_gesture == prior
            && frame_preview_owner_->document_revision == preview_host_.document_revision()
            && frame_preview_owner_->node_id == node_id && frame_preview_owner_->view_ticket == view_ticket
            && release.part.node_id == node_id && release.maximized_view_ticket == view_ticket
            && pending_run_.expected_doc_id == store.document_id()
            && pending_run_.expected_state_token == store.current_state_token()
            && same_seek_sources(release.seek_sources, store, target);
        clear_queued_frame_seek(prior);
        if (keep_picture) {
            // The newer gesture can roll back the visible picture, but the old run cannot
            // settle or fail it. The host disarms unadmitted work without clearing the picture.
            frame_preview_owner_->seek_gesture = gesture;
            frame_preview_owner_->run_revision = 0u;
        } else {
            abandon_frame_seek_preview(prior);
        }
    }
    if (frame_preview_owner_ && frame_preview_owner_->mode != BackendPreviewMode::Ordinary) {
        preview_host_.clear_sized_preview(frame_preview_owner_->node_id);
    }
    return gesture;
}

std::optional<std::vector<uint32_t>> Win32App::frame_seek_preview_sizes(std::string_view node_id) const {
    if (!::IsWindowVisible(hwnd_) || ::IsIconic(hwnd_)) return std::nullopt;
    std::vector<uint32_t> sizes;
    const auto add = [&](double width) {
        const double rounded = std::ceil(width);
        if (rounded > 0.0 && rounded <= std::numeric_limits<uint32_t>::max()) {
            sizes.push_back(static_cast<uint32_t>(rounded));
        }
    };
    if (maximized_preview_ && maximized_preview_->node_id == node_id) {
        const auto layout = modal_preview_viewport_.resolve_layout(preview_modal_.image_rect,
            modal_preview_info_.source_width, modal_preview_info_.source_height, shell_scale());
        add(layout.image_rect.width());
    } else {
        for (const auto& card : inline_cards_) {
            if (card.node_id == node_id && card.pane_visible) add(card.layout.pane.width());
        }
    }
    if (sizes.empty()) return std::nullopt;
    std::ranges::sort(sizes);
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

int64_t Win32App::displayed_frame_seek(std::string_view node_id, int64_t committed) const noexcept {
    return chrome_.seek_draft && chrome_.seek_draft->node == node_id ? chrome_.seek_draft->frame : committed;
}

bool Win32App::step_frame_seek(std::string_view node_id, int64_t frame, bool by_key) {
    if (frame_seek_press_ && frame_seek_press_->control == FrameSeekControl::Slider) return false;
    const std::string id(node_id);
    const auto& store = controller_.store();
    if (frame_seek_steps_ && frame_seek_steps_->node != id) finish_frame_seek_steps();

    const auto index = store.find_node_index(id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_seek()) return false;
    const uint64_t view_ticket = maximized_preview_ && maximized_preview_->node_id == id ? maximized_view_ticket_ : 0u;
    if (frame_seek_steps_ && (frame_seek_steps_->document_id != store.document_id()
        || !same_seek_sources(frame_seek_steps_->sources, store, *target))) drop_frame_seek_steps();
    if (!frame_seek_steps_) {
        auto& steps = frame_seek_steps_.emplace();
        steps.document_id = store.document_id();
        steps.gesture = begin_frame_seek_gesture(id, view_ticket, *target);
        steps.node = id;
        steps.sources = seek_source_ids(store, *target);
    }

    auto& steps = *frame_seek_steps_;
    const int64_t requested = clamp_seek_frame(frame, target->video);
    steps.frame = requested;
    steps.by_key = by_key;
    steps.view_ticket = view_ticket;
    steps.finish_at = by_key ? 0 : ::GetTickCount64() + kFrameSeekStepEndDelayMs;
    if (failed_frame_seek_gesture_ == steps.gesture) failed_frame_seek_gesture_ = 0;
    chrome_.seek_draft = UiChromeState::SeekDraft{id, requested};
    force_present_ = true;
    if (by_key) {
        ::KillTimer(hwnd_, kFrameSeekStepTimer);
    } else if (::SetTimer(hwnd_, kFrameSeekStepTimer, kFrameSeekStepEndDelayMs, nullptr) == 0) {
        finish_frame_seek_steps();
        return true;
    }
    request_frame_seek_preview(id, requested, true, steps.gesture);
    return true;
}

std::optional<Win32App::FrameSeekSteps> Win32App::take_frame_seek_steps() {
    auto steps = std::exchange(frame_seek_steps_, std::nullopt);
    if (!steps) return std::nullopt;
    ::KillTimer(hwnd_, kFrameSeekStepTimer);
    if (chrome_.seek_draft && chrome_.seek_draft->node == steps->node) chrome_.seek_draft.reset();
    clear_queued_frame_seek(steps->gesture);
    force_present_ = true;
    return steps;
}

void Win32App::drop_frame_seek_steps() {
    (void)take_frame_seek_steps();
}

void Win32App::finish_frame_seek_steps(FrameSeekFinish how) {
    const auto steps = take_frame_seek_steps();
    if (!steps || closing_for_render_release_ || destroy_window_called_ || fatal_exit_pending_) return;
    if (steps->document_id == controller_.store().document_id()
        && set_frame_seek(steps->node, steps->frame, steps->sources) && how != FrameSeekFinish::CommitOnly
        && failed_frame_seek_gesture_ != steps->gesture
        && request_frame_seek_preview(steps->node, std::nullopt, true, steps->gesture,
            how == FrameSeekFinish::LeavingView)) return;
    abandon_frame_seek_preview(steps->gesture);
}

void Win32App::finish_frame_seek_steps_for_edit(std::string_view node_id) {
    if (frame_seek_steps_ && frame_seek_steps_->node == node_id) finish_frame_seek_steps();
}

void Win32App::finish_frame_seek_key_steps() {
    if (frame_seek_steps_ && frame_seek_steps_->by_key) finish_frame_seek_steps();
}

void Win32App::clear_queued_frame_seek(uint64_t gesture) {
    if (gesture != 0 && pending_run_.active && pending_run_.scoped && pending_run_.scoped->seek_gesture == gesture) {
        pending_run_ = {};
        refresh_io_status();
    }
}

void Win32App::abandon_frame_seek_preview(uint64_t gesture) {
    if (gesture == 0 || !frame_preview_owner_ || frame_preview_owner_->seek_gesture != gesture
        || frame_preview_owner_->mode != BackendPreviewMode::InterimSeek) return;
    const auto owner = std::exchange(frame_preview_owner_, std::nullopt);
    force_present_ |= preview_host_.restore_sized_preview(owner->node_id, owner->document_revision);
}

void Win32App::fail_frame_seek_gesture(uint64_t gesture) {
    if (gesture == 0) return;
    failed_frame_seek_gesture_ = gesture;
    clear_queued_frame_seek(gesture);
}

bool Win32App::frame_seek_step_timer(UINT_PTR timer) {
    if (timer != kFrameSeekStepTimer) return false;
    if (!frame_seek_steps_ || frame_seek_steps_->by_key) return true;
    const ULONGLONG now = ::GetTickCount64();
    if (now < frame_seek_steps_->finish_at && ::SetTimer(hwnd_, kFrameSeekStepTimer,
            static_cast<UINT>(frame_seek_steps_->finish_at - now), nullptr) != 0) return true;
    finish_frame_seek_steps();
    return true;
}

bool Win32App::frame_seek_key_up(WPARAM key) {
    if (!frame_seek_steps_ || !frame_seek_steps_->by_key) return false;
    if (key != VK_HOME && key != VK_END && key != VK_LEFT && key != VK_RIGHT) return false;
    finish_frame_seek_steps();
    return true;
}

std::unordered_map<std::string, std::vector<ConnectedPreviewInput>> Win32App::capture_connected_preview_sources(
    const BackendRunPayloadResult& payload, bool scoped_run
) const {
    const auto& store = controller_.store();
    const auto& catalog = editor_catalog();
    std::unordered_map<std::string, std::vector<ConnectedPreviewInput>> sources;
    for (const auto& id : payload.runnable_node_ids) {
        const bool reports_seek = payload.seek_outputs.contains(id);
        // Full-run viewer images stay available while their input signatures differ.
        if (!reports_seek && !scoped_run) continue;
        const auto index = store.find_node_index(id);
        if (!index) continue;
        const auto* schema = catalog.find(store.nodes()[*index].schema_id);
        if (!schema || (!reports_seek && !is_seek_viewer(*schema))) continue;
        auto inputs = connected_preview_inputs(store, catalog, *index);
        if (!inputs.empty()) sources.emplace(id, std::move(inputs));
    }
    return sources;
}

uint64_t Win32App::preview_input_signature(size_t node_index) {
    const auto& store = controller_.store();
    const auto& catalog = editor_catalog();
    const std::array key{store.document_id(), store.content_revision(), store.topology_revision(), editor_catalog_rev_};
    if (preview_input_signature_key_ != key) {
        preview_input_signatures_ = preview_input_signatures(store, catalog);
        preview_input_signature_key_ = key;
    }
    return node_index < preview_input_signatures_.size() ? preview_input_signatures_[node_index] : 0u;
}

void Win32App::bind_preview_input_signatures(BackendRunPayloadResult& payload) {
    const auto& store = controller_.store();
    const auto& catalog = editor_catalog();
    for (const auto& id : payload.runnable_node_ids) {
        const auto index = store.find_node_index(id);
        const auto* schema = index ? catalog.find(store.nodes()[*index].schema_id) : nullptr;
        if (schema && has_large_image_output(*schema)) {
            payload.preview_input_signatures.emplace(id, preview_input_signature(*index));
        }
    }
}

void Win32App::discard_changed_connected_previews(std::optional<std::string_view> source) {
    const auto& store = controller_.store();
    std::erase_if(connected_preview_sources_, [&](const auto& entry) {
        const auto& [target, binding] = entry;
        if (source) {
            if (std::ranges::find(binding.inputs, *source, &ConnectedPreviewInput::node_id) == binding.inputs.end())
                return false;
        } else {
            const auto index = store.find_node_index(target);
            if (index && binding.inputs == connected_preview_inputs(store, editor_catalog(), *index)) return false;
        }
        preview_host_.invalidate_source_preview(target);
        if (chrome_.erase_seek_video(target)) force_present_ = true;
        cancel_seeks_for_source_change(target);
        return true;
    });
}

void Win32App::cancel_seeks_for_source_change(std::string_view node) {
    if (frame_seek_steps_ && (frame_seek_steps_->node == node || std::ranges::any_of(
        frame_seek_steps_->sources, [&](const auto& source) { return source.first == node; }))) {
        abandon_frame_seek_preview(frame_seek_steps_->gesture);
        drop_frame_seek_steps();
    }
    if (frame_seek_press_ && (frame_seek_press_->node == node || std::ranges::any_of(
        frame_seek_press_->sources, [&](const auto& source) { return source.first == node; }))) {
        cancel_frame_seek(false);
    }
    if (frame_preview_owner_ && frame_preview_owner_->node_id == node) frame_preview_owner_.reset();
    if (pending_run_.active && pending_run_.scoped && pending_run_.scoped->frame_preview()) {
        const auto& request = *pending_run_.scoped;
        bool uses_source = request.part.node_id == node;
        if (!uses_source && request.preview_mode != BackendPreviewMode::Ordinary) {
            const auto& store = controller_.store();
            const auto index = store.find_node_index(request.part.node_id);
            const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index)
                                      : std::nullopt;
            uses_source = target && std::ranges::any_of(target->sources,
                [&](const FrameSeekSource& source) { return store.nodes()[source.node_index].id == node; });
        }
        if (uses_source) {
            pending_run_ = {};
            refresh_io_status();
        }
    }
}

void Win32App::clear_frame_seek_document() {
    drop_frame_seek_steps();
    clear_automatic_source_previews(/*release_cache=*/true);
    cancel_frame_seek(false);
    for (const auto& [node, video] : chrome_.seek_videos()) {
        (void)video;
        backend_.clear_node_cache(node);
    }
    if (chrome_.clear_seek_videos()) {
        force_present_ = true;
    }
    chrome_.clear_preview_failures();
    frame_preview_owner_.reset();
    connected_preview_sources_.clear();
    preview_input_signatures_.clear();
    preview_input_signature_key_ = {};
    chrome_.focused_seek_node.clear();
    chrome_.seek_draft.reset();
    if (chrome_.inline_invalid_number && chrome_.inline_invalid_number->input_id < 0) chrome_.inline_invalid_number.reset();
}

FrameSeekControlLayout Win32App::frame_seek_layout(std::string_view node_id) {
    if (maximized_preview_) {
        return maximized_preview_->node_id == node_id ? maximized_frame_seek_.controls : FrameSeekControlLayout{};
    }
    const auto index = controller_.store().find_node_index(node_id);
    const auto& geometry = synced_scene_geometry();
    if (!index || *index >= geometry.nodes().size()) return {};
    return project_frame_seek_controls(geometry.nodes()[*index], canvas_screen_viewport());
}

preview::PaneRect Win32App::frame_seek_bounds() const noexcept {
    return maximized_preview_ ? preview_modal_.outer_rect : canvas_bounds();
}

float Win32App::frame_seek_scale() const noexcept {
    return maximized_preview_ ? shell_scale() : static_cast<float>(canvas_screen_viewport().zoom);
}

bool Win32App::frame_seek_thumb_at(const NodeRecord& node, const preview::PaneRect& track, float x, float y,
    const FrameSeekTarget* known_target) {
    const float zoom = frame_seek_scale();
    const auto& store = controller_.store();
    if (node.is_locked || !store.envelope().can_edit_and_save() || !slider_thumb_may_hit(track, zoom, x, y)) return false;

    const auto hit = [&](int64_t committed, int64_t last_frame, bool dragging) {
        if (last_frame < 1) return false;
        const double fraction = static_cast<double>(displayed_frame_seek(node.id, committed)) / static_cast<double>(last_frame);
        return hit_slider_thumb(track, fraction, zoom, dragging, x, y);
    };
    if (const auto& press = frame_seek_press_;
        press && press->document_id == store.document_id() && press->node == node.id
        && press->control == FrameSeekControl::Slider && !press->scrub_picture) {
        return hit(press->scrub_start_frame, press->last_frame, true);
    }

    std::optional<FrameSeekTarget> inspected;
    if (!known_target) {
        const auto index = store.find_node_index(node.id);
        if (!index) return false;
        inspected = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index);
        if (!inspected) return false;
        known_target = &*inspected;
    }
    return known_target->can_seek() && hit(known_target->frame, known_target->video->frame_count - 1, false);
}

void Win32App::layout_maximized_frame_seek(const preview::PaneRect& bounds, float scale) {
    maximized_frame_seek_ = {};
    if (!maximized_preview_) return;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(maximized_preview_->node_id);
    const auto* schema = index ? editor_catalog().find(store.nodes()[*index].schema_id) : nullptr;
    const auto seek = schema ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!seek) return;
    if (seek->part == BackendRunPartKind::Downstream) {
        const auto output = std::ranges::find_if(schema->outputs, [](const OutputSchema& candidate) {
            return candidate.kind == "large-image";
        });
        if (output == schema->outputs.end() || output->id != maximized_output_choice_) return;
    }
    const auto& state = synced_scene_geometry().card_state(*index);
    maximized_frame_seek_ = layout_maximized_frame_seek_controls(bounds, scale, store, *index,
        *schema, state, *seek, chrome_);
}

void Win32App::append_maximized_frame_seek(FrameScene& scene, float scale) {
    if (!maximized_preview_ || !maximized_frame_seek_.controls.slider.valid()) return;
    const auto& store = controller_.store();
    const auto index = store.find_node_index(maximized_preview_->node_id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target) return;
    append_maximized_frame_seek_controls(scene, font_atlas_, maximized_frame_seek_, *target, chrome_, cached_exec_snap_,
        store, editor_catalog(), *index, can_read_video_source(*index), scale);
}

bool Win32App::frame_seek_mouse_down(size_t index, float x, float y) {
    const auto& store = controller_.store();
    if (index >= store.nodes().size()) return false;
    const auto& node = store.nodes()[index];
    const auto layout = frame_seek_layout(node.id);
    if (!layout.slider.valid()) return false;
    const bool modal = maximized_preview_.has_value();
    const bool scrub_picture = modal && (::GetKeyState(VK_MENU) & 0x8000)
        && modal_preview_info_.has_image && preview_modal_.image_rect.contains(x, y);
    auto target = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), index);
    if (!target) return false;
    const bool read = should_read_video_source(*target, cached_exec_snap_.lifecycle) && can_read_video_source(index);
    auto control = scrub_picture ? FrameSeekControl::Slider : layout.hit(x, y, read);
    if (control == FrameSeekControl::None && frame_seek_thumb_at(node, layout.slider, x, y, &*target)) {
        control = FrameSeekControl::Slider;
    }
    if (control == FrameSeekControl::None) return false;
    if (!modal && hit_test_port(synced_scene_geometry(), store, canvas_screen_viewport(), x, y, canvas_hit_height())) return false;
    if (!target->can_seek() && control != FrameSeekControl::Read) return true;

    chrome_.focused_seek_node = node.id;
    force_present_ = true;
    if (control == FrameSeekControl::Number) {
        const auto edit = small_number_edit_bounds(layout.number, frame_seek_scale());
        const bool step = x > edit.x1;
        const int direction = step ? (y <= layout.number.center_y() ? 1 : -1) : 0;
        inline_node_editor_.begin_frame_seek_number(*this, node.id, layout.number,
            displayed_frame_seek(node.id, target->frame), direction);
        return true;
    }
    if (control == FrameSeekControl::Slider && target->video->frame_count < 2) return true;
    const std::string node_id = node.id;
    if (control == FrameSeekControl::Slider && frame_seek_steps_ && frame_seek_steps_->node != node_id) {
        finish_frame_seek_steps();
        const auto current = store.find_node_index(node_id);
        target = current ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *current) : std::nullopt;
        if (!target || !target->can_seek() || target->video->frame_count < 2) return true;
    }
    frame_seek_press_ = FrameSeekPress{store.document_id(), node_id, control};
    auto& press = *frame_seek_press_;
    press.track = layout.slider;
    press.scrub_picture = scrub_picture;
    press.scrub_start_x = x;
    press.scrub_start_frame = displayed_frame_seek(node_id, target->frame);
    if (target->video) press.last_frame = target->video->frame_count - 1;
    ::SetCapture(hwnd_);
    if (::GetCapture() != hwnd_) {
        frame_seek_press_.reset();
        return true;
    }
    if (control == FrameSeekControl::Slider) {
        if (scrub_picture) suppress_next_alt_menu_ = true;
        press.sources = seek_source_ids(store, *target);
        if (const auto steps = take_frame_seek_steps()) {
            // The drag replaces the pending steps for this bar and commits only once.
            press.gesture = steps->gesture;
            if (failed_frame_seek_gesture_ == press.gesture) failed_frame_seek_gesture_ = 0;
            chrome_.seek_draft = UiChromeState::SeekDraft{node_id, press.scrub_start_frame};
        } else {
            const uint64_t view_ticket = maximized_preview_ && maximized_preview_->node_id == node_id ? maximized_view_ticket_ : 0u;
            press.gesture = begin_frame_seek_gesture(node_id, view_ticket, *target);
            if (frame_preview_owner_ && frame_preview_owner_->seek_gesture == press.gesture) {
                // A press without movement still owns the superseded release's final frame.
                chrome_.seek_draft = UiChromeState::SeekDraft{node_id, press.scrub_start_frame};
            }
        }
    }
    return frame_seek_pointer(x, y, false);
}

bool Win32App::frame_seek_pointer(float x, float y, bool release) {
    if (!frame_seek_press_) return false;
    const auto& current_press = *frame_seek_press_;
    if (current_press.control == FrameSeekControl::Slider) {
        const auto& track = current_press.track;
        const double offset = static_cast<double>(x - current_press.scrub_start_x) / (4.0 * frame_seek_scale());
        const auto frame = current_press.scrub_picture
            ? std::clamp(current_press.scrub_start_frame + static_cast<int64_t>(offset), int64_t{0}, current_press.last_frame)
            : round_seek_frame(std::clamp(static_cast<double>((x - track.x0) / track.width()), 0.0, 1.0)
                * static_cast<double>(current_press.last_frame));
        const bool changed = displayed_frame_seek(current_press.node, current_press.scrub_start_frame) != frame;
        if (changed) {
            chrome_.seek_draft = UiChromeState::SeekDraft{current_press.node, frame};
            force_present_ = true;
        }
        if (release) {
            cancel_frame_seek(true, FrameSeekFinish::Preview);
        } else if (changed && failed_frame_seek_gesture_ != current_press.gesture) {
            request_frame_seek_preview(current_press.node, frame, true, current_press.gesture);
        }
        return true;
    }
    if (!release) return true;
    const auto press = current_press;
    const auto& store = controller_.store();
    const auto index = store.document_id() == press.document_id ? store.find_node_index(press.node) : std::nullopt;
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target) {
        cancel_frame_seek(false);
        return true;
    }
    const auto layout = frame_seek_layout(press.node);
    const bool read = should_read_video_source(*target, cached_exec_snap_.lifecycle) && can_read_video_source(*index);
    cancel_frame_seek(false);
    if (!frame_seek_bounds().contains(x, y) || layout.hit(x, y, read) != press.control) return true;
    execute_frame_seek_control(press.node, press.control, *target, layout);
    return true;
}

bool Win32App::execute_frame_seek_control(std::string_view node_id, FrameSeekControl control,
                                         const FrameSeekTarget& target, const FrameSeekControlLayout& layout,
                                         bool by_key) {
    if (control == FrameSeekControl::Read) {
        read_video_source(node_id);
        return true;
    }
    if (!target.can_seek()) return false;
    const int64_t current = displayed_frame_seek(node_id, target.frame);
    switch (control) {
        case FrameSeekControl::Number:
            return inline_node_editor_.begin_frame_seek_number(*this, std::string(node_id), layout.number, current);
        case FrameSeekControl::Run: run_this_frame(node_id, current); break;
        case FrameSeekControl::SetStart:
        case FrameSeekControl::SetEnd:
            set_frame_seek_range_end(node_id, current, control == FrameSeekControl::SetStart);
            break;
        case FrameSeekControl::None:
        case FrameSeekControl::Slider:
        case FrameSeekControl::Read: return false;
        default: return step_frame_seek(node_id,
            frame_after_control(target, current, control, maximized_preview_.has_value()), by_key);
    }
    return true;
}

bool Win32App::frame_seek_key(WPARAM key, bool shift) {
    if (key == VK_ESCAPE && frame_seek_press_) {
        cancel_frame_seek(false);
        return true;
    }
    if (frame_seek_press_) return false;
    FrameSeekControl control = FrameSeekControl::None;
    switch (key) {
        case VK_HOME: control = FrameSeekControl::First; break;
        case VK_END: control = FrameSeekControl::Last; break;
        case VK_LEFT: control = shift ? FrameSeekControl::BackSecond : FrameSeekControl::Prev; break;
        case VK_RIGHT: control = shift ? FrameSeekControl::ForwardSecond : FrameSeekControl::Next; break;
        case VK_TAB: control = FrameSeekControl::Number; break;
        default: return false;
    }
    const auto& store = controller_.store();
    const auto id = maximized_preview_ ? maximized_preview_->node_id : chrome_.focused_seek_node;
    if (id.empty()) return false;
    const auto index = store.find_node_index(id);
    const auto target = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (!target || !target->can_seek()) return false;
    const auto layout = frame_seek_layout(id);
    if (!layout.number.valid()) return false;
    return execute_frame_seek_control(id, control, *target, layout, true);
}

bool Win32App::frame_seek_wheel(float x, float y, int delta) {
    if (!maximized_preview_ || !maximized_frame_seek_.controls.slider.valid()
        || !maximized_frame_seek_.controls.slider.contains(x, y)) {
        return false;
    }
    const auto& store = controller_.store();
    const auto id = maximized_preview_->node_id;
    const auto index = store.find_node_index(id);
    const auto seek = index ? inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index) : std::nullopt;
    if (delta != 0 && seek && seek->can_seek()) {
        const int64_t current = displayed_frame_seek(id, seek->frame);
        step_frame_seek(id, frame_after_control(*seek, current,
            delta < 0 ? FrameSeekControl::Next : FrameSeekControl::Prev, true));
    }
    return true;
}

bool Win32App::show_frame_seek_context_menu(float x, float y) {
    if (!frame_seek_bounds().contains(x, y)) return false;
    const auto& store = controller_.store();
    const auto index = maximized_preview_ ? store.find_node_index(maximized_preview_->node_id)
        : canvas_node_at(x, y);
    if (!index) return false;
    const auto& node = store.nodes()[*index];
    const auto layout = frame_seek_layout(node.id);
    auto control = layout.hit(x, y, false);
    if (control == FrameSeekControl::None && frame_seek_thumb_at(node, layout.slider, x, y)) {
        control = FrameSeekControl::Slider;
    }
    if (control != FrameSeekControl::Slider && control != FrameSeekControl::Number) return false;
    if (!maximized_preview_ && hit_test_port(synced_scene_geometry(), store, canvas_screen_viewport(), x, y, canvas_hit_height())) {
        return false;
    }

    POINT screen = maximized_viewer_presented_point(x, y);
    ::ClientToScreen(hwnd_, &screen);
    return show_frame_seek_context_menu_for_node(node.id, screen);
}

bool Win32App::show_frame_seek_context_menu_for_node(std::string_view node_id, POINT screen) {
    if (!frame_seek_layout(node_id).slider.valid()) return false;
    const std::string id(node_id);
    const auto& store = controller_.store();
    const auto index = store.find_node_index(id);
    if (!index) return false;
    const auto target = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *index);
    if (!target) return false;

    enum : UINT { Copy = 1, Paste, CopyOverride };
    const bool has_override = target->part == BackendRunPartKind::Downstream
        && !target->sources.empty() && target->sources.front().input != nullptr;
    std::vector<StockContextMenuItem> menu{
        graph_context_item(Copy, "inputs.number.copyText", "Copy Number", "MdContentCopy"),
        graph_context_item(Paste, "inputs.number.paste", "Paste", "MdContentPaste", target->can_seek()),
    };
    if (has_override) {
        menu.emplace_back();
        menu.push_back(graph_context_item(CopyOverride, "inputs.copyInputOverrideId", "Copy Input Override Id",
            "MdContentCopy", is_uuid_string(id)));
    }

    const uint64_t doc = store.document_id();
    const bool was_maximized = maximized_preview_.has_value();
    clear_input_hint();
    const UINT choice = track_graph_context_menu(screen, menu);
    if (!choice || store.document_id() != doc || closing_for_render_release_
        || destroy_window_called_ || fatal_exit_pending_) return true;
    if (was_maximized && (!maximized_preview_ || maximized_preview_->node_id != id)) return true;

    const auto current_index = store.find_node_index(id);
    if (!current_index) return true;
    if (choice == Copy) {
        const auto current = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *current_index);
        if (!current) return true;
        if (!write_clipboard_text(hwnd_, std::to_wstring(displayed_frame_seek(id, current->frame)))) {
            set_notice("Could not access the Windows clipboard.", true);
        }
    } else if (choice == Paste) {
        if (const auto frame = pasted_frame_number(hwnd_); frame && set_frame_seek(id, *frame)) {
            if (chrome_.inline_invalid_number && chrome_.inline_invalid_number->document_id == doc
                && chrome_.inline_invalid_number->node_id == id && chrome_.inline_invalid_number->input_id < 0) {
                chrome_.inline_invalid_number.reset();
                force_present_ = true;
            }
            preview_frame_seek(id);
        }
    } else if (choice == CopyOverride && is_uuid_string(id)) {
        const auto current = inspect_frame_seek(store, editor_catalog(), chrome_.seek_videos(), *current_index);
        if (!current || current->part != BackendRunPartKind::Downstream
            || current->sources.empty() || !current->sources.front().input) return true;
        const auto override_id = "#" + id + ":" + std::to_string(current->sources.front().input->id);
        if (!write_clipboard_text(hwnd_, decode_utf8_to_utf16_checked(override_id).utf16)) {
            set_notice("Could not access the Windows clipboard.", true);
        }
    }
    return true;
}

void Win32App::cancel_frame_seek(bool commit, FrameSeekFinish finish) {
    const auto press = std::exchange(frame_seek_press_, std::nullopt);
    if (!press) return;
    auto draft = press->control == FrameSeekControl::Slider
        ? std::exchange(chrome_.seek_draft, std::nullopt) : std::nullopt;
    clear_queued_frame_seek(press->gesture);
    if (::GetCapture() == hwnd_) ::ReleaseCapture();
    force_present_ = true;
    if (commit && draft && draft->node == press->node && press->document_id == controller_.store().document_id()
        && !closing_for_render_release_ && !destroy_window_called_ && !fatal_exit_pending_
        && set_frame_seek(draft->node, draft->frame, press->sources) && finish != FrameSeekFinish::CommitOnly
        && failed_frame_seek_gesture_ != press->gesture
        && request_frame_seek_preview(draft->node, std::nullopt, true, press->gesture,
            finish == FrameSeekFinish::LeavingView)) return;
    abandon_frame_seek_preview(press->gesture);
}

} // namespace cn::app
