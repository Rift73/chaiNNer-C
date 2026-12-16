#include "core/frame_run.hpp"

#include "authoring/input_values.hpp"
#include "core/connection_types.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <limits>
#include <unordered_set>

namespace cn::app {
namespace {

std::vector<size_t> upstream_nodes(const GraphStore& store, size_t target) {
    const auto& topology = store.topology_index();
    std::unordered_set<size_t> reached{target};
    std::vector<size_t> pending{target};
    std::vector<size_t> upstream;
    while (!pending.empty()) {
        const size_t at = pending.back();
        pending.pop_back();
        for (uint32_t edge = topology.in_offset[at]; edge < topology.in_offset[at + 1]; ++edge) {
            const auto source = topology.edge_source_node[topology.in_edges[edge]];
            if (source == GraphTopologyIndex::kInvalidNodeIndex || !reached.insert(source).second) continue;
            pending.push_back(source);
            upstream.push_back(source);
        }
    }
    std::sort(upstream.begin(), upstream.end());
    return upstream;
}

int64_t saved_seek_frame(const NodeRecord& node, const InputSchema& input) {
    const JsonValue* value = node.input_data.find(std::to_string(input.id));
    if (value && value->is_number()) return round_seek_frame(value->as_number());
    return input.has_default && input.default_value.is_number() ? round_seek_frame(input.default_value.as_number()) : 0;
}

std::optional<SeekVideo> node_video(const SeekVideos& videos, const NodeRecord& node) {
    const auto found = videos.find(node.id);
    return found == videos.end() ? std::nullopt : std::optional<SeekVideo>{found->second};
}

std::optional<double> numeric_output(const JsonValue& types, int id) {
    const auto* expr = types.find(std::to_string(id));
    if (!expr) return std::nullopt;
    const auto* kind = expr->find("type");
    const auto* value = kind && kind->is_string() && kind->as_string() == "numeric-literal"
        ? expr->find("value") : expr;
    if (!value || !value->is_number() || !std::isfinite(value->as_number())) return std::nullopt;
    return value->as_number();
}

// The frame starts of "frameMs": the milliseconds from each frame's start to the next one's joined by commas, a run
// of k equal steps d written d*k. None unless it gives exactly frame_count starts; it stops at the first step past
// frame_count, and allocates by what it has read, never by frame_count.
std::shared_ptr<const std::vector<int64_t>> parse_frame_ms(std::string_view text, int64_t frame_count) {
    std::vector<std::pair<int64_t, int64_t>> runs;
    int64_t starts_read = 1;
    const char* at = text.data();
    const char* const end = at + text.size();
    while (at != end) {
        int64_t step = 0;
        int64_t count = 1;
        auto read = std::from_chars(at, end, step);
        if (read.ec != std::errc{} || step < 0) return nullptr;
        if (read.ptr != end && *read.ptr == '*') {
            read = std::from_chars(read.ptr + 1, end, count);
            if (read.ec != std::errc{} || count < 1) return nullptr;
        }
        if (count > frame_count - starts_read) return nullptr;
        starts_read += count;
        runs.emplace_back(step, count);
        at = read.ptr;
        if (at != end && (*at != ',' || ++at == end)) return nullptr;
    }
    if (starts_read != frame_count) return nullptr;
    auto starts = std::make_shared<std::vector<int64_t>>();
    starts->reserve(static_cast<size_t>(starts_read));
    starts->push_back(0);
    for (const auto& [step, count] : runs) {
        for (int64_t i = 0; i < count; ++i) starts->push_back(starts->back() + step);
    }
    return starts;
}

// The FPS output's frame starts: its data's "frameTimes" key, with "frameMs" the first time a run sends them.
std::shared_ptr<const std::vector<int64_t>> frame_ms_table(const JsonValue& broadcast, int fps_output,
                                                           int64_t frame_count, SeekFrameTimes& known) {
    const auto* data = broadcast.find("data");
    const auto* fps = data && data->is_object() ? data->find(std::to_string(fps_output)) : nullptr;
    const auto* key = fps && fps->is_object() ? fps->find("frameTimes") : nullptr;
    if (!key || !key->is_string()) {
        known = {};
        return nullptr;
    }
    if (const auto* steps = fps->find("frameMs")) {
        known = {key->as_string(), steps->is_string() ? parse_frame_ms(steps->as_string(), frame_count) : nullptr};
    } else if (known.key != key->as_string()) {
        return nullptr;
    }
    const bool fits = known.frame_ms && static_cast<int64_t>(known.frame_ms->size()) == frame_count;
    return fits ? known.frame_ms : nullptr;
}

} // namespace

const InputSchema* find_video_seek_input(const NodeSchema& schema) noexcept {
    const auto first = std::find_if(schema.inputs.begin(), schema.inputs.end(), [](const InputSchema& input) {
        return input.kind == "video-seek";
    });
    if (first == schema.inputs.end() || !first->seek_frames_input_id || !first->seek_in_input_id
        || !first->seek_out_input_id || !first->seek_frame_count_output_id || !first->seek_fps_output_id) return nullptr;
    return &*first;
}

const InputSchema* find_source_file_input(const NodeSchema& schema) noexcept {
    const InputSchema* first = nullptr;
    for (const auto& input : schema.inputs) {
        if (input.kind != "file") continue;
        if (input.primary_input) return &input;
        if (!first) first = &input;
    }
    return first;
}

std::optional<std::string> effective_source_file(const GraphStore& store, const SchemaCatalog& catalog, size_t index) {
    const auto& node = store.nodes()[index];
    const auto* schema = catalog.find(node.schema_id);
    const auto* file = schema ? find_source_file_input(*schema) : nullptr;
    if (!file) return std::nullopt;
    if (has_connected_input(store, index, file->id)) {
        const auto typed = ConnectionTypes(store, catalog).assigned_input(index, file->id);
        const auto path = typed.string_literal();
        return path ? std::string(*path) : std::string{};
    }
    const auto* value = resolve_effective_input_value(*schema, node.input_data, file->id);
    return value ? value->as_string() : std::string{};
}

bool is_seek_viewer(const NodeSchema& schema) noexcept {
    unsigned images = 0;
    for (const auto& output : schema.outputs) {
        if (output.kind == "large-image" && ++images == 2) return true;
    }
    return false;
}

bool supports_automatic_source_preview(const NodeSchema& schema) {
    // Individual execution supports functions and generators. Leave output-less sinks
    // to an explicit chain run, even if a saved graph supplies their input by value.
    return schema.has_side_effects && !schema.outputs.empty()
        && (schema.kind == "regularNode" || schema.kind == "generator")
        && std::ranges::none_of(schema.inputs, [](const auto& input) { return input.kind == "static"; });
}

bool has_large_image_output(const NodeSchema& schema) noexcept {
    return std::ranges::any_of(schema.outputs, [](const OutputSchema& output) { return output.kind == "large-image"; });
}

// useRunNode.ts runs a valid automatic node whether it is disabled or skipped: its preview shows either way.
bool can_automatically_preview_source(const GraphStore& store, const NodeSchema& schema, size_t index) {
    if (!store.envelope().can_run() || !supports_automatic_source_preview(schema)) return false;
    const auto& topology = store.topology_index();
    return topology.in_offset[index] == topology.in_offset[index + 1];
}

bool can_preview_video_source(const GraphStore& store, const NodeSchema& schema, size_t index) {
    const auto& node = store.nodes()[index];
    if (node.is_disabled || !schema.has_side_effects || schema.kind != "generator"
        || !find_video_seek_input(schema) || !store.envelope().can_run()) return false;
    const auto& topology = store.topology_index();
    if (topology.in_offset[index] != topology.in_offset[index + 1]) return false;
    return std::ranges::all_of(schema.inputs, [&](const InputSchema& input) {
        if (input.kind != "file" || input.optional) return true;
        const auto* value = resolve_effective_input_value(schema, node.input_data, input.id);
        return value && value->is_string() && !value->as_string().empty();
    });
}

bool can_preview_connected_clip(const GraphStore& store, const NodeSchema& schema, size_t index) {
    if (schema.schema_id != "chainner:vapoursynth:clip_frames" || store.nodes()[index].is_disabled
        || !store.envelope().can_run()) return false;
    const auto* seek = find_video_seek_input(schema);
    return seek && !has_connected_input(store, index, seek->id) && has_connected_input(store, index, 0);
}

bool has_connected_input(const GraphStore& store, size_t node_index, int input_id) {
    const auto& topology = store.topology_index();
    for (uint32_t i = topology.in_offset[node_index]; i < topology.in_offset[node_index + 1]; ++i) {
        if (store.edges()[topology.in_edges[i]].target_input_id == input_id) return true;
    }
    return false;
}

std::string source_preview_inputs(const NodeSchema& schema, const NodeRecord& node) {
    JsonValue values = JsonValue::make_array();
    const auto* seek = find_video_seek_input(schema);
    for (const auto& input : schema.inputs) {
        // Frame controls select a different picture of the same source.
        if (seek && (input.id == seek->id || input.id == seek->seek_frames_input_id
            || input.id == seek->seek_in_input_id || input.id == seek->seek_out_input_id)) continue;
        const auto* value = resolve_effective_input_value(schema, node.input_data, input.id);
        values.as_array().push_back(value ? *value : JsonValue{});
    }
    return values.stringify_js();
}

std::vector<uint64_t> preview_input_signatures(const GraphStore& store, const SchemaCatalog& catalog) {
    const auto& nodes = store.nodes();
    const auto& edges = store.edges();
    const auto& graph = store.topology_index();
    std::vector<uint64_t> signatures(nodes.size());
    std::vector<uint32_t> pending_edges(nodes.size());
    std::vector<uint32_t> ready;
    ready.reserve(nodes.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        for (uint32_t e = graph.in_offset[i]; e < graph.in_offset[i + 1u]; ++e) {
            if (graph.edge_source_node[graph.in_edges[e]] != GraphTopologyIndex::kInvalidNodeIndex) {
                ++pending_edges[i];
            }
        }
        if (!pending_edges[i]) ready.push_back(static_cast<uint32_t>(i));
    }

    std::unordered_map<int, uint32_t> connected;
    for (size_t cursor = 0; cursor < ready.size(); ++cursor) {
        const auto index = ready[cursor];
        const auto& node = nodes[index];
        connected.clear();
        for (uint32_t i = graph.in_offset[index]; i < graph.in_offset[index + 1u]; ++i) {
            const auto edge = graph.in_edges[i];
            const auto source = graph.edge_source_node[edge];
            if (source != GraphTopologyIndex::kInvalidNodeIndex) {
                connected.insert_or_assign(edges[edge].target_input_id, source);
            }
        }

        uint64_t hash = 14695981039346656037ULL;
        const auto byte = [&](uint8_t value) { hash = (hash ^ value) * 1099511628211ULL; };
        const auto number = [&](uint64_t value) {
            for (unsigned shift = 0; shift < 64u; shift += 8u) byte(static_cast<uint8_t>(value >> shift));
        };
        const auto text = [&](std::string_view value) {
            number(value.size());
            for (const unsigned char c : value) byte(c);
        };

        text(node.schema_id);
        byte(node.is_passthrough ? 1u : 0u);
        bool known = true;
        if (const auto* schema = catalog.find(node.schema_id)) {
            for (size_t i = 0; i < schema->inputs.size(); ++i) {
                const auto& input = schema->inputs[i];
                const auto source = connected.find(input.id);
                if (source != connected.end()) {
                    // Stock hashes the source node's value, indexed by the target input,
                    // including when several inputs share the same upstream node.
                    const auto upstream = signatures[source->second];
                    known &= upstream != 0u;
                    byte(1);
                    number(upstream);
                    continue;
                }
                const auto* value = i < schema->input_id_keys.size()
                    ? node.input_data.find(schema->input_id_keys[i]) : node.input_data.find(std::to_string(input.id));
                if (value && !value->is_null()) {
                    byte(2);
                    // Stock hashes String(value) for an unwired input, excluding the hidden value of a wired field.
                    if (value->is_string()) text(value->as_string());
                    else text(value->stringify_js());
                } else {
                    byte(0);
                }
            }
        } else if (is_breakpoint_node(node) && connected.size() == 1u) {
            const auto upstream = signatures[connected.begin()->second];
            known = upstream != 0u;
            number(upstream);
        } else {
            known = false;
        }
        if (known) signatures[index] = hash ? hash : 1u;

        for (uint32_t i = graph.out_offset[index]; i < graph.out_offset[index + 1u]; ++i) {
            const auto target = graph.edge_target_node[graph.out_edges[i]];
            if (target != GraphTopologyIndex::kInvalidNodeIndex && --pending_edges[target] == 0u) {
                ready.push_back(target);
            }
        }
    }
    return signatures;
}

std::vector<ConnectedPreviewInput> connected_preview_inputs(
    const GraphStore& store, const SchemaCatalog& catalog, size_t node_index
) {
    auto upstream = upstream_nodes(store, node_index);
    if (upstream.empty()) return {};
    upstream.push_back(node_index);
    const auto& graph = store.topology_index();
    std::vector<ConnectedPreviewInput> result;
    result.reserve(upstream.size());
    for (const auto index : upstream) {
        const auto& node = store.nodes()[index];
        const auto* schema = catalog.find(node.schema_id);
        if (!schema) return {};
        auto& record = result.emplace_back();
        record.node_id = node.id;
        record.schema_id = node.schema_id;
        record.inputs = source_preview_inputs(*schema, node);
        record.disabled = node.is_disabled;
        record.passthrough = node.is_passthrough;
        for (uint32_t i = graph.in_offset[index]; i < graph.in_offset[index + 1]; ++i) {
            const auto& edge = store.edges()[graph.in_edges[i]];
            record.incoming.emplace_back(edge.target_input_id, edge.source, edge.source_output_id);
        }
        std::ranges::sort(record.incoming);
    }
    std::ranges::sort(result, {}, &ConnectedPreviewInput::node_id);
    return result;
}

std::optional<SeekVideo> read_seek_video(const JsonValue& broadcast, int count_output, int fps_output,
                                         SeekFrameTimes& known) {
    const auto* types = broadcast.find("types");
    if (!types || !types->is_object()) return std::nullopt;
    const auto count = numeric_output(*types, count_output);
    const auto fps = numeric_output(*types, fps_output);
    if (!count || !fps || *count < 1.0 || *fps < 0.0) return std::nullopt;
    SeekVideo video{round_seek_frame(*count), *fps};
    video.frame_ms = frame_ms_table(broadcast, fps_output, video.frame_count, known);
    return video;
}

bool SeekVideo::operator==(const SeekVideo& other) const noexcept {
    const bool same_times = frame_ms == other.frame_ms
        || (frame_ms && other.frame_ms && *frame_ms == *other.frame_ms);
    return frame_count == other.frame_count && fps == other.fps && source_file == other.source_file && same_times;
}

std::optional<int64_t> seek_frame_ms(const SeekVideo& video, int64_t frame) noexcept {
    if (video.frame_ms) {
        return (*video.frame_ms)[static_cast<size_t>(std::clamp(frame, int64_t{0}, video.frame_count - 1))];
    }
    if (!(video.fps > 0.0)) return std::nullopt;
    const double time_ms = std::round(static_cast<double>(frame) / video.fps * 1000.0);
    if (!std::isfinite(time_ms) || time_ms >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
        return std::nullopt;
    }
    return static_cast<int64_t>(time_ms);
}

int64_t seek_second_step(const SeekVideo& video, int64_t frame, bool forward) noexcept {
    if (!video.frame_ms) {
        const int64_t skip = std::max(int64_t{1}, round_seek_frame(video.fps));
        return forward ? frame + skip : frame - skip;
    }
    const auto& starts = *video.frame_ms;
    const int64_t current = std::clamp(frame, int64_t{0}, video.frame_count - 1);
    const int64_t target = starts[static_cast<size_t>(current)] + (forward ? 1000 : -1000);
    // The frame on screen at the target time: the last one that starts at or before it.
    const int64_t shown = std::upper_bound(starts.begin(), starts.end(), target) - starts.begin() - 1;
    return forward ? std::max(shown, current + 1) : std::min(shown, current - 1);
}

int64_t clamp_seek_frame(int64_t frame, const std::optional<SeekVideo>& video) noexcept {
    const int64_t last = video ? std::max(int64_t{0}, video->frame_count - 1) : std::numeric_limits<int64_t>::max();
    return std::clamp(frame, int64_t{0}, last);
}

int64_t round_seek_frame(double frame) noexcept {
    // A chaiNNer number is an IEEE 754 double; keep intentional integer values exact.
    constexpr double last_exact_frame = 9'007'199'254'740'991.0;
    if (!std::isfinite(frame)) return 0;
    return static_cast<int64_t>(std::round(std::clamp(frame, 0.0, last_exact_frame)));
}

std::string format_seek_timecode(int64_t frame, const SeekVideo& video) {
    const auto time_ms = seek_frame_ms(video, frame);
    if (!time_ms) return {};
    const int64_t ms = *time_ms;
    char buffer[48];
    std::snprintf(buffer, sizeof(buffer), "%lld:%02lld:%02lld.%03lld",
        static_cast<long long>(ms / 3'600'000), static_cast<long long>(ms / 60'000 % 60),
        static_cast<long long>(ms / 1000 % 60), static_cast<long long>(ms % 1000));
    return buffer;
}

std::optional<FrameSeekTarget> inspect_frame_seek(
    const GraphStore& store, const SchemaCatalog& catalog, const SeekVideos& videos, size_t target
) {
    if (target >= store.nodes().size()) return std::nullopt;
    const auto& node = store.nodes()[target];
    const auto* schema = catalog.find(node.schema_id);
    if (!schema) return std::nullopt;

    FrameSeekTarget result;
    result.locked = node.is_locked || !store.envelope().can_edit_and_save();
    if (const auto* seek = find_video_seek_input(*schema)) {
        result.connected = has_connected_input(store, target, seek->id);
        result.part = BackendRunPartKind::Downstream;
        result.sources.push_back({target, seek});
        result.video = node_video(videos, node);
    } else if (is_seek_viewer(*schema)) {
        for (const auto index : upstream_nodes(store, target)) {
            const auto& source = store.nodes()[index];
            const auto* source_schema = catalog.find(source.schema_id);
            if (!source_schema) continue;
            const auto* seek = find_video_seek_input(*source_schema);
            const bool has_own_frame = seek && !has_connected_input(store, index, seek->id);
            if (source_schema->kind == "generator" && !has_own_frame) result.blocked_by_full_loop = true;
            if (!has_own_frame || source.is_locked) continue;
            result.sources.push_back({index, seek});
            if (const auto known = node_video(videos, source)) {
                if (result.video) result.video->frame_count = std::min(result.video->frame_count, known->frame_count);
                else result.video = known;
            }
        }
    }
    if (result.sources.empty()) return std::nullopt;
    const auto& first = result.sources.front();
    result.frame = clamp_seek_frame(saved_seek_frame(store.nodes()[first.node_index], *first.input), result.video);
    return result;
}

std::vector<BackendInputOverride> one_frame_run_overrides(
    const GraphStore& store, const SchemaCatalog& catalog, const SeekVideos& videos
) {
    std::vector<BackendInputOverride> overrides;
    for (size_t i = 0; i < store.nodes().size(); ++i) {
        const auto& node = store.nodes()[i];
        const auto* schema = catalog.find(node.schema_id);
        const auto* seek = schema ? find_video_seek_input(*schema) : nullptr;
        if (!seek || has_connected_input(store, i, seek->id)) continue;
        const int64_t frame = clamp_seek_frame(saved_seek_frame(node, *seek), node_video(videos, node));
        append_frame_range(overrides, node.id, *seek, frame);
    }
    return overrides;
}

void append_frame_range(std::vector<BackendInputOverride>& out, const std::string& node,
    const InputSchema& seek, int64_t frame
) {
    out.push_back({node, *seek.seek_frames_input_id, JsonValue("range")});
    out.push_back({node, *seek.seek_in_input_id, JsonValue(frame)});
    out.push_back({node, *seek.seek_out_input_id, JsonValue(frame)});
}

} // namespace cn::app
