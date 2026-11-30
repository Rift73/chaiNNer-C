#pragma once

#include "core/backend_json.hpp"

#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace cn::app {

struct SeekVideo {
    int64_t frame_count = 0;
    double fps = 0.0;
    std::optional<std::string> source_file = std::nullopt;
    bool operator==(const SeekVideo&) const noexcept = default;
};

using SeekVideos = std::unordered_map<std::string, SeekVideo>;

struct FrameSeekSource {
    size_t node_index = 0;
    const InputSchema* input = nullptr;
};

struct FrameSeekTarget {
    BackendRunPartKind part = BackendRunPartKind::UpTo;
    // The source itself, or the movable ancestor bars in document order.
    std::vector<FrameSeekSource> sources;
    std::optional<SeekVideo> video;
    int64_t frame = 0;
    bool locked = false;
    bool connected = false;
    bool blocked_by_full_loop = false;

    bool can_seek() const noexcept { return video.has_value() && !locked && !connected; }
    bool can_run() const noexcept { return can_seek() && !blocked_by_full_loop; }
};

const InputSchema* find_video_seek_input(const NodeSchema& schema) noexcept;
const InputSchema* find_source_file_input(const NodeSchema& schema) noexcept;
std::optional<std::string> effective_source_file(const GraphStore& store, const SchemaCatalog& catalog, size_t node);
bool supports_automatic_source_preview(const NodeSchema& schema);
bool can_automatically_preview_source(const GraphStore& store, const NodeSchema& schema, size_t node);
bool is_seek_viewer(const NodeSchema& schema) noexcept;
bool has_large_image_output(const NodeSchema& schema) noexcept;
bool can_preview_video_source(const GraphStore& store, const NodeSchema& schema, size_t index);
bool can_preview_connected_clip(const GraphStore& store, const NodeSchema& schema, size_t index);
bool has_connected_input(const GraphStore& store, size_t node_index, int input_id);
std::string source_preview_inputs(const NodeSchema& schema, const NodeRecord& node);

// Document-local display signatures for the saved inputs or their connected producers.
// Zero indicates a node whose dependency chain could not be resolved.
std::vector<uint64_t> preview_input_signatures(const GraphStore& store, const SchemaCatalog& catalog);

struct ConnectedPreviewInput {
    std::string node_id;
    std::string schema_id;
    std::string inputs;
    bool disabled = false;
    bool passthrough = false;
    std::vector<std::tuple<int, std::string, int>> incoming;
    bool operator==(const ConnectedPreviewInput&) const = default;
};

std::vector<ConnectedPreviewInput> connected_preview_inputs(
    const GraphStore& store, const SchemaCatalog& catalog, size_t node_index);

std::optional<SeekVideo> read_seek_video(const JsonValue& broadcast, int count_output, int fps_output);
int64_t clamp_seek_frame(int64_t frame, const std::optional<SeekVideo>& video) noexcept;
int64_t round_seek_frame(double frame) noexcept;
std::string format_seek_timecode(int64_t frame, double fps);

std::optional<FrameSeekTarget> inspect_frame_seek(
    const GraphStore& store, const SchemaCatalog& catalog, const SeekVideos& videos, size_t target
);

// Applies the stock one-frame range to every unwired seek bar. Values already persisted by
// the pressed source or the viewer's movable bars take precedence through their saved inputs.
std::vector<BackendInputOverride> one_frame_run_overrides(
    const GraphStore& store, const SchemaCatalog& catalog, const SeekVideos& videos
);
void append_frame_range(std::vector<BackendInputOverride>& out, const std::string& node,
    const InputSchema& seek, int64_t frame);

} // namespace cn::app
