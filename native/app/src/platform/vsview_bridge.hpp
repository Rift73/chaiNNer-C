#pragma once

#include "render/render_worker.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

namespace cn::app {

enum class VsviewMode : uint32_t {
    Starting = 0, Embedded = 1, Maximized = 2, Standalone = 3, Failed = 4,
    Missing, InUse, NoSlot,
};

enum class VsviewInputKind : int32_t {
    Move = 1, Down, Up, Double, Wheel, KeyDown, KeyUp, Maximize, Embed, ReleaseFocus, Text,
};

struct VsviewInput {
    VsviewInputKind kind;
    int32_t x = 0;
    int32_t y = 0;
    int32_t value = 0;
    int32_t modifiers = 0;
    int32_t text = 0;
    int32_t reserved[2]{};
};

struct VsviewState {
    VsviewMode mode = VsviewMode::Missing;
    uint32_t producer_pid = 0;
    uint32_t texture_slot = 0;
    uint64_t generation = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    int32_t frame = -1;
    int32_t output = -1;
    bool viewer_popup = false;

    bool has_picture() const noexcept { return mode == VsviewMode::Embedded && width && height; }
    bool can_toggle() const noexcept { return mode == VsviewMode::Embedded || mode == VsviewMode::Maximized; }
    bool operator==(const VsviewState&) const noexcept = default;
};

struct VsviewRequest {
    const std::string& node_id;
    bool visible;
};

// The detached viewer owns the mapping and its lifetime. The editor only holds a
// short lease while the graph contains the node. Polling and input never wait on Qt.
class VsviewBridge {
public:
    VsviewBridge();
    ~VsviewBridge();
    VsviewBridge(const VsviewBridge&) = delete;
    VsviewBridge& operator=(const VsviewBridge&) = delete;

    bool refresh_display_color(HWND window, bool poll_active_hdr = false);
    void set_storage_dir(const std::filesystem::path& storage);
    bool synchronize(std::span<const VsviewRequest> requests, PreviewTextureUpdates& updates);
    bool poll(HWND editor, bool draw_enabled, bool frames_only, PreviewTextureUpdates& updates);
    UINT service_interval_ms() const noexcept;
    void detach() noexcept;

    const VsviewState* state(const std::string& node_id) const;
    bool send(const std::string& node_id, VsviewInput input);

private:
    struct Channel;
    void clear_picture(Channel& channel, PreviewTextureUpdates& updates);
    void poll_channel(Channel& channel, HWND editor, bool draw_enabled, bool frames_only, PreviewTextureUpdates& updates);

    std::filesystem::path directory_;
    std::unordered_map<std::string, std::unique_ptr<Channel>> channels_;
    float sdr_white_ = 1.0f;
    bool hdr_display_ = false;
    uint64_t next_color_check_ = 0;
    uint64_t watch_revision_ = 0;
    uint64_t next_generation_ = 0;
};

} // namespace cn::app
