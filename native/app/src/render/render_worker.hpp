#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "preview/preview_types.hpp"
#include "preview/preview_viewport.hpp"
#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cn::app {

enum class RenderEventKind : uint8_t {
    Ready,
    InitFailed,
    NonFatalError,
    FatalError,
    SurfaceReleased,
    ViewportCaptured,
};

struct RenderEvent {
    RenderEventKind kind = RenderEventKind::Ready;
    std::string message; // device name for Ready; diagnostic text for errors
    uint32_t max_preview_texture_dimension = 4096u; // populated on Ready

    // Populated on ViewportCaptured
    uint64_t capture_request_id = 0;
    bool capture_ok = false;
    uint32_t capture_width = 0;
    uint32_t capture_height = 0;
    std::vector<uint8_t> capture_bgra_pixels;
};

struct ViewportCaptureRequest {
    uint64_t request_id = 0;
    uint32_t total_width = 0;
    uint32_t total_height = 0;
    std::vector<OffscreenCaptureTile> tiles;
};

enum class PreviewTextureOpKind : uint8_t {
    None,
    Clear,
    Upload,
};

// Per-slot preview texture state transition moved from UI to RenderWorker.
// Generation is a monotonic UI counter; Clear retires the active GPU texture and Upload
// replaces it on the render owner thread without blocking the UI pump.
struct PreviewTextureUpdate {
    PreviewTextureOpKind kind = PreviewTextureOpKind::None;
    uint64_t generation = 0;
    std::optional<preview::DecodedPreviewImage> image;
};

using PreviewTextureUpdates = std::vector<PreviewTextureUpdate>;
bool has_preview_updates(const PreviewTextureUpdates& updates) noexcept;

// Atomic scene and texture updates. Each scene draw expects a particular slot generation.
struct RenderFrameSubmission {
    FrameScene scene;
    PreviewTextureUpdates preview_updates;
    uint64_t frame_seq = 0; // optional monotonic UI submission sequence for presentation confirmation
};

// Dedicated single-owner Vulkan render thread off the Win32 UI message pump.
// Owns the sole VulkanRenderer instance exclusively on its worker thread (initialization,
// WSI surface/swapchain lifecycle, font atlas upload, preview texture upload/clear,
// presentation, and full teardown).
// UI thread publishes complete FrameScenes and preview texture updates into bounded 1-slot
// latest-wins mailboxes without waiting on GPU work or prior presentation, coalesces resize
// notifications, and consumes value-typed RenderEvents via posted wakeups (no raw pointer payloads).
class RenderWorker {
public:
    using NotifyCallback = std::function<void()>;

    RenderWorker() = default;
    ~RenderWorker();
    RenderWorker(const RenderWorker&) = delete;
    RenderWorker& operator=(const RenderWorker&) = delete;

    void set_notify_callback(NotifyCallback cb);

    // Starts the render owner thread for a live HWND.
    // Must be called at most once; `atlas` pixels are moved for initial GPU upload and freed right after.
    // The optional software manifest selects the private CPU driver for the worker's lifetime.
    // Optional `fonts_dir` names the private bundled fonts folder (<exe_dir>/resources/fonts when empty).
    bool start(
        HWND hwnd,
        uint32_t initial_width,
        uint32_t initial_height,
        FontAtlas atlas,
        std::optional<std::filesystem::path> software_icd_manifest,
        std::filesystem::path fonts_dir = {}
    );

    // Nonblocking coalesced resize notification from Win32 WM_SIZE.
    // Drops any stale or zero-size pending FrameScene outside locks while preserving any
    // unconsumed PreviewTextureUpdate.
    void notify_resize(uint32_t width, uint32_t height, bool display_changed = false);

    // Coalesced monitor/settings change for the next onscreen present. The UI submits the scene.
    void notify_text_display_settings_changed();

    // Nonblocking atomic publish into the bounded 1-slot latest-wins FrameScene + preview
    // mailbox (never waits on GPU/present).
    // Any PreviewTextureUpdate (Upload or Clear) is preserved even if a subsequent FrameScene
    // without a texture update replaces the pending scene, or if the scene itself is dropped
    // due to stale resize or zero-size/minimized state.
    // Any replaced or dropped FrameScene / DecodedPreviewImage is destroyed outside locks.
    // Returns true if `scene` was accepted into the frame mailbox.
    bool submit_frame(RenderFrameSubmission submission);

    // Nonblocking publish of a standalone preview Upload or Clear (used while minimized or
    // during startup before Ready so texture clears/uploads are never lost).
    // Any replaced/dropped DecodedPreviewImage is destroyed outside locks.
    void submit_preview_updates(PreviewTextureUpdates updates);

    // Nonblocking single-slot publish of an offscreen viewport export capture request rendered
    // on the single Vulkan owner thread. Returns false if shutting down or a capture is already queued.
    bool submit_viewport_capture(ViewportCaptureRequest request);

    // Nonblocking shutdown request: drops pending frames/uploads, wakes the render thread to
    // destroy Vulkan device/swapchain/surface, emits SurfaceReleased, and exits.
    // Must be called while HWND is still alive and dispatching Win32 messages.
    void request_shutdown();

    // Joins the render thread. Call ONLY after SurfaceReleased has been observed or the UI
    // pump has completed pumping until is_surface_released() is true.
    void join();

    // Drains queued value-typed render events on the UI thread.
    std::vector<RenderEvent> take_events();

    bool is_started() const noexcept {
        return started_.load(std::memory_order_acquire);
    }
    bool is_surface_released() const noexcept {
        return surface_released_.load(std::memory_order_acquire);
    }
    // Highest monotonic UI `frame_seq` that reached PresentStatus::Presented on the owner thread.
    uint64_t last_presented_frame_seq() const noexcept {
        return last_presented_frame_seq_.load(std::memory_order_acquire);
    }
    struct PresentedViewer {
        uint64_t frame_seq;
        MaximizedViewerPose pose;
        bool composed;
    };
    std::optional<PresentedViewer> last_presented_viewer();

    // The UI requests a coalesced wake only while advancing foreground motion.
    void set_present_wake_enabled(bool enabled) noexcept {
        present_wake_enabled_.store(enabled, std::memory_order_release);
    }

private:
    struct StartParams {
        HWND hwnd = nullptr;
        FontAtlas atlas;
        std::optional<std::filesystem::path> software_icd_manifest;
        std::filesystem::path fonts_dir;
        std::shared_ptr<const std::atomic<bool>> stop_signal;
    };

    void worker_loop(StartParams params);
    void merge_preview_updates_locked(
        PreviewTextureUpdates& incoming,
        PreviewTextureUpdates& out_discarded
    );
    void push_event(RenderEvent ev);
    void finish_and_mark_surface_released(
        bool has_terminal_event,
        RenderEventKind terminal_kind,
        std::string terminal_message
    );
    void notify_ui();

    mutable std::mutex notify_mutex_;
    NotifyCallback notify_cb_;
    std::atomic<bool> notify_pending_{false};
    std::atomic<bool> present_wake_enabled_{false};

    std::mutex events_mutex_;
    std::vector<RenderEvent> events_;

    std::mutex mailbox_mutex_;
    std::condition_variable mailbox_cv_;
    bool shutdown_requested_ = false;
    bool terminal_error_ = false;
    bool resize_dirty_ = false;
    bool text_display_settings_dirty_ = false;
    uint32_t latest_resize_w_ = 0;
    uint32_t latest_resize_h_ = 0;
    uint64_t latest_resize_seq_ = 0;

    // Bounded 1-slot latest-wins scene mailbox.
    bool has_pending_scene_ = false;
    uint64_t pending_scene_resize_seq_ = 0;
    uint64_t pending_scene_frame_seq_ = 0;
    FrameScene pending_scene_;
    // Latest texture transition per slot survives scene replacement and minimize.
    PreviewTextureUpdates pending_preview_updates_;

    // Bounded 1-slot offscreen viewport capture request (rendered on the Vulkan owner thread).
    std::optional<ViewportCaptureRequest> pending_capture_;

    std::atomic<bool> started_{false};
    std::atomic<bool> surface_released_{false};
    std::atomic<uint64_t> last_presented_frame_seq_{0};
    std::optional<PresentedViewer> last_presented_viewer_; // Protected by mailbox_mutex_.
    // Shared stop flag read by VulkanRenderer on the owner thread to cancel WSI waits promptly
    // without exposing any raw VulkanRenderer pointer or invoking Vulkan from the UI thread.
    std::shared_ptr<std::atomic<bool>> stop_signal_;

    std::mutex thread_mutex_;
    std::thread worker_thread_;
};

} // namespace cn::app
