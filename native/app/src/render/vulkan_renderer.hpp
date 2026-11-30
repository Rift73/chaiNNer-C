#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "preview/vulkan_preview_renderer.hpp"
#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"
#include "render/text_shaper.hpp"
#include "render/vulkan_dispatch.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cn::app {

// Outcome of one VulkanRenderer::present_frame_ex() attempt so a dedicated Vulkan owner thread
// can distinguish a genuine image presentation from transient WSI retries, minimized skips,
// interruptible shutdown cancellation, non-fatal preview errors, and fatal device errors.
enum class PresentStatus : uint8_t {
    Presented,        // Image legally rendered and queued for presentation
    RetryNeeded,      // Transient WSI timeout/not-ready/out-of-date/suboptimal resize; retain newest frame & retry
    SkippedMinimized, // Surface or window extent is 0x0 (minimized/offscreen); nothing presented, non-fatal
    Cancelled,        // Interrupted by request_stop() between WSI operations
    PreviewError,     // Non-fatal preview lazy-init/upload error before acquire; main UI remains usable
    FatalError,       // Unrecoverable Vulkan device/surface error (has_fatal_error() == true)
};

struct OffscreenCaptureResult {
    bool ok = false;
    bool cancelled = false;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> bgra_pixels; // tightly packed top-down 32bpp BGRA8 (opaque alpha)
    std::string error;
};

// Minimal Vulkan 1.1 renderer for Win32 surface.
//
// Threading & lifecycle contract (single Vulkan owner):
//   - All Vulkan-calling methods (initialize, present_frame_ex, present_frame, upload_preview_image,
//     clear_preview_image, reap_retired_resources, shutdown) must be invoked ONLY on the single
//     Vulkan owner thread.
//   - notify_resize(), request_stop(), clear_stop(), and is_stop_requested() are lock-free atomics
//     safe to call from the Win32 UI thread to signal resize or interrupt pending WSI retries.
//   - shutdown() destroys all active and retired swapchains, preview resources, VkDevice,
//     VkSurfaceKHR, and VkInstance; it MUST finish on the owner thread BEFORE DestroyWindow(hwnd).
class VulkanRenderer {
public:
    static constexpr uint64_t kDefaultAcquireTimeoutNs = 50'000'000ULL;   // 50 ms finite acquire bound
    static constexpr uint64_t kDefaultFenceWaitTimeoutNs = 50'000'000ULL; // 50 ms finite fence-wait bound

    VulkanRenderer() = default;
    ~VulkanRenderer();
    VulkanRenderer(const VulkanRenderer&) = delete;
    VulkanRenderer& operator=(const VulkanRenderer&) = delete;

    bool initialize(
        HWND hwnd,
        uint32_t width,
        uint32_t height,
        const FontAtlas& atlas,
        std::string& out_error,
        const std::optional<std::filesystem::path>& software_icd_manifest,
        const std::filesystem::path& fonts_dir = {}
    );

    // One-shot concise diagnostic warning for non-fatal DirectWrite / bundled font / shaped
    // text atlas degradation (returns empty once consumed; owner-thread only).
    std::string take_nonfatal_warning();
    // Invalidate the active monitor's Windows font settings on the Vulkan owner thread.
    void invalidate_text_display_settings() noexcept;

    // Thread-safe atomic controls (safe from UI thread while owner thread drives Vulkan).
    void notify_resize(uint32_t width, uint32_t height) noexcept;
    // Attaches a shared stop flag owned by RenderWorker so UI shutdown requests can interrupt
    // WSI waits cleanly without holding any raw VulkanRenderer pointer or calling Vulkan on UI.
    void set_stop_signal(std::shared_ptr<const std::atomic<bool>> external_stop) noexcept;
    void request_stop() noexcept;
    void clear_stop() noexcept;
    bool is_stop_requested() const noexcept {
        return stop_requested_.load(std::memory_order_acquire)
            || (external_stop_ && external_stop_->load(std::memory_order_acquire));
    }

    // Primary owner-thread presentation entry point with finite acquire/fence timeouts,
    // interruptible shutdown, deferred swapchain retirement, and explicit retryable status.
    PresentStatus present_frame_ex(
        const FrameScene& scene,
        const preview::PreviewDrawParams* preview_draw,
        std::string& out_error,
        uint64_t acquire_timeout_ns = kDefaultAcquireTimeoutNs,
        bool* viewer_composition_skipped = nullptr
    );

    // Backwards-compatible bool wrappers (bounded retry on transient WSI states).
    bool present_frame(const FrameScene& scene, std::string& out_error);
    bool present_frame(
        const FrameScene& scene,
        const preview::PreviewDrawParams* preview_draw,
        std::string& out_error
    );

    // Non-blocking owner-thread maintenance: reaps completed retired swapchains, present fences,
    // acquire fences, and preview resources while idle or minimized (never stalls GPU).
    void reap_retired_resources() noexcept;

    // Owner-thread guidance for RenderWorker to advance deferred swapchain retirement without
    // idle redraws, busy polling, or speculative cap-based destruction.
    enum class RetirementFollowup : uint8_t {
        None,              // No retired resources awaiting retirement work
        WaitReap,          // Submitted preview or WSI fences can release retired resources
        PresentProofFrame, // Legacy 1.1 WSI only: present bounded proof frame to reach image reacquire
    };
    RetirementFollowup retirement_followup() const noexcept;
    uint32_t fallback_proof_frame_budget() const noexcept;
    uint64_t active_swapchain_generation_id() const noexcept {
        return active_swapchain_.has_value() ? active_swapchain_->id : 0u;
    }

    // Owner-thread teardown: waits on pending acquire/present fences and drains GPU work before
    // destroying swapchains, device, surface, and instance. Must complete BEFORE DestroyWindow(hwnd).
    void shutdown();

    // Owner-thread offscreen tiled capture using the existing graphics pipelines and active GPU
    // preview texture without touching the live swapchain or WSI state.
    OffscreenCaptureResult render_offscreen_tiles_bgra8(
        uint32_t total_width,
        uint32_t total_height,
        const std::vector<OffscreenCaptureTile>& tiles
    );

    // Preview texture integration sharing this Vulkan device, swapchain, frames in flight, and render pass.
    // Preview GPU pipeline/resources are created lazily on first upload (zero allocations while idle).
    uint32_t max_preview_texture_dimension() const noexcept { return max_image_dimension_2d_; }
    bool upload_preview_image(
        preview::DecodedPreviewImage image, uint64_t generation, std::string& out_error,
        uint32_t texture_slot = 0u);
    bool upload_preview_image(preview::DecodedPreviewImage image, std::string& out_error);
    void clear_preview_image(uint32_t texture_slot = 0u);
    bool has_preview_image(uint32_t texture_slot = 0u) const noexcept;
    // Generation of the preview texture actually live/staged on this renderer (0 if none or failed).
    uint64_t preview_generation(uint32_t texture_slot = 0u) const noexcept;

    bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    bool has_fatal_error() const noexcept { return fatal_error_; }
    bool uses_swapchain_maintenance1() const noexcept { return swapchain_maint_mode_ != SwapchainMaintMode::None; }
    size_t retired_swapchain_count() const noexcept { return retired_swapchains_.size(); }
    std::string device_name() const { return device_name_; }

private:
    static constexpr uint32_t kMaxFramesInFlight = 2;
    static constexpr size_t kMaxRetiredSwapchainsFallback = 4u;
    static constexpr size_t kMaxRetiredSwapchainsMaint1 = 8u;
    static constexpr size_t kMaxPooledPresentSync = 16u;

    enum class SwapchainMaintMode : uint8_t {
        None, // Pure Vulkan 1.1 fallback (no maintenance1 present fences)
        Ext,  // VK_EXT_swapchain_maintenance1 + VK_EXT_surface_maintenance1
        Khr,  // VK_KHR_swapchain_maintenance1 + VK_KHR_surface_maintenance1
    };

    enum class RecreateOutcome : uint8_t {
        Ready,
        RetryNeeded,
        Minimized,
        Cancelled,
        FatalError,
    };

    enum class AcquireFenceState : uint8_t {
        Idle,     // Unsignaled and ready to pass to vkAcquireNextImageKHR
        Pending,  // Passed to a succeeded vkAcquireNextImageKHR; awaiting WSI signal
        Signaled, // Confirmed VK_SUCCESS; must vkResetFences before reuse
    };

    struct ViewerImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkExtent2D extent{};
    };

    struct ViewerFrame {
        std::array<ViewerImage, preview::VulkanPreviewRenderer::kCompositionSamplesPerFrame> images;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkBuffer staging = VK_NULL_HANDLE;
        VkDeviceMemory staging_memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize capacity = 0;
    };

    struct FrameSync {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore image_available = VK_NULL_HANDLE;
        VkFence acquire_fence = VK_NULL_HANDLE;
        AcquireFenceState acquire_state = AcquireFenceState::Idle;
        VkFence in_flight = VK_NULL_HANDLE;
        bool submitted = false;
        VkBuffer upload_buffer = VK_NULL_HANDLE;
        VkDeviceMemory upload_memory = VK_NULL_HANDLE;
        void* upload_mapped = nullptr;
        VkDeviceSize upload_capacity = 0;
        // Fence-coherent per-in-flight-frame lazy staging buffer for shaped R8 text tile copies.
        VkBuffer text_staging_buffer = VK_NULL_HANDLE;
        VkDeviceMemory text_staging_memory = VK_NULL_HANDLE;
        void* text_staging_mapped = nullptr;
        VkDeviceSize text_staging_capacity = 0;
        ViewerFrame viewer;
    };

    struct ShapedTextKey {
        std::string text;
        int32_t px_eighths = 0;
        int32_t max_w_px = -1;
        int32_t win_x0 = 0;
        int32_t win_x1 = 0;
        uint8_t font_role = 0;
        uint16_t weight = 400;
        uint8_t style = 0;
        uint8_t ellipsis = 0;
        uint8_t coverage_preblend = 0; // raw or one of eight ink-luminance masks
        int16_t subpixel_level = 0; // negative for BGR, zero for grayscale
        uint16_t subpixel_ink = 0; // three quantized RGB channels for LCD mask preblending

        bool operator==(const ShapedTextKey& o) const noexcept {
            return px_eighths == o.px_eighths
                && max_w_px == o.max_w_px
                && win_x0 == o.win_x0
                && win_x1 == o.win_x1
                && font_role == o.font_role
                && weight == o.weight
                && style == o.style
                && ellipsis == o.ellipsis
                && coverage_preblend == o.coverage_preblend
                && subpixel_level == o.subpixel_level
                && subpixel_ink == o.subpixel_ink
                && text == o.text;
        }
    };

    struct ShapedTextKeyHash {
        static void mix(size_t& h, uint64_t v) noexcept {
            h ^= static_cast<size_t>(v + 0x9e3779b97f4a7c15ULL
                + (static_cast<uint64_t>(h) << 6u) + (static_cast<uint64_t>(h) >> 2u));
        }

        size_t with_text(const ShapedTextKey& k, std::string_view text) const noexcept {
            size_t h = std::hash<std::string_view>{}(text);
            mix(h, static_cast<uint32_t>(k.px_eighths));
            mix(h, static_cast<uint32_t>(k.max_w_px));
            mix(h, static_cast<uint32_t>(k.win_x0));
            mix(h, static_cast<uint32_t>(k.win_x1));
            mix(h, (static_cast<uint64_t>(static_cast<uint16_t>(k.subpixel_level)) << 16u) | k.subpixel_ink);
            mix(h, (static_cast<uint64_t>(k.coverage_preblend) << 40u)
                | (static_cast<uint64_t>(k.weight) << 24u)
                | (static_cast<uint64_t>(k.font_role) << 16u)
                | (static_cast<uint64_t>(k.style) << 8u)
                | static_cast<uint64_t>(k.ellipsis));
            return h;
        }

        size_t operator()(const ShapedTextKey& k) const noexcept { return with_text(k, k.text); }
    };

    struct ShapedTextCacheEntry {
        uint32_t width = 0;
        uint32_t height = 0;
        float u0 = 0.0f;
        float v0 = 0.0f;
        float u1 = 0.0f;
        float v1 = 0.0f;
        float offset_x = 0.0f;
        float offset_y = 0.0f;
        float advance_width = 0.0f;
        bool clipped = false;
    };

    struct PendingPresent {
        VkFence fence = VK_NULL_HANDLE;
        VkSemaphore render_finished = VK_NULL_HANDLE;
    };

    // Self-contained resource bundle for one swapchain generation (active or retired oldSwapchain).
    struct SwapchainGeneration {
        uint64_t id = 0;
        VkSwapchainKHR swapchain = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_B8G8R8A8_UNORM;
        VkColorSpaceKHR color_space = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        VkExtent2D extent{};
        std::vector<VkImage> images;
        std::vector<VkImageView> views;
        std::vector<VkFramebuffer> framebuffers;
        // Vulkan 1.1 fallback: 1 render_finished semaphore per swapchain image (per Khronos
        // swapchain_semaphore_reuse guide; destroyed only with this swapchain generation).
        std::vector<VkSemaphore> image_render_finished;
        // Semaphores signaled by graphics_queue_ whose vkQueuePresentKHR failed with OOM before
        // enqueueing; destroyed strictly once graphics_slot_mask == 0 (never waited via present fence).
        std::vector<VkSemaphore> orphaned_signaled_semaphores;
        // True for image i once vkQueuePresentKHR succeeded (VK_SUCCESS / VK_SUBOPTIMAL_KHR) for i.
        std::vector<bool> image_presented_once;
        std::vector<uint32_t> image_last_graphics_slot;
        // Bitmask of frames_[slot] with uncompleted graphics_queue_ submits touching this generation.
        // Tracked strictly on graphics_queue_ fences (never assumes graphics_queue_ == present_queue_).
        uint32_t graphics_slot_mask = 0;
        // Bitmask of frames_[slot] whose vkAcquireNextImageKHR succeeded on this generation and
        // whose acquire_fence has not yet been host-observed signaled VK_SUCCESS.
        uint32_t acquire_slot_mask = 0;
        // Vulkan 1.1 fallback: bitmask of frames_[slot] whose acquire_fence (or graphics fence
        // waiting on frame.image_available) proves re-acquisition of an image with
        // image_presented_once[i] == true. Once either fence signals VK_SUCCESS, earlier
        // generations (id < this->id) may legally retire once their graphics_slot_mask == 0.
        uint32_t reacquire_proof_acquire_slot_mask = 0;
        uint32_t reacquire_proof_slot_mask = 0;
        // Maintenance1 path: ONLY spec-proven enqueued presentations (SUCCESS, SUBOPTIMAL,
        // OUT_OF_DATE, SURFACE_LOST, FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) whose present fence
        // is guaranteed by Khronos spec to signal.
        std::vector<PendingPresent> pending_presents;
        // Maintenance1 path: terminal uncertain or DEVICE_LOST presentations whose enqueue is
        // NOT guaranteed by spec; NEVER waited on with UINT64_MAX — retained through device
        // teardown after vkDeviceWaitIdle / device loss.
        std::vector<PendingPresent> uncertain_presents;
        // True if any vkQueuePresentKHR enqueued a present wait on this generation.
        bool had_present_enqueue = false;
        // True if any vkQueuePresentKHR failed with a terminal uncertain/device-lost outcome
        // (keeps generation retained until final device teardown).
        bool had_uncertain_present = false;
        // True once views & framebuffers have already been destroyed after graphics_slot_mask == 0.
        bool graphics_resources_destroyed = false;
    };

    static uint64_t pack_size(uint32_t w, uint32_t h) noexcept {
        return (static_cast<uint64_t>(w) << 32u) | static_cast<uint64_t>(h);
    }
    void load_desired_size(uint32_t& out_w, uint32_t& out_h) const noexcept {
        const uint64_t packed = desired_size_packed_.load(std::memory_order_acquire);
        out_w = static_cast<uint32_t>(packed >> 32u);
        out_h = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    }

    bool create_instance(std::string& out_error);
    bool pick_physical_device(std::string& out_error);
    bool create_device(std::string& out_error);
    RecreateOutcome recreate_swapchain_internal(bool initial, std::string& out_error);
    bool create_render_pass(std::string& out_error);
    bool create_color_pass(VkImageLayout final_layout, VkRenderPass& pass) const noexcept;
    bool create_framebuffers_for(SwapchainGeneration& gen, std::string& out_error);
    bool create_command_pool_and_sync(std::string& out_error);
    bool upload_font_atlas(const FontAtlas& atlas, std::string& out_error);
    bool create_pipelines(std::string& out_error);
    void destroy_main_pipelines() noexcept;
    bool rebuild_render_pass_and_pipelines(VkFormat new_format, std::string& out_error);
    bool ensure_preview_renderer_initialized(std::string& out_error);
    struct SceneBufferOffsets {
        VkDeviceSize edge, canvas_rect, canvas_glyph, canvas_fallback, canvas_shaped;
        VkDeviceSize chrome_rect, chrome_glyph, chrome_fallback, chrome_shaped, end;
    };
    SceneBufferOffsets scene_buffer_offsets(const FrameScene& scene) const noexcept;
    void write_scene_vertices(const FrameScene& scene, const SceneBufferOffsets& offsets, void* mapped) const;
    bool record_shaped_text_uploads(VkCommandBuffer cmd, const FrameSync& frame);
    bool prepare_scene_previews(uint32_t frame_slot, std::string& error);
    bool record_scene_uploads(VkCommandBuffer cmd, uint32_t frame_slot, std::string& error);
    void commit_scene_uploads() noexcept;
    void record_grid(VkCommandBuffer cmd, VkRect2D clip, VkExtent2D viewport, const GridPushConstants& grid);
    enum class SceneSection { All, Editor, Viewer };
    bool record_scene(VkCommandBuffer cmd, uint32_t frame_slot, VkBuffer buffer, VkExtent2D extent,
                      const FrameScene& scene, const SceneBufferOffsets& offsets,
                      const preview::PreviewDrawParams* dock_preview, std::string& error,
                      SceneSection section = SceneSection::All, bool canvas_subpixel_text = false);
    bool prepare_viewer_frame(FrameSync& frame, VkExtent2D extent, const MaximizedViewerComposition& viewer);
    bool ensure_viewer_image(ViewerImage& image, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage);
    void destroy_viewer_image(ViewerImage& image) noexcept;
    void destroy_viewer_frame(ViewerFrame& viewer) noexcept;
    void retire_viewer_frames() noexcept;
    void record_viewer_uploads(const FrameSync& frame, const MaximizedViewerComposition& viewer);
    void record_viewer_composite(const FrameSync& frame, VkExtent2D extent,
                                 const MaximizedViewerComposition& viewer);


    void mark_graphics_slot_completed(uint32_t slot_index) noexcept;
    void mark_acquire_slot_signaled(uint32_t slot_index) noexcept;
    void poll_graphics_fences() noexcept;
    void destroy_generation_graphics_resources(SwapchainGeneration& gen) noexcept;
    void destroy_swapchain_generation(SwapchainGeneration& gen, bool recycle_to_pools) noexcept;
    bool acquire_present_sync(VkFence& out_fence, VkSemaphore& out_sem, std::string& out_error);
    void recycle_present_fence(VkFence fence, bool is_signaled) noexcept;
    void recycle_present_semaphore(VkSemaphore sem) noexcept;
    void poll_generation_presents(SwapchainGeneration& gen) noexcept;
    void reap_retired_swapchains(bool try_wait_for_cap) noexcept;

    bool find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props, uint32_t& out_index) const noexcept;
    bool create_buffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags props,
        VkBuffer& out_buf,
        VkDeviceMemory& out_mem,
        std::string& out_error
    ) const;
    bool ensure_upload_capacity(FrameSync& frame, VkDeviceSize required, std::string& out_error);
    bool ensure_text_staging_capacity(FrameSync& frame, VkDeviceSize required, std::string& out_error);
    bool ensure_shaped_text_atlas(std::string& out_error);
    void rollback_uncommitted_shaped_text() noexcept;
    void commit_shaped_text_frame(bool had_copies) noexcept;
    void record_nonfatal_text_warning_once(std::string msg);
    void emit_fallback_ascii_run(const TextRun& run, std::vector<GlyphInstance>& out_glyphs) const;
    // Updates canvas_subpixels to the mode actually packed for drawing.
    bool prepare_shaped_text_for_frame(
        const FrameScene& scene,
        uint32_t frame_slot,
        std::string& out_fatal_error,
        TextShaper::SubpixelParams& canvas_subpixels
    );
    VkShaderModule create_shader_module(const uint8_t* spv_bytes, size_t spv_size) const;

    HWND hwnd_ = nullptr;
    std::atomic<uint64_t> desired_size_packed_{0};
    std::atomic<bool> framebuffer_resized_{false};
    std::atomic<bool> stop_requested_{false};
    std::shared_ptr<const std::atomic<bool>> external_stop_;

    VulkanDispatch api_;
    bool software_only_ = false;
    bool has_swapchain_colorspace_ = false;
    float hdr_sdr_white_ = 0.0f;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t graphics_family_ = 0;
    uint32_t present_family_ = 0;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    VkQueue present_queue_ = VK_NULL_HANDLE;
    std::string device_name_;

    bool has_surface_maint1_khr_ = false;
    bool has_surface_maint1_ext_ = false;
    SwapchainMaintMode swapchain_maint_mode_ = SwapchainMaintMode::None;

    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    VkFormat render_pass_format_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapchain_extent_{};
    bool fatal_error_ = false;
    bool device_lost_ = false;

    uint64_t next_swapchain_gen_id_ = 0;
    uint64_t fallback_proven_generation_id_ = 0;
    bool storm_extent_tracking_ = false;
    VkExtent2D storm_last_extent_{};
    std::chrono::steady_clock::time_point storm_extent_stable_since_{};
    std::optional<SwapchainGeneration> active_swapchain_;
    std::deque<SwapchainGeneration> retired_swapchains_;
    std::vector<VkFence> free_present_fences_;
    std::vector<VkSemaphore> free_present_semaphores_;

    VkRenderPass render_pass_ = VK_NULL_HANDLE;
    VkRenderPass viewer_pass_ = VK_NULL_HANDLE;
    bool viewer_frames_retiring_ = false;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;

    VkImage font_image_ = VK_NULL_HANDLE;
    VkDeviceMemory font_memory_ = VK_NULL_HANDLE;
    VkImageView font_view_ = VK_NULL_HANDLE;
    VkSampler font_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout text_desc_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkDescriptorSet text_desc_set_ = VK_NULL_HANDLE;

    // Bounded lazy dynamic R8 shelf atlas for DirectWrite-shaped bundled Open Sans / Roboto Mono /
    // Noto Emoji / system-fallback text (at most 2048x2048 = 4 MiB VRAM; 1px zero tile border).
    static constexpr uint32_t kMaxShapedAtlasDim = 2048u;
    static constexpr size_t kMaxShapedCacheEntries = 1024u;
    static constexpr VkDeviceSize kMaxTextStagingBytes = 2u * 1024u * 1024u;

    VkImage shaped_font_image_ = VK_NULL_HANDLE;
    VkDeviceMemory shaped_font_memory_ = VK_NULL_HANDLE;
    VkImageView shaped_font_view_ = VK_NULL_HANDLE;
    VkDescriptorSet shaped_text_desc_set_ = VK_NULL_HANDLE;
    VkImageLayout shaped_font_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t shaped_atlas_w_ = 0;
    uint32_t shaped_atlas_h_ = 0;
    uint32_t shelf_x_ = 0;
    uint32_t shelf_y_ = 0;
    uint32_t shelf_row_h_ = 0;

    TextShaper text_shaper_;
    HMONITOR text_monitor_ = nullptr;
    TextShaper::SubpixelParams monitor_subpixels_{};
    bool text_shaper_failed_ = false;
    bool shaped_atlas_failed_ = false;
    bool warned_nonfatal_text_ = false;
    std::string pending_nonfatal_warning_;
    FontAtlas fallback_ascii_metrics_;

    using ShapedTextCache = std::unordered_map<ShapedTextKey, ShapedTextCacheEntry, ShapedTextKeyHash>;
    ShapedTextCache shaped_cache_;
    std::optional<ShapedTextCache> uncommitted_evicted_shaped_cache_;
    std::optional<size_t> last_lcd_capacity_failure_;
    bool has_uncommitted_shaped_ = false;
    uint32_t uncommitted_saved_shelf_x_ = 0;
    uint32_t uncommitted_saved_shelf_y_ = 0;
    uint32_t uncommitted_saved_shelf_h_ = 0;
    std::vector<ShapedTextKey> uncommitted_keys_;
    std::vector<uint8_t> text_staging_cpu_;
    std::vector<VkBufferImageCopy> pending_text_copies_;
    std::vector<GlyphInstance> prepared_shaped_canvas_glyphs_;
    std::vector<GlyphInstance> prepared_shaped_chrome_glyphs_;
    std::vector<GlyphInstance> prepared_fallback_canvas_glyphs_;
    std::vector<GlyphInstance> prepared_fallback_chrome_glyphs_;
    std::vector<size_t> prepared_canvas_shaped_offsets_;
    std::vector<size_t> prepared_canvas_fallback_offsets_;
    std::vector<size_t> prepared_chrome_shaped_offsets_;
    std::vector<size_t> prepared_chrome_fallback_offsets_;

    VkPipelineLayout grid_layout_ = VK_NULL_HANDLE;
    VkPipeline grid_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout grid_band_layout_ = VK_NULL_HANDLE;
    VkPipeline grid_band_pipeline_ = VK_NULL_HANDLE;
    VkPipeline grid_band_mask_pipeline_ = VK_NULL_HANDLE; // shares grid_band_layout_
    VkPipeline grid_band_dense_pipeline_ = VK_NULL_HANDLE; // shares grid_band_layout_
    VkPipeline grid_band_integral_pipeline_ = VK_NULL_HANDLE; // shares grid_band_layout_
    VkPipelineLayout rect_layout_ = VK_NULL_HANDLE;
    VkPipeline rect_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout plain_rect_layout_ = VK_NULL_HANDLE;
    VkPipeline plain_rect_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout edge_layout_ = VK_NULL_HANDLE;
    VkPipeline edge_pipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout text_layout_ = VK_NULL_HANDLE;
    VkPipeline text_pipeline_ = VK_NULL_HANDLE;
    VkPipeline lcd_text_pipeline_ = VK_NULL_HANDLE; // shares text_layout_

    std::array<FrameSync, kMaxFramesInFlight> frames_{};
    uint32_t current_frame_ = 0;
    uint32_t max_image_dimension_2d_ = 4096u;

    preview::VulkanPreviewRenderer preview_renderer_;
    struct PreviewUploadSlot {
        std::optional<preview::DecodedPreviewImage> pending;
        uint64_t pending_generation = 0u;
        uint64_t prepared_generation = 0u;
        uint64_t active_generation = 0u;
        bool recorded = false;
    };
    std::vector<PreviewUploadSlot> preview_uploads_;
};

} // namespace cn::app
