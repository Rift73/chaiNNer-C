#pragma once

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "preview/preview_types.hpp"
#include "preview/preview_viewport.hpp"

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cn::app {
class VulkanDispatch;
}

namespace cn::app::preview {

// Push-constant flags matching native/app/shaders/preview.frag.
inline constexpr uint32_t kPreviewFlagNearestFilter = 1u << 0u;
inline constexpr uint32_t kPreviewFlagCheckerBackdrop = 1u << 1u;
inline constexpr uint32_t kPreviewFlagDrawEmptyBg = 1u << 2u;
inline constexpr uint32_t kPreviewFlagHasTexture = 1u << 3u;
inline constexpr uint32_t kPreviewFlagTransparentBackdrop = 1u << 4u;
inline constexpr uint32_t kPreviewFlagImageCenteredChecker = 1u << 5u;

// Tightly packed 128-byte push constant block matching preview.vert & preview.frag byte-for-byte.
struct PreviewPushConstants {
    float viewport_size[2] = {1.0f, 1.0f};
    float checker_size_px = 10.0f;
    uint32_t flags = 0u;
    float pane_rect[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float image_rect[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float bg_color[4] = {0.118f, 0.133f, 0.165f, 1.0f};
    float checker_a[4] = {0.804f, 0.804f, 0.804f, 1.0f}; // #CDCDCD
    float checker_b[4] = {1.0f, 1.0f, 1.0f, 1.0f};       // #FFFFFF
    float style_params[4] = {0.0f, 1.0f, 0.0f, 0.0f};    // radius, opacity, border_width, pad
    float border_color[4] = {0.25f, 0.29f, 0.36f, 1.0f};
};
static_assert(
    sizeof(PreviewPushConstants) == 128u,
    "PreviewPushConstants must fit within Vulkan 1.1's guaranteed 128-byte push constant limit"
);

// Initialization inputs borrowing the EXISTING VulkanRenderer device and render pass.
// Never creates a second VkInstance, VkDevice, VkQueue, window, or render pass.
struct VulkanPreviewInitInfo {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkRenderPass render_pass = VK_NULL_HANDLE;
    uint32_t subpass = 0;
    uint32_t max_frames_in_flight = 2; // must match host renderer's frame-in-flight count (1..32)

    // Color attachment format of the host swapchain / render pass (e.g. B8G8R8A8_UNORM or B8G8R8A8_SRGB).
    // Selects VK_FORMAT_R8G8B8A8_SRGB + linearized push-constant colors on SRGB swapchains so decoded
    // sRGB bytes are never double-encoded, and VK_FORMAT_R8G8B8A8_UNORM on UNORM swapchains.
    VkFormat color_attachment_format = VK_FORMAT_B8G8R8A8_UNORM;

    // Optional explicit SPIR-V bytes for preview.vert and preview.frag.
    // If left null, VulkanPreviewRenderer automatically uses the CMake-embedded
    // preview_vert_spv.hpp / preview_frag_spv.hpp headers when generated.
    const uint8_t* vert_spv = nullptr;
    size_t vert_spv_size = 0;
    const uint8_t* frag_spv = nullptr;
    size_t frag_spv_size = 0;

    // Maximum staging buffer capacity retained per frame slot between frames;
    // oversized one-off upload staging buffers are released once their frame completes.
    VkDeviceSize max_cached_staging_bytes = 16u * 1024u * 1024u;
};

// Vulkan 1.1 preview texture uploader and quad renderer sharing the host's device, queue, and render pass.
//
// Integration lifecycle (in host VulkanRenderer):
//   1. Init:      initialize(info, err) lazily on first preview upload (zero idle allocations).
//   2. Enqueue:   enqueue_upload(std::move(decoded_img), err) when PreviewHost delivers a decoded frame.
//   3. Frame:     begin_frame(current_frame_) right after vkWaitForFences(frame.in_flight).
//   4. Prepare:   prepare_upload(current_frame_, err) BEFORE vkAcquireNextImageKHR (early-error safe).
//   5. Upload:    record_uploads(frame.cmd, current_frame_, err) BEFORE vkCmdBeginRenderPass.
//   6. Draw:      record_draw(frame.cmd, current_frame_, draw_params, err) INSIDE vkCmdBeginRenderPass.
//   7. Submit:    notify_frame_submitted(current_frame_, frame.in_flight) after vkQueueSubmit.
//   8. Resize:    no stall needed on ordinary extent resizes; call recreate_for_render_pass() if
//                 the host recreates VkRenderPass (e.g. surface format change), and poll_completed_fences()
//                 non-blockingly while idle/minimized.
//   9. Teardown:  shutdown() BEFORE vkDestroyRenderPass / vkDestroyDevice (never calls vkDeviceWaitIdle per frame).
class VulkanPreviewRenderer {
public:
    VulkanPreviewRenderer() = default;
    ~VulkanPreviewRenderer();
    VulkanPreviewRenderer(const VulkanPreviewRenderer&) = delete;
    VulkanPreviewRenderer& operator=(const VulkanPreviewRenderer&) = delete;

    // Creates immutable samplers, per-frame descriptor sets, and graphics pipeline for render_pass.
    bool initialize(const VulkanDispatch& api, const VulkanPreviewInitInfo& info, std::string& out_error);

    // Rebuilds the graphics pipeline when the host recreates VkRenderPass (e.g. surface format change).
    // Caller must ensure no in-flight graphics command buffers reference the old pipeline/render pass
    // (e.g. graphics queue idle). Preserves active preview texture when sRGB/UNORM space is unchanged;
    // safely retires/recreates texture state if the swapchain color space flips between UNORM and SRGB.
    bool recreate_for_render_pass(
        VkRenderPass render_pass,
        uint32_t subpass,
        VkFormat color_attachment_format,
        std::string& out_error
    );

    // Releases all live and retired Vulkan resources. Safe to call multiple times or after failed init.
    // Must be called before the host destroys VkDevice.
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return device_ != VK_NULL_HANDLE && pipeline_ != VK_NULL_HANDLE; }
    uint32_t max_texture_dimension() const noexcept { return max_image_dimension_2d_; }

    // Stages a decoded straight-alpha RGBA8 preview image for upload on the next record_uploads().
    // Validates dimensions, byte size, and hardware limits immediately (no silent incorrect success).
    // Latest-only: calling again before record_uploads() replaces the un-uploaded image.
    bool enqueue_upload(DecodedPreviewImage image, std::string& out_error, uint32_t texture_slot = 0u);

    // Clears any pending upload and safely retires the active GPU texture once in-flight frames complete.
    void clear_texture(uint32_t texture_slot = 0u);

    bool has_pending_upload(uint32_t texture_slot = 0u) const noexcept {
        return texture_slot < textures_.size() && textures_[texture_slot].pending.has_value();
    }
    bool has_prepared_upload(uint32_t texture_slot = 0u) const noexcept;
    bool has_texture(uint32_t texture_slot = 0u) const noexcept {
        return texture_slot < textures_.size() && textures_[texture_slot].image.has_value();
    }

    // Metadata of the currently uploaded GPU texture (valid == false if none uploaded yet).
    PreviewTextureMetadata active_metadata(uint32_t texture_slot = 0u) const;

    // Metadata of the pending/prepared upload if queued, else active_metadata() (useful for computing
    // PreviewLayout before record_uploads() executes in the same frame).
    PreviewTextureMetadata latest_metadata(uint32_t texture_slot = 0u) const;

    // Notifies that `frame_index`'s previous submission has completed (its fence signaled).
    // Safely destroys retired images/views/memories and oversized staging buffers no longer referenced
    // by any in-flight frame. Zero GPU stalls.
    void begin_frame(uint32_t frame_index) noexcept;

    // Allocates/copies staging memory and creates any replacement VkImage BEFORE vkAcquireNextImageKHR
    // so allocation or validation errors fail cleanly without stranding an acquired swapchain image.
    bool prepare_upload(uint32_t frame_index, std::string& out_error, uint32_t texture_slot = 0u);

    // Records buffer-to-image upload and layout barriers into `cmd` OUTSIDE the render pass.
    // If prepare_upload() was not already called for this frame, runs it automatically.
    bool record_uploads(
        VkCommandBuffer cmd, uint32_t frame_index, std::string& out_error, uint32_t texture_slot = 0u);

    // Records the preview quad draw call into `cmd` INSIDE the host's render pass.
    // Safe no-op when !has_texture().
    bool record_draw(
        VkCommandBuffer cmd,
        uint32_t frame_index,
        const PreviewDrawParams& params,
        std::string& out_error,
        uint32_t texture_slot = 0u
    );

    // Renderer-owned views use the same sampler and blend pipeline without occupying backend slots.
    static constexpr uint32_t kCompositionSamplesPerFrame = 3u;
    bool prepare_composition_samples(uint32_t frame, const VkImageView* views, uint32_t count) noexcept;
    void record_composition_sample(
        VkCommandBuffer cmd, uint32_t frame, uint32_t index, const PreviewDrawParams& params);
    VkFormat sampled_color_format() const noexcept { return texture_format_; }
    void set_display_white(float scale) noexcept { display_white_ = scale; }

    // Optional: associates the host's per-frame submit fence with `frame_index` so
    // poll_completed_fences() can reclaim retired resources non-blockingly while idle.
    void notify_frame_submitted(uint32_t frame_index, VkFence submit_fence) noexcept;

    // Optional: non-blocking vkGetFenceStatus check across frame slots to retire completed resources early.
    void poll_completed_fences() noexcept;

    // Optional: call after graphics queue / device idle (e.g. surface format rebuild) to reclaim all retired resources.
    void on_device_idle() noexcept;

    size_t retired_texture_count() const noexcept { return retired_textures_.size(); }
    size_t retired_staging_count() const noexcept { return retired_staging_.size(); }

private:
    static constexpr uint32_t kMaxSupportedFramesInFlight = 32u;

    struct GpuTexture {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t generation = 0;
        uint32_t in_flight_slot_mask = 0;
    };

    struct StagingBuffer {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        void* mapped = nullptr;
        VkDeviceSize capacity = 0;
        uint32_t in_flight_slot_mask = 0;
    };

    struct FrameSlot {
        VkDescriptorSet desc_set = VK_NULL_HANDLE;
        uint64_t bound_texture_generation = 0;
        StagingBuffer staging{};
        bool staging_used_this_frame = false;
        bool has_unrecorded_upload = false;
        PreviewTextureMetadata prepared_meta{};
    };

    struct TextureSlot {
        std::vector<FrameSlot> frames;
        std::optional<DecodedPreviewImage> pending;
        std::optional<DecodedPreviewImage> hdr_source;
        std::optional<GpuTexture> image;
        PreviewTextureMetadata metadata;
        bool track_fences = false;
    };

    bool find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props, uint32_t& out_index) const noexcept;
    bool create_staging_buffer(VkDeviceSize size, StagingBuffer& out_staging, std::string& out_error) const;
    void destroy_staging_buffer(StagingBuffer& stg) const noexcept;
    bool create_gpu_texture(uint32_t width, uint32_t height, VkFormat format, GpuTexture& out_tex, std::string& out_error) const;
    void destroy_gpu_texture(GpuTexture& tex) const noexcept;
    VkShaderModule create_shader_module(const uint8_t* spv_bytes, size_t spv_size) const;
    bool create_graphics_pipeline(
        VkRenderPass render_pass,
        uint32_t subpass,
        const uint8_t* vs_bytes,
        size_t vs_size,
        const uint8_t* fs_bytes,
        size_t fs_size,
        VkPipeline& out_pipeline,
        std::string& out_error
    ) const;

    void reclaim_slot_resources(uint32_t frame_index) noexcept;
    void retire_texture(GpuTexture& tex);
    void retire_staging(StagingBuffer& stg, uint32_t active_slot_index);
    void sync_descriptor_for_frame(TextureSlot& texture, uint32_t frame_index) noexcept;
    void write_sampled_image(VkDescriptorSet set, VkImageView view) noexcept;
    bool record_sampled_image(
        VkCommandBuffer cmd, VkDescriptorSet set, const PreviewDrawParams& params, bool has_alpha, bool display_linear);
    bool allocate_slot_descriptors(uint32_t texture_slot, std::string& out_error);
    VkDeviceSize cached_staging_limit(uint32_t texture_slot) const noexcept;

    const VulkanDispatch* api_ = nullptr;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    uint32_t max_frames_in_flight_ = 0;
    uint32_t max_image_dimension_2d_ = 4096u;
    VkDeviceSize max_cached_staging_bytes_ = 16u * 1024u * 1024u;
    VkFormat texture_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    bool swapchain_is_srgb_ = false;
    bool hdr_target_ = false;
    float display_white_ = 0.0f;
    std::array<std::array<VkDescriptorSet, kCompositionSamplesPerFrame>, kMaxSupportedFramesInFlight>
        composition_sets_{};
    std::vector<uint8_t> custom_vert_spv_;
    std::vector<uint8_t> custom_frag_spv_;

    VkSampler linear_sampler_ = VK_NULL_HANDLE;
    VkSampler nearest_sampler_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_set_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;

    std::vector<TextureSlot> textures_;
    std::vector<uint32_t> fence_tracked_textures_;
    std::array<VkFence, kMaxSupportedFramesInFlight> submitted_fences_{};
    uint32_t last_begun_frame_index_ = UINT32_MAX;

    uint64_t next_texture_generation_ = 0;

    std::vector<GpuTexture> retired_textures_;
    std::vector<StagingBuffer> retired_staging_;
};

} // namespace cn::app::preview
