#include "preview/vulkan_preview_renderer.hpp"
#include "render/vulkan_dispatch.hpp"

#if defined(__has_include)
#if __has_include("preview_vert_spv.hpp") && __has_include("preview_frag_spv.hpp")
#include "preview_frag_spv.hpp"
#include "preview_vert_spv.hpp"
#define CN_APP_HAS_EMBEDDED_PREVIEW_SHADERS 1
#endif
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <utility>

namespace cn::app::preview {

static_assert(offsetof(PreviewPushConstants, viewport_size) == 0u);
static_assert(offsetof(PreviewPushConstants, checker_size_px) == 8u);
static_assert(offsetof(PreviewPushConstants, flags) == 12u);
static_assert(offsetof(PreviewPushConstants, pane_rect) == 16u);
static_assert(offsetof(PreviewPushConstants, image_rect) == 32u);
static_assert(offsetof(PreviewPushConstants, bg_color) == 48u);
static_assert(offsetof(PreviewPushConstants, checker_a) == 64u);
static_assert(offsetof(PreviewPushConstants, checker_b) == 80u);
static_assert(offsetof(PreviewPushConstants, style_params) == 96u);
static_assert(offsetof(PreviewPushConstants, border_color) == 112u);

namespace {

VkDeviceSize align_up_size(VkDeviceSize value, VkDeviceSize alignment) noexcept {
    if (alignment <= 1u) {
        return value;
    }
    const VkDeviceSize rem = value % alignment;
    if (rem == 0u) {
        return value;
    }
    const VkDeviceSize add = alignment - rem;
    if (value > std::numeric_limits<VkDeviceSize>::max() - add) {
        return value;
    }
    return value + add;
}

std::string format_vk_error(const char* op, VkResult res) {
    return std::string(op) + " failed (VkResult " + std::to_string(static_cast<int>(res)) + ").";
}

bool is_srgb_vk_format(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        case VK_FORMAT_R8G8B8_SRGB:
        case VK_FORMAT_B8G8R8_SRGB:
            return true;
        default:
            return false;
    }
}

float srgb_to_linear(float c) noexcept {
    const float clamped = std::clamp(c, 0.0f, 1.0f);
    if (clamped <= 0.04045f) {
        return clamped / 12.92f;
    }
    return std::pow((clamped + 0.055f) / 1.055f, 2.4f);
}

void convert_rgba_srgb_to_linear(float rgba[4]) noexcept {
    rgba[0] = srgb_to_linear(rgba[0]);
    rgba[1] = srgb_to_linear(rgba[1]);
    rgba[2] = srgb_to_linear(rgba[2]);
}

} // namespace

VulkanPreviewRenderer::~VulkanPreviewRenderer() {
    shutdown();
}

bool VulkanPreviewRenderer::initialize(
    const VulkanDispatch& api, const VulkanPreviewInitInfo& info, std::string& out_error
) {
    out_error.clear();
    shutdown();

    if (info.physical_device == VK_NULL_HANDLE || info.device == VK_NULL_HANDLE || info.render_pass == VK_NULL_HANDLE) {
        out_error = "VulkanPreviewRenderer::initialize requires valid physical_device, device, and render_pass.";
        return false;
    }
    if (info.max_frames_in_flight == 0u || info.max_frames_in_flight > kMaxSupportedFramesInFlight) {
        out_error = "VulkanPreviewRenderer::initialize requires max_frames_in_flight in [1, 32].";
        return false;
    }

    const uint8_t* vs_bytes = info.vert_spv;
    size_t vs_size = info.vert_spv_size;
    const uint8_t* fs_bytes = info.frag_spv;
    size_t fs_size = info.frag_spv_size;

#if defined(CN_APP_HAS_EMBEDDED_PREVIEW_SHADERS)
    if (vs_bytes == nullptr || vs_size == 0u) {
        vs_bytes = cn::app::shaders::kSpv_preview_vert;
        vs_size = cn::app::shaders::kSpv_preview_vert_size;
    }
    if (fs_bytes == nullptr || fs_size == 0u) {
        fs_bytes = cn::app::shaders::kSpv_preview_frag;
        fs_size = cn::app::shaders::kSpv_preview_frag_size;
    }
#endif

    if (vs_bytes == nullptr || vs_size < 4u || (vs_size % 4u) != 0u
        || fs_bytes == nullptr || fs_size < 4u || (fs_size % 4u) != 0u) {
        out_error = "Preview SPIR-V shaders missing or invalid (embed preview.vert/preview.frag or pass vert_spv/frag_spv).";
        return false;
    }

    // Match texture color space to the host swapchain format so decoded sRGB bytes never double-encode:
    //   - SRGB swapchain: sample VK_FORMAT_R8G8B8A8_SRGB (GPU decodes sRGB->linear), blend in linear,
    //                     swapchain applies linear->sRGB once on write.
    //   - UNORM swapchain: sample VK_FORMAT_R8G8B8A8_UNORM and write decoded sRGB bytes directly.
    hdr_target_ = info.color_attachment_format == VK_FORMAT_R16G16B16A16_SFLOAT;
    const bool srgb_surface = is_srgb_vk_format(info.color_attachment_format);
    const VkFormat selected_tex_format = srgb_surface
        ? VK_FORMAT_R8G8B8A8_SRGB
        : VK_FORMAT_R8G8B8A8_UNORM;

    VkFormatProperties fmt_props{};
    api.vkGetPhysicalDeviceFormatProperties(info.physical_device, selected_tex_format, &fmt_props);
    const VkFormatFeatureFlags required_features = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((fmt_props.optimalTilingFeatures & required_features) != required_features) {
        out_error = srgb_surface
            ? "Vulkan physical device does not support required VK_FORMAT_R8G8B8A8_SRGB optimal texture features."
            : "Vulkan physical device does not support required VK_FORMAT_R8G8B8A8_UNORM optimal texture features.";
        return false;
    }

    VkPhysicalDeviceProperties dev_props{};
    api.vkGetPhysicalDeviceProperties(info.physical_device, &dev_props);
    if (dev_props.limits.maxImageDimension2D == 0u) {
        out_error = "Vulkan physical device reported invalid maxImageDimension2D.";
        return false;
    }
    if (dev_props.limits.maxPushConstantsSize < sizeof(PreviewPushConstants)) {
        out_error = "Vulkan physical device maxPushConstantsSize is smaller than PreviewPushConstants (128 bytes).";
        return false;
    }

    api_ = &api;
    physical_device_ = info.physical_device;
    device_ = info.device;
    max_frames_in_flight_ = info.max_frames_in_flight;
    max_image_dimension_2d_ = dev_props.limits.maxImageDimension2D;
    max_cached_staging_bytes_ = info.max_cached_staging_bytes;
    texture_format_ = selected_tex_format;
    swapchain_is_srgb_ = srgb_surface;
    last_begun_frame_index_ = UINT32_MAX;

    // 1. Create immutable linear & nearest samplers (no optional device features required).
    auto create_sampler = [&](VkFilter filter, VkSampler& out_sampler) -> bool {
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = filter;
        sci.minFilter = filter;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.mipLodBias = 0.0f;
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
        sci.compareEnable = VK_FALSE;
        sci.minLod = 0.0f;
        sci.maxLod = 0.0f;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        sci.unnormalizedCoordinates = VK_FALSE;
        const VkResult r = api_->vkCreateSampler(device_, &sci, nullptr, &out_sampler);
        if (r != VK_SUCCESS) {
            out_error = format_vk_error("vkCreateSampler", r);
            return false;
        }
        return true;
    };

    if (!create_sampler(VK_FILTER_LINEAR, linear_sampler_)
        || !create_sampler(VK_FILTER_NEAREST, nearest_sampler_)) {
        shutdown();
        return false;
    }

    // 2. Descriptor set layout with immutable samplers (binding 0 = linear, binding 1 = nearest).
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[0].pImmutableSamplers = &linear_sampler_;

    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    bindings[1].pImmutableSamplers = &nearest_sampler_;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkResult res = api_->vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &desc_set_layout_);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreateDescriptorSetLayout", res);
        shutdown();
        return false;
    }

    // 3. Descriptor pool & one dedicated descriptor set per frame-in-flight slot.
    // Per-slot sets guarantee we NEVER update a descriptor set referenced by an in-flight command buffer.
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const uint32_t set_count = max_frames_in_flight_ * (kMaxPreviewTextureSlots + kCompositionSamplesPerFrame);
    pool_size.descriptorCount = set_count * 2u;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = set_count;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    res = api_->vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreateDescriptorPool", res);
        shutdown();
        return false;
    }

    retired_textures_.reserve(static_cast<size_t>(max_frames_in_flight_) * 2u);
    retired_staging_.reserve(static_cast<size_t>(max_frames_in_flight_) * 2u);

    if (info.vert_spv != nullptr && info.vert_spv_size > 0u) {
        custom_vert_spv_.assign(info.vert_spv, info.vert_spv + info.vert_spv_size);
    }
    if (info.frag_spv != nullptr && info.frag_spv_size > 0u) {
        custom_frag_spv_.assign(info.frag_spv, info.frag_spv + info.frag_spv_size);
    }

    // 4. Graphics pipeline compatible with host's existing VkRenderPass.
    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = static_cast<uint32_t>(sizeof(PreviewPushConstants));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &desc_set_layout_;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    res = api_->vkCreatePipelineLayout(device_, &plci, nullptr, &pipeline_layout_);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreatePipelineLayout", res);
        shutdown();
        return false;
    }

    if (!create_graphics_pipeline(
            info.render_pass,
            info.subpass,
            vs_bytes,
            vs_size,
            fs_bytes,
            fs_size,
            pipeline_,
            out_error)) {
        shutdown();
        return false;
    }

    return true;
}

bool VulkanPreviewRenderer::recreate_for_render_pass(
    VkRenderPass render_pass,
    uint32_t subpass,
    VkFormat color_attachment_format,
    std::string& out_error
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "VulkanPreviewRenderer is not initialized.";
        return false;
    }
    if (render_pass == VK_NULL_HANDLE) {
        out_error = "VulkanPreviewRenderer::recreate_for_render_pass requires a valid VkRenderPass.";
        return false;
    }

    const bool next_srgb = is_srgb_vk_format(color_attachment_format);
    const VkFormat next_tex_format = next_srgb
        ? VK_FORMAT_R8G8B8A8_SRGB
        : VK_FORMAT_R8G8B8A8_UNORM;

    VkFormatProperties fmt_props{};
    api_->vkGetPhysicalDeviceFormatProperties(physical_device_, next_tex_format, &fmt_props);
    const VkFormatFeatureFlags required_features = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if ((fmt_props.optimalTilingFeatures & required_features) != required_features) {
        out_error = next_srgb
            ? "Vulkan physical device does not support required VK_FORMAT_R8G8B8A8_SRGB optimal texture features."
            : "Vulkan physical device does not support required VK_FORMAT_R8G8B8A8_UNORM optimal texture features.";
        return false;
    }

    const uint8_t* vs_bytes = custom_vert_spv_.empty() ? nullptr : custom_vert_spv_.data();
    size_t vs_size = custom_vert_spv_.size();
    const uint8_t* fs_bytes = custom_frag_spv_.empty() ? nullptr : custom_frag_spv_.data();
    size_t fs_size = custom_frag_spv_.size();
#if defined(CN_APP_HAS_EMBEDDED_PREVIEW_SHADERS)
    if (vs_bytes == nullptr || vs_size == 0u) {
        vs_bytes = cn::app::shaders::kSpv_preview_vert;
        vs_size = cn::app::shaders::kSpv_preview_vert_size;
    }
    if (fs_bytes == nullptr || fs_size == 0u) {
        fs_bytes = cn::app::shaders::kSpv_preview_frag;
        fs_size = cn::app::shaders::kSpv_preview_frag_size;
    }
#endif

    VkPipeline next_pipeline = VK_NULL_HANDLE;
    if (!create_graphics_pipeline(
            render_pass,
            subpass,
            vs_bytes,
            vs_size,
            fs_bytes,
            fs_size,
            next_pipeline,
            out_error)) {
        return false;
    }

    // Caller guarantees graphics queue is idle before replacing render pass / pipeline.
    on_device_idle();
    if (pipeline_ != VK_NULL_HANDLE) {
        api_->vkDestroyPipeline(device_, pipeline_, nullptr);
    }
    pipeline_ = next_pipeline;

    const bool next_hdr = color_attachment_format == VK_FORMAT_R16G16B16A16_SFLOAT;
    if (hdr_target_ != next_hdr) {
        for (auto& slot : textures_) {
            if (!slot.hdr_source) continue;
            slot.pending = *slot.hdr_source;
            for (auto& frame : slot.frames) frame.has_unrecorded_upload = false;
        }
    }
    hdr_target_ = next_hdr;
    if (next_tex_format != texture_format_) {
        texture_format_ = next_tex_format;
        swapchain_is_srgb_ = next_srgb;
        // Existing VkImage was allocated in the old UNORM/SRGB format; destroy cleanly and
        // reset descriptor bindings. If an unrecorded prepared upload exists, rebuild its
        // target texture in the new format while keeping the staged RGBA8 bytes intact.
        for (auto& texture : textures_) {
            if (texture.image) destroy_gpu_texture(*texture.image);
            texture.image.reset();
            texture.metadata = {};
            for (auto& slot : texture.frames) {
                slot.bound_texture_generation = 0;
                if (!slot.has_unrecorded_upload) continue;
                GpuTexture replacement{};
                std::string tex_err;
                if (slot.prepared_meta.valid && slot.staging.buffer != VK_NULL_HANDLE
                    && create_gpu_texture(
                        slot.prepared_meta.texture_width,
                        slot.prepared_meta.texture_height, next_tex_format,
                        replacement, tex_err)) {
                    replacement.generation = ++next_texture_generation_;
                    slot.prepared_meta.texture_generation = replacement.generation;
                    texture.image = replacement;
                } else {
                    slot.has_unrecorded_upload = false;
                    slot.prepared_meta = PreviewTextureMetadata{};
                }
            }
        }
    }
    return true;
}

void VulkanPreviewRenderer::shutdown() noexcept {
    if (device_ != VK_NULL_HANDLE) {
        // Teardown only: ensure GPU is idle before destroying live/retired Vulkan resources.
        api_->vkDeviceWaitIdle(device_);

        for (auto& texture : textures_) {
            if (texture.image) destroy_gpu_texture(*texture.image);
            for (auto& slot : texture.frames) destroy_staging_buffer(slot.staging);
        }
        for (auto& tex : retired_textures_) {
            destroy_gpu_texture(tex);
        }
        retired_textures_.clear();

        for (auto& stg : retired_staging_) {
            destroy_staging_buffer(stg);
        }
        retired_staging_.clear();


        if (pipeline_ != VK_NULL_HANDLE) {
            api_->vkDestroyPipeline(device_, pipeline_, nullptr);
            pipeline_ = VK_NULL_HANDLE;
        }
        if (pipeline_layout_ != VK_NULL_HANDLE) {
            api_->vkDestroyPipelineLayout(device_, pipeline_layout_, nullptr);
            pipeline_layout_ = VK_NULL_HANDLE;
        }
        if (desc_pool_ != VK_NULL_HANDLE) {
            api_->vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
            desc_pool_ = VK_NULL_HANDLE;
        }
        if (desc_set_layout_ != VK_NULL_HANDLE) {
            api_->vkDestroyDescriptorSetLayout(device_, desc_set_layout_, nullptr);
            desc_set_layout_ = VK_NULL_HANDLE;
        }
        if (linear_sampler_ != VK_NULL_HANDLE) {
            api_->vkDestroySampler(device_, linear_sampler_, nullptr);
            linear_sampler_ = VK_NULL_HANDLE;
        }
        if (nearest_sampler_ != VK_NULL_HANDLE) {
            api_->vkDestroySampler(device_, nearest_sampler_, nullptr);
            nearest_sampler_ = VK_NULL_HANDLE;
        }
    }

    api_ = nullptr;
    physical_device_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    max_frames_in_flight_ = 0;
    composition_sets_ = {};
    texture_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    swapchain_is_srgb_ = false;
    textures_.clear();
    fence_tracked_textures_.clear();
    submitted_fences_ = {};
    custom_vert_spv_.clear();
    custom_frag_spv_.clear();
    last_begun_frame_index_ = UINT32_MAX;
}

bool VulkanPreviewRenderer::enqueue_upload(
    DecodedPreviewImage image, std::string& out_error, uint32_t texture_slot
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "VulkanPreviewRenderer is not initialized.";
        return false;
    }
    if (!image.valid()) {
        out_error = "Decoded preview image has invalid dimensions or pixel buffer size.";
        return false;
    }
    if (image.decoded_width > max_image_dimension_2d_ || image.decoded_height > max_image_dimension_2d_) {
        out_error = "Decoded preview image dimensions exceed Vulkan device maxImageDimension2D ("
            + std::to_string(max_image_dimension_2d_) + ").";
        return false;
    }
    if (!allocate_slot_descriptors(texture_slot, out_error)) return false;
    auto& texture = textures_[texture_slot];
    if (!texture.track_fences) {
        texture.track_fences = true;
        fence_tracked_textures_.push_back(texture_slot);
    }
    if (image.scrgb) texture.hdr_source = image.share_for_fanout();
    else texture.hdr_source.reset();
    texture.pending = std::move(image);
    return true;
}

bool VulkanPreviewRenderer::allocate_slot_descriptors(uint32_t texture_slot, std::string& out_error) {
    if (texture_slot >= kMaxPreviewTextureSlots) {
        out_error = "Preview texture slot is out of range.";
        return false;
    }
    if (textures_.size() <= texture_slot) textures_.resize(texture_slot + 1u);
    auto& frames = textures_[texture_slot].frames;
    if (!frames.empty()) return true;

    std::array<VkDescriptorSetLayout, kMaxSupportedFramesInFlight> layouts{};
    layouts.fill(desc_set_layout_);
    std::array<VkDescriptorSet, kMaxSupportedFramesInFlight> sets{};
    VkDescriptorSetAllocateInfo allocate{};
    allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate.descriptorPool = desc_pool_;
    allocate.descriptorSetCount = max_frames_in_flight_;
    allocate.pSetLayouts = layouts.data();
    const VkResult res = api_->vkAllocateDescriptorSets(device_, &allocate, sets.data());
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkAllocateDescriptorSets", res);
        return false;
    }
    frames.resize(max_frames_in_flight_);
    for (uint32_t frame = 0; frame < max_frames_in_flight_; ++frame) frames[frame].desc_set = sets[frame];
    return true;
}

VkDeviceSize VulkanPreviewRenderer::cached_staging_limit(uint32_t texture_slot) const noexcept {
    return texture_slot == 0u ? max_cached_staging_bytes_ : 0u;
}

void VulkanPreviewRenderer::clear_texture(uint32_t texture_slot) {
    if (texture_slot >= textures_.size()) return;
    auto& texture = textures_[texture_slot];
    texture.pending.reset();
    texture.hdr_source.reset();
    for (auto& slot : texture.frames) {
        slot.has_unrecorded_upload = false;
        slot.prepared_meta = PreviewTextureMetadata{};
        if (slot.staging.buffer != VK_NULL_HANDLE && slot.staging.capacity > cached_staging_limit(texture_slot)) {
            if (slot.staging.in_flight_slot_mask == 0u) {
                destroy_staging_buffer(slot.staging);
            } else {
                retired_staging_.push_back(std::exchange(slot.staging, {}));
            }
        }
    }
    if (texture.image) {
        retire_texture(*texture.image);
        texture.image.reset();
    }
    texture.metadata = {};
    if (texture_slot != 0u && texture.track_fences) {
        std::erase(fence_tracked_textures_, texture_slot);
        texture.track_fences = false;
    }
}

bool VulkanPreviewRenderer::has_prepared_upload(uint32_t texture_slot) const noexcept {
    if (texture_slot >= textures_.size()) return false;
    for (const auto& slot : textures_[texture_slot].frames) {
        if (slot.has_unrecorded_upload) {
            return true;
        }
    }
    return false;
}

PreviewTextureMetadata VulkanPreviewRenderer::active_metadata(uint32_t texture_slot) const {
    if (texture_slot >= textures_.size()) return {};
    return textures_[texture_slot].metadata;
}

PreviewTextureMetadata VulkanPreviewRenderer::latest_metadata(uint32_t texture_slot) const {
    if (texture_slot >= textures_.size()) return {};
    const auto& texture = textures_[texture_slot];
    if (texture.pending) {
        PreviewTextureMetadata m{};
        m.valid = true;
        m.texture_width = texture.pending->decoded_width;
        m.texture_height = texture.pending->decoded_height;
        m.source_width = texture.pending->source_width;
        m.source_height = texture.pending->source_height;
        m.source_channels = texture.pending->source_channels;
        m.has_alpha = texture.pending->has_alpha;
        m.texture_generation = next_texture_generation_ + 1u;
        m.producer = texture.pending->producer;
        return m;
    }
    for (const auto& slot : texture.frames) {
        if (slot.has_unrecorded_upload && slot.prepared_meta.valid) {
            return slot.prepared_meta;
        }
    }
    return texture.metadata;
}

void VulkanPreviewRenderer::begin_frame(uint32_t frame_index) noexcept {
    if (!is_initialized() || frame_index >= max_frames_in_flight_) {
        return;
    }
    reclaim_slot_resources(frame_index);
    last_begun_frame_index_ = frame_index;
}

void VulkanPreviewRenderer::notify_frame_submitted(uint32_t frame_index, VkFence submit_fence) noexcept {
    if (!is_initialized() || frame_index >= max_frames_in_flight_) {
        return;
    }
    submitted_fences_[frame_index] = submit_fence;
    if (last_begun_frame_index_ == frame_index) {
        last_begun_frame_index_ = UINT32_MAX;
    }
}

void VulkanPreviewRenderer::poll_completed_fences() noexcept {
    if (!is_initialized()) {
        return;
    }
    for (uint32_t i = 0; i < max_frames_in_flight_; ++i) {
        VkFence fence = submitted_fences_[i];
        if (fence != VK_NULL_HANDLE && api_->vkGetFenceStatus(device_, fence) == VK_SUCCESS) {
            reclaim_slot_resources(i);
            if (last_begun_frame_index_ == i) {
                last_begun_frame_index_ = UINT32_MAX;
            }
        }
    }
}

void VulkanPreviewRenderer::on_device_idle() noexcept {
    if (!is_initialized()) {
        return;
    }
    for (uint32_t i = 0; i < max_frames_in_flight_; ++i) {
        reclaim_slot_resources(i);
    }
    last_begun_frame_index_ = UINT32_MAX;
}

bool VulkanPreviewRenderer::prepare_upload(
    uint32_t frame_index, std::string& out_error, uint32_t texture_slot
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "VulkanPreviewRenderer is not initialized.";
        return false;
    }
    if (frame_index >= max_frames_in_flight_) {
        out_error = "VulkanPreviewRenderer::prepare_upload frame_index out of range.";
        return false;
    }

    if (last_begun_frame_index_ != frame_index) {
        begin_frame(frame_index);
    }

    if (!has_pending_upload(texture_slot)) return true;
    auto& texture = textures_[texture_slot];

    DecodedPreviewImage upload = std::move(*texture.pending);
    texture.pending.reset();

    if (!upload.valid()
        || upload.decoded_width > max_image_dimension_2d_
        || upload.decoded_height > max_image_dimension_2d_) {
        out_error = "Pending preview image failed validation during Vulkan upload.";
        return false;
    }

    const bool use_scrgb = hdr_target_ && upload.scrgb;
    const VkFormat format = use_scrgb ? VK_FORMAT_R16G16B16A16_SFLOAT : texture_format_;
    const std::span<const uint8_t> pixel_span = use_scrgb
        ? std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(upload.scrgb->data()), upload.scrgb->size() * sizeof(uint16_t))
        : upload.pixel_bytes();
    const VkDeviceSize byte_size = static_cast<VkDeviceSize>(pixel_span.size());
    FrameSlot& slot = texture.frames[frame_index];

    // Clear any previously prepared unrecorded state on all slots before mutating staging/texture
    // so an OOM failure can never leave a stale upload flag pointing at a freed staging buffer.
    for (auto& s : texture.frames) {
        s.has_unrecorded_upload = false;
        s.prepared_meta = PreviewTextureMetadata{};
    }

    if (slot.staging_used_this_frame) {
        // Retire prior staging buffer if caller recorded multiple uploads in one command buffer.
        retire_staging(slot.staging, frame_index);
    }

    if (slot.staging.buffer == VK_NULL_HANDLE || slot.staging.capacity < byte_size) {
        if (slot.staging.buffer != VK_NULL_HANDLE) {
            if (slot.staging.in_flight_slot_mask == 0u) {
                destroy_staging_buffer(slot.staging);
            } else {
                retire_staging(slot.staging, frame_index);
            }
        }
        const VkDeviceSize alloc_size = align_up_size(byte_size, 65536u);
        if (!create_staging_buffer(alloc_size, slot.staging, out_error)) {
            return false;
        }
    }

    // Reuse this slot's GPU image in-place when dimensions match;
    // otherwise create a replacement transactionally and defer old texture retirement.
    const bool reuse_existing = texture.image
        && texture.image->width == upload.decoded_width
        && texture.image->height == upload.decoded_height && texture.image->format == format;

    if (!reuse_existing) {
        GpuTexture replacement{};
        if (!create_gpu_texture(upload.decoded_width, upload.decoded_height, format, replacement, out_error)) {
            return false;
        }
        replacement.generation = ++next_texture_generation_;
        if (texture.image) {
            retire_texture(*texture.image);
        }
        texture.image = replacement;
    }

    std::memcpy(slot.staging.mapped, pixel_span.data(), static_cast<size_t>(byte_size));

    slot.prepared_meta = PreviewTextureMetadata{};
    slot.prepared_meta.valid = true;
    slot.prepared_meta.texture_width = texture.image->width;
    slot.prepared_meta.texture_height = texture.image->height;
    slot.prepared_meta.source_width = upload.source_width;
    slot.prepared_meta.source_height = upload.source_height;
    slot.prepared_meta.source_channels = upload.source_channels;
    slot.prepared_meta.has_alpha = upload.has_alpha;
    slot.prepared_meta.texture_generation = texture.image->generation;
    slot.prepared_meta.producer = std::move(upload.producer);
    slot.has_unrecorded_upload = true;
    return true;
}

bool VulkanPreviewRenderer::record_uploads(
    VkCommandBuffer cmd,
    uint32_t frame_index,
    std::string& out_error,
    uint32_t texture_slot
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "VulkanPreviewRenderer is not initialized.";
        return false;
    }
    if (cmd == VK_NULL_HANDLE) {
        out_error = "VulkanPreviewRenderer::record_uploads called with VK_NULL_HANDLE command buffer.";
        return false;
    }
    if (frame_index >= max_frames_in_flight_) {
        out_error = "VulkanPreviewRenderer::record_uploads frame_index out of range.";
        return false;
    }

    if (last_begun_frame_index_ != frame_index) {
        begin_frame(frame_index);
    }

    if (texture_slot >= textures_.size() || textures_[texture_slot].frames.empty()) return true;
    auto& texture = textures_[texture_slot];
    if (texture.pending) {
        if (!prepare_upload(frame_index, out_error, texture_slot)) {
            return false;
        }
    }

    FrameSlot& slot = texture.frames[frame_index];
    if (!slot.has_unrecorded_upload || !texture.image || slot.staging.buffer == VK_NULL_HANDLE) {
        sync_descriptor_for_frame(texture, frame_index);
        return true;
    }

    slot.staging.in_flight_slot_mask |= (1u << frame_index);
    slot.staging_used_this_frame = true;

    GpuTexture& tex = *texture.image;

    VkImageMemoryBarrier to_dst{};
    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.image = tex.image;
    to_dst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    to_dst.subresourceRange.baseMipLevel = 0;
    to_dst.subresourceRange.levelCount = 1;
    to_dst.subresourceRange.baseArrayLayer = 0;
    to_dst.subresourceRange.layerCount = 1;
    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    if (tex.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        to_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        // Queue-order execution & memory barrier covers both prior fragment reads (WAR)
        // and consecutive uploads without an intervening draw (WAW).
        src_stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        to_dst.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else {
        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        to_dst.srcAccessMask = 0;
    }

    api_->vkCmdPipelineBarrier(
        cmd,
        src_stage,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &to_dst
    );

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {tex.width, tex.height, 1u};

    api_->vkCmdCopyBufferToImage(
        cmd,
        slot.staging.buffer,
        tex.image,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1,
        &region
    );

    VkImageMemoryBarrier to_sample{};
    to_sample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_sample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_sample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    to_sample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_sample.image = tex.image;
    to_sample.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    to_sample.subresourceRange.baseMipLevel = 0;
    to_sample.subresourceRange.levelCount = 1;
    to_sample.subresourceRange.baseArrayLayer = 0;
    to_sample.subresourceRange.layerCount = 1;
    to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

    api_->vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0,
        0, nullptr,
        0, nullptr,
        1, &to_sample
    );

    tex.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    tex.in_flight_slot_mask |= (1u << frame_index);

    texture.metadata = std::move(slot.prepared_meta);
    slot.prepared_meta = PreviewTextureMetadata{};
    slot.has_unrecorded_upload = false;
    if (slot.staging.capacity > cached_staging_limit(texture_slot)) {
        retire_staging(slot.staging, frame_index);
    }

    sync_descriptor_for_frame(texture, frame_index);
    return true;
}

bool VulkanPreviewRenderer::record_draw(
    VkCommandBuffer cmd,
    uint32_t frame_index,
    const PreviewDrawParams& params,
    std::string& out_error,
    uint32_t texture_slot
) {
    out_error.clear();
    if (!is_initialized()) {
        out_error = "VulkanPreviewRenderer is not initialized.";
        return false;
    }
    if (cmd == VK_NULL_HANDLE) {
        out_error = "VulkanPreviewRenderer::record_draw called with VK_NULL_HANDLE command buffer.";
        return false;
    }
    if (frame_index >= max_frames_in_flight_) {
        out_error = "VulkanPreviewRenderer::record_draw frame_index out of range.";
        return false;
    }

    if (last_begun_frame_index_ != frame_index) {
        begin_frame(frame_index);
    }

    if (!has_texture(texture_slot)) return true;
    auto& texture = textures_[texture_slot];
    if (texture.image->layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
        || params.viewport_width == 0u
        || params.viewport_height == 0u
        || !params.pane_rect.valid()) {
        return true;
    }

    sync_descriptor_for_frame(texture, frame_index);
    if (record_sampled_image(cmd, texture.frames[frame_index].desc_set, params, texture.metadata.has_alpha,
            texture.image->format == VK_FORMAT_R16G16B16A16_SFLOAT)) {
        texture.image->in_flight_slot_mask |= (1u << frame_index);
    }
    return true;
}

bool VulkanPreviewRenderer::prepare_composition_samples(
    uint32_t frame, const VkImageView* views, uint32_t count
) noexcept {
    auto& sets = composition_sets_[frame];
    if (!sets.front()) {
        std::array<VkDescriptorSetLayout, kCompositionSamplesPerFrame> layouts;
        layouts.fill(desc_set_layout_);
        VkDescriptorSetAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        info.descriptorPool = desc_pool_;
        info.descriptorSetCount = kCompositionSamplesPerFrame;
        info.pSetLayouts = layouts.data();
        if (api_->vkAllocateDescriptorSets(device_, &info, sets.data()) != VK_SUCCESS) {
            sets = {};
            return false;
        }
    }
    for (uint32_t i = 0; i < count; ++i) write_sampled_image(sets[i], views[i]);
    return true;
}

void VulkanPreviewRenderer::record_composition_sample(
    VkCommandBuffer cmd, uint32_t frame, uint32_t index, const PreviewDrawParams& params
) {
    // The offscreen scene uses the presentation format. Shell bitmaps use ordinary SDR pixels.
    record_sampled_image(cmd, composition_sets_[frame][index], params, false, index == 0);
}

bool VulkanPreviewRenderer::record_sampled_image(
    VkCommandBuffer cmd, VkDescriptorSet set, const PreviewDrawParams& params, bool source_has_alpha, bool display_linear
) {
    if (params.apply_scissor) {
        auto clamp_coord = [](float v, uint32_t limit, bool round_up) noexcept -> int32_t {
            if (!std::isfinite(v)) {
                return 0;
            }
            const double rounded = round_up
                ? std::ceil(static_cast<double>(v))
                : std::floor(static_cast<double>(v));
            const double clamped = std::clamp(rounded, 0.0, static_cast<double>(limit));
            return static_cast<int32_t>(clamped);
        };
        const PaneRect clip = params.scissor_rect.value_or(params.pane_rect);
        const int32_t sx0 = clamp_coord(std::max(clip.x0, params.pane_rect.x0), params.viewport_width, false);
        const int32_t sy0 = clamp_coord(std::max(clip.y0, params.pane_rect.y0), params.viewport_height, false);
        const int32_t sx1 = clamp_coord(std::min(clip.x1, params.pane_rect.x1), params.viewport_width, true);
        const int32_t sy1 = clamp_coord(std::min(clip.y1, params.pane_rect.y1), params.viewport_height, true);
        if (sx1 <= sx0 || sy1 <= sy0) {
            return false;
        }
        VkRect2D sc{};
        sc.offset = {sx0, sy0};
        sc.extent = {static_cast<uint32_t>(sx1 - sx0), static_cast<uint32_t>(sy1 - sy0)};
        api_->vkCmdSetScissor(cmd, 0, 1, &sc);
    }

    PreviewPushConstants pc{};
    pc.viewport_size[0] = static_cast<float>(params.viewport_width);
    pc.viewport_size[1] = static_cast<float>(params.viewport_height);
    pc.checker_size_px = params.checker_centered_on_image && params.checker_size_px > 0.0f
        ? params.checker_size_px : std::max(params.checker_size_px, 2.0f);
    pc.flags = kPreviewFlagHasTexture;
    if (params.checker_centered_on_image) {
        pc.flags |= kPreviewFlagImageCenteredChecker;
    }
    if (params.nearest_filter) {
        pc.flags |= kPreviewFlagNearestFilter;
    }
    if (params.draw_empty_background) {
        pc.flags |= kPreviewFlagDrawEmptyBg;
    }

    pc.pane_rect[0] = params.pane_rect.x0;
    pc.pane_rect[1] = params.pane_rect.y0;
    pc.pane_rect[2] = params.pane_rect.x1;
    pc.pane_rect[3] = params.pane_rect.y1;

    pc.image_rect[0] = params.image_rect.x0;
    pc.image_rect[1] = params.image_rect.y0;
    pc.image_rect[2] = params.image_rect.x1;
    pc.image_rect[3] = params.image_rect.y1;

    // Configure empty pane color and image RGBA checker backdrop per PreviewBackdrop.
    const bool has_alpha = params.image_has_alpha || source_has_alpha;
    switch (params.backdrop) {
        case PreviewBackdrop::Theme:
            std::memcpy(pc.bg_color, params.theme_bg_color, sizeof(pc.bg_color));
            if (has_alpha) {
                pc.flags |= kPreviewFlagCheckerBackdrop;
                // Classic chaiNNer light checker (#CDCDCD / #FFFFFF, imageCompare.ts line 298).
                pc.checker_a[0] = 0.804f; pc.checker_a[1] = 0.804f; pc.checker_a[2] = 0.804f; pc.checker_a[3] = 1.0f;
                pc.checker_b[0] = 1.0f;   pc.checker_b[1] = 1.0f;   pc.checker_b[2] = 1.0f;   pc.checker_b[3] = 1.0f;
            }
            break;
        case PreviewBackdrop::White:
            pc.bg_color[0] = 1.0f; pc.bg_color[1] = 1.0f; pc.bg_color[2] = 1.0f; pc.bg_color[3] = 1.0f;
            break;
        case PreviewBackdrop::Black:
            pc.bg_color[0] = 0.0f; pc.bg_color[1] = 0.0f; pc.bg_color[2] = 0.0f; pc.bg_color[3] = 1.0f;
            break;
        case PreviewBackdrop::Checker:
            std::memcpy(pc.bg_color, params.theme_bg_color, sizeof(pc.bg_color));
            pc.flags |= kPreviewFlagCheckerBackdrop;
            pc.checker_a[0] = 0.804f; pc.checker_a[1] = 0.804f; pc.checker_a[2] = 0.804f; pc.checker_a[3] = 1.0f;
            pc.checker_b[0] = 1.0f;   pc.checker_b[1] = 1.0f;   pc.checker_b[2] = 1.0f;   pc.checker_b[3] = 1.0f;
            break;
        case PreviewBackdrop::DarkChecker:
            std::memcpy(pc.bg_color, params.theme_bg_color, sizeof(pc.bg_color));
            if (has_alpha) {
                pc.flags |= kPreviewFlagCheckerBackdrop;
                pc.checker_a[0] = 0.227f; pc.checker_a[1] = 0.247f; pc.checker_a[2] = 0.294f; pc.checker_a[3] = 1.0f;
                pc.checker_b[0] = 0.149f; pc.checker_b[1] = 0.165f; pc.checker_b[2] = 0.200f; pc.checker_b[3] = 1.0f;
            }
            break;
        case PreviewBackdrop::Transparent:
            pc.bg_color[0] = 0.0f; pc.bg_color[1] = 0.0f; pc.bg_color[2] = 0.0f; pc.bg_color[3] = 0.0f;
            pc.flags |= kPreviewFlagTransparentBackdrop;
            break;
    }

    pc.style_params[0] = std::max(params.corner_radius_px, 0.0f);
    pc.style_params[1] = std::clamp(params.opacity, 0.0f, 1.0f);
    pc.style_params[2] = std::max(params.border_width_px, 0.0f);
    pc.style_params[3] = hdr_target_ && !display_linear ? display_white_ : 0.0f;
    std::memcpy(pc.border_color, params.border_color, sizeof(pc.border_color));

    // When rendering into an SRGB swapchain, convert sRGB push-constant colors to linear so they
    // composite linearly against the VK_FORMAT_R8G8B8A8_SRGB texture before hardware sRGB encode.
    // An inherited canvas fill already uses the native scene's attachment color convention.
    if (swapchain_is_srgb_ || hdr_target_) {
        if (hdr_target_ || !params.theme_bg_from_scene) convert_rgba_srgb_to_linear(pc.bg_color);
        convert_rgba_srgb_to_linear(pc.checker_a);
        convert_rgba_srgb_to_linear(pc.checker_b);
        convert_rgba_srgb_to_linear(pc.border_color);
        if (hdr_target_) for (auto* color : {pc.bg_color, pc.checker_a, pc.checker_b, pc.border_color})
            for (int c = 0; c < 3; ++c) color[c] *= display_white_;
    }

    api_->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_);
    api_->vkCmdBindDescriptorSets(
        cmd,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipeline_layout_,
        0,
        1,
        &set,
        0,
        nullptr
    );
    api_->vkCmdPushConstants(
        cmd,
        pipeline_layout_,
        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
        0,
        static_cast<uint32_t>(sizeof(pc)),
        &pc
    );
    api_->vkCmdDraw(cmd, 6u, 1u, 0u, 0u);
    return true;
}

bool VulkanPreviewRenderer::find_memory_type(
    uint32_t type_filter,
    VkMemoryPropertyFlags props,
    uint32_t& out_index
) const noexcept {
    VkPhysicalDeviceMemoryProperties mp{};
    api_->vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) != 0u && (mp.memoryTypes[i].propertyFlags & props) == props) {
            out_index = i;
            return true;
        }
    }
    return false;
}

bool VulkanPreviewRenderer::create_staging_buffer(
    VkDeviceSize size,
    StagingBuffer& out_staging,
    std::string& out_error
) const {
    out_staging = StagingBuffer{};

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    VkResult res = api_->vkCreateBuffer(device_, &bci, nullptr, &buf);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreateBuffer(preview staging)", res);
        return false;
    }

    VkMemoryRequirements req{};
    api_->vkGetBufferMemoryRequirements(device_, buf, &req);
    uint32_t mem_idx = 0;
    if (!find_memory_type(
            req.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            mem_idx)) {
        api_->vkDestroyBuffer(device_, buf, nullptr);
        out_error = "Failed finding host-visible coherent Vulkan memory for preview staging buffer.";
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    res = api_->vkAllocateMemory(device_, &mai, nullptr, &mem);
    if (res != VK_SUCCESS) {
        api_->vkDestroyBuffer(device_, buf, nullptr);
        out_error = format_vk_error("vkAllocateMemory(preview staging)", res);
        return false;
    }

    res = api_->vkBindBufferMemory(device_, buf, mem, 0);
    if (res != VK_SUCCESS) {
        api_->vkDestroyBuffer(device_, buf, nullptr);
        api_->vkFreeMemory(device_, mem, nullptr);
        out_error = format_vk_error("vkBindBufferMemory(preview staging)", res);
        return false;
    }

    void* mapped = nullptr;
    res = api_->vkMapMemory(device_, mem, 0, size, 0, &mapped);
    if (res != VK_SUCCESS || mapped == nullptr) {
        api_->vkDestroyBuffer(device_, buf, nullptr);
        api_->vkFreeMemory(device_, mem, nullptr);
        out_error = format_vk_error("vkMapMemory(preview staging)", res);
        return false;
    }

    out_staging.buffer = buf;
    out_staging.memory = mem;
    out_staging.mapped = mapped;
    out_staging.capacity = size;
    out_staging.in_flight_slot_mask = 0u;
    return true;
}

void VulkanPreviewRenderer::destroy_staging_buffer(StagingBuffer& stg) const noexcept {
    if (device_ == VK_NULL_HANDLE) {
        stg = StagingBuffer{};
        return;
    }
    if (stg.mapped != nullptr && stg.memory != VK_NULL_HANDLE) {
        api_->vkUnmapMemory(device_, stg.memory);
        stg.mapped = nullptr;
    }
    if (stg.buffer != VK_NULL_HANDLE) {
        api_->vkDestroyBuffer(device_, stg.buffer, nullptr);
        stg.buffer = VK_NULL_HANDLE;
    }
    if (stg.memory != VK_NULL_HANDLE) {
        api_->vkFreeMemory(device_, stg.memory, nullptr);
        stg.memory = VK_NULL_HANDLE;
    }
    stg.capacity = 0;
    stg.in_flight_slot_mask = 0;
}

bool VulkanPreviewRenderer::create_gpu_texture(
    uint32_t width,
    uint32_t height,
    VkFormat format,
    GpuTexture& out_tex,
    std::string& out_error
) const {
    out_tex = GpuTexture{};

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1u};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage img = VK_NULL_HANDLE;
    VkResult res = api_->vkCreateImage(device_, &ici, nullptr, &img);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreateImage(preview)", res);
        return false;
    }

    VkMemoryRequirements req{};
    api_->vkGetImageMemoryRequirements(device_, img, &req);
    uint32_t mem_idx = 0;
    if (!find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mem_idx)
        && !find_memory_type(req.memoryTypeBits, 0, mem_idx)) {
        api_->vkDestroyImage(device_, img, nullptr);
        out_error = "Failed finding Vulkan memory type for preview image.";
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    res = api_->vkAllocateMemory(device_, &mai, nullptr, &mem);
    if (res != VK_SUCCESS) {
        api_->vkDestroyImage(device_, img, nullptr);
        out_error = format_vk_error("vkAllocateMemory(preview image)", res);
        return false;
    }

    res = api_->vkBindImageMemory(device_, img, mem, 0);
    if (res != VK_SUCCESS) {
        api_->vkDestroyImage(device_, img, nullptr);
        api_->vkFreeMemory(device_, mem, nullptr);
        out_error = format_vk_error("vkBindImageMemory(preview image)", res);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = format;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;

    VkImageView view = VK_NULL_HANDLE;
    res = api_->vkCreateImageView(device_, &ivci, nullptr, &view);
    if (res != VK_SUCCESS) {
        api_->vkDestroyImage(device_, img, nullptr);
        api_->vkFreeMemory(device_, mem, nullptr);
        out_error = format_vk_error("vkCreateImageView(preview)", res);
        return false;
    }

    out_tex.image = img;
    out_tex.memory = mem;
    out_tex.view = view;
    out_tex.width = width;
    out_tex.height = height;
    out_tex.format = format;
    out_tex.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    out_tex.generation = 0;
    out_tex.in_flight_slot_mask = 0;
    return true;
}

void VulkanPreviewRenderer::destroy_gpu_texture(GpuTexture& tex) const noexcept {
    if (device_ == VK_NULL_HANDLE) {
        tex = GpuTexture{};
        return;
    }
    if (tex.view != VK_NULL_HANDLE) {
        api_->vkDestroyImageView(device_, tex.view, nullptr);
        tex.view = VK_NULL_HANDLE;
    }
    if (tex.image != VK_NULL_HANDLE) {
        api_->vkDestroyImage(device_, tex.image, nullptr);
        tex.image = VK_NULL_HANDLE;
    }
    if (tex.memory != VK_NULL_HANDLE) {
        api_->vkFreeMemory(device_, tex.memory, nullptr);
        tex.memory = VK_NULL_HANDLE;
    }
    tex.width = 0;
    tex.height = 0;
    tex.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    tex.in_flight_slot_mask = 0;
}

VkShaderModule VulkanPreviewRenderer::create_shader_module(const uint8_t* spv_bytes, size_t spv_size) const {
    if (spv_bytes == nullptr || spv_size < 4u || (spv_size % 4u) != 0u) {
        return VK_NULL_HANDLE;
    }

    std::vector<uint32_t> aligned_copy;
    const uint32_t* code_ptr = nullptr;
    if ((reinterpret_cast<uintptr_t>(spv_bytes) % alignof(uint32_t)) == 0u) {
        code_ptr = reinterpret_cast<const uint32_t*>(spv_bytes);
    } else {
        aligned_copy.resize(spv_size / sizeof(uint32_t));
        std::memcpy(aligned_copy.data(), spv_bytes, spv_size);
        code_ptr = aligned_copy.data();
    }

    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_size;
    smci.pCode = code_ptr;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (api_->vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VulkanPreviewRenderer::create_graphics_pipeline(
    VkRenderPass render_pass,
    uint32_t subpass,
    const uint8_t* vs_bytes,
    size_t vs_size,
    const uint8_t* fs_bytes,
    size_t fs_size,
    VkPipeline& out_pipeline,
    std::string& out_error
) const {
    out_pipeline = VK_NULL_HANDLE;
    VkShaderModule vs = create_shader_module(vs_bytes, vs_size);
    VkShaderModule fs = create_shader_module(fs_bytes, fs_size);
    if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) {
        if (vs != VK_NULL_HANDLE) api_->vkDestroyShaderModule(device_, vs, nullptr);
        if (fs != VK_NULL_HANDLE) api_->vkDestroyShaderModule(device_, fs, nullptr);
        out_error = "vkCreateShaderModule failed for preview shaders.";
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo vp_state{};
    vp_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp_state.viewportCount = 1;
    vp_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rast{};
    rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rast.polygonMode = VK_POLYGON_MODE_FILL;
    rast.cullMode = VK_CULL_MODE_NONE;
    rast.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rast.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState blend_att{};
    blend_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT
        | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    blend_att.blendEnable = VK_TRUE;
    blend_att.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend_att.colorBlendOp = VK_BLEND_OP_ADD;
    blend_att.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    blend_att.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend_att.alphaBlendOp = VK_BLEND_OP_ADD;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &blend_att;

    const VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp_state;
    gpci.pRasterizationState = &rast;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &blend;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipeline_layout_;
    gpci.renderPass = render_pass;
    gpci.subpass = subpass;

    const VkResult res = api_->vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_pipeline);
    api_->vkDestroyShaderModule(device_, vs, nullptr);
    api_->vkDestroyShaderModule(device_, fs, nullptr);
    if (res != VK_SUCCESS) {
        out_error = format_vk_error("vkCreateGraphicsPipelines", res);
        return false;
    }
    return true;
}

void VulkanPreviewRenderer::reclaim_slot_resources(uint32_t frame_index) noexcept {
    const uint32_t bit = (1u << frame_index);
    submitted_fences_[frame_index] = VK_NULL_HANDLE;
    for (uint32_t texture_slot : fence_tracked_textures_) {
        auto& texture = textures_[texture_slot];
        auto& slot = texture.frames[frame_index];
        slot.staging_used_this_frame = false;
        slot.staging.in_flight_slot_mask &= ~bit;
        if (!slot.has_unrecorded_upload
            && slot.staging.buffer != VK_NULL_HANDLE
            && slot.staging.in_flight_slot_mask == 0u
            && slot.staging.capacity > cached_staging_limit(texture_slot)) {
            destroy_staging_buffer(slot.staging);
        }
        if (texture.image) texture.image->in_flight_slot_mask &= ~bit;
    }

    for (size_t i = 0; i < retired_textures_.size(); ) {
        retired_textures_[i].in_flight_slot_mask &= ~bit;
        if (retired_textures_[i].in_flight_slot_mask == 0u) {
            destroy_gpu_texture(retired_textures_[i]);
            retired_textures_[i] = retired_textures_.back();
            retired_textures_.pop_back();
        } else {
            ++i;
        }
    }

    for (size_t i = 0; i < retired_staging_.size(); ) {
        retired_staging_[i].in_flight_slot_mask &= ~bit;
        if (retired_staging_[i].in_flight_slot_mask == 0u) {
            destroy_staging_buffer(retired_staging_[i]);
            retired_staging_[i] = retired_staging_.back();
            retired_staging_.pop_back();
        } else {
            ++i;
        }
    }
}

void VulkanPreviewRenderer::retire_texture(GpuTexture& tex) {
    if (tex.image == VK_NULL_HANDLE && tex.view == VK_NULL_HANDLE && tex.memory == VK_NULL_HANDLE) {
        return;
    }
    if (tex.in_flight_slot_mask == 0u) {
        destroy_gpu_texture(tex);
    } else {
        retired_textures_.push_back(tex);
        tex = GpuTexture{};
    }
}

void VulkanPreviewRenderer::retire_staging(StagingBuffer& stg, uint32_t active_slot_index) {
    if (stg.buffer == VK_NULL_HANDLE && stg.memory == VK_NULL_HANDLE) {
        return;
    }
    stg.in_flight_slot_mask |= (1u << active_slot_index);
    retired_staging_.push_back(stg);
    stg = StagingBuffer{};
}

void VulkanPreviewRenderer::sync_descriptor_for_frame(TextureSlot& texture, uint32_t frame_index) noexcept {
    if (!texture.image) {
        return;
    }
    FrameSlot& slot = texture.frames[frame_index];
    if (slot.bound_texture_generation == texture.image->generation) {
        return;
    }

    write_sampled_image(slot.desc_set, texture.image->view);
    slot.bound_texture_generation = texture.image->generation;
}

void VulkanPreviewRenderer::write_sampled_image(VkDescriptorSet set, VkImageView view) noexcept {
    VkDescriptorImageInfo dii{};
    dii.sampler = VK_NULL_HANDLE; // ignored because layout uses immutable samplers
    dii.imageView = view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &dii;

    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = set;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[1].pImageInfo = &dii;

    api_->vkUpdateDescriptorSets(device_, 2u, writes, 0u, nullptr);
}

} // namespace cn::app::preview
