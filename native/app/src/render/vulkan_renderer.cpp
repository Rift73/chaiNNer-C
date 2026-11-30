#include "render/vulkan_renderer.hpp"
#include "render/hdr_surface.hpp"
#include "render/windows_display_color.hpp"
#include "preview/hdr_color.hpp"
#include <DirectXPackedVector.h>

#include "grid_band_dense_frag_spv.hpp"
#include "grid_band_frag_spv.hpp"
#include "grid_band_integral_frag_spv.hpp"
#include "grid_band_mask_frag_spv.hpp"
#include "grid_band_vert_spv.hpp"
#include "grid_frag_spv.hpp"
#include "grid_vert_spv.hpp"
#include "ui_edge_frag_spv.hpp"
#include "ui_edge_vert_spv.hpp"
#include "ui_plain_rect_frag_spv.hpp"
#include "ui_plain_rect_vert_spv.hpp"
#include "ui_rect_frag_spv.hpp"
#include "ui_rect_vert_spv.hpp"
#include "ui_text_frag_spv.hpp"
#include "ui_text_lcd_frag_spv.hpp"
#include "ui_text_vert_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <utility>

namespace cn::app {
namespace {

constexpr unsigned expand_text_luminance(unsigned bucket) noexcept {
    return (bucket << 5u) | (bucket << 2u) | (bucket >> 1u);
}

unsigned text_ink_bucket(float channel) noexcept {
    return static_cast<unsigned>(std::clamp(channel, 0.0f, 1.0f) * 255.0f + 0.5f) >> 5u;
}

uint8_t text_mask_preblend_key(const float (&color)[4]) noexcept {
    auto canonical_channel = [](float channel) {
        return expand_text_luminance(text_ink_bucket(channel));
    };
    // Skia canonicalizes the paint RGB before computing its three-bit A8 luminance.
    const unsigned luminance = (54u * canonical_channel(color[0]) + 183u * canonical_channel(color[1])
        + 19u * canonical_channel(color[2])) >> 8u;
    return static_cast<uint8_t>((luminance >> 5u) + 1u);
}

uint16_t text_subpixel_ink_key(const float (&color)[4]) noexcept {
    return static_cast<uint16_t>(text_ink_bucket(color[0])
        | (text_ink_bucket(color[1]) << 3u) | (text_ink_bucket(color[2]) << 6u));
}

bool byte_color_target(VkFormat format) noexcept {
    return format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM;
}

const std::array<uint8_t, 256>& text_mask_preblend_lut(const TextShaper& shaper, uint8_t key) {
    // Skia's SkMaskGamma maps device coverage for a complementary ink/background pair.
    // The byte-domain attachment then blends the adjusted coverage with the actual paint alpha.
    static const auto tables = [&shaper] {
        const auto params = shaper.windows_mask_blend_params();
        const auto linear = [gamma = params.gamma](float s) {
            if (gamma > 0.0f) return std::pow(s, gamma);
            return s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
        };
        const auto encoded = [gamma = params.gamma](float l) {
            if (gamma > 0.0f) return std::pow(l, 1.0f / gamma);
            return l <= 0.0031308f ? 12.92f * l : 1.055f * std::pow(l, 1.0f / 2.4f) - 0.055f;
        };
        std::array<std::array<uint8_t, 256>, 8> result{};
        for (unsigned bucket = 0; bucket < result.size(); ++bucket) {
            const float ink = static_cast<float>(expand_text_luminance(bucket)) / 255.0f;
            const float paper = 1.0f - ink;
            const float ink_linear = linear(ink);
            const float paper_linear = linear(paper);
            auto& lut = result[bucket];
            for (unsigned i = 1; i < 255; ++i) {
                const float coverage = static_cast<float>(i) / 255.0f;
                const float contrasted = coverage + coverage * (1.0f - coverage) * (params.contrast * paper_linear);
                const float blended = encoded(std::lerp(paper_linear, ink_linear, contrasted));
                const float adjusted = std::clamp((blended - paper) / (ink - paper), 0.0f, 1.0f);
                lut[i] = static_cast<uint8_t>(std::lround(adjusted * 255.0f));
            }
            lut.back() = 255;
        }
        return result;
    }();
    return tables[key - 1u];
}

struct GridDrawPushConstants {
    GridPushConstants grid;
    float first_band_y = 0.0f;
    float band_half_height = 0.0f; // zero draws the original scissored fullscreen triangle
    float band_pitch = 0.0f;
    float area_00 = 0.0f;
    float area_01 = 0.0f;
    float area_11 = 0.0f;
};
static_assert(offsetof(GridDrawPushConstants, first_band_y) == 96u);
static_assert(offsetof(GridDrawPushConstants, area_00) == 108u);
static_assert(sizeof(GridDrawPushConstants) == 120u);

constexpr size_t kMaxBandMaskSide = 5u;
constexpr size_t kMaxBandIntegralSide = 14u;
struct GridBandPushConstants {
    float center[2]{};
    float pitch = 0.0f;
    float reciprocal_pitch = 0.0f;
    float bg_rgba[4]{};
    float dot_rgba[4]{};
    float first_band_y = 0.0f;
    float band_half_height = 0.0f;
    float band_pitch = 0.0f;
    float first_row = 0.0f;
    float dot_radius = 0.0f;
    // Symmetric texel areas through 5x5, or one integral per integer cut through 14x14.
    float tile_data[kMaxBandIntegralSide + 1u]{};
};
static_assert(offsetof(GridBandPushConstants, pitch) == 8u);
static_assert(offsetof(GridBandPushConstants, bg_rgba) == 16u);
static_assert(offsetof(GridBandPushConstants, first_band_y) == 48u);
static_assert(offsetof(GridBandPushConstants, dot_radius) == 64u);
static_assert(offsetof(GridBandPushConstants, tile_data) == 68u);
static_assert(sizeof(GridBandPushConstants) == 128u);
static_assert(kMaxBandMaskSide * (kMaxBandMaskSide + 1u) / 2u <= kMaxBandIntegralSide + 1u);
constexpr VkShaderStageFlags kGridStages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

void prepare_grid_texel_areas(GridDrawPushConstants& draw) {
    const double radius = draw.grid.dot_radius;
    constexpr double kPi = 3.14159265358979323846;
    if (radius <= 0.5) {
        // The single texel occupies the first cell of the fast shader's 2x2 tile.
        draw.area_00 = static_cast<float>(kPi) * draw.grid.dot_radius * draw.grid.dot_radius;
        return;
    }
    if (radius > 1.0) return;

    // The SVG disk is centered at (r,r), so the texel boundary at 1 is 1-r
    // from the center on both axes. Integrate the strip between the center and
    // that cut once. The far corner is the overlap of the two identical caps.
    const double rr = radius * radius;
    const double disk_area = kPi * rr;
    const double cut = 1.0 - radius;
    const double cut_sq = cut * cut;
    const double strip = cut * std::sqrt(rr - cut_sq) + rr * std::asin(cut / radius);
    const double cap = 0.5 * disk_area - strip;
    const double corner = 2.0 * cut_sq < rr ? 0.25 * disk_area - strip + cut_sq : 0.0;
    draw.area_00 = static_cast<float>(std::clamp(2.0 * strip + corner, 0.0, 1.0));
    draw.area_01 = static_cast<float>(std::clamp(cap - corner, 0.0, 1.0));
    draw.area_11 = static_cast<float>(std::clamp(corner, 0.0, 1.0));
}

double disk_cut_integral(double reach, double radius, double rr) noexcept {
    return 0.5 * (reach * std::sqrt(std::max(0.0, rr - reach * reach))
        + rr * std::asin(reach / radius));
}

void prepare_band_mask(GridBandPushConstants& draw, size_t side) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    const double radius = draw.dot_radius;
    const double rr = radius * radius;
    const double quarter = 0.25 * kPi * rr;
    struct Cut {
        double reach;
        double square;
        double integral;
        double sign;
    };
    std::array<Cut, kMaxBandMaskSide + 1u> cuts{};
    for (size_t i = 0; i <= side; ++i) {
        const double coordinate = static_cast<double>(i) - radius;
        const double reach = std::min(std::abs(coordinate), radius);
        cuts[i] = {reach, reach * reach, disk_cut_integral(reach, radius, rr), coordinate < 0.0 ? -1.0 : 1.0};
    }
    // The prefix is a rectangle inside the disk, or the quadrant minus two disjoint caps.
    const auto prefix = [&](size_t x, size_t y) {
        const auto& a = cuts[x];
        const auto& b = cuts[y];
        const double area = a.square + b.square <= rr
            ? a.reach * b.reach : a.integral + b.integral - quarter;
        return a.sign * b.sign * area;
    };
    for (size_t y = 0; y < side; ++y) {
        for (size_t x = 0; x <= y; ++x) {
            const double area = prefix(x + 1u, y + 1u) + prefix(x, y) - prefix(x + 1u, y) - prefix(x, y + 1u);
            draw.tile_data[y * (y + 1u) / 2u + x] = static_cast<float>(std::clamp(area, 0.0, 1.0));
        }
    }
}

void prepare_band_integrals(GridBandPushConstants& draw, size_t side) noexcept {
    const double radius = draw.dot_radius;
    const double rr = radius * radius;
    for (size_t i = 0; i <= side; ++i) {
        const double reach = std::min(std::abs(static_cast<double>(i) - radius), radius);
        draw.tile_data[i] = static_cast<float>(disk_cut_integral(reach, radius, rr));
    }
}

VkDeviceSize align_up(VkDeviceSize v, VkDeviceSize align) noexcept {
    return (v + align - 1u) & ~(align - 1u);
}

bool env_flag_enabled(const char* name) noexcept {
    char buf[16]{};
    const DWORD n = ::GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    return n == 1 && buf[0] == '1';
}

bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) noexcept {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

} // namespace

VulkanRenderer::~VulkanRenderer() {
    shutdown();
}

bool VulkanRenderer::initialize(
    HWND hwnd,
    uint32_t width,
    uint32_t height,
    const FontAtlas& atlas,
    std::string& out_error,
    const std::optional<std::filesystem::path>& software_icd_manifest,
    const std::filesystem::path& fonts_dir
) {
    shutdown();
    stop_requested_.store(false, std::memory_order_release);
    fatal_error_ = false;
    device_lost_ = false;
    fallback_proven_generation_id_ = 0;
    storm_extent_tracking_ = false;
    storm_last_extent_ = {};
    hwnd_ = hwnd;
    desired_size_packed_.store(
        pack_size(std::max(width, 1u), std::max(height, 1u)),
        std::memory_order_release
    );
    framebuffer_resized_.store(false, std::memory_order_release);

    software_only_ = software_icd_manifest.has_value();
    if (!api_.load(software_icd_manifest, out_error) || !create_instance(out_error)) {
        shutdown();
        return false;
    }

    VkWin32SurfaceCreateInfoKHR surf_info{};
    surf_info.sType = VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR;
    surf_info.hinstance = ::GetModuleHandleW(nullptr);
    surf_info.hwnd = hwnd_;
    if (api_.vkCreateWin32SurfaceKHR(instance_, &surf_info, nullptr, &surface_) != VK_SUCCESS) {
        out_error = "vkCreateWin32SurfaceKHR failed.";
        shutdown();
        return false;
    }

    if (!pick_physical_device(out_error)) { shutdown(); return false; }
    if (!create_device(out_error)) { shutdown(); return false; }

    const RecreateOutcome sc_res = recreate_swapchain_internal(true, out_error);
    if (sc_res != RecreateOutcome::Ready || !active_swapchain_.has_value()) {
        if (out_error.empty()) {
            out_error = "Initial Vulkan swapchain creation failed (surface unavailable or 0x0).";
        }
        shutdown();
        return false;
    }

    if (!create_render_pass(out_error)) { shutdown(); return false; }
    if (!create_framebuffers_for(*active_swapchain_, out_error)) { shutdown(); return false; }
    if (!create_command_pool_and_sync(out_error)) { shutdown(); return false; }
    if (!upload_font_atlas(atlas, out_error)) { shutdown(); return false; }
    if (!create_pipelines(out_error)) { shutdown(); return false; }

    // Retain metrics-only fallback copy (zero CPU pixels) for emergency DirectWrite/atlas fallback.
    fallback_ascii_metrics_ = FontAtlas{};
    fallback_ascii_metrics_.width = atlas.width;
    fallback_ascii_metrics_.height = atlas.height;
    fallback_ascii_metrics_.base_px = atlas.base_px;
    fallback_ascii_metrics_.line_height = atlas.line_height;
    fallback_ascii_metrics_.ascent = atlas.ascent;
    fallback_ascii_metrics_.glyphs = atlas.glyphs;

    // Initialize render-worker-owned DirectWrite shaper + private bundled Open Sans / Roboto Mono /
    // Noto Emoji font collection once off the UI thread.
    std::string shaper_err;
    if (!text_shaper_.initialize(fonts_dir, shaper_err)) {
        text_shaper_failed_ = true;
        record_nonfatal_text_warning_once("DirectWrite text shaper unavailable: " + shaper_err);
    } else if (const std::string font_warn = text_shaper_.bundled_font_warning(); !font_warn.empty()) {
        record_nonfatal_text_warning_once(font_warn);
    }

    return true;
}

std::string VulkanRenderer::take_nonfatal_warning() {
    std::string out = std::move(pending_nonfatal_warning_);
    pending_nonfatal_warning_.clear();
    return out;
}

void VulkanRenderer::notify_resize(uint32_t width, uint32_t height) noexcept {
    desired_size_packed_.store(pack_size(width, height), std::memory_order_release);
    framebuffer_resized_.store(true, std::memory_order_release);
}

void VulkanRenderer::set_stop_signal(std::shared_ptr<const std::atomic<bool>> external_stop) noexcept {
    external_stop_ = std::move(external_stop);
}

void VulkanRenderer::request_stop() noexcept {
    stop_requested_.store(true, std::memory_order_release);
}

void VulkanRenderer::clear_stop() noexcept {
    stop_requested_.store(false, std::memory_order_release);
}

bool VulkanRenderer::create_instance(std::string& out_error) {
    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "chaiNNer";
    app_info.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.pEngineName = "chaiNNer-C Native";
    app_info.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    app_info.apiVersion = VK_API_VERSION_1_1;

    uint32_t inst_ext_count = 0;
    api_.vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(inst_ext_count);
    if (inst_ext_count > 0) {
        api_.vkEnumerateInstanceExtensionProperties(nullptr, &inst_ext_count, avail_exts.data());
    }

    std::vector<const char*> extensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_WIN32_SURFACE_EXTENSION_NAME,
    };

    has_swapchain_colorspace_ = has_extension(avail_exts, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    if (has_swapchain_colorspace_) extensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);

    has_surface_maint1_khr_ = false;
    has_surface_maint1_ext_ = false;
#if defined(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) \
    && (defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) || defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME))
    const bool has_surf_caps2 = has_extension(avail_exts, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    bool want_khr_surf_maint1 = false;
    bool want_ext_surf_maint1 = false;
#if defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    if (has_surf_caps2 && has_extension(avail_exts, VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME)) {
        want_khr_surf_maint1 = true;
    }
#endif
#if defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    if (has_surf_caps2 && has_extension(avail_exts, VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME)) {
        want_ext_surf_maint1 = true;
    }
#endif
    (void)has_surf_caps2;
    if (want_khr_surf_maint1 || want_ext_surf_maint1) {
        extensions.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
#if defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
        if (want_khr_surf_maint1) {
            extensions.push_back(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
            has_surface_maint1_khr_ = true;
        }
#endif
#if defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
        if (want_ext_surf_maint1) {
            extensions.push_back(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
            has_surface_maint1_ext_ = true;
        }
#endif
    }
#endif

    std::vector<const char*> layers;
    if (!software_only_ && env_flag_enabled("CHAINNER_C_VK_VALIDATION")) {
        uint32_t layer_count = 0;
        api_.vkEnumerateInstanceLayerProperties(&layer_count, nullptr);
        std::vector<VkLayerProperties> avail(layer_count);
        if (layer_count > 0) {
            api_.vkEnumerateInstanceLayerProperties(&layer_count, avail.data());
        }
        for (const auto& lp : avail) {
            if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                break;
            }
        }
    }

    VkInstanceCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.pApplicationInfo = &app_info;
    ci.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    ci.ppEnabledExtensionNames = extensions.data();
    ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

    const VkResult res = api_.vkCreateInstance(&ci, nullptr, &instance_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateInstance failed (VkResult " + std::to_string(static_cast<int>(res)) + ").";
        return false;
    }
    return api_.bind_instance(instance_, out_error);
}

bool VulkanRenderer::pick_physical_device(std::string& out_error) {
    uint32_t count = 0;
    api_.vkEnumeratePhysicalDevices(instance_, &count, nullptr);
    if (count == 0) {
        out_error = "No Vulkan physical devices found.";
        return false;
    }
    std::vector<VkPhysicalDevice> devs(count);
    api_.vkEnumeratePhysicalDevices(instance_, &count, devs.data());

    int best_score = -1;
    swapchain_maint_mode_ = SwapchainMaintMode::None;

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        api_.vkGetPhysicalDeviceProperties(pd, &props);
        if (software_only_ && props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) continue;

        uint32_t ext_count = 0;
        api_.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        if (ext_count > 0) {
            api_.vkEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, exts.data());
        }
        if (!has_extension(exts, VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            continue;
        }

        uint32_t qcount = 0;
        api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        if (qcount > 0) {
            api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qprops.data());
        }

        int gfx = -1;
        int pres = -1;
        for (uint32_t i = 0; i < qcount; ++i) {
            VkBool32 surf_ok = VK_FALSE;
            api_.vkGetPhysicalDeviceSurfaceSupportKHR(pd, i, surface_, &surf_ok);
            if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && surf_ok) {
                gfx = static_cast<int>(i);
                pres = static_cast<int>(i);
                break;
            }
            if ((qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && gfx < 0) gfx = static_cast<int>(i);
            if (surf_ok && pres < 0) pres = static_cast<int>(i);
        }
        if (gfx < 0 || pres < 0) continue;

        uint32_t fmt_count = 0;
        uint32_t mode_count = 0;
        api_.vkGetPhysicalDeviceSurfaceFormatsKHR(pd, surface_, &fmt_count, nullptr);
        api_.vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface_, &mode_count, nullptr);
        if (fmt_count == 0 || mode_count == 0) continue;

        // Probe optional KHR/EXT swapchain_maintenance1 ONLY when instance surface dependency
        // AND device extension AND positive feature bit are all present (Vulkan 1.1+ core Features2).
        SwapchainMaintMode cand_maint = SwapchainMaintMode::None;
        if (props.apiVersion >= VK_API_VERSION_1_1) {
#if defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
            if (cand_maint == SwapchainMaintMode::None
                && has_surface_maint1_khr_
                && has_extension(exts, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
                VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR maint_feat{};
                maint_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR;
                VkPhysicalDeviceFeatures2 feat2{};
                feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feat2.pNext = &maint_feat;
                api_.vkGetPhysicalDeviceFeatures2(pd, &feat2);
                if (maint_feat.swapchainMaintenance1 == VK_TRUE) {
                    cand_maint = SwapchainMaintMode::Khr;
                }
            }
#endif
#if defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
            if (cand_maint == SwapchainMaintMode::None
                && has_surface_maint1_ext_
                && has_extension(exts, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)) {
                VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT maint_feat{};
                maint_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT;
                VkPhysicalDeviceFeatures2 feat2{};
                feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
                feat2.pNext = &maint_feat;
                api_.vkGetPhysicalDeviceFeatures2(pd, &feat2);
                if (maint_feat.swapchainMaintenance1 == VK_TRUE) {
                    cand_maint = SwapchainMaintMode::Ext;
                }
            }
#endif
        }

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 70;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 20;

        if (score > best_score) {
            best_score = score;
            physical_device_ = pd;
            graphics_family_ = static_cast<uint32_t>(gfx);
            present_family_ = static_cast<uint32_t>(pres);
            device_name_ = props.deviceName;
            max_image_dimension_2d_ = props.limits.maxImageDimension2D > 0u
                ? props.limits.maxImageDimension2D
                : 4096u;
            swapchain_maint_mode_ = cand_maint;
        }
    }

    if (physical_device_ == VK_NULL_HANDLE) {
        out_error = software_only_
            ? "The bundled driver exposed no CPU device with graphics and Win32 swapchain support."
            : "No suitable Vulkan device with graphics and Win32 swapchain support was found.";
        return false;
    }
    return true;
}

bool VulkanRenderer::create_device(std::string& out_error) {
    const std::set<uint32_t> families = {graphics_family_, present_family_};
    std::vector<VkDeviceQueueCreateInfo> qinfos;
    const float prio = 1.0f;
    for (uint32_t fam : families) {
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = fam;
        qi.queueCount = 1;
        qi.pQueuePriorities = &prio;
        qinfos.push_back(qi);
    }

    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceFeatures features{};

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = static_cast<uint32_t>(qinfos.size());
    dci.pQueueCreateInfos = qinfos.data();
    dci.pEnabledFeatures = &features;

#if defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    VkPhysicalDeviceSwapchainMaintenance1FeaturesKHR khr_maint_feat{};
    khr_maint_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_KHR;
    khr_maint_feat.swapchainMaintenance1 = VK_TRUE;
    if (swapchain_maint_mode_ == SwapchainMaintMode::Khr) {
        dev_exts.push_back(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
        dci.pNext = &khr_maint_feat;
    }
#endif
#if defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT ext_maint_feat{};
    ext_maint_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT;
    ext_maint_feat.swapchainMaintenance1 = VK_TRUE;
    if (swapchain_maint_mode_ == SwapchainMaintMode::Ext) {
        dev_exts.push_back(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
        dci.pNext = &ext_maint_feat;
    }
#endif

    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();

    const VkResult res = api_.vkCreateDevice(physical_device_, &dci, nullptr, &device_);
    if (res != VK_SUCCESS) {
        out_error = "vkCreateDevice failed (VkResult " + std::to_string(static_cast<int>(res)) + ").";
        return false;
    }
    if (!api_.bind_device(device_, out_error)) return false;

    api_.vkGetDeviceQueue(device_, graphics_family_, 0, &graphics_queue_);
    api_.vkGetDeviceQueue(device_, present_family_, 0, &present_queue_);
    return true;
}

void VulkanRenderer::mark_graphics_slot_completed(uint32_t slot_index) noexcept {
    if (slot_index >= kMaxFramesInFlight) {
        return;
    }
    frames_[slot_index].submitted = false;
    if (viewer_frames_retiring_) retire_viewer_frames();
    const uint32_t bit = (1u << slot_index);
    const uint32_t clear_bit = ~bit;

    auto clear_in_gen = [&](SwapchainGeneration& gen) noexcept {
        gen.graphics_slot_mask &= clear_bit;
        if ((gen.reacquire_proof_slot_mask & bit) != 0u) {
            gen.reacquire_proof_slot_mask &= clear_bit;
            if (gen.id > fallback_proven_generation_id_) {
                fallback_proven_generation_id_ = gen.id;
            }
        }
        for (uint32_t& last_slot : gen.image_last_graphics_slot) {
            if (last_slot == slot_index) {
                last_slot = UINT32_MAX;
            }
        }
    };

    if (active_swapchain_.has_value()) {
        clear_in_gen(*active_swapchain_);
    }
    for (auto& gen : retired_swapchains_) {
        clear_in_gen(gen);
    }
}

void VulkanRenderer::mark_acquire_slot_signaled(uint32_t slot_index) noexcept {
    if (slot_index >= kMaxFramesInFlight) {
        return;
    }
    frames_[slot_index].acquire_state = AcquireFenceState::Signaled;
    const uint32_t bit = (1u << slot_index);
    const uint32_t clear_bit = ~bit;

    auto clear_in_gen = [&](SwapchainGeneration& gen) noexcept {
        gen.acquire_slot_mask &= clear_bit;
        if ((gen.reacquire_proof_acquire_slot_mask & bit) != 0u) {
            gen.reacquire_proof_acquire_slot_mask &= clear_bit;
            if (gen.id > fallback_proven_generation_id_) {
                fallback_proven_generation_id_ = gen.id;
            }
        }
    };

    if (active_swapchain_.has_value()) {
        clear_in_gen(*active_swapchain_);
    }
    for (auto& gen : retired_swapchains_) {
        clear_in_gen(gen);
    }
}

void VulkanRenderer::poll_graphics_fences() noexcept {
    if (device_ == VK_NULL_HANDLE || device_lost_) {
        return;
    }
    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        if (frames_[i].acquire_state == AcquireFenceState::Pending
            && frames_[i].acquire_fence != VK_NULL_HANDLE) {
            const VkResult ast = api_.vkGetFenceStatus(device_, frames_[i].acquire_fence);
            if (ast == VK_SUCCESS) {
                mark_acquire_slot_signaled(i);
            } else if (ast == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
                return;
            }
        }
        if (frames_[i].submitted && frames_[i].in_flight != VK_NULL_HANDLE) {
            const VkResult st = api_.vkGetFenceStatus(device_, frames_[i].in_flight);
            if (st == VK_SUCCESS) {
                mark_graphics_slot_completed(i);
            } else if (st == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
                return;
            }
        }
    }
}

void VulkanRenderer::destroy_generation_graphics_resources(SwapchainGeneration& gen) noexcept {
    if (device_ == VK_NULL_HANDLE || gen.graphics_resources_destroyed) {
        return;
    }
    for (VkFramebuffer fb : gen.framebuffers) {
        if (fb != VK_NULL_HANDLE) {
            api_.vkDestroyFramebuffer(device_, fb, nullptr);
        }
    }
    gen.framebuffers.clear();
    for (VkImageView iv : gen.views) {
        if (iv != VK_NULL_HANDLE) {
            api_.vkDestroyImageView(device_, iv, nullptr);
        }
    }
    gen.views.clear();
    gen.graphics_resources_destroyed = true;
}

void VulkanRenderer::recycle_present_fence(VkFence fence, bool is_signaled) noexcept {
    if (device_ == VK_NULL_HANDLE || fence == VK_NULL_HANDLE) {
        return;
    }
    if (is_signaled) {
        if (api_.vkResetFences(device_, 1, &fence) != VK_SUCCESS) {
            api_.vkDestroyFence(device_, fence, nullptr);
            return;
        }
    }
    if (free_present_fences_.size() < kMaxPooledPresentSync) {
        free_present_fences_.push_back(fence);
    } else {
        api_.vkDestroyFence(device_, fence, nullptr);
    }
}

void VulkanRenderer::recycle_present_semaphore(VkSemaphore sem) noexcept {
    if (device_ == VK_NULL_HANDLE || sem == VK_NULL_HANDLE) {
        return;
    }
    if (free_present_semaphores_.size() < kMaxPooledPresentSync) {
        free_present_semaphores_.push_back(sem);
    } else {
        api_.vkDestroySemaphore(device_, sem, nullptr);
    }
}

bool VulkanRenderer::acquire_present_sync(
    VkFence& out_fence,
    VkSemaphore& out_sem,
    std::string& out_error
) {
    out_fence = VK_NULL_HANDLE;
    out_sem = VK_NULL_HANDLE;

    if (!free_present_fences_.empty()) {
        out_fence = free_present_fences_.back();
        free_present_fences_.pop_back();
    } else {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        const VkResult r = api_.vkCreateFence(device_, &fci, nullptr, &out_fence);
        if (r != VK_SUCCESS) {
            out_error = "vkCreateFence(present) failed (VkResult " + std::to_string(static_cast<int>(r)) + ").";
            return false;
        }
    }

    if (!free_present_semaphores_.empty()) {
        out_sem = free_present_semaphores_.back();
        free_present_semaphores_.pop_back();
    } else {
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        const VkResult r = api_.vkCreateSemaphore(device_, &sci, nullptr, &out_sem);
        if (r != VK_SUCCESS) {
            recycle_present_fence(out_fence, false);
            out_fence = VK_NULL_HANDLE;
            out_error = "vkCreateSemaphore(present) failed (VkResult " + std::to_string(static_cast<int>(r)) + ").";
            return false;
        }
    }

    return true;
}

void VulkanRenderer::poll_generation_presents(SwapchainGeneration& gen) noexcept {
    if (device_ == VK_NULL_HANDLE || device_lost_ || swapchain_maint_mode_ == SwapchainMaintMode::None) {
        return;
    }
    for (size_t i = 0; i < gen.pending_presents.size(); ) {
        const PendingPresent pp = gen.pending_presents[i];
        if (pp.fence != VK_NULL_HANDLE) {
            const VkResult st = api_.vkGetFenceStatus(device_, pp.fence);
            if (st == VK_SUCCESS) {
                recycle_present_fence(pp.fence, true);
                recycle_present_semaphore(pp.render_finished);
                gen.pending_presents[i] = gen.pending_presents.back();
                gen.pending_presents.pop_back();
                continue;
            }
            if (st == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
                return;
            }
        }
        ++i;
    }
}

void VulkanRenderer::destroy_swapchain_generation(SwapchainGeneration& gen, bool recycle_to_pools) noexcept {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    destroy_generation_graphics_resources(gen);

    for (const PendingPresent& pp : gen.pending_presents) {
        if (recycle_to_pools && !device_lost_ && pp.fence != VK_NULL_HANDLE
            && api_.vkGetFenceStatus(device_, pp.fence) == VK_SUCCESS) {
            recycle_present_fence(pp.fence, true);
            recycle_present_semaphore(pp.render_finished);
        } else {
            if (pp.fence != VK_NULL_HANDLE) {
                api_.vkDestroyFence(device_, pp.fence, nullptr);
            }
            if (pp.render_finished != VK_NULL_HANDLE) {
                api_.vkDestroySemaphore(device_, pp.render_finished, nullptr);
            }
        }
    }
    gen.pending_presents.clear();

    for (const PendingPresent& up : gen.uncertain_presents) {
        if (up.fence != VK_NULL_HANDLE) {
            api_.vkDestroyFence(device_, up.fence, nullptr);
        }
        if (up.render_finished != VK_NULL_HANDLE) {
            api_.vkDestroySemaphore(device_, up.render_finished, nullptr);
        }
    }
    gen.uncertain_presents.clear();

    for (VkSemaphore s : gen.orphaned_signaled_semaphores) {
        if (s != VK_NULL_HANDLE) {
            api_.vkDestroySemaphore(device_, s, nullptr);
        }
    }
    gen.orphaned_signaled_semaphores.clear();

    for (VkSemaphore s : gen.image_render_finished) {
        if (s != VK_NULL_HANDLE) {
            api_.vkDestroySemaphore(device_, s, nullptr);
        }
    }
    gen.image_render_finished.clear();
    gen.images.clear();
    gen.image_presented_once.clear();
    gen.image_last_graphics_slot.clear();

    if (gen.swapchain != VK_NULL_HANDLE) {
        api_.vkDestroySwapchainKHR(device_, gen.swapchain, nullptr);
        gen.swapchain = VK_NULL_HANDLE;
    }
}

void VulkanRenderer::reap_retired_swapchains(bool try_wait_for_cap) noexcept {
    if (device_ == VK_NULL_HANDLE || device_lost_) {
        return;
    }

    auto nonblocking_pass = [&]() noexcept {
        poll_graphics_fences();
        if (device_lost_) {
            return;
        }
        if (preview_renderer_.is_initialized()) {
            preview_renderer_.poll_completed_fences();
        }
        if (active_swapchain_.has_value()) {
            poll_generation_presents(*active_swapchain_);
            if (active_swapchain_->graphics_slot_mask == 0u) {
                for (VkSemaphore s : active_swapchain_->orphaned_signaled_semaphores) {
                    if (s != VK_NULL_HANDLE) {
                        api_.vkDestroySemaphore(device_, s, nullptr);
                    }
                }
                active_swapchain_->orphaned_signaled_semaphores.clear();
            }
        }

        for (auto it = retired_swapchains_.begin(); it != retired_swapchains_.end(); ) {
            SwapchainGeneration& gen = *it;
            if (gen.graphics_slot_mask == 0u) {
                if (!gen.graphics_resources_destroyed) {
                    destroy_generation_graphics_resources(gen);
                }
                for (VkSemaphore s : gen.orphaned_signaled_semaphores) {
                    if (s != VK_NULL_HANDLE) {
                        api_.vkDestroySemaphore(device_, s, nullptr);
                    }
                }
                gen.orphaned_signaled_semaphores.clear();
            }
            poll_generation_presents(gen);
            if (device_lost_) {
                return;
            }

            // Per Khronos swapchain_semaphore_reuse guide & swapchain_recreation sample:
            // vkQueueWaitIdle / vkDeviceWaitIdle do NOT prove presentation-engine release, and
            // hitting a retired-swapchain cap NEVER implies safety. Legal destruction requires:
            //   1. All graphics_queue_ submissions referencing this generation completed via
            //      signaled graphics fence (gen.graphics_slot_mask == 0), AND
            //   2. Presentation completion is proven:
            //      - Zero presents were ever enqueued on this generation (!gen.had_present_enqueue), OR
            //      - Maintenance1 path: EVERY enqueued present fence (including OUT_OF_DATE and
            //        SURFACE_LOST) has signaled VK_SUCCESS (gen.pending_presents.empty()), OR
            //      - Vulkan 1.1 fallback path: a NEWER generation (id > gen.id) completed a graphics
            //        fence for a submission that waited on re-acquisition of a previously successfully
            //        presented image (gen.id < fallback_proven_generation_id_).
            bool present_proven_done = false;
            if (!gen.had_present_enqueue) {
                present_proven_done = true;
            } else if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
                present_proven_done = gen.pending_presents.empty();
            } else {
                present_proven_done = (gen.id < fallback_proven_generation_id_);
            }

            if (!gen.had_uncertain_present
                && gen.graphics_slot_mask == 0u
                && gen.acquire_slot_mask == 0u
                && present_proven_done) {
                destroy_swapchain_generation(gen, true);
                it = retired_swapchains_.erase(it);
            } else {
                ++it;
            }
        }
    };

    nonblocking_pass();
    if (!try_wait_for_cap || retired_swapchains_.empty() || device_lost_) {
        return;
    }

    const size_t cap = (swapchain_maint_mode_ != SwapchainMaintMode::None)
        ? kMaxRetiredSwapchainsMaint1
        : kMaxRetiredSwapchainsFallback;
    if (retired_swapchains_.size() < cap) {
        return;
    }

    // Bounded finite wait ONLY on genuine graphics / maintenance1 present fences whose
    // completion can legitimately prove retirement. Never fall back to vkQueueWaitIdle(present)
    // or force-destroy un-proven generations when the cap is reached.
    std::array<VkFence, 64> wait_fences{};
    uint32_t wait_count = 0;
    auto add_fence = [&](VkFence f) noexcept {
        if (f == VK_NULL_HANDLE || wait_count >= wait_fences.size()) {
            return;
        }
        for (uint32_t i = 0; i < wait_count; ++i) {
            if (wait_fences[i] == f) {
                return;
            }
        }
        wait_fences[wait_count++] = f;
    };

    if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
        const SwapchainGeneration& oldest = retired_swapchains_.front();
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if ((oldest.acquire_slot_mask & (1u << s)) != 0u) {
                add_fence(frames_[s].acquire_fence);
            }
            if ((oldest.graphics_slot_mask & (1u << s)) != 0u) {
                add_fence(frames_[s].in_flight);
            }
        }
        for (const PendingPresent& pp : oldest.pending_presents) {
            add_fence(pp.fence);
        }
    } else {
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (frames_[s].acquire_state == AcquireFenceState::Pending) {
                add_fence(frames_[s].acquire_fence);
            }
            if (frames_[s].submitted) {
                add_fence(frames_[s].in_flight);
            }
        }
    }

    if (wait_count > 0u) {
        const VkResult wr = api_.vkWaitForFences(
            device_,
            wait_count,
            wait_fences.data(),
            VK_TRUE,
            kDefaultFenceWaitTimeoutNs
        );
        if (wr == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
            fatal_error_ = true;
            return;
        }
        nonblocking_pass();
    }
}

void VulkanRenderer::reap_retired_resources() noexcept {
    uint32_t width = 0, height = 0;
    load_desired_size(width, height);
    if (viewer_pass_ && (!width || !height)) {
        viewer_frames_retiring_ = true;
        retire_viewer_frames();
    }
    reap_retired_swapchains(false);
}

VulkanRenderer::RetirementFollowup VulkanRenderer::retirement_followup() const noexcept {
    if (device_ == VK_NULL_HANDLE || device_lost_ || fatal_error_) {
        return RetirementFollowup::None;
    }
    if (retired_swapchains_.empty()) {
        return viewer_frames_retiring_ || preview_renderer_.retired_texture_count() != 0u
            || preview_renderer_.retired_staging_count() != 0u
            ? RetirementFollowup::WaitReap : RetirementFollowup::None;
    }
    if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
        // Maintenance1 present fences signal asynchronously without needing extra frames.
        return RetirementFollowup::WaitReap;
    }

    // Legacy Vulkan 1.1 fallback: find the newest retired generation that still awaits a
    // strictly newer generation's reacquisition proof fence (rather than merely its own
    // graphics/acquire fence).
    uint64_t newest_unproven_retired_id = 0;
    for (const auto& gen : retired_swapchains_) {
        if (!gen.had_uncertain_present
            && gen.had_present_enqueue
            && gen.id >= fallback_proven_generation_id_) {
            if (gen.id > newest_unproven_retired_id) {
                newest_unproven_retired_id = gen.id;
            }
        }
    }
    if (newest_unproven_retired_id == 0) {
        return RetirementFollowup::WaitReap;
    }

    // Suppress proof-frame requests ONLY when a pending reacquisition proof fence belongs to a
    // generation STRICTLY NEWER than `newest_unproven_retired_id`. On a quick second resize
    // G -> G+1, an older pending proof on G can only retire generations < G, leaving G itself
    // unproven unless G+1 reaches its own reacquisition proof.
    if (active_swapchain_.has_value()
        && active_swapchain_->id > newest_unproven_retired_id
        && (active_swapchain_->reacquire_proof_acquire_slot_mask != 0u
            || active_swapchain_->reacquire_proof_slot_mask != 0u)) {
        return RetirementFollowup::WaitReap;
    }
    for (const auto& gen : retired_swapchains_) {
        if (gen.id > newest_unproven_retired_id
            && (gen.reacquire_proof_acquire_slot_mask != 0u
                || gen.reacquire_proof_slot_mask != 0u)) {
            return RetirementFollowup::WaitReap;
        }
    }

    return active_swapchain_.has_value()
        ? RetirementFollowup::PresentProofFrame
        : RetirementFollowup::None;
}

uint32_t VulkanRenderer::fallback_proof_frame_budget() const noexcept {
    if (swapchain_maint_mode_ != SwapchainMaintMode::None || !active_swapchain_.has_value()) {
        return 0u;
    }
    // Presenting at most images.size() + 2 additional frames is sufficient on FIFO/MAILBOX
    // swapchains to cycle through unpresented images and reach a re-acquisition of a
    // previously presented image without ever spinning indefinitely.
    const size_t n = active_swapchain_->images.size();
    return static_cast<uint32_t>(std::clamp<size_t>(n + 2u, 3u, 8u));
}

VulkanRenderer::RecreateOutcome VulkanRenderer::recreate_swapchain_internal(bool initial, std::string& out_error) {
    out_error.clear();
    if (!initial && is_stop_requested()) {
        return RecreateOutcome::Cancelled;
    }

    const uint64_t size_before = desired_size_packed_.load(std::memory_order_acquire);
    const uint32_t req_w = static_cast<uint32_t>(size_before >> 32u);
    const uint32_t req_h = static_cast<uint32_t>(size_before & 0xFFFFFFFFULL);
    if (req_w == 0u || req_h == 0u) {
        reap_retired_swapchains(false);
        return RecreateOutcome::Minimized;
    }

    VkSurfaceCapabilitiesKHR caps{};
    const VkResult cap_res = api_.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps);
    if (cap_res != VK_SUCCESS) {
        if (cap_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed (VkResult "
            + std::to_string(static_cast<int>(cap_res)) + ").";
        return RecreateOutcome::FatalError;
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(req_w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(req_h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0u || extent.height == 0u) {
        reap_retired_swapchains(false);
        return RecreateOutcome::Minimized;
    }

    if (!initial) {
        reap_retired_swapchains(true);
        if (is_stop_requested()) {
            return RecreateOutcome::Cancelled;
        }
        if (device_lost_) {
            out_error = "Vulkan device was lost while retiring previous swapchains.";
            return RecreateOutcome::FatalError;
        }

        // Coalesce rapidly changing extents: if a newer WM_SIZE already arrived while we
        // queried capabilities or waited on fences, retry immediately with the newer extent.
        if (desired_size_packed_.load(std::memory_order_acquire) != size_before) {
            return RecreateOutcome::RetryNeeded;
        }

        const size_t cap = (swapchain_maint_mode_ != SwapchainMaintMode::None)
            ? kMaxRetiredSwapchainsMaint1
            : kMaxRetiredSwapchainsFallback;
        if (retired_swapchains_.size() >= cap) {
            if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
                // Maintenance1 present fences signal asynchronously without requiring another
                // swapchain; back off cleanly rather than growing past cap or forcing destroy.
                return RecreateOutcome::RetryNeeded;
            }
            // Unextended Vulkan 1.1 fallback: coalesce rapid resize storms until the target extent
            // settles for >= 24 ms, NEVER inferring safety from hitting cap. Once settled, allow
            // creating the single settled replacement swapchain while keeping un-proven retired
            // generations intact until the new generation presents and completes a reacquire fence.
            const auto now = std::chrono::steady_clock::now();
            if (!storm_extent_tracking_
                || storm_last_extent_.width != extent.width
                || storm_last_extent_.height != extent.height) {
                storm_extent_tracking_ = true;
                storm_last_extent_ = extent;
                storm_extent_stable_since_ = now;
                return RecreateOutcome::RetryNeeded;
            }
            if ((now - storm_extent_stable_since_) < std::chrono::milliseconds(24)) {
                return RecreateOutcome::RetryNeeded;
            }
            storm_extent_tracking_ = false;
        } else {
            storm_extent_tracking_ = false;
        }
    }

    uint32_t fmt_count = 0;
    const VkResult fmt_res = api_.vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_count, nullptr);
    if (fmt_res != VK_SUCCESS || fmt_count == 0u) {
        fatal_error_ = true;
        out_error = "Vulkan surface reported zero usable formats.";
        return RecreateOutcome::FatalError;
    }
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    api_.vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_count, formats.data());

    const auto display = has_swapchain_colorspace_ ? window_display_color(hwnd_) : WindowsDisplayColor{};
    VkFormatProperties fp16{};
    if (display.hdr) api_.vkGetPhysicalDeviceFormatProperties(physical_device_, VK_FORMAT_R16G16B16A16_SFLOAT, &fp16);
    constexpr auto needed = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    const auto chosen = select_preview_surface(formats, render_pass_format_,
        display.hdr && (fp16.optimalTilingFeatures & needed) == needed);
    if (chosen.format == VK_FORMAT_UNDEFINED) {
        out_error = "The display offers neither an SDR surface nor a supported HDR scRGB surface.";
        return RecreateOutcome::FatalError;
    }
    const float new_white = chosen.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT ? display.sdr_white : 0.0f;

    uint32_t img_count = caps.minImageCount + 1u;
    if (caps.maxImageCount > 0u && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    // Per Vulkan spec, passing oldSwapchain retires oldSwapchain EVEN IF vkCreateSwapchainKHR fails.
    // Move the existing active generation into retired_swapchains_ unconditionally before creation so
    // it is never reused as oldSwapchain twice and always undergoes legal deferred retirement.
    VkSwapchainKHR old_handle = VK_NULL_HANDLE;
    if (active_swapchain_.has_value()) {
        old_handle = active_swapchain_->swapchain;
        retired_swapchains_.push_back(std::move(*active_swapchain_));
        active_swapchain_.reset();
    }

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = surface_;
    sci.minImageCount = img_count;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

    const uint32_t qf_indices[2] = {graphics_family_, present_family_};
    if (graphics_family_ != present_family_) {
        sci.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
        sci.queueFamilyIndexCount = 2;
        sci.pQueueFamilyIndices = qf_indices;
    } else {
        sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    }

    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = old_handle;

    VkSwapchainKHR new_sc = VK_NULL_HANDLE;
    const VkResult create_res = api_.vkCreateSwapchainKHR(device_, &sci, nullptr, &new_sc);
    if (create_res != VK_SUCCESS) {
        // Re-check whether the window transitioned to 0x0 or resized concurrently on Win32.
        // Note: old_handle was ALREADY moved to retired_swapchains_ above (retired per Vulkan spec).
        uint32_t cur_w = 0;
        uint32_t cur_h = 0;
        load_desired_size(cur_w, cur_h);
        VkSurfaceCapabilitiesKHR latest_caps{};
        const bool caps_ok = (api_.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &latest_caps) == VK_SUCCESS);
        const bool became_zero = (cur_w == 0u || cur_h == 0u)
            || (caps_ok && (latest_caps.currentExtent.width == 0u || latest_caps.currentExtent.height == 0u));
        if (became_zero && create_res != VK_ERROR_SURFACE_LOST_KHR && create_res != VK_ERROR_DEVICE_LOST) {
            framebuffer_resized_.store(true, std::memory_order_release);
            reap_retired_swapchains(false);
            return RecreateOutcome::Minimized;
        }
        if (!initial && create_res == VK_ERROR_OUT_OF_DATE_KHR) {
            framebuffer_resized_.store(true, std::memory_order_release);
            reap_retired_swapchains(false);
            return is_stop_requested() ? RecreateOutcome::Cancelled : RecreateOutcome::RetryNeeded;
        }
        if (create_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkCreateSwapchainKHR failed (VkResult " + std::to_string(static_cast<int>(create_res)) + ").";
        return RecreateOutcome::FatalError;
    }

    // Rare surface format change: legally drain graphics work and rebuild render pass + pipelines
    // (including preview pipeline / color space) before creating framebuffers for the new generation.
    const bool white_changed = new_white != hdr_sdr_white_;
    hdr_sdr_white_ = new_white;
    preview_renderer_.set_display_white(new_white);
    if (!initial && render_pass_ != VK_NULL_HANDLE && (chosen.format != render_pass_format_ || white_changed)) {
        if (!rebuild_render_pass_and_pipelines(chosen.format, out_error)) {
            api_.vkDestroySwapchainKHR(device_, new_sc, nullptr);
            fatal_error_ = true;
            return RecreateOutcome::FatalError;
        }
    }

    SwapchainGeneration next_gen{};
    next_gen.id = ++next_swapchain_gen_id_;
    next_gen.swapchain = new_sc;
    next_gen.format = chosen.format;
    next_gen.color_space = chosen.colorSpace;
    next_gen.extent = extent;

    uint32_t sc_count = 0;
    api_.vkGetSwapchainImagesKHR(device_, new_sc, &sc_count, nullptr);
    if (sc_count == 0u) {
        destroy_swapchain_generation(next_gen, false);
        fatal_error_ = true;
        out_error = "vkGetSwapchainImagesKHR returned zero images.";
        return RecreateOutcome::FatalError;
    }
    next_gen.images.resize(sc_count);
    api_.vkGetSwapchainImagesKHR(device_, new_sc, &sc_count, next_gen.images.data());

    next_gen.views.resize(sc_count, VK_NULL_HANDLE);
    next_gen.image_presented_once.assign(sc_count, false);
    next_gen.image_last_graphics_slot.assign(sc_count, UINT32_MAX);

    if (swapchain_maint_mode_ == SwapchainMaintMode::None) {
        next_gen.image_render_finished.resize(sc_count, VK_NULL_HANDLE);
    }

    VkSemaphoreCreateInfo sem_ci{};
    sem_ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (uint32_t i = 0; i < sc_count; ++i) {
        VkImageViewCreateInfo iv{};
        iv.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv.image = next_gen.images[i];
        iv.viewType = VK_IMAGE_VIEW_TYPE_2D;
        iv.format = next_gen.format;
        iv.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        iv.subresourceRange.baseMipLevel = 0;
        iv.subresourceRange.levelCount = 1;
        iv.subresourceRange.baseArrayLayer = 0;
        iv.subresourceRange.layerCount = 1;
        if (api_.vkCreateImageView(device_, &iv, nullptr, &next_gen.views[i]) != VK_SUCCESS) {
            destroy_swapchain_generation(next_gen, false);
            fatal_error_ = true;
            out_error = "vkCreateImageView failed for swapchain.";
            return RecreateOutcome::FatalError;
        }
        if (swapchain_maint_mode_ == SwapchainMaintMode::None) {
            if (api_.vkCreateSemaphore(device_, &sem_ci, nullptr, &next_gen.image_render_finished[i]) != VK_SUCCESS) {
                destroy_swapchain_generation(next_gen, false);
                fatal_error_ = true;
                out_error = "vkCreateSemaphore failed for swapchain.";
                return RecreateOutcome::FatalError;
            }
        }
    }

    if (!initial && render_pass_ != VK_NULL_HANDLE) {
        if (!create_framebuffers_for(next_gen, out_error)) {
            destroy_swapchain_generation(next_gen, false);
            fatal_error_ = true;
            return RecreateOutcome::FatalError;
        }
    }

    swapchain_format_ = next_gen.format;
    swapchain_extent_ = next_gen.extent;
    active_swapchain_ = std::move(next_gen);

    // Clear framebuffer_resized_ only if no newer WM_SIZE arrived concurrently during recreation.
    if (desired_size_packed_.load(std::memory_order_acquire) == size_before) {
        framebuffer_resized_.store(false, std::memory_order_release);
    }

    if (!initial) {
        reap_retired_swapchains(false);
    }
    return RecreateOutcome::Ready;
}

bool VulkanRenderer::create_color_pass(VkImageLayout final_layout, VkRenderPass& pass) const noexcept {
    VkAttachmentDescription color{};
    color.format = swapchain_format_;
    color.samples = VK_SAMPLE_COUNT_1_BIT;
    color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    color.finalLayout = final_layout;

    VkAttachmentReference ref{};
    ref.attachment = 0;
    ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &color;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;

    return api_.vkCreateRenderPass(device_, &rpci, nullptr, &pass) == VK_SUCCESS;
}

bool VulkanRenderer::create_render_pass(std::string& out_error) {
    if (!create_color_pass(VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, render_pass_)) {
        out_error = "vkCreateRenderPass failed.";
        return false;
    }
    render_pass_format_ = swapchain_format_;
    return true;
}

bool VulkanRenderer::create_framebuffers_for(SwapchainGeneration& gen, std::string& out_error) {
    gen.framebuffers.assign(gen.views.size(), VK_NULL_HANDLE);
    for (size_t i = 0; i < gen.views.size(); ++i) {
        VkFramebufferCreateInfo fbci{};
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = render_pass_;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &gen.views[i];
        fbci.width = gen.extent.width;
        fbci.height = gen.extent.height;
        fbci.layers = 1;
        if (api_.vkCreateFramebuffer(device_, &fbci, nullptr, &gen.framebuffers[i]) != VK_SUCCESS) {
            out_error = "vkCreateFramebuffer failed.";
            return false;
        }
    }
    return true;
}

void VulkanRenderer::destroy_main_pipelines() noexcept {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    const auto destroy_pipeline = [&](VkPipeline& p) noexcept {
        if (p != VK_NULL_HANDLE) { api_.vkDestroyPipeline(device_, p, nullptr); p = VK_NULL_HANDLE; }
    };
    const auto destroy_pipe = [&](VkPipeline& p, VkPipelineLayout& l) noexcept {
        destroy_pipeline(p);
        if (l != VK_NULL_HANDLE) { api_.vkDestroyPipelineLayout(device_, l, nullptr); l = VK_NULL_HANDLE; }
    };
    destroy_pipeline(lcd_text_pipeline_);
    destroy_pipe(text_pipeline_, text_layout_);
    destroy_pipe(edge_pipeline_, edge_layout_);
    destroy_pipe(plain_rect_pipeline_, plain_rect_layout_);
    destroy_pipe(rect_pipeline_, rect_layout_);
    destroy_pipeline(grid_band_dense_pipeline_);
    destroy_pipeline(grid_band_mask_pipeline_);
    destroy_pipeline(grid_band_integral_pipeline_);
    destroy_pipe(grid_band_pipeline_, grid_band_layout_);
    destroy_pipe(grid_pipeline_, grid_layout_);
}

bool VulkanRenderer::rebuild_render_pass_and_pipelines(VkFormat new_format, std::string& out_error) {
    // Only reached on a rare swapchain surface format change. Wait on every submitted
    // graphics_queue_ fence (all runtime graphics submissions use frames_[s].in_flight) so
    // every old framebuffer, image view, pipeline, and render pass is legally idle without
    // issuing a redundant vkQueueWaitIdle(graphics_queue_) or touching present semaphores.
    std::array<VkFence, kMaxFramesInFlight> gfx_fences{};
    uint32_t gfx_count = 0;
    for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
        if (frames_[s].submitted && frames_[s].in_flight != VK_NULL_HANDLE) {
            gfx_fences[gfx_count++] = frames_[s].in_flight;
        }
    }
    if (gfx_count > 0u) {
        const VkResult fw = api_.vkWaitForFences(device_, gfx_count, gfx_fences.data(), VK_TRUE, UINT64_MAX);
        if (fw != VK_SUCCESS) {
            if (fw == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
            }
            out_error = "vkWaitForFences(graphics) failed during format-change rebuild (VkResult "
                + std::to_string(static_cast<int>(fw)) + ").";
            return false;
        }
        for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
            if (frames_[s].submitted) {
                mark_graphics_slot_completed(s);
            }
        }
    }
    // Destroy framebuffers & image views referencing the old render pass across retired generations
    // while keeping their VkSwapchainKHR and presentation semaphores intact until present finishes.
    for (auto& gen : retired_swapchains_) {
        if (gen.graphics_slot_mask == 0u) {
            destroy_generation_graphics_resources(gen);
        }
    }

    destroy_main_pipelines();
    viewer_frames_retiring_ = true;
    retire_viewer_frames();
    const VkRenderPass old_rp = render_pass_;
    render_pass_ = VK_NULL_HANDLE;
    swapchain_format_ = new_format;

    if (!create_render_pass(out_error)) {
        if (old_rp != VK_NULL_HANDLE) {
            api_.vkDestroyRenderPass(device_, old_rp, nullptr);
        }
        return false;
    }
    if (!create_pipelines(out_error)) {
        if (old_rp != VK_NULL_HANDLE) {
            api_.vkDestroyRenderPass(device_, old_rp, nullptr);
        }
        return false;
    }
    if (preview_renderer_.is_initialized()) {
        if (!preview_renderer_.recreate_for_render_pass(render_pass_, 0, new_format, out_error)) {
            if (old_rp != VK_NULL_HANDLE) {
                api_.vkDestroyRenderPass(device_, old_rp, nullptr);
            }
            return false;
        }
        for (uint32_t index = 0; index < preview_uploads_.size(); ++index) {
            auto& upload = preview_uploads_[index];
            if (!preview_renderer_.has_prepared_upload(index)) upload.prepared_generation = 0u;
            if (!preview_renderer_.has_texture(index)) upload.active_generation = 0u;
        }
    }
    if (old_rp != VK_NULL_HANDLE) {
        api_.vkDestroyRenderPass(device_, old_rp, nullptr);
    }
    return true;
}

bool VulkanRenderer::find_memory_type(
    uint32_t type_filter,
    VkMemoryPropertyFlags props,
    uint32_t& out_index
) const noexcept {
    VkPhysicalDeviceMemoryProperties mp{};
    api_.vkGetPhysicalDeviceMemoryProperties(physical_device_, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && (mp.memoryTypes[i].propertyFlags & props) == props) {
            out_index = i;
            return true;
        }
    }
    return false;
}

bool VulkanRenderer::create_buffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags props,
    VkBuffer& out_buf,
    VkDeviceMemory& out_mem,
    std::string& out_error
) const {
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (api_.vkCreateBuffer(device_, &bci, nullptr, &out_buf) != VK_SUCCESS) {
        out_error = "vkCreateBuffer failed.";
        return false;
    }

    VkMemoryRequirements req{};
    api_.vkGetBufferMemoryRequirements(device_, out_buf, &req);
    uint32_t mem_idx = 0;
    if (!find_memory_type(req.memoryTypeBits, props, mem_idx)) {
        api_.vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        out_error = "Failed finding suitable Vulkan memory type.";
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (api_.vkAllocateMemory(device_, &mai, nullptr, &out_mem) != VK_SUCCESS) {
        api_.vkDestroyBuffer(device_, out_buf, nullptr);
        out_buf = VK_NULL_HANDLE;
        out_error = "vkAllocateMemory failed.";
        return false;
    }
    api_.vkBindBufferMemory(device_, out_buf, out_mem, 0);
    return true;
}

bool VulkanRenderer::ensure_upload_capacity(FrameSync& frame, VkDeviceSize required, std::string& out_error) {
    const VkDeviceSize min_cap = std::max<VkDeviceSize>(required, 512u * 1024u);
    if (frame.upload_buffer != VK_NULL_HANDLE && frame.upload_capacity >= min_cap) {
        return true;
    }
    if (frame.upload_mapped) {
        api_.vkUnmapMemory(device_, frame.upload_memory);
        frame.upload_mapped = nullptr;
    }
    if (frame.upload_buffer != VK_NULL_HANDLE) {
        api_.vkDestroyBuffer(device_, frame.upload_buffer, nullptr);
        frame.upload_buffer = VK_NULL_HANDLE;
    }
    if (frame.upload_memory != VK_NULL_HANDLE) {
        api_.vkFreeMemory(device_, frame.upload_memory, nullptr);
        frame.upload_memory = VK_NULL_HANDLE;
    }
    const VkDeviceSize new_cap = align_up(min_cap + (min_cap / 2u), 65536u);
    if (!create_buffer(
            new_cap,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            frame.upload_buffer,
            frame.upload_memory,
            out_error)) {
        return false;
    }
    if (api_.vkMapMemory(device_, frame.upload_memory, 0, new_cap, 0, &frame.upload_mapped) != VK_SUCCESS) {
        out_error = "vkMapMemory failed for dynamic upload buffer.";
        return false;
    }
    frame.upload_capacity = new_cap;
    return true;
}

bool VulkanRenderer::ensure_text_staging_capacity(
    FrameSync& frame,
    VkDeviceSize required,
    std::string& out_error
) {
    if (required == 0u) {
        return true;
    }
    if (required > kMaxTextStagingBytes) {
        out_error = "Shaped text upload exceeded per-frame staging budget.";
        return false;
    }
    const VkDeviceSize min_cap = std::min<VkDeviceSize>(
        std::max<VkDeviceSize>(required, 64u * 1024u),
        kMaxTextStagingBytes
    );
    if (frame.text_staging_buffer != VK_NULL_HANDLE && frame.text_staging_capacity >= min_cap) {
        return true;
    }
    if (frame.text_staging_mapped) {
        api_.vkUnmapMemory(device_, frame.text_staging_memory);
        frame.text_staging_mapped = nullptr;
    }
    if (frame.text_staging_buffer != VK_NULL_HANDLE) {
        api_.vkDestroyBuffer(device_, frame.text_staging_buffer, nullptr);
        frame.text_staging_buffer = VK_NULL_HANDLE;
    }
    if (frame.text_staging_memory != VK_NULL_HANDLE) {
        api_.vkFreeMemory(device_, frame.text_staging_memory, nullptr);
        frame.text_staging_memory = VK_NULL_HANDLE;
    }
    frame.text_staging_capacity = 0;

    const VkDeviceSize new_cap = std::min<VkDeviceSize>(
        align_up(min_cap + (min_cap / 2u), 65536u),
        kMaxTextStagingBytes
    );
    if (!create_buffer(
            new_cap,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            frame.text_staging_buffer,
            frame.text_staging_memory,
            out_error)) {
        return false;
    }
    const VkResult mr = api_.vkMapMemory(device_, frame.text_staging_memory, 0, new_cap, 0, &frame.text_staging_mapped);
    if (mr != VK_SUCCESS) {
        api_.vkDestroyBuffer(device_, frame.text_staging_buffer, nullptr);
        api_.vkFreeMemory(device_, frame.text_staging_memory, nullptr);
        frame.text_staging_buffer = VK_NULL_HANDLE;
        frame.text_staging_memory = VK_NULL_HANDLE;
        frame.text_staging_mapped = nullptr;
        if (mr == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        out_error = "vkMapMemory failed for shaped text staging buffer.";
        return false;
    }
    frame.text_staging_capacity = new_cap;
    return true;
}

bool VulkanRenderer::ensure_shaped_text_atlas(std::string& out_error) {
    if (shaped_font_image_ != VK_NULL_HANDLE && shaped_text_desc_set_ != VK_NULL_HANDLE) {
        return true;
    }
    if (shaped_atlas_failed_) {
        out_error = "Dynamic shaped text atlas previously failed initialization.";
        return false;
    }
    if (device_ == VK_NULL_HANDLE || desc_pool_ == VK_NULL_HANDLE
        || text_desc_layout_ == VK_NULL_HANDLE || font_sampler_ == VK_NULL_HANDLE) {
        out_error = "VulkanRenderer text descriptors are not initialized.";
        return false;
    }

    const uint32_t atlas_dim = std::min<uint32_t>(kMaxShapedAtlasDim, std::max<uint32_t>(512u, max_image_dimension_2d_));

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.extent.width = atlas_dim;
    ici.extent.height = atlas_dim;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.format = VK_FORMAT_R8_UNORM;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;

    VkResult r = api_.vkCreateImage(device_, &ici, nullptr, &shaped_font_image_);
    if (r != VK_SUCCESS) {
        if (r == VK_ERROR_DEVICE_LOST) device_lost_ = true;
        out_error = "vkCreateImage failed for dynamic shaped text atlas.";
        shaped_atlas_failed_ = true;
        return false;
    }

    VkMemoryRequirements req{};
    api_.vkGetImageMemoryRequirements(device_, shaped_font_image_, &req);
    uint32_t mem_idx = 0;
    if (!find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mem_idx)) {
        api_.vkDestroyImage(device_, shaped_font_image_, nullptr);
        shaped_font_image_ = VK_NULL_HANDLE;
        out_error = "Failed finding device-local memory for dynamic shaped text atlas.";
        shaped_atlas_failed_ = true;
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    r = api_.vkAllocateMemory(device_, &mai, nullptr, &shaped_font_memory_);
    if (r != VK_SUCCESS) {
        api_.vkDestroyImage(device_, shaped_font_image_, nullptr);
        shaped_font_image_ = VK_NULL_HANDLE;
        if (r == VK_ERROR_DEVICE_LOST) device_lost_ = true;
        out_error = "vkAllocateMemory failed for dynamic shaped text atlas.";
        shaped_atlas_failed_ = true;
        return false;
    }
    api_.vkBindImageMemory(device_, shaped_font_image_, shaped_font_memory_, 0);

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = shaped_font_image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8_UNORM;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    r = api_.vkCreateImageView(device_, &ivci, nullptr, &shaped_font_view_);
    if (r != VK_SUCCESS) {
        api_.vkDestroyImage(device_, shaped_font_image_, nullptr);
        api_.vkFreeMemory(device_, shaped_font_memory_, nullptr);
        shaped_font_image_ = VK_NULL_HANDLE;
        shaped_font_memory_ = VK_NULL_HANDLE;
        if (r == VK_ERROR_DEVICE_LOST) device_lost_ = true;
        out_error = "vkCreateImageView failed for dynamic shaped text atlas.";
        shaped_atlas_failed_ = true;
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &text_desc_layout_;
    r = api_.vkAllocateDescriptorSets(device_, &dsai, &shaped_text_desc_set_);
    if (r != VK_SUCCESS) {
        api_.vkDestroyImageView(device_, shaped_font_view_, nullptr);
        api_.vkDestroyImage(device_, shaped_font_image_, nullptr);
        api_.vkFreeMemory(device_, shaped_font_memory_, nullptr);
        shaped_font_view_ = VK_NULL_HANDLE;
        shaped_font_image_ = VK_NULL_HANDLE;
        shaped_font_memory_ = VK_NULL_HANDLE;
        if (r == VK_ERROR_DEVICE_LOST) device_lost_ = true;
        out_error = "vkAllocateDescriptorSets failed for dynamic shaped text atlas.";
        shaped_atlas_failed_ = true;
        return false;
    }

    VkDescriptorImageInfo dii{};
    dii.sampler = font_sampler_;
    dii.imageView = shaped_font_view_;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = shaped_text_desc_set_;
    wds.dstBinding = 0;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.descriptorCount = 1;
    wds.pImageInfo = &dii;
    api_.vkUpdateDescriptorSets(device_, 1, &wds, 0, nullptr);

    shaped_atlas_w_ = atlas_dim;
    shaped_atlas_h_ = atlas_dim;
    shaped_font_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    shelf_x_ = 0;
    shelf_y_ = 0;
    shelf_row_h_ = 0;
    return true;
}

void VulkanRenderer::record_nonfatal_text_warning_once(std::string msg) {
    if (!warned_nonfatal_text_ && !msg.empty()) {
        warned_nonfatal_text_ = true;
        pending_nonfatal_warning_ = std::move(msg);
    }
}

void VulkanRenderer::rollback_uncommitted_shaped_text() noexcept {
    if (!has_uncommitted_shaped_) {
        pending_text_copies_.clear();
        return;
    }
    if (uncommitted_evicted_shaped_cache_) {
        shaped_cache_.swap(*uncommitted_evicted_shaped_cache_);
        uncommitted_evicted_shaped_cache_.reset();
    } else {
        for (const auto& k : uncommitted_keys_) {
            shaped_cache_.erase(k);
        }
    }
    shelf_x_ = uncommitted_saved_shelf_x_;
    shelf_y_ = uncommitted_saved_shelf_y_;
    shelf_row_h_ = uncommitted_saved_shelf_h_;
    uncommitted_keys_.clear();
    has_uncommitted_shaped_ = false;
    pending_text_copies_.clear();
}

void VulkanRenderer::commit_shaped_text_frame(bool had_copies) noexcept {
    uncommitted_keys_.clear();
    uncommitted_evicted_shaped_cache_.reset();
    has_uncommitted_shaped_ = false;
    if (had_copies) {
        shaped_font_layout_ = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    pending_text_copies_.clear();
}

void VulkanRenderer::emit_fallback_ascii_run(
    const TextRun& run,
    std::vector<GlyphInstance>& out_glyphs
) const {
    if (run.text.empty() || !std::isfinite(run.font_px)
        || run.font_px < kMinTextFontPx || fallback_ascii_metrics_.base_px <= 0.0f) {
        return;
    }
    std::string fitted;
    std::string_view draw_str = run.text;
    if (run.max_width > 0.0f && has_text_ellipsis(run.ellipsis)) {
        fitted = fallback_ascii_metrics_.ellipsize(
            run.text, run.font_px, run.max_width, run.ellipsis == TextEllipsisMode::Start);
        if (fitted.empty()) return;
        draw_str = fitted;
    }

    float pen_x = run.anchor_x - run.scroll_x;
    if (run.align != TextAlign::Left) {
        const float tw = fallback_ascii_metrics_.measure_width(draw_str, run.font_px);
        pen_x = (run.align == TextAlign::Center) ? (run.anchor_x - tw * 0.5f) : (run.anchor_x - tw);
    }

    const float scale = run.font_px / fallback_ascii_metrics_.base_px;
    const bool hard_clip_w = (run.ellipsis == TextEllipsisMode::HardClip && run.max_width > 0.0f);
    const bool has_clip = run.force_clip_rect || hard_clip_w;
    float clip_x0 = run.force_clip_rect ? run.clip_rect[0] : -1e9f;
    float clip_y0 = run.force_clip_rect ? run.clip_rect[1] : -1e9f;
    float clip_x1 = run.force_clip_rect ? run.clip_rect[2] : +1e9f;
    float clip_y1 = run.force_clip_rect ? run.clip_rect[3] : +1e9f;
    if (hard_clip_w) {
        const float hx0 = (run.align == TextAlign::Center)
            ? (run.anchor_x - run.max_width * 0.5f)
            : ((run.align == TextAlign::Right) ? (run.anchor_x - run.max_width) : run.anchor_x);
        const float hx1 = hx0 + run.max_width;
        clip_x0 = std::max(clip_x0, hx0);
        clip_x1 = std::min(clip_x1, hx1);
    }

    size_t pos = 0u;
    while (pos < draw_str.size()) {
        const char ch = FontAtlas::next_fallback_character(draw_str, pos);
        const GlyphMetrics& gm = fallback_ascii_metrics_.glyph_for(ch);
        if (ch != ' ' && gm.width > 0.0f && gm.height > 0.0f) {
            float bx0 = pen_x + gm.x_offset * scale;
            float by0 = run.y + gm.y_offset * scale;
            float bx1 = bx0 + gm.width * scale;
            float by1 = by0 + gm.height * scale;
            float u0 = gm.u0, v0 = gm.v0, u1 = gm.u1, v1 = gm.v1;

            bool visible = true;
            if (has_clip) {
                const float nx0 = std::max(bx0, clip_x0);
                const float ny0 = std::max(by0, clip_y0);
                const float nx1 = std::min(bx1, clip_x1);
                const float ny1 = std::min(by1, clip_y1);
                if (nx1 <= nx0 || ny1 <= ny0) {
                    visible = false;
                } else {
                    const float bw = bx1 - bx0;
                    const float bh = by1 - by0;
                    const float tx0 = (nx0 - bx0) / bw;
                    const float tx1 = (nx1 - bx0) / bw;
                    const float ty0 = (ny0 - by0) / bh;
                    const float ty1 = (ny1 - by0) / bh;
                    u0 = gm.u0 + (gm.u1 - gm.u0) * tx0;
                    u1 = gm.u0 + (gm.u1 - gm.u0) * tx1;
                    v0 = gm.v0 + (gm.v1 - gm.v0) * ty0;
                    v1 = gm.v0 + (gm.v1 - gm.v0) * ty1;
                    bx0 = nx0; by0 = ny0; bx1 = nx1; by1 = ny1;
                }
            }
            if (visible) {
                GlyphInstance gi{};
                gi.bounds[0] = bx0; gi.bounds[1] = by0; gi.bounds[2] = bx1; gi.bounds[3] = by1;
                gi.uv[0] = u0; gi.uv[1] = v0; gi.uv[2] = u1; gi.uv[3] = v1;
                gi.color[0] = run.color[0];
                gi.color[1] = run.color[1];
                gi.color[2] = run.color[2];
                gi.color[3] = run.color[3];
                out_glyphs.push_back(gi);
            }
        }
        pen_x += gm.advance * scale;
    }
}

bool VulkanRenderer::prepare_shaped_text_for_frame(
    const FrameScene& scene,
    uint32_t frame_slot,
    std::string& out_fatal_error,
    TextShaper::SubpixelParams& canvas_subpixels
) {
    // Always roll back any uncommitted tiles from an earlier interrupted/retried WSI attempt.
    rollback_uncommitted_shaped_text();

    const auto clear_prepared_text = [&] {
        prepared_shaped_canvas_glyphs_.clear();
        prepared_shaped_chrome_glyphs_.clear();
        prepared_fallback_canvas_glyphs_.clear();
        prepared_fallback_chrome_glyphs_.clear();
        prepared_canvas_shaped_offsets_.assign(scene.canvas_text_runs.size() + 1u, 0u);
        prepared_canvas_fallback_offsets_.assign(scene.canvas_text_runs.size() + 1u, 0u);
        prepared_chrome_shaped_offsets_.assign(scene.chrome_text_runs.size() + 1u, 0u);
        prepared_chrome_fallback_offsets_.assign(scene.chrome_text_runs.size() + 1u, 0u);
        text_staging_cpu_.clear();
        pending_text_copies_.clear();
    };
    clear_prepared_text();

    if (scene.canvas_text_runs.empty() && scene.chrome_text_runs.empty()) {
        return true;
    }

    auto fallback_all = [&]() {
        clear_prepared_text();
        canvas_subpixels = {};
        for (size_t i = 0u; i < scene.canvas_text_runs.size(); ++i) {
            emit_fallback_ascii_run(scene.canvas_text_runs[i], prepared_fallback_canvas_glyphs_);
            prepared_canvas_fallback_offsets_[i + 1u] = prepared_fallback_canvas_glyphs_.size();
        }
        for (size_t i = 0u; i < scene.chrome_text_runs.size(); ++i) {
            emit_fallback_ascii_run(scene.chrome_text_runs[i], prepared_fallback_chrome_glyphs_);
            prepared_chrome_fallback_offsets_[i + 1u] = prepared_fallback_chrome_glyphs_.size();
        }
    };

    if (text_shaper_failed_ || shaped_atlas_failed_ || !text_shaper_.is_initialized()) {
        fallback_all();
        return true;
    }

    std::string atlas_err;
    if (!ensure_shaped_text_atlas(atlas_err)) {
        if (device_lost_) {
            fatal_error_ = true;
            out_fatal_error = atlas_err;
            return false;
        }
        record_nonfatal_text_warning_once(atlas_err);
        fallback_all();
        return true;
    }

    const float inv_aw = 1.0f / static_cast<float>(shaped_atlas_w_);
    const float inv_ah = 1.0f / static_cast<float>(shaped_atlas_h_);
    const uint32_t max_tile_w = (shaped_atlas_w_ > 4u) ? (shaped_atlas_w_ - 4u) : 1u;
    const uint32_t max_tile_h = std::min<uint32_t>(
        TextShaper::kDefaultMaxRasterHeight,
        (shaped_atlas_h_ > 4u) ? (shaped_atlas_h_ - 4u) : 1u
    );

    auto append_quad_for_entry = [](
        const TextRun& run,
        const ShapedTextCacheEntry& e,
        std::vector<GlyphInstance>& out_glyphs
    ) {
        if (e.width == 0u || e.height == 0u) return;

        float layout_left = run.anchor_x - run.scroll_x;
        if (run.align == TextAlign::Center) {
            layout_left = run.anchor_x - e.advance_width * 0.5f;
        } else if (run.align == TextAlign::Right) {
            layout_left = run.anchor_x - e.advance_width;
        }
        layout_left = std::floor(layout_left + 0.5f);
        const float layout_top = std::floor(run.y + 0.5f);

        float bx0 = layout_left + e.offset_x;
        float by0 = layout_top + e.offset_y;
        float bx1 = bx0 + static_cast<float>(e.width);
        float by1 = by0 + static_cast<float>(e.height);
        float u0 = e.u0;
        float v0 = e.v0;
        float u1 = e.u1;
        float v1 = e.v1;

        const bool hard_clip_w = (run.ellipsis == TextEllipsisMode::HardClip && run.max_width > 0.0f);
        if (run.force_clip_rect || hard_clip_w) {
            float cx0 = run.force_clip_rect ? run.clip_rect[0] : -1e9f;
            float cy0 = run.force_clip_rect ? run.clip_rect[1] : -1e9f;
            float cx1 = run.force_clip_rect ? run.clip_rect[2] : +1e9f;
            float cy1 = run.force_clip_rect ? run.clip_rect[3] : +1e9f;
            if (hard_clip_w) {
                const float hx0 = (run.align == TextAlign::Center)
                    ? (run.anchor_x - run.max_width * 0.5f)
                    : ((run.align == TextAlign::Right) ? (run.anchor_x - run.max_width) : run.anchor_x);
                const float hx1 = hx0 + run.max_width;
                cx0 = std::max(cx0, hx0);
                cx1 = std::min(cx1, hx1);
            }
            const float nx0 = std::max(bx0, cx0);
            const float ny0 = std::max(by0, cy0);
            const float nx1 = std::min(bx1, cx1);
            const float ny1 = std::min(by1, cy1);
            if (nx1 <= nx0 || ny1 <= ny0) {
                return;
            }
            const float bw = bx1 - bx0;
            const float bh = by1 - by0;
            if (bw <= 0.0f || bh <= 0.0f) {
                return;
            }
            const float tx0 = (nx0 - bx0) / bw;
            const float tx1 = (nx1 - bx0) / bw;
            const float ty0 = (ny0 - by0) / bh;
            const float ty1 = (ny1 - by0) / bh;
            u0 = e.u0 + (e.u1 - e.u0) * tx0;
            u1 = e.u0 + (e.u1 - e.u0) * tx1;
            v0 = e.v0 + (e.v1 - e.v0) * ty0;
            v1 = e.v0 + (e.v1 - e.v0) * ty1;
            bx0 = nx0;
            by0 = ny0;
            bx1 = nx1;
            by1 = ny1;
        }

        GlyphInstance gi{};
        gi.bounds[0] = bx0; gi.bounds[1] = by0; gi.bounds[2] = bx1; gi.bounds[3] = by1;
        gi.uv[0] = u0; gi.uv[1] = v0; gi.uv[2] = u1; gi.uv[3] = v1;
        gi.color[0] = run.color[0];
        gi.color[1] = run.color[1];
        gi.color[2] = run.color[2];
        gi.color[3] = run.color[3];
        out_glyphs.push_back(gi);
    };

    ShapedTextBitmap bmp;
    // UNORM blends encoded color bytes. An sRGB attachment already blends in linear light.
    const bool preblend_canvas_text = byte_color_target(render_pass_format_);
    const auto drawable_run = [](const TextRun& run) {
        return !run.text.empty() && std::isfinite(run.font_px) && run.font_px >= kMinTextFontPx;
    };
    const auto ellipsis_constrained = [](const TextRun& run) {
        return run.max_width > 0.0f && has_text_ellipsis(run.ellipsis);
    };
    const auto raster_key = [](const TextRun& run, bool preblend, TextShaper::SubpixelParams subpixels) {
        ShapedTextKey key{};
        key.px_eighths = quantized_text_font_eighths(run.font_px);
        key.font_role = static_cast<uint8_t>(run.font_role == TextFontRole::Heading ? TextFontRole::Body : run.font_role);
        key.weight = static_cast<uint16_t>(run.weight);
        key.style = static_cast<uint8_t>(run.style);
        if (subpixels.level != 0u) {
            const int level = subpixels.level;
            key.subpixel_level = static_cast<int16_t>(subpixels.bgr_order ? -level : level);
            key.subpixel_ink = text_subpixel_ink_key(run.color);
        } else if (preblend) {
            key.coverage_preblend = text_mask_preblend_key(run.color);
        }
        if (run.ellipsis == TextEllipsisMode::HardClip && run.align == TextAlign::Left) {
            const bool has_clip_rect = run.force_clip_rect && run.clip_rect[2] > run.clip_rect[0];
            if (has_clip_rect || run.max_width > 0.0f) {
                const float layout_left = run.anchor_x - run.scroll_x;
                const float raw_x0 = has_clip_rect ? std::max(0.0f, run.clip_rect[0] - layout_left)
                    : std::max(0.0f, run.scroll_x);
                const float raw_x1 = has_clip_rect ? std::max(raw_x0 + 1.0f, run.clip_rect[2] - layout_left)
                    : raw_x0 + run.max_width;
                key.win_x0 = std::max<int32_t>(0, (static_cast<int32_t>(std::floor(raw_x0)) / 16) * 16 - 16);
                key.win_x1 = ((static_cast<int32_t>(std::ceil(raw_x1)) + 31) / 16) * 16;
                key.ellipsis = static_cast<uint8_t>(TextEllipsisMode::HardClip);
            }
        }
        return key;
    };
    const auto lcd_workload = [&] {
        size_t hash = 0;
        const auto add_runs = [&](const std::vector<TextRun>& runs, bool preblend, TextShaper::SubpixelParams subpixels) {
            ShapedTextKeyHash::mix(hash, runs.size());
            for (const TextRun& run : runs) {
                if (!drawable_run(run)) continue;
                auto key = raster_key(run, preblend, subpixels);
                if (ellipsis_constrained(run)) {
                    key.ellipsis = static_cast<uint8_t>(run.ellipsis);
                    ShapedTextKeyHash::mix(hash, std::hash<float>{}(run.max_width));
                }
                ShapedTextKeyHash::mix(hash, ShapedTextKeyHash{}.with_text(key, run.text));
            }
        };
        add_runs(scene.canvas_text_runs, preblend_canvas_text, canvas_subpixels);
        add_runs(scene.chrome_text_runs, false, {});
        return hash;
    };
    std::optional<size_t> lcd_fingerprint;
    if (canvas_subpixels.level != 0u && last_lcd_capacity_failure_) {
        lcd_fingerprint = lcd_workload();
        if (lcd_fingerprint == last_lcd_capacity_failure_) canvas_subpixels = {};
    }

    enum class TextPackResult { Complete, AtlasFull, StagingFull };
    const auto process_all_runs = [&](bool allow_reset_signal) {
        TextPackResult result = TextPackResult::Complete;
        // Canvas LCD can consume the budget before we even get to the grayscale chrome.
        const bool require_shaped_capacity = canvas_subpixels.level != 0u;
        auto process_vec = [&](
            const std::vector<TextRun>& runs,
            bool preblend,
            TextShaper::SubpixelParams subpixels,
            std::vector<GlyphInstance>& out_shaped,
            std::vector<GlyphInstance>& out_fallback,
            std::vector<size_t>& out_shaped_offsets,
            std::vector<size_t>& out_fallback_offsets
        ) -> bool {
            const bool use_subpixels = subpixels.level != 0u;
            const uint32_t mask_rows = use_subpixels ? 3u : 1u;
            auto process_one = [&](const TextRun& run) -> bool {
                if (!drawable_run(run)) return true;
                auto unclipped_key = raster_key(run, preblend, subpixels);
                unclipped_key.text = run.text;
                const bool is_ellipsis_constrained = ellipsis_constrained(run);

                // Check unclipped cache entry first so splitter/window resizes avoid re-rasterizing
                // labels that fit comfortably inside max_width.
                bool unclipped_cached_unusable = false;
                if (const auto it_u = shaped_cache_.find(unclipped_key); it_u != shaped_cache_.end()) {
                    if (!is_ellipsis_constrained
                        || (!it_u->second.clipped && it_u->second.advance_width <= run.max_width + 0.05f)) {
                        append_quad_for_entry(run, it_u->second, out_shaped);
                        return true;
                    }
                    unclipped_cached_unusable = true;
                }

                ShapedTextKey lookup_key = unclipped_key;
                if (is_ellipsis_constrained) {
                    lookup_key.max_w_px = std::max<int32_t>(1, static_cast<int32_t>(std::floor(run.max_width)));
                    lookup_key.ellipsis = static_cast<uint8_t>(run.ellipsis);
                    if (const auto it_c = shaped_cache_.find(lookup_key); it_c != shaped_cache_.end()) {
                        append_quad_for_entry(run, it_c->second, out_shaped);
                        return true;
                    }
                }

                // Cache miss: shape and rasterize via DirectWrite bundled Open Sans / Roboto Mono /
                // Noto Emoji / Windows system fallback.
                TextStyleSpec spec{};
                spec.role = static_cast<TextFontRole>(unclipped_key.font_role);
                spec.weight = run.weight;
                spec.style = run.style;
                spec.ellipsis = run.ellipsis;

                std::string shape_err;
                const float req_max_w = is_ellipsis_constrained ? run.max_width : -1.0f;
                if (!text_shaper_.shape_and_rasterize(
                        run.text,
                        spec,
                        static_cast<float>(unclipped_key.px_eighths) * 0.125f,
                        req_max_w,
                        max_tile_w,
                        std::min(max_tile_h, shaped_atlas_h_ / mask_rows - 2u),
                        bmp,
                        shape_err,
                        unclipped_key.ellipsis == static_cast<uint8_t>(TextEllipsisMode::HardClip),
                        static_cast<float>(unclipped_key.win_x0),
                        static_cast<float>(unclipped_key.win_x1),
                        use_subpixels)) {
                    record_nonfatal_text_warning_once("DirectWrite text shaping failed: " + shape_err);
                    emit_fallback_ascii_run(run, out_fallback);
                    return true;
                }

                const ShapedTextKey& store_key = (is_ellipsis_constrained && (bmp.clipped || unclipped_cached_unusable))
                    ? lookup_key
                    : unclipped_key;

                ShapedTextCacheEntry entry{};
                entry.advance_width = bmp.advance_width;
                entry.offset_x = bmp.offset_x;
                entry.offset_y = bmp.offset_y;
                entry.clipped = bmp.clipped;

                if (bmp.width > 0u && bmp.height > 0u
                    && bmp.coverage.size() == static_cast<size_t>(bmp.width) * static_cast<size_t>(bmp.height)) {
                    const uint32_t pack_w = bmp.width + 2u;
                    const uint32_t pack_h = (bmp.height + 2u) * mask_rows;

                    uint32_t next_x = shelf_x_;
                    uint32_t next_y = shelf_y_;
                    uint32_t next_row_h = shelf_row_h_;
                    if (next_x + pack_w > shaped_atlas_w_) {
                        next_x = 0u;
                        next_y += next_row_h;
                        next_row_h = 0u;
                    }

                    const bool cache_over_cap = (shaped_cache_.size() >= kMaxShapedCacheEntries);
                    const bool atlas_full = (next_y + pack_h > shaped_atlas_h_) || (pack_w > shaped_atlas_w_);
                    if (cache_over_cap || atlas_full) {
                        if (allow_reset_signal || require_shaped_capacity) {
                            result = TextPackResult::AtlasFull;
                            return false;
                        }
                        emit_fallback_ascii_run(run, out_fallback);
                        return true;
                    }

                    const VkDeviceSize aligned_off = align_up(text_staging_cpu_.size(), 4u);
                    const VkDeviceSize tile_bytes = static_cast<VkDeviceSize>(pack_w) * static_cast<VkDeviceSize>(pack_h);
                    if (aligned_off + tile_bytes > kMaxTextStagingBytes) {
                        if (require_shaped_capacity) {
                            result = TextPackResult::StagingFull;
                            return false;
                        }
                        emit_fallback_ascii_run(run, out_fallback);
                        return true;
                    }

                    text_staging_cpu_.resize(static_cast<size_t>(aligned_off + tile_bytes), 0u);
                    uint8_t* tile_dst = text_staging_cpu_.data() + static_cast<size_t>(aligned_off);
                    if (use_subpixels) {
                        // Pack the RGB masks for one screen row in three successive atlas rows.
                        // The grayscale tiles keep their usual R8 layout for capture and chrome.
                        for (unsigned channel = 0u; channel < 3u; ++channel) {
                            const unsigned source = subpixels.bgr_order ? 2u - channel : channel;
                            const auto ink = static_cast<uint8_t>(((store_key.subpixel_ink >> (channel * 3u)) & 7u) + 1u);
                            const auto& lut = text_mask_preblend_lut(text_shaper_, ink);
                            const unsigned level = subpixels.level;
                            for (uint32_t row = 0u; row < bmp.height; ++row) {
                                const size_t src_offset = static_cast<size_t>(row) * bmp.width;
                                const uint8_t* gray = bmp.coverage.data() + src_offset;
                                const uint8_t* rgb = bmp.subpixel_coverage.data() + src_offset * 3u;
                                uint8_t* dst = tile_dst + (static_cast<size_t>(row + 1u) * 3u + channel) * pack_w + 1u;
                                for (uint32_t x = 0u; x < bmp.width; ++x) {
                                    const unsigned coverage = (gray[x] * (255u - level)
                                        + rgb[x * 3u + source] * level + 127u) / 255u;
                                    dst[x] = lut[coverage];
                                }
                            }
                        }
                    } else {
                        const auto* lut = store_key.coverage_preblend == 0u
                            ? nullptr : &text_mask_preblend_lut(text_shaper_, store_key.coverage_preblend);
                        // A zero border on each side prevents neighbor bleed under linear filtering.
                        for (uint32_t row = 0u; row < bmp.height; ++row) {
                            const uint8_t* src_row = bmp.coverage.data() + static_cast<size_t>(row) * bmp.width;
                            uint8_t* dst_row = tile_dst + static_cast<size_t>(row + 1u) * pack_w + 1u;
                            if (lut) {
                                std::transform(src_row, src_row + bmp.width, dst_row, [lut](uint8_t raw) { return (*lut)[raw]; });
                            } else {
                                std::memcpy(dst_row, src_row, bmp.width);
                            }
                        }
                    }

                    VkBufferImageCopy copy{};
                    copy.bufferOffset = aligned_off;
                    copy.bufferRowLength = 0;
                    copy.bufferImageHeight = 0;
                    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    copy.imageSubresource.mipLevel = 0;
                    copy.imageSubresource.baseArrayLayer = 0;
                    copy.imageSubresource.layerCount = 1;
                    copy.imageOffset = {static_cast<int32_t>(next_x), static_cast<int32_t>(next_y), 0};
                    copy.imageExtent = {pack_w, pack_h, 1};
                    pending_text_copies_.push_back(copy);

                    entry.width = bmp.width;
                    entry.height = bmp.height;
                    entry.u0 = static_cast<float>(next_x + 1u) * inv_aw;
                    entry.v0 = static_cast<float>(next_y + mask_rows) * inv_ah;
                    entry.u1 = static_cast<float>(next_x + 1u + bmp.width) * inv_aw;
                    entry.v1 = static_cast<float>(next_y + (bmp.height + 1u) * mask_rows) * inv_ah;

                    shelf_x_ = next_x + pack_w;
                    shelf_y_ = next_y;
                    shelf_row_h_ = std::max(next_row_h, pack_h);
                }

                auto [ins_it, inserted] = shaped_cache_.emplace(store_key, entry);
                if (inserted) {
                    if (!uncommitted_evicted_shaped_cache_) uncommitted_keys_.push_back(store_key);
                    append_quad_for_entry(run, ins_it->second, out_shaped);
                } else {
                    append_quad_for_entry(run, entry, out_shaped);
                }
                return true;
            };

            for (size_t run_idx = 0u; run_idx < runs.size(); ++run_idx) {
                if (!process_one(runs[run_idx])) {
                    return false;
                }
                out_shaped_offsets[run_idx + 1u] = out_shaped.size();
                out_fallback_offsets[run_idx + 1u] = out_fallback.size();
            }
            return true;
        };

        if (!process_vec(
                scene.canvas_text_runs,
                preblend_canvas_text,
                canvas_subpixels,
                prepared_shaped_canvas_glyphs_,
                prepared_fallback_canvas_glyphs_,
                prepared_canvas_shaped_offsets_,
                prepared_canvas_fallback_offsets_)) {
            return result;
        }
        (void)process_vec(
                scene.chrome_text_runs,
                false,
                {},
                prepared_shaped_chrome_glyphs_,
                prepared_fallback_chrome_glyphs_,
                prepared_chrome_shaped_offsets_,
                prepared_chrome_fallback_offsets_);
        return result;
    };

    const auto pack_frame = [&] {
        const bool can_repack = !shaped_cache_.empty() || shelf_x_ > 0u || shelf_y_ > 0u;
        uncommitted_saved_shelf_x_ = shelf_x_;
        uncommitted_saved_shelf_y_ = shelf_y_;
        uncommitted_saved_shelf_h_ = shelf_row_h_;
        has_uncommitted_shaped_ = true;
        const auto result = process_all_runs(can_repack);
        if (!can_repack || result != TextPackResult::AtlasFull) return result;

        // Repack once without writing the atlas. Until submission the old cache still
        // describes the resident texels and can be restored if this attempt fails.
        rollback_uncommitted_shaped_text();
        clear_prepared_text();
        uncommitted_evicted_shaped_cache_.emplace().swap(shaped_cache_);
        shelf_x_ = shelf_y_ = shelf_row_h_ = 0;
        has_uncommitted_shaped_ = true;
        return process_all_runs(false);
    };
    const auto packed = pack_frame();
    if (canvas_subpixels.level != 0u) {
        if (packed == TextPackResult::Complete) {
            last_lcd_capacity_failure_.reset();
        } else {
            // Retry both canvas and chrome with the established grayscale packing
            // rules before allowing their ordinary ASCII capacity fallback.
            last_lcd_capacity_failure_ = lcd_fingerprint ? *lcd_fingerprint : lcd_workload();
            canvas_subpixels = {};
            rollback_uncommitted_shaped_text();
            clear_prepared_text();
            (void)pack_frame();
        }
    }

    if (!text_staging_cpu_.empty()) {
        FrameSync& frame = frames_[frame_slot];
        std::string stage_err;
        if (!ensure_text_staging_capacity(frame, text_staging_cpu_.size(), stage_err)) {
            if (device_lost_) {
                rollback_uncommitted_shaped_text();
                fatal_error_ = true;
                out_fatal_error = stage_err;
                return false;
            }
            record_nonfatal_text_warning_once(stage_err);
            rollback_uncommitted_shaped_text();
            text_staging_cpu_.clear();
            fallback_all();
            return true;
        }
        std::memcpy(frame.text_staging_mapped, text_staging_cpu_.data(), text_staging_cpu_.size());
    }

    text_staging_cpu_.clear();
    if (text_staging_cpu_.capacity() > 512u * 1024u) {
        text_staging_cpu_.shrink_to_fit();
    }
    return true;
}

bool VulkanRenderer::create_command_pool_and_sync(std::string& out_error) {
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = graphics_family_;
    if (api_.vkCreateCommandPool(device_, &cpci, nullptr, &command_pool_) != VK_SUCCESS) {
        out_error = "vkCreateCommandPool failed.";
        return false;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = kMaxFramesInFlight;
    std::array<VkCommandBuffer, kMaxFramesInFlight> cmds{};
    if (api_.vkAllocateCommandBuffers(device_, &cbai, cmds.data()) != VK_SUCCESS) {
        out_error = "vkAllocateCommandBuffers failed.";
        return false;
    }

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci_sig{};
    fci_sig.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci_sig.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    VkFenceCreateInfo fci_unsig{};
    fci_unsig.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
        frames_[i].cmd = cmds[i];
        frames_[i].submitted = false;
        frames_[i].acquire_state = AcquireFenceState::Idle;
        if (api_.vkCreateSemaphore(device_, &sci, nullptr, &frames_[i].image_available) != VK_SUCCESS
            || api_.vkCreateFence(device_, &fci_unsig, nullptr, &frames_[i].acquire_fence) != VK_SUCCESS
            || api_.vkCreateFence(device_, &fci_sig, nullptr, &frames_[i].in_flight) != VK_SUCCESS) {
            out_error = "Failed creating Vulkan frame synchronization primitives.";
            return false;
        }
        if (!ensure_upload_capacity(frames_[i], 512u * 1024u, out_error)) {
            return false;
        }
    }
    return true;
}

bool VulkanRenderer::upload_font_atlas(const FontAtlas& atlas, std::string& out_error) {
    const VkDeviceSize img_bytes = static_cast<VkDeviceSize>(atlas.width) * atlas.height;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    if (!create_buffer(
            img_bytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            staging_buf,
            staging_mem,
            out_error)) {
        return false;
    }

    void* mapped = nullptr;
    api_.vkMapMemory(device_, staging_mem, 0, img_bytes, 0, &mapped);
    std::memcpy(mapped, atlas.pixels.data(), static_cast<size_t>(img_bytes));
    api_.vkUnmapMemory(device_, staging_mem);

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.extent.width = atlas.width;
    ici.extent.height = atlas.height;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.format = VK_FORMAT_R8_UNORM;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;

    if (api_.vkCreateImage(device_, &ici, nullptr, &font_image_) != VK_SUCCESS) {
        api_.vkDestroyBuffer(device_, staging_buf, nullptr);
        api_.vkFreeMemory(device_, staging_mem, nullptr);
        out_error = "vkCreateImage failed for font atlas.";
        return false;
    }

    VkMemoryRequirements req{};
    api_.vkGetImageMemoryRequirements(device_, font_image_, &req);
    uint32_t mem_idx = 0;
    if (!find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mem_idx)) {
        api_.vkDestroyBuffer(device_, staging_buf, nullptr);
        api_.vkFreeMemory(device_, staging_mem, nullptr);
        out_error = "Failed finding device-local memory for font atlas.";
        return false;
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;
    if (api_.vkAllocateMemory(device_, &mai, nullptr, &font_memory_) != VK_SUCCESS) {
        api_.vkDestroyBuffer(device_, staging_buf, nullptr);
        api_.vkFreeMemory(device_, staging_mem, nullptr);
        out_error = "vkAllocateMemory failed for font atlas.";
        return false;
    }
    api_.vkBindImageMemory(device_, font_image_, font_memory_, 0);

    // One-time startup transfer command buffer
    VkCommandBufferAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    ai.commandPool = command_pool_;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    api_.vkAllocateCommandBuffers(device_, &ai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api_.vkBeginCommandBuffer(cmd, &bi);

    VkImageMemoryBarrier to_dst{};
    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.image = font_image_;
    to_dst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    to_dst.subresourceRange.levelCount = 1;
    to_dst.subresourceRange.layerCount = 1;
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    api_.vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_dst
    );

    VkBufferImageCopy region{};
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.layerCount = 1;
    region.imageExtent = {atlas.width, atlas.height, 1};
    api_.vkCmdCopyBufferToImage(cmd, staging_buf, font_image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    VkImageMemoryBarrier to_sample{};
    to_sample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_sample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_sample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    to_sample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_sample.image = font_image_;
    to_sample.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    to_sample.subresourceRange.levelCount = 1;
    to_sample.subresourceRange.layerCount = 1;
    to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    api_.vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 0, nullptr, 0, nullptr, 1, &to_sample
    );

    api_.vkEndCommandBuffer(cmd);
    VkSubmitInfo sub{};
    sub.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    sub.commandBufferCount = 1;
    sub.pCommandBuffers = &cmd;
    api_.vkQueueSubmit(graphics_queue_, 1, &sub, VK_NULL_HANDLE);
    api_.vkQueueWaitIdle(graphics_queue_);

    api_.vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
    api_.vkDestroyBuffer(device_, staging_buf, nullptr);
    api_.vkFreeMemory(device_, staging_mem, nullptr);

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = font_image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8_UNORM;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.layerCount = 1;
    if (api_.vkCreateImageView(device_, &ivci, nullptr, &font_view_) != VK_SUCCESS) {
        out_error = "vkCreateImageView failed for font atlas.";
        return false;
    }

    VkSamplerCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    smci.magFilter = VK_FILTER_LINEAR;
    smci.minFilter = VK_FILTER_LINEAR;
    smci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    smci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (api_.vkCreateSampler(device_, &smci, nullptr, &font_sampler_) != VK_SUCCESS) {
        out_error = "vkCreateSampler failed for font atlas.";
        return false;
    }

    VkDescriptorSetLayoutBinding bind{};
    bind.binding = 0;
    bind.descriptorCount = 1;
    bind.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bind.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dsl{};
    dsl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl.bindingCount = 1;
    dsl.pBindings = &bind;
    if (api_.vkCreateDescriptorSetLayout(device_, &dsl, nullptr, &text_desc_layout_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorSetLayout failed.";
        return false;
    }

    VkDescriptorPoolSize dps{};
    dps.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dps.descriptorCount = 2;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 2;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (api_.vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        out_error = "vkCreateDescriptorPool failed.";
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &text_desc_layout_;
    if (api_.vkAllocateDescriptorSets(device_, &dsai, &text_desc_set_) != VK_SUCCESS) {
        out_error = "vkAllocateDescriptorSets failed.";
        return false;
    }

    VkDescriptorImageInfo dii{};
    dii.sampler = font_sampler_;
    dii.imageView = font_view_;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkWriteDescriptorSet wds{};
    wds.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wds.dstSet = text_desc_set_;
    wds.dstBinding = 0;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.descriptorCount = 1;
    wds.pImageInfo = &dii;
    api_.vkUpdateDescriptorSets(device_, 1, &wds, 0, nullptr);
    return true;
}

VkShaderModule VulkanRenderer::create_shader_module(const uint8_t* spv_bytes, size_t spv_size) const {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_size;
    smci.pCode = reinterpret_cast<const uint32_t*>(spv_bytes);
    VkShaderModule mod = VK_NULL_HANDLE;
    if (api_.vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return mod;
}

bool VulkanRenderer::create_pipelines(std::string& out_error) {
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

    const VkDynamicState dyn_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    auto build_one = [&](
        const uint8_t* vs_data, size_t vs_size,
        const uint8_t* fs_data, size_t fs_size,
        const VkPipelineVertexInputStateCreateInfo& vi,
        VkPushConstantRange pcr,
        VkDescriptorSetLayout dsl,
        VkPipelineLayout& out_layout,
        VkPipeline& out_pipe,
        const VkSpecializationInfo* fragment_specialization = nullptr
    ) -> bool {
        VkShaderModule vs = create_shader_module(vs_data, vs_size);
        VkShaderModule fs = create_shader_module(fs_data, fs_size);
        if (vs == VK_NULL_HANDLE || fs == VK_NULL_HANDLE) {
            if (vs != VK_NULL_HANDLE) api_.vkDestroyShaderModule(device_, vs, nullptr);
            if (fs != VK_NULL_HANDLE) api_.vkDestroyShaderModule(device_, fs, nullptr);
            out_error = "vkCreateShaderModule failed.";
            return false;
        }

        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (dsl != VK_NULL_HANDLE) {
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &dsl;
        }
        if (out_layout == VK_NULL_HANDLE
            && api_.vkCreatePipelineLayout(device_, &plci, nullptr, &out_layout) != VK_SUCCESS) {
            api_.vkDestroyShaderModule(device_, vs, nullptr);
            api_.vkDestroyShaderModule(device_, fs, nullptr);
            out_error = "vkCreatePipelineLayout failed.";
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
        constexpr VkSpecializationMapEntry white_entry{2, 0, sizeof(float)};
        const VkSpecializationInfo white_info{1, &white_entry, sizeof(float), &hdr_sdr_white_};
        stages[1].pSpecializationInfo = hdr_sdr_white_ > 0.0f ? &white_info : fragment_specialization;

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
        gpci.layout = out_layout;
        gpci.renderPass = render_pass_;
        gpci.subpass = 0;

        const VkResult r = api_.vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &gpci, nullptr, &out_pipe);
        api_.vkDestroyShaderModule(device_, vs, nullptr);
        api_.vkDestroyShaderModule(device_, fs, nullptr);
        if (r != VK_SUCCESS) {
            out_error = "vkCreateGraphicsPipelines failed.";
            return false;
        }
        return true;
    };

    // 1. Grid background pipeline
    {
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPushConstantRange pcr{kGridStages, 0, sizeof(GridDrawPushConstants)};
        if (!build_one(
                shaders::kSpv_grid_vert, shaders::kSpv_grid_vert_size,
                shaders::kSpv_grid_frag, shaders::kSpv_grid_frag_size,
                vi, pcr, VK_NULL_HANDLE, grid_layout_, grid_pipeline_)) {
            return false;
        }
        // This variant writes the fully mixed, opaque canvas color.
        blend_att.blendEnable = VK_FALSE;
        const VkPushConstantRange band_pcr{kGridStages, 0, sizeof(GridBandPushConstants)};
        const auto build_band = [&](const uint8_t* frag, size_t frag_size, VkPipeline& pipeline) {
            return build_one(
                shaders::kSpv_grid_band_vert, shaders::kSpv_grid_band_vert_size,
                frag, frag_size, vi, band_pcr, VK_NULL_HANDLE, grid_band_layout_, pipeline);
        };
        const bool bands_ready = build_band(shaders::kSpv_grid_band_frag, shaders::kSpv_grid_band_frag_size, grid_band_pipeline_)
            && build_band(shaders::kSpv_grid_band_mask_frag, shaders::kSpv_grid_band_mask_frag_size, grid_band_mask_pipeline_)
            && build_band(shaders::kSpv_grid_band_integral_frag, shaders::kSpv_grid_band_integral_frag_size,
                grid_band_integral_pipeline_)
            && build_band(shaders::kSpv_grid_band_dense_frag, shaders::kSpv_grid_band_dense_frag_size, grid_band_dense_pipeline_);
        blend_att.blendEnable = VK_TRUE;
        if (!bands_ready) return false;
    }

    // 2. Instanced SDF rounded rect/circle pipeline
    {
        VkVertexInputBindingDescription bind{};
        bind.binding = 0;
        bind.stride = sizeof(RectInstance);
        bind.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

        VkVertexInputAttributeDescription attrs[4]{};
        attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(RectInstance, bounds))};
        attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(RectInstance, fill))};
        attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(RectInstance, border))};
        attrs[3] = {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(RectInstance, params))};

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 4;
        vi.pVertexAttributeDescriptions = attrs;

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 2u};
        if (!build_one(
                shaders::kSpv_ui_rect_vert, shaders::kSpv_ui_rect_vert_size,
                shaders::kSpv_ui_rect_frag, shaders::kSpv_ui_rect_frag_size,
                vi, pcr, text_desc_layout_, rect_layout_, rect_pipeline_)) {
            return false;
        }
        if (software_only_ && !build_one(
                shaders::kSpv_ui_plain_rect_vert, shaders::kSpv_ui_plain_rect_vert_size,
                shaders::kSpv_ui_plain_rect_frag, shaders::kSpv_ui_plain_rect_frag_size,
                vi, pcr, VK_NULL_HANDLE, plain_rect_layout_, plain_rect_pipeline_)) {
            return false;
        }
    }

    // 3. Anti-aliased cubic Bezier edge ribbon pipeline
    {
        VkVertexInputBindingDescription bind{};
        bind.binding = 0;
        bind.stride = sizeof(EdgeVertex);
        bind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

        VkVertexInputAttributeDescription attrs[4]{};
        attrs[0] = {0, 0, VK_FORMAT_R32G32_SFLOAT, static_cast<uint32_t>(offsetof(EdgeVertex, pos))};
        attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(EdgeVertex, color))};
        attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(EdgeVertex, metrics))};
        attrs[3] = {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(EdgeVertex, dash))};

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 4;
        vi.pVertexAttributeDescriptions = attrs;

        VkPushConstantRange pcr{
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(EdgePushConstants),
        };
        if (!build_one(
                shaders::kSpv_ui_edge_vert, shaders::kSpv_ui_edge_vert_size,
                shaders::kSpv_ui_edge_frag, shaders::kSpv_ui_edge_frag_size,
                vi, pcr, VK_NULL_HANDLE, edge_layout_, edge_pipeline_)) {
            return false;
        }
    }

    // 4. Instanced textured glyph atlas pipeline
    {
        VkVertexInputBindingDescription bind{};
        bind.binding = 0;
        bind.stride = sizeof(GlyphInstance);
        bind.inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;

        VkVertexInputAttributeDescription attrs[3]{};
        attrs[0] = {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(GlyphInstance, bounds))};
        attrs[1] = {1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(GlyphInstance, uv))};
        attrs[2] = {2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, static_cast<uint32_t>(offsetof(GlyphInstance, color))};

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bind;
        vi.vertexAttributeDescriptionCount = 3;
        vi.pVertexAttributeDescriptions = attrs;

        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(float) * 2u};
        if (!build_one(
                shaders::kSpv_ui_text_vert, shaders::kSpv_ui_text_vert_size,
                shaders::kSpv_ui_text_frag, shaders::kSpv_ui_text_frag_size,
                vi, pcr, text_desc_layout_, text_layout_, text_pipeline_)) {
            return false;
        }
        if (byte_color_target(render_pass_format_)) {
            dyn.dynamicStateCount = 3;
            blend_att.srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR;
            blend_att.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
            // Source coverage changes RGB independently. Only the opaque on-screen
            // attachment uses this pipeline, with its alpha left intact.
            blend_att.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
            constexpr VkBool32 quantize_lcd16 = VK_TRUE;
            constexpr VkSpecializationMapEntry lcd_entry{0, 0, sizeof(quantize_lcd16)};
            const VkSpecializationInfo software_lcd{1, &lcd_entry, sizeof(quantize_lcd16), &quantize_lcd16};
            if (!build_one(
                    shaders::kSpv_ui_text_vert, shaders::kSpv_ui_text_vert_size,
                    shaders::kSpv_ui_text_lcd_frag, shaders::kSpv_ui_text_lcd_frag_size,
                    vi, pcr, text_desc_layout_, text_layout_, lcd_text_pipeline_,
                    software_only_ ? &software_lcd : nullptr)) {
                if (lcd_text_pipeline_ != VK_NULL_HANDLE) {
                    api_.vkDestroyPipeline(device_, lcd_text_pipeline_, nullptr);
                    lcd_text_pipeline_ = VK_NULL_HANDLE;
                }
                record_nonfatal_text_warning_once("Subpixel text pipeline unavailable: " + out_error);
                out_error.clear();
            }
        }
    }

    return true;
}

bool VulkanRenderer::ensure_preview_renderer_initialized(std::string& out_error) {
    if (preview_renderer_.is_initialized()) {
        return true;
    }
    if (physical_device_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE || render_pass_ == VK_NULL_HANDLE) {
        out_error = "VulkanRenderer must be initialized before creating preview resources.";
        return false;
    }
    preview::VulkanPreviewInitInfo info{};
    info.physical_device = physical_device_;
    info.device = device_;
    info.render_pass = render_pass_;
    info.subpass = 0;
    info.max_frames_in_flight = kMaxFramesInFlight;
    info.color_attachment_format = swapchain_format_;
    return preview_renderer_.initialize(api_, info, out_error);
}

bool VulkanRenderer::upload_preview_image(
    preview::DecodedPreviewImage image,
    uint64_t generation,
    std::string& out_error,
    uint32_t texture_slot
) {
    out_error.clear();
    if (!is_initialized() || fatal_error_) {
        out_error = "VulkanRenderer is not ready to accept a preview image.";
        return false;
    }
    if (!image.valid()) {
        out_error = "Decoded preview image has invalid dimensions or pixel buffer size.";
        return false;
    }
    if (image.decoded_width > max_image_dimension_2d_ || image.decoded_height > max_image_dimension_2d_) {
        out_error = "Decoded preview image exceeds Vulkan device maxImageDimension2D ("
            + std::to_string(max_image_dimension_2d_) + ").";
        return false;
    }
    if (texture_slot >= preview::kMaxPreviewTextureSlots) {
        out_error = "Preview texture slot is out of range.";
        return false;
    }
    if (preview_uploads_.size() <= texture_slot) preview_uploads_.resize(texture_slot + 1u);
    auto& upload = preview_uploads_[texture_slot];
    upload.pending = std::move(image);
    upload.pending_generation = generation;
    return true;
}

bool VulkanRenderer::upload_preview_image(preview::DecodedPreviewImage image, std::string& out_error) {
    return upload_preview_image(std::move(image), 0u, out_error);
}

void VulkanRenderer::clear_preview_image(uint32_t texture_slot) {
    if (texture_slot >= preview_uploads_.size()) return;
    preview_uploads_[texture_slot] = {};
    if (preview_renderer_.is_initialized()) {
        preview_renderer_.clear_texture(texture_slot);
    }
    while (!preview_uploads_.empty()) {
        const auto& last = preview_uploads_.back();
        if (last.pending || last.active_generation != 0u || last.prepared_generation != 0u) break;
        const uint32_t index = static_cast<uint32_t>(preview_uploads_.size() - 1u);
        if (preview_renderer_.has_texture(index) || preview_renderer_.has_prepared_upload(index)) break;
        preview_uploads_.pop_back();
    }
}

bool VulkanRenderer::has_preview_image(uint32_t texture_slot) const noexcept {
    if (texture_slot >= preview_uploads_.size()) return false;
    if (preview_uploads_[texture_slot].pending) {
        return true;
    }
    return preview_renderer_.is_initialized()
        && (preview_renderer_.has_texture(texture_slot)
            || preview_renderer_.has_pending_upload(texture_slot)
            || preview_renderer_.has_prepared_upload(texture_slot));
}

uint64_t VulkanRenderer::preview_generation(uint32_t texture_slot) const noexcept {
    if (texture_slot >= preview_uploads_.size()) return 0u;
    const auto& upload = preview_uploads_[texture_slot];
    if (upload.pending) return upload.pending_generation;
    if (upload.prepared_generation != 0u && preview_renderer_.has_prepared_upload(texture_slot)) {
        return upload.prepared_generation;
    }
    return preview_renderer_.has_texture(texture_slot) ? upload.active_generation : 0u;
}

VulkanRenderer::SceneBufferOffsets VulkanRenderer::scene_buffer_offsets(const FrameScene& scene) const noexcept {
    SceneBufferOffsets offsets{};
    offsets.canvas_rect = align_up(scene.canvas_edges.size() * sizeof(EdgeVertex), 16u);
    offsets.canvas_glyph = align_up(offsets.canvas_rect + scene.canvas_rects.size() * sizeof(RectInstance), 16u);
    offsets.canvas_fallback = align_up(offsets.canvas_glyph + scene.canvas_glyphs.size() * sizeof(GlyphInstance), 16u);
    offsets.canvas_shaped = align_up(offsets.canvas_fallback + prepared_fallback_canvas_glyphs_.size() * sizeof(GlyphInstance), 16u);
    offsets.chrome_rect = align_up(offsets.canvas_shaped + prepared_shaped_canvas_glyphs_.size() * sizeof(GlyphInstance), 16u);
    offsets.chrome_glyph = align_up(offsets.chrome_rect + scene.chrome_rects.size() * sizeof(RectInstance), 16u);
    offsets.chrome_fallback = align_up(offsets.chrome_glyph + scene.chrome_glyphs.size() * sizeof(GlyphInstance), 16u);
    offsets.chrome_shaped = align_up(offsets.chrome_fallback + prepared_fallback_chrome_glyphs_.size() * sizeof(GlyphInstance), 16u);
    offsets.end = align_up(offsets.chrome_shaped + prepared_shaped_chrome_glyphs_.size() * sizeof(GlyphInstance), 16u);
    return offsets;
}

void VulkanRenderer::write_scene_vertices(const FrameScene& scene, const SceneBufferOffsets& offsets, void* mapped) const {
    auto copy = [dst = static_cast<uint8_t*>(mapped)](VkDeviceSize offset, const auto& values) {
        if (!values.empty()) std::memcpy(dst + offset, values.data(), values.size() * sizeof(values[0]));
    };
    copy(offsets.edge, scene.canvas_edges);
    copy(offsets.canvas_rect, scene.canvas_rects);
    copy(offsets.canvas_glyph, scene.canvas_glyphs);
    copy(offsets.chrome_rect, scene.chrome_rects);
    copy(offsets.chrome_glyph, scene.chrome_glyphs);
    copy(offsets.canvas_fallback, prepared_fallback_canvas_glyphs_);
    copy(offsets.canvas_shaped, prepared_shaped_canvas_glyphs_);
    copy(offsets.chrome_fallback, prepared_fallback_chrome_glyphs_);
    copy(offsets.chrome_shaped, prepared_shaped_chrome_glyphs_);
}

bool VulkanRenderer::prepare_scene_previews(uint32_t frame_slot, std::string& out_error) {
    for (uint32_t index = 0; index < preview_uploads_.size(); ++index) {
        auto& target = preview_uploads_[index];
        if (!target.pending) continue;
        auto upload = std::move(*target.pending);
        target.pending.reset();
        const uint64_t req_gen = std::exchange(target.pending_generation, 0u);

        if (!ensure_preview_renderer_initialized(out_error)
            || !preview_renderer_.enqueue_upload(std::move(upload), out_error, index)
            || !preview_renderer_.prepare_upload(frame_slot, out_error, index)) {
            clear_preview_image(index);
            return false;
        }
        target.prepared_generation = req_gen;
    }
    return true;
}

bool VulkanRenderer::record_scene_uploads(VkCommandBuffer cmd, uint32_t frame_slot, std::string& out_error) {
    if (preview_renderer_.is_initialized()) {
        for (uint32_t index = 0; index < preview_uploads_.size(); ++index) {
            auto& upload = preview_uploads_[index];
            upload.recorded = false;
            if (!preview_renderer_.has_prepared_upload(index)) continue;
            if (!preview_renderer_.record_uploads(cmd, frame_slot, out_error, index)) {
                return false;
            }
            upload.recorded = !preview_renderer_.has_prepared_upload(index);
        }
    }
    return true;
}

void VulkanRenderer::commit_scene_uploads() noexcept {
    for (uint32_t index = 0; index < preview_uploads_.size(); ++index) {
        auto& upload = preview_uploads_[index];
        if (!upload.recorded) continue;
        upload.active_generation = std::exchange(upload.prepared_generation, 0u);
        upload.recorded = false;
    }
}

void VulkanRenderer::record_grid(VkCommandBuffer cmd, VkRect2D clip, VkExtent2D viewport,
                                 const GridPushConstants& grid) {
    if (clip.extent.width == 0 || clip.extent.height == 0) return;

    GridDrawPushConstants draw{};
    draw.grid = grid;
    draw.grid.viewport_w = static_cast<float>(viewport.width);
    draw.grid.viewport_h = static_cast<float>(viewport.height);
    prepare_grid_texel_areas(draw);
    const auto bind_and_push = [&](VkPipeline pipeline, VkPipelineLayout layout, const auto& constants) {
        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        api_.vkCmdPushConstants(cmd, layout, kGridStages, 0, sizeof(constants), &constants);
    };

    const int32_t left = clip.offset.x;
    const int32_t top = clip.offset.y;
    const int32_t right = left + static_cast<int32_t>(clip.extent.width);
    const int32_t bottom = top + static_cast<int32_t>(clip.extent.height);

    // In this range reciprocal rounding only affects periods near the half-pitch seam.
    // Banded one-texel grids start at 2.5 px, leaving at least 0.25 px outside their ink.
    constexpr double phase_limit = 65'536.0;
    const auto phase_in_range = [&](int32_t edge, float center) {
        return std::abs(static_cast<double>(edge) - center) < phase_limit;
    };
    const bool small_tile = grid.dot_radius > 0.0f && grid.dot_radius <= 1.0f && grid.pitch <= 32.0f;
    constexpr float mask_max_radius = 0.5f * kMaxBandMaskSide;
    constexpr float mask_max_pitch = 16.0f * kMaxBandMaskSide;
    const bool mask_tile = grid.dot_radius > 1.0f && grid.dot_radius <= mask_max_radius
        && grid.pitch >= 32.0f && grid.pitch <= mask_max_pitch;
    const bool integral_tile = grid.dot_radius > mask_max_radius && grid.dot_radius <= 0.5f * kMaxBandIntegralSide
        && grid.pitch >= mask_max_pitch && grid.pitch <= 16.0f * kMaxBandIntegralSide;
    const bool use_band_interior = (small_tile || mask_tile || integral_tile)
        && viewport.width < phase_limit && viewport.height < phase_limit
        && phase_in_range(left, grid.center_x) && phase_in_range(right, grid.center_x)
        && phase_in_range(top, grid.center_y) && phase_in_range(bottom, grid.center_y)
        && std::isfinite(grid.top_bar_h) && std::isfinite(grid.bottom_bar_h);

    const bool valid_grid = grid.pitch > 0.0f && std::isfinite(grid.pitch)
        && grid.dot_radius > 0.0f && std::isfinite(grid.dot_radius)
        && std::isfinite(grid.center_x) && std::isfinite(grid.center_y);
    const bool dense_single_texel = grid.pitch < 8.0f && grid.dot_radius <= 0.5f && use_band_interior;
    // Below two physical pixels the reference's disk-area/period-area filter is constant.
    const float pitch_squared = grid.pitch * grid.pitch;
    const float average = dense_single_texel && grid.pitch < 2.0f && pitch_squared > 0.0f
        ? draw.area_00 / pitch_squared : -1.0f;
    const float ink = average * grid.dot_rgba[3];
    const bool use_average = average >= 0.0f && average <= 1.0f && ink >= 0.0f && ink <= 1.0f;
    if (!valid_grid || (grid.pitch < 8.0f && !dense_single_texel) || (grid.pitch < 2.0f && !use_average)) {
        bind_and_push(grid_pipeline_, grid_layout_, draw);
        api_.vkCmdDraw(cmd, 3, 1, 0, 0);
        return;
    }

    VkRect2D band_clip = clip;
    if (use_band_interior) {
        // The complete shader evaluates its bar boundaries on pixel centers.
        const double first = std::ceil(static_cast<double>(grid.top_bar_h) - 0.5);
        const float bar_bottom = draw.grid.viewport_h - grid.bottom_bar_h;
        const double end = std::floor(static_cast<double>(bar_bottom) - 0.5) + 1.0;
        band_clip.offset.y = static_cast<int32_t>(std::clamp(first, static_cast<double>(top), static_cast<double>(bottom)));
        const auto band_end = static_cast<int32_t>(std::clamp(end, static_cast<double>(band_clip.offset.y), static_cast<double>(bottom)));
        band_clip.extent.height = static_cast<uint32_t>(band_end - band_clip.offset.y);
    }

    VkClearAttachment bg{};
    bg.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    std::copy_n(grid.bg_rgba, 3, bg.clearValue.color.float32);
    bg.clearValue.color.float32[3] = 1.0f;
    const auto clear = [&](VkRect2D area) {
        const VkClearRect clear_rect{area, 0, 1};
        api_.vkCmdClearAttachments(cmd, 1, &bg, 1, &clear_rect);
    };
    if (!use_average || band_clip.extent.height != clip.extent.height) clear(clip);

    if (use_average && band_clip.extent.height != 0) {
        for (size_t i = 0; i < 3u; ++i) {
            bg.clearValue.color.float32[i] = grid.bg_rgba[i] * (1.0f - ink) + grid.dot_rgba[i] * ink;
        }
        clear(band_clip);
    } else if (band_clip.extent.height != 0) {
        const bool dense_quad = grid.pitch < 2.5f;
        // Cover all rows whose bilinear footprint meets the clip, including 1/4 px for raster rounding.
        const double ink_side = std::ceil(2.0 * grid.dot_radius);
        const double ink_center_y = grid.center_y + (0.5 * ink_side - grid.dot_radius);
        const double half_support = 0.5 * (ink_side + 1.0) + 0.25;
        const double band_end = static_cast<double>(band_clip.offset.y) + band_clip.extent.height;
        const double first_row = std::ceil((band_clip.offset.y - half_support - ink_center_y) / grid.pitch);
        const double last_row = std::floor((band_end + half_support - ink_center_y) / grid.pitch);
        if (dense_quad || first_row <= last_row) {
            const double ndc_per_pixel = 2.0 / viewport.height;
            draw.first_band_y = static_cast<float>((ink_center_y + first_row * grid.pitch) * ndc_per_pixel - 1.0);
            draw.band_half_height = static_cast<float>(half_support * ndc_per_pixel);
            draw.band_pitch = static_cast<float>(grid.pitch * ndc_per_pixel);
            api_.vkCmdSetScissor(cmd, 0, 1, &band_clip);
            if (use_band_interior) {
                GridBandPushConstants band{};
                band.center[0] = grid.center_x;
                band.center[1] = grid.center_y;
                band.pitch = grid.pitch;
                band.reciprocal_pitch = 1.0f / grid.pitch;
                std::copy_n(grid.bg_rgba, 4, band.bg_rgba);
                std::copy_n(grid.dot_rgba, 4, band.dot_rgba);
                band.first_band_y = dense_quad ? 0.0f : draw.first_band_y;
                band.band_half_height = dense_quad ? 1.0f : draw.band_half_height;
                band.band_pitch = draw.band_pitch;
                band.first_row = static_cast<float>(first_row);
                band.dot_radius = grid.dot_radius;
                VkPipeline pipeline = dense_quad ? grid_band_dense_pipeline_ : grid_band_pipeline_;
                if (small_tile) {
                    band.tile_data[0] = draw.area_00;
                    band.tile_data[1] = draw.area_01;
                    band.tile_data[2] = draw.area_11;
                } else if (mask_tile) {
                    prepare_band_mask(band, static_cast<size_t>(ink_side));
                    pipeline = grid_band_mask_pipeline_;
                } else {
                    prepare_band_integrals(band, static_cast<size_t>(ink_side));
                    pipeline = grid_band_integral_pipeline_;
                }
                bind_and_push(pipeline, grid_band_layout_, band);
            } else {
                bind_and_push(grid_pipeline_, grid_layout_, draw);
            }
            const auto instances = dense_quad ? 1u : static_cast<uint32_t>(last_row - first_row + 1.0);
            api_.vkCmdDraw(cmd, 6, instances, 0, 0);
        }
    }

    const float* box = grid.canvas_bounds;
    const float radius = std::min(grid.canvas_radius, 0.5f * std::min(box[2] - box[0], box[3] - box[1]));
    if (radius > 0.0f) {
        // Redraw the corner boxes last with the complete shader's surround and dot coverage.
        const int32_t x_start[] = {left, std::clamp(static_cast<int32_t>(std::floor(box[2] - radius)), left, right)};
        const int32_t x_end[] = {std::clamp(static_cast<int32_t>(std::ceil(box[0] + radius)), left, right), right};
        const int32_t y_start[] = {top, std::clamp(static_cast<int32_t>(std::floor(box[3] - radius)), top, bottom)};
        const int32_t y_end[] = {std::clamp(static_cast<int32_t>(std::ceil(box[1] + radius)), top, bottom), bottom};
        draw.band_half_height = 0.0f;
        bind_and_push(grid_pipeline_, grid_layout_, draw);
        for (int y = 0; y < 2; ++y) {
            for (int x = 0; x < 2; ++x) {
                if (x_start[x] >= x_end[x] || y_start[y] >= y_end[y]) continue;
                const VkRect2D corner{{x_start[x], y_start[y]},
                    {static_cast<uint32_t>(x_end[x] - x_start[x]), static_cast<uint32_t>(y_end[y] - y_start[y])}};
                api_.vkCmdSetScissor(cmd, 0, 1, &corner);
                api_.vkCmdDraw(cmd, 3, 1, 0, 0);
            }
        }
    }
    api_.vkCmdSetScissor(cmd, 0, 1, &clip);
}

bool VulkanRenderer::record_scene(VkCommandBuffer cmd, uint32_t frame_slot, VkBuffer buffer, VkExtent2D extent,
                                 const FrameScene& scene, const SceneBufferOffsets& offsets,
                                 const preview::PreviewDrawParams* preview_draw, std::string& out_error,
                                 SceneSection section, bool canvas_subpixel_text) {
    VkViewport vp{};
    vp.x = 0.0f;
    vp.y = 0.0f;
    vp.width = static_cast<float>(extent.width);
    vp.height = static_cast<float>(extent.height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;
    api_.vkCmdSetViewport(cmd, 0, 1, &vp);

    const VkRect2D full_scissor{{0, 0}, extent};
    const int32_t top_y = std::min(static_cast<int32_t>(kTopBarHeight), static_cast<int32_t>(extent.height));
    const int32_t bot_h = static_cast<int32_t>(kBottomBarHeight);
    const int32_t canvas_h = std::max<int32_t>(0, static_cast<int32_t>(extent.height) - top_y - bot_h);
    VkRect2D canvas_scissor{{0, top_y}, {extent.width, static_cast<uint32_t>(canvas_h)}};
    if (scene.canvas_bounds) {
        const auto& rect = *scene.canvas_bounds;
        const int32_t left = static_cast<int32_t>(std::clamp(rect.x0, 0.0f, vp.width));
        const int32_t top = static_cast<int32_t>(std::clamp(rect.y0, 0.0f, vp.height));
        const uint32_t right = static_cast<uint32_t>(std::clamp(rect.x1, static_cast<float>(left), vp.width));
        const uint32_t bottom = static_cast<uint32_t>(std::clamp(rect.y1, static_cast<float>(top), vp.height));
        canvas_scissor = {{left, top}, {right - static_cast<uint32_t>(left), bottom - static_cast<uint32_t>(top)}};
    }

    const float vp_size[2] = {vp.width, vp.height};
    const bool draw_canvas = section != SceneSection::Viewer;
    const auto boundary = scene.maximized_viewer
        ? scene.maximized_viewer->viewer_begin : CanvasPreviewInsertion{};
    const size_t preview_begin = section == SceneSection::Viewer ? boundary.first_draw : 0u;
    const size_t preview_end = section == SceneSection::Editor ? boundary.first_draw : scene.preview_draws.size();

    VkDescriptorSet bound_glyph_atlas = VK_NULL_HANDLE;
    // The general rectangle and text pipelines share set 0 and identical push ranges.
    auto bind_glyph_atlas = [&](VkDescriptorSet atlas) {
        if (bound_glyph_atlas == atlas) return;
        api_.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, text_layout_, 0, 1,
            &atlas, 0, nullptr);
        bound_glyph_atlas = atlas;
    };

    auto record_preview = [&](const preview::PreviewDrawParams& draw, uint32_t index) {
        preview::PreviewDrawParams eff = draw;
        eff.viewport_width = extent.width;
        eff.viewport_height = extent.height;
        bound_glyph_atlas = VK_NULL_HANDLE; // Image previews replace set 0 with their own texture.
        return preview_renderer_.record_draw(cmd, frame_slot, eff, out_error, index);
    };
    auto record_scene_preview = [&](const ScenePreviewDraw& entry) {
        if (!preview_renderer_.is_initialized() || entry.texture_slot >= preview_uploads_.size()) return true;
        const auto index = entry.texture_slot;
        const auto& upload = preview_uploads_[index];
        const uint64_t generation = upload.recorded
            ? upload.prepared_generation : upload.active_generation;
        return entry.generation == 0u || entry.generation != generation
            || !preview_renderer_.has_texture(index) || record_preview(entry.params, index);
    };
    auto record_preview_for_layer = [&](preview::PreviewLayer layer) {
        if (!preview_renderer_.is_initialized()) return true;
        if (preview_draw && preview_draw->layer == layer && preview_renderer_.has_texture()
            && !record_preview(*preview_draw, 0u)) {
            return false;
        }
        for (size_t i = preview_begin; i < preview_end; ++i) {
            const auto& entry = scene.preview_draws[i];
            if (entry.params.layer == layer && !record_scene_preview(entry)) return false;
        }
        return true;
    };

    auto draw_layer_primitives = [&](
        const std::vector<RectInstance>& rects,
        VkDeviceSize rect_off,
        VkDeviceSize glyph_off,
        VkDeviceSize fallback_off,
        VkDeviceSize shaped_off,
        const std::vector<size_t>& fallback_offsets,
        const std::vector<size_t>& shaped_offsets,
        CanvasPreviewInsertion first,
        CanvasPreviewInsertion last,
        bool subpixel_text = false
    ) {
        if (first.rect_count < last.rect_count) {
            const auto is_plain = [](const RectInstance& rect) { return rect.params[3] <= 0.5f; };
            for (size_t start = first.rect_count; start < last.rect_count;) {
                size_t end = last.rect_count;
                VkPipeline pipeline = rect_pipeline_;
                if (software_only_) {
                    // Keep overlapping and translucent rectangles in their original paint order.
                    const bool plain = is_plain(rects[start]);
                    end = start + 1u;
                    while (end < last.rect_count && is_plain(rects[end]) == plain) ++end;
                    if (plain) pipeline = plain_rect_pipeline_;
                }
                api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
                if (pipeline == rect_pipeline_) bind_glyph_atlas(text_desc_set_);
                if (start == first.rect_count) {
                    // Both rectangle pipelines have the same push range and instance layout.
                    api_.vkCmdPushConstants(cmd, rect_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(vp_size), vp_size);
                    api_.vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &rect_off);
                }
                api_.vkCmdDraw(cmd, 6, static_cast<uint32_t>(end - start), 0, static_cast<uint32_t>(start));
                start = end;
            }
        }

        // Static base-atlas glyph sprites (immutable base font atlas, independent of dynamic shaped text).
        bool bound_text_pipeline = false;
        if (first.glyph_count < last.glyph_count) {
            api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, text_pipeline_);
            api_.vkCmdPushConstants(cmd, text_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(vp_size), vp_size);
            bind_glyph_atlas(text_desc_set_);
            api_.vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &glyph_off);
            api_.vkCmdDraw(cmd, 6, static_cast<uint32_t>(last.glyph_count - first.glyph_count),
                0, static_cast<uint32_t>(first.glyph_count));
            bound_text_pipeline = true;
        }

        if (first.text_run_count < last.text_run_count) {
            if (last.text_run_count < fallback_offsets.size()) {
                const size_t fb0 = fallback_offsets[first.text_run_count];
                const size_t fb1 = fallback_offsets[last.text_run_count];
                if (fb0 < fb1) {
                    if (!bound_text_pipeline) {
                        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, text_pipeline_);
                        api_.vkCmdPushConstants(cmd, text_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(vp_size), vp_size);
                        bind_glyph_atlas(text_desc_set_);
                        bound_text_pipeline = true;
                    }
                    api_.vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &fallback_off);
                    api_.vkCmdDraw(cmd, 6, static_cast<uint32_t>(fb1 - fb0),
                        0, static_cast<uint32_t>(fb0));
                }
            }

            if (shaped_text_desc_set_ != VK_NULL_HANDLE && last.text_run_count < shaped_offsets.size()) {
                const size_t sh0 = shaped_offsets[first.text_run_count];
                const size_t sh1 = shaped_offsets[last.text_run_count];
                if (sh0 < sh1) {
                    if (!bound_text_pipeline || subpixel_text) {
                        api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            subpixel_text ? lcd_text_pipeline_ : text_pipeline_);
                        api_.vkCmdPushConstants(cmd, text_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(vp_size), vp_size);
                    }
                    bind_glyph_atlas(shaped_text_desc_set_);
                    api_.vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &shaped_off);
                    if (subpixel_text) {
                        // Match the prepared canvas instance range and retain paint order
                        // where differently colored glyphs overlap within this layer.
                        const auto& glyphs = prepared_shaped_canvas_glyphs_;
                        for (size_t start = sh0; start < sh1;) {
                            const float (&ink)[4] = glyphs[start].color;
                            size_t end = start + 1u;
                            while (end < sh1 && std::equal(ink, ink + 3, glyphs[end].color)) ++end;
                            api_.vkCmdSetBlendConstants(cmd, ink);
                            api_.vkCmdDraw(cmd, 6, static_cast<uint32_t>(end - start), 0, static_cast<uint32_t>(start));
                            start = end;
                        }
                    } else {
                        api_.vkCmdDraw(cmd, 6, static_cast<uint32_t>(sh1 - sh0), 0, static_cast<uint32_t>(sh0));
                    }
                }
            }
        }
    };

    // Pass 1: Canvas background. Flat scenes use the render-pass clear.
    const VkRect2D& grid_scissor = draw_canvas && scene.canvas_bounds ? canvas_scissor : full_scissor;
    api_.vkCmdSetScissor(cmd, 0, 1, &grid_scissor);
    if (draw_canvas && scene.draw_canvas_grid) {
        record_grid(cmd, grid_scissor, extent, scene.grid_pc);
    }

    // Pass 2: Graph canvas (clipped strictly between top toolbar and bottom status bar)
    if (draw_canvas && canvas_scissor.extent.width > 0 && canvas_scissor.extent.height > 0) {
        api_.vkCmdSetScissor(cmd, 0, 1, &canvas_scissor);

        EdgePushConstants epc = scene.edge_pc;
        epc.viewport_w = vp.width;
        epc.viewport_h = vp.height;
        const auto draw_edges = [&](size_t first, size_t count) {
            if (count == 0) return;
            api_.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, edge_pipeline_);
            api_.vkCmdPushConstants(
                cmd,
                edge_layout_,
                VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                0,
                sizeof(epc),
                &epc
            );
            api_.vkCmdBindVertexBuffers(cmd, 0, 1, &buffer, &offsets.edge);
            api_.vkCmdDraw(cmd, static_cast<uint32_t>(count), 1, static_cast<uint32_t>(first), 0);
        };
        const CanvasPreviewInsertion end{
            .rect_count = scene.canvas_rects.size(),
            .glyph_count = scene.canvas_glyphs.size(),
            .text_run_count = scene.canvas_text_runs.size(),
            .edge_count = scene.canvas_edges.size(),
        };
        auto clamp_cp = [&](CanvasPreviewInsertion cp) noexcept -> CanvasPreviewInsertion {
            return {
                .rect_count = std::min(cp.rect_count, end.rect_count),
                .glyph_count = std::min(cp.glyph_count, end.glyph_count),
                .text_run_count = std::min(cp.text_run_count, end.text_run_count),
                .edge_count = std::min(cp.edge_count, end.edge_count),
            };
        };
        auto cp_eq = [](const CanvasPreviewInsertion& a, const CanvasPreviewInsertion& b) noexcept {
            return a.rect_count == b.rect_count
                && a.glyph_count == b.glyph_count
                && a.text_run_count == b.text_run_count;
        };
        auto cp_leq = [](const CanvasPreviewInsertion& a, const CanvasPreviewInsertion& b) noexcept {
            return a.rect_count <= b.rect_count
                && a.glyph_count <= b.glyph_count
                && a.text_run_count <= b.text_run_count
                && a.edge_count <= b.edge_count;
        };

        CanvasPreviewInsertion cursor{};
        auto advance_to = [&](CanvasPreviewInsertion raw_target) {
            CanvasPreviewInsertion target = clamp_cp(raw_target);
            target.rect_count = std::max(target.rect_count, cursor.rect_count);
            target.glyph_count = std::max(target.glyph_count, cursor.glyph_count);
            target.text_run_count = std::max(target.text_run_count, cursor.text_run_count);
            target.edge_count = std::max(target.edge_count, cursor.edge_count);
            draw_edges(cursor.edge_count, target.edge_count - cursor.edge_count);
            if (!cp_eq(cursor, target)) {
                draw_layer_primitives(
                    scene.canvas_rects,
                    offsets.canvas_rect, offsets.canvas_glyph, offsets.canvas_fallback, offsets.canvas_shaped,
                    prepared_canvas_fallback_offsets_, prepared_canvas_shaped_offsets_,
                    cursor, target, canvas_subpixel_text
                );
            }
            cursor = target;
        };

        size_t layer_idx = 0;
        for (const CanvasPreviewInsertion& raw_ins : scene.canvas_preview_insertions) {
            const CanvasPreviewInsertion ins = clamp_cp(raw_ins);
            while (layer_idx < scene.canvas_z_layers.size()) {
                const CanvasPreviewInsertion layer = clamp_cp(scene.canvas_z_layers[layer_idx]);
                if (!cp_leq(layer, ins)) {
                    break;
                }
                advance_to(layer);
                ++layer_idx;
            }
            advance_to(ins);
            for (size_t i = 0; i < raw_ins.draw_count && raw_ins.first_draw + i < scene.preview_draws.size(); ++i) {
                if (!record_scene_preview(scene.preview_draws[raw_ins.first_draw + i])) {
                    return false;
                }
            }
            api_.vkCmdSetScissor(cmd, 0, 1, &canvas_scissor);
        }

        while (layer_idx < scene.canvas_z_layers.size()) {
            advance_to(scene.canvas_z_layers[layer_idx++]);
        }
        advance_to(end);

        if (scene.canvas_preview_insertions.empty() && preview_draw
            && preview_draw->layer == preview::PreviewLayer::InsideCanvasCard
            && preview_renderer_.is_initialized() && preview_renderer_.has_texture()) {
            if (!record_preview(*preview_draw, 0u)) {
                return false;
            }
            api_.vkCmdSetScissor(cmd, 0, 1, &canvas_scissor);
        }
    }

    // Pass 2.5: Optional preview pane drawn above canvas and beneath UI chrome
    if (!record_preview_for_layer(preview::PreviewLayer::AboveCanvasBelowChrome)) {
        return false;
    }

    // Pass 3: Chrome overlay (toolbar, error banner, status bar, docked/maximized preview chrome)
    {
        const CanvasPreviewInsertion chrome_end = section == SceneSection::Editor ? boundary
            : CanvasPreviewInsertion{scene.chrome_rects.size(), scene.chrome_glyphs.size(), scene.chrome_text_runs.size()};
        CanvasPreviewInsertion chrome_cursor = section == SceneSection::Viewer ? boundary : CanvasPreviewInsertion{};
        auto advance_chrome_to = [&](CanvasPreviewInsertion raw_target) {
            CanvasPreviewInsertion target{
                std::clamp(raw_target.rect_count, chrome_cursor.rect_count, chrome_end.rect_count),
                std::clamp(raw_target.glyph_count, chrome_cursor.glyph_count, chrome_end.glyph_count),
                std::clamp(raw_target.text_run_count, chrome_cursor.text_run_count, chrome_end.text_run_count),
            };
            if (target.rect_count != chrome_cursor.rect_count
                || target.glyph_count != chrome_cursor.glyph_count
                || target.text_run_count != chrome_cursor.text_run_count) {
                draw_layer_primitives(
                    scene.chrome_rects,
                    offsets.chrome_rect, offsets.chrome_glyph, offsets.chrome_fallback, offsets.chrome_shaped,
                    prepared_chrome_fallback_offsets_, prepared_chrome_shaped_offsets_,
                    chrome_cursor, target
                );
                chrome_cursor = target;
            }
        };
        if (draw_canvas && scene.canvas_chrome_end) {
            api_.vkCmdSetScissor(cmd, 0, 1, &canvas_scissor);
            advance_chrome_to(*scene.canvas_chrome_end);
        }
        api_.vkCmdSetScissor(cmd, 0, 1, &full_scissor);
        for (const CanvasPreviewInsertion& raw_layer : scene.chrome_z_layers) {
            advance_chrome_to(raw_layer);
        }
        advance_chrome_to(chrome_end);
    }

    // Pass 4: Optional preview pane drawn above UI chrome
    if (!record_preview_for_layer(preview::PreviewLayer::AboveChrome)) {
        return false;
    }
    return true;
}

bool VulkanRenderer::record_shaped_text_uploads(VkCommandBuffer cmd, const FrameSync& frame) {
    // Upload only newly rasterized shaped-text tiles into the bounded R8 dynamic shelf atlas.
    // On steady-state cache-hit frames, pending_text_copies_ is empty (zero barriers/copies).
    const bool had_text_copies = !pending_text_copies_.empty()
        && shaped_font_image_ != VK_NULL_HANDLE
        && frame.text_staging_buffer != VK_NULL_HANDLE;
    if (had_text_copies) {
        const bool was_sampled = (shaped_font_layout_ == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkImageMemoryBarrier to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.oldLayout = shaped_font_layout_;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = shaped_font_image_;
        to_dst.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        to_dst.subresourceRange.levelCount = 1;
        to_dst.subresourceRange.layerCount = 1;
        to_dst.srcAccessMask = was_sampled
            ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
            : 0u;
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        api_.vkCmdPipelineBarrier(
            cmd,
            was_sampled
                ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT)
                : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &to_dst
        );

        api_.vkCmdCopyBufferToImage(
            cmd,
            frame.text_staging_buffer,
            shaped_font_image_,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(pending_text_copies_.size()),
            pending_text_copies_.data()
        );

        VkImageMemoryBarrier to_sample{};
        to_sample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_sample.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_sample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_sample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_sample.image = shaped_font_image_;
        to_sample.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        to_sample.subresourceRange.levelCount = 1;
        to_sample.subresourceRange.layerCount = 1;
        to_sample.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        api_.vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &to_sample
        );
    }
    return had_text_copies;
}

void VulkanRenderer::destroy_viewer_image(ViewerImage& image) noexcept {
    if (image.view) api_.vkDestroyImageView(device_, image.view, nullptr);
    if (image.image) api_.vkDestroyImage(device_, image.image, nullptr);
    if (image.memory) api_.vkFreeMemory(device_, image.memory, nullptr);
    image = {};
}

void VulkanRenderer::destroy_viewer_frame(ViewerFrame& viewer) noexcept {
    if (viewer.framebuffer) api_.vkDestroyFramebuffer(device_, viewer.framebuffer, nullptr);
    for (auto& image : viewer.images) destroy_viewer_image(image);
    if (viewer.mapped) api_.vkUnmapMemory(device_, viewer.staging_memory);
    if (viewer.staging) api_.vkDestroyBuffer(device_, viewer.staging, nullptr);
    if (viewer.staging_memory) api_.vkFreeMemory(device_, viewer.staging_memory, nullptr);
    viewer = {};
}

void VulkanRenderer::retire_viewer_frames() noexcept {
    if (!viewer_frames_retiring_) return;
    for (auto& frame : frames_) {
        if (!frame.submitted) destroy_viewer_frame(frame.viewer);
    }
    if (std::none_of(frames_.begin(), frames_.end(), [](const auto& frame) {
            return frame.viewer.framebuffer != VK_NULL_HANDLE;
        })) {
        if (viewer_pass_) api_.vkDestroyRenderPass(device_, viewer_pass_, nullptr);
        viewer_pass_ = VK_NULL_HANDLE;
        viewer_frames_retiring_ = false;
    }
}

bool VulkanRenderer::ensure_viewer_image(
    ViewerImage& image, VkExtent2D extent, VkFormat format, VkImageUsageFlags usage
) {
    if (image.view && image.extent.width == extent.width && image.extent.height == extent.height) return true;
    destroy_viewer_image(image);
    VkFormatProperties properties{};
    api_.vkGetPhysicalDeviceFormatProperties(physical_device_, format, &properties);
    if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) return false;

    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {extent.width, extent.height, 1u};
    info.mipLevels = 1u;
    info.arrayLayers = 1u;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (api_.vkCreateImage(device_, &info, nullptr, &image.image) != VK_SUCCESS) return false;

    VkMemoryRequirements requirements{};
    api_.vkGetImageMemoryRequirements(device_, image.image, &requirements);
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = requirements.size;
    if (!find_memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, alloc.memoryTypeIndex)
        || api_.vkAllocateMemory(device_, &alloc, nullptr, &image.memory) != VK_SUCCESS
        || api_.vkBindImageMemory(device_, image.image, image.memory, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo view{};
    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = image.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (api_.vkCreateImageView(device_, &view, nullptr, &image.view) != VK_SUCCESS) return false;
    image.extent = extent;
    return true;
}

bool VulkanRenderer::prepare_viewer_frame(
    FrameSync& frame, VkExtent2D extent, const MaximizedViewerComposition& viewer
) {
    auto& resources = frame.viewer;
    std::string error;
    if (!ensure_preview_renderer_initialized(error)) return false;
    if (!viewer_pass_ && !create_color_pass(VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, viewer_pass_)) return false;

    auto& layer = resources.images.front();
    if (resources.framebuffer && (layer.extent.width != extent.width || layer.extent.height != extent.height)) {
        api_.vkDestroyFramebuffer(device_, resources.framebuffer, nullptr);
        resources.framebuffer = VK_NULL_HANDLE;
    }
    if (!ensure_viewer_image(layer, extent, swapchain_format_, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) return false;
    if (!resources.framebuffer) {
        VkFramebufferCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        info.renderPass = viewer_pass_;
        info.attachmentCount = 1u;
        info.pAttachments = &layer.view;
        info.width = extent.width;
        info.height = extent.height;
        info.layers = 1u;
        if (api_.vkCreateFramebuffer(device_, &info, nullptr, &resources.framebuffer) != VK_SUCCESS) return false;
    }

    std::array<VkImageView, preview::VulkanPreviewRenderer::kCompositionSamplesPerFrame> views{};
    if (viewer.shell.size() >= views.size()) return false;
    views[0] = layer.view;
    VkDeviceSize staging_size = 0;
    for (size_t i = 0; i < viewer.shell.size(); ++i) {
        const auto& bitmap = viewer.shell[i];
        const VkExtent2D bitmap_extent{static_cast<uint32_t>(bitmap.bounds.width()),
                                     static_cast<uint32_t>(bitmap.bounds.height())};
        if (!bitmap_extent.width || !bitmap_extent.height
            || bitmap.rgba.size() != static_cast<VkDeviceSize>(bitmap_extent.width) * bitmap_extent.height * 4u) {
            return false;
        }
        auto& image = resources.images[i + 1];
        if (!ensure_viewer_image(image, bitmap_extent, preview_renderer_.sampled_color_format(),
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return false;
        views[i + 1] = image.view;
        staging_size += bitmap.rgba.size();
    }
    if (staging_size > resources.capacity) {
        if (resources.mapped) api_.vkUnmapMemory(device_, resources.staging_memory);
        if (resources.staging) api_.vkDestroyBuffer(device_, resources.staging, nullptr);
        if (resources.staging_memory) api_.vkFreeMemory(device_, resources.staging_memory, nullptr);
        resources.mapped = nullptr;
        resources.staging = VK_NULL_HANDLE;
        resources.staging_memory = VK_NULL_HANDLE;
        resources.capacity = 0;
        if (!create_buffer(staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                           resources.staging, resources.staging_memory, error)
            || api_.vkMapMemory(device_, resources.staging_memory, 0, staging_size, 0, &resources.mapped) != VK_SUCCESS)
            return false;
        resources.capacity = staging_size;
    }
    auto* dst = static_cast<uint8_t*>(resources.mapped);
    for (const auto& bitmap : viewer.shell) {
        std::memcpy(dst, bitmap.rgba.data(), bitmap.rgba.size());
        dst += bitmap.rgba.size();
    }
    return preview_renderer_.prepare_composition_samples(
        current_frame_, views.data(), static_cast<uint32_t>(viewer.shell.size() + 1));
}

void VulkanRenderer::record_viewer_uploads(
    const FrameSync& frame, const MaximizedViewerComposition& viewer
) {
    VkDeviceSize offset = 0;
    for (size_t i = 0; i < viewer.shell.size(); ++i) {
        const auto& image = frame.viewer.images[i + 1];
        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image.image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        api_.vkCmdPipelineBarrier(frame.cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  0, 0, nullptr, 0, nullptr, 1, &barrier);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {image.extent.width, image.extent.height, 1};
        api_.vkCmdCopyBufferToImage(frame.cmd, frame.viewer.staging, image.image,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        offset += viewer.shell[i].rgba.size();
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        api_.vkCmdPipelineBarrier(frame.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                  0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
}

void VulkanRenderer::record_viewer_composite(
    const FrameSync& frame, VkExtent2D extent, const MaximizedViewerComposition& viewer
) {
    preview::PreviewDrawParams draw{};
    draw.viewport_width = extent.width;
    draw.viewport_height = extent.height;
    draw.apply_scissor = true;
    draw.backdrop = preview::PreviewBackdrop::Transparent;
    draw.draw_empty_background = false;
    for (size_t i = 0; i < viewer.shell.size(); ++i) {
        draw.pane_rect = draw.image_rect = viewer.shell[i].bounds;
        draw.nearest_filter = true;
        preview_renderer_.record_composition_sample(frame.cmd, current_frame_, static_cast<uint32_t>(i + 1), draw);
    }

    // Stock dims the whole editor independently of the viewer group's alpha.
    draw.pane_rect = viewer.pose.layout_bounds;
    draw.image_rect = {-2.0f, -2.0f, -1.0f, -1.0f};
    draw.backdrop = preview::PreviewBackdrop::Theme;
    std::fill_n(draw.theme_bg_color, 3, 0.0f);
    draw.theme_bg_color[3] = 1.0f;
    draw.opacity = viewer.pose.opacity * 0.48f;
    draw.draw_empty_background = true;
    preview_renderer_.record_composition_sample(frame.cmd, current_frame_, 0, draw);

    const auto& rest = viewer.pose.layout_bounds;
    const auto& shown = viewer.pose.presented_bounds;
    const float sx = shown.width() / rest.width();
    const float sy = shown.height() / rest.height();
    const float left = shown.x0 - sx * rest.x0;
    const float top = shown.y0 - sy * rest.y0;
    draw.pane_rect = shown;
    draw.image_rect = {left, top, left + sx * static_cast<float>(extent.width),
                                   top + sy * static_cast<float>(extent.height)};
    draw.backdrop = preview::PreviewBackdrop::Transparent;
    draw.opacity = viewer.pose.opacity;
    draw.nearest_filter = false;
    draw.draw_empty_background = false;
    auto composite = [&](const preview::PaneRect& clip) {
        if (!clip.valid()) return;
        draw.scissor_rect = clip;
        preview_renderer_.record_composition_sample(frame.cmd, current_frame_, 0, draw);
    };
    if (viewer.native_edit_bounds) {
        // The live EDIT is layered at the same alpha over this hole, avoiding a second blend.
        const auto& edit = *viewer.native_edit_bounds;
        composite({shown.x0, shown.y0, shown.x1, edit.y0});
        composite({shown.x0, edit.y1, shown.x1, shown.y1});
        composite({shown.x0, edit.y0, edit.x0, edit.y1});
        composite({edit.x1, edit.y0, shown.x1, edit.y1});
    } else {
        composite(shown);
    }
}

void VulkanRenderer::invalidate_text_display_settings() noexcept {
    text_monitor_ = nullptr;
    monitor_subpixels_ = {};
}

PresentStatus VulkanRenderer::present_frame_ex(
    const FrameScene& scene,
    const preview::PreviewDrawParams* preview_draw,
    std::string& out_error,
    uint64_t acquire_timeout_ns,
    bool* viewer_composition_skipped
) {
    out_error.clear();
    if (is_stop_requested()) {
        return PresentStatus::Cancelled;
    }
    if (fatal_error_) {
        out_error = "Vulkan renderer is in a fatal error state.";
        return PresentStatus::FatalError;
    }
    if (device_ == VK_NULL_HANDLE) {
        return PresentStatus::SkippedMinimized;
    }

    uint32_t req_w = 0;
    uint32_t req_h = 0;
    load_desired_size(req_w, req_h);
    if (req_w == 0u || req_h == 0u) {
        reap_retired_swapchains(false);
        return PresentStatus::SkippedMinimized;
    }

    if (!active_swapchain_.has_value() || framebuffer_resized_.load(std::memory_order_acquire)) {
        const RecreateOutcome rec = recreate_swapchain_internal(false, out_error);
        switch (rec) {
            case RecreateOutcome::Ready:
                break;
            case RecreateOutcome::RetryNeeded:
                return PresentStatus::RetryNeeded;
            case RecreateOutcome::Minimized:
                return PresentStatus::SkippedMinimized;
            case RecreateOutcome::Cancelled:
                return PresentStatus::Cancelled;
            case RecreateOutcome::FatalError:
                return PresentStatus::FatalError;
        }
        if (!active_swapchain_.has_value()) {
            return PresentStatus::SkippedMinimized;
        }
    }

    if (is_stop_requested()) {
        return PresentStatus::Cancelled;
    }

    if (viewer_composition_skipped) *viewer_composition_skipped = false;
    const bool translucent_viewer = scene.maximized_viewer && scene.maximized_viewer->pose.opacity < 1.0f;
    if (!translucent_viewer && viewer_pass_) {
        viewer_frames_retiring_ = true;
        retire_viewer_frames();
    }

    // Finite fence wait for this frame-in-flight slot so shutdown or newer frames are never blocked indefinitely.
    FrameSync& frame = frames_[current_frame_];
    const VkResult fence_res = api_.vkWaitForFences(
        device_, 1, &frame.in_flight, VK_TRUE, kDefaultFenceWaitTimeoutNs
    );
    if (fence_res == VK_TIMEOUT) {
        reap_retired_swapchains(false);
        return is_stop_requested() ? PresentStatus::Cancelled : PresentStatus::RetryNeeded;
    }
    if (fence_res != VK_SUCCESS) {
        if (fence_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkWaitForFences failed (VkResult " + std::to_string(static_cast<int>(fence_res)) + ").";
        return PresentStatus::FatalError;
    }

    mark_graphics_slot_completed(current_frame_);
    reap_retired_swapchains(false);

    if (preview_renderer_.is_initialized()) {
        preview_renderer_.begin_frame(current_frame_);
    }

    // Lazily initialize preview pipeline and prepare staging/texture BEFORE vkAcquireNextImageKHR
    // so early preview allocation/shader errors fail cleanly without stranding a swapchain image.
    // On failure, retire any older GPU texture and clear prepared/active generations so stale
    // pixels can NEVER be displayed mislabeled under the failed request's generation.
    if (!prepare_scene_previews(current_frame_, out_error)) return PresentStatus::PreviewError;

    const bool compose_viewer = translucent_viewer
        && prepare_viewer_frame(frame, active_swapchain_->extent, *scene.maximized_viewer);
    if (translucent_viewer) {
        viewer_frames_retiring_ = !compose_viewer;
        if (!compose_viewer) {
            // Keep the viewer usable if animation-only allocations fail.
            retire_viewer_frames();
            if (viewer_composition_skipped) *viewer_composition_skipped = true;
        }
    }

    if (is_stop_requested()) {
        return PresentStatus::Cancelled;
    }

    // Move ALL fallible per-frame allocations & staging work BEFORE vkAcquireNextImageKHR so
    // an OOM or command-buffer reset failure can never leave a pending acquire semaphore/image
    // without a submit.
    TextShaper::SubpixelParams canvas_subpixels{};
    if (lcd_text_pipeline_ != VK_NULL_HANDLE && active_swapchain_->color_space == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
        && !scene.canvas_text_runs.empty()
        && (compose_viewer || !scene.maximized_viewer)) {
        const HMONITOR monitor = ::MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONULL);
        if (monitor != text_monitor_) {
            text_monitor_ = monitor;
            monitor_subpixels_ = text_shaper_.windows_subpixel_params(monitor);
        }
        canvas_subpixels = monitor_subpixels_;
    }
    if (!prepare_shaped_text_for_frame(scene, current_frame_, out_error, canvas_subpixels)) {
        return PresentStatus::FatalError;
    }

    const auto offsets = scene_buffer_offsets(scene);
    if (!ensure_upload_capacity(frame, offsets.end, out_error)) {
        fatal_error_ = true;
        return PresentStatus::FatalError;
    }
    write_scene_vertices(scene, offsets, frame.upload_mapped);

    const VkResult reset_cmd_res = api_.vkResetCommandBuffer(frame.cmd, 0);
    if (reset_cmd_res != VK_SUCCESS) {
        if (reset_cmd_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkResetCommandBuffer failed (VkResult " + std::to_string(static_cast<int>(reset_cmd_res)) + ").";
        return PresentStatus::FatalError;
    }

    // Prepare maintenance1 present synchronization BEFORE vkAcquireNextImageKHR so fence/semaphore
    // allocation failure cannot happen after acquiring an image.
    VkFence present_fence = VK_NULL_HANDLE;
    VkSemaphore render_done = VK_NULL_HANDLE;
    if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
        if (!acquire_present_sync(present_fence, render_done, out_error)) {
            fatal_error_ = true;
            return PresentStatus::FatalError;
        }
    }

    auto release_unused_present_sync = [&]() noexcept {
        if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
            recycle_present_fence(present_fence, false);
            recycle_present_semaphore(render_done);
            present_fence = VK_NULL_HANDLE;
            render_done = VK_NULL_HANDLE;
        }
    };

    // Ensure this slot's acquire_fence is confirmed signaled and reset to Idle BEFORE reusing it.
    if (frame.acquire_state == AcquireFenceState::Pending) {
        const VkResult af_res = api_.vkWaitForFences(
            device_, 1, &frame.acquire_fence, VK_TRUE, kDefaultFenceWaitTimeoutNs
        );
        if (af_res == VK_TIMEOUT) {
            release_unused_present_sync();
            reap_retired_swapchains(false);
            return is_stop_requested() ? PresentStatus::Cancelled : PresentStatus::RetryNeeded;
        }
        if (af_res != VK_SUCCESS) {
            release_unused_present_sync();
            if (af_res == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
            }
            fatal_error_ = true;
            out_error = "vkWaitForFences(acquire_fence) failed (VkResult "
                + std::to_string(static_cast<int>(af_res)) + ").";
            return PresentStatus::FatalError;
        }
        mark_acquire_slot_signaled(current_frame_);
    }
    if (frame.acquire_state == AcquireFenceState::Signaled) {
        const VkResult rf_res = api_.vkResetFences(device_, 1, &frame.acquire_fence);
        if (rf_res != VK_SUCCESS) {
            release_unused_present_sync();
            if (rf_res == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
            }
            fatal_error_ = true;
            out_error = "vkResetFences(acquire_fence) failed (VkResult "
                + std::to_string(static_cast<int>(rf_res)) + ").";
            return PresentStatus::FatalError;
        }
        frame.acquire_state = AcquireFenceState::Idle;
    }

    // Bound acquire timeout strictly finite (never UINT64_MAX) so minimized/offscreen close
    // or software ICD stalls can always interrupt cleanly between WSI attempts.
    const uint64_t bounded_timeout = (acquire_timeout_ns == 0u || acquire_timeout_ns == UINT64_MAX)
        ? kDefaultAcquireTimeoutNs
        : acquire_timeout_ns;

    SwapchainGeneration& gen = *active_swapchain_;
    uint32_t image_index = 0;
    const VkResult acq = api_.vkAcquireNextImageKHR(
        device_, gen.swapchain, bounded_timeout, frame.image_available, frame.acquire_fence, &image_index
    );
    if (acq == VK_TIMEOUT || acq == VK_NOT_READY) {
        // Per Vulkan spec, neither image_available nor acquire_fence is signaled on timeout/not-ready.
        release_unused_present_sync();
        reap_retired_swapchains(false);
        return is_stop_requested() ? PresentStatus::Cancelled : PresentStatus::RetryNeeded;
    }
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        release_unused_present_sync();
        framebuffer_resized_.store(true, std::memory_order_release);
        if (is_stop_requested()) {
            return PresentStatus::Cancelled;
        }
        const RecreateOutcome rec = recreate_swapchain_internal(false, out_error);
        if (rec == RecreateOutcome::Minimized) return PresentStatus::SkippedMinimized;
        if (rec == RecreateOutcome::Cancelled) return PresentStatus::Cancelled;
        if (rec == RecreateOutcome::FatalError) return PresentStatus::FatalError;
        return PresentStatus::RetryNeeded;
    }
    if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
        release_unused_present_sync();
        if (acq == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkAcquireNextImageKHR failed (VkResult " + std::to_string(static_cast<int>(acq)) + ").";
        return PresentStatus::FatalError;
    }

    // vkAcquireNextImageKHR succeeded: BOTH frame.image_available and frame.acquire_fence are now
    // pending WSI signal. Even if a subsequent record/submit call fails fatally, shutdown() will
    // wait on frame.acquire_fence (when !device_lost_) before destroying frame.image_available
    // or gen.swapchain.
    frame.acquire_state = AcquireFenceState::Pending;
    gen.acquire_slot_mask |= (1u << current_frame_);

    if (image_index < gen.image_last_graphics_slot.size()) {
        const uint32_t prev_slot = gen.image_last_graphics_slot[image_index];
        if (prev_slot != UINT32_MAX && prev_slot != current_frame_ && frames_[prev_slot].submitted) {
            constexpr int kMaxWaitSlices = 200;
            bool waited = false;
            for (int slice = 0; slice < kMaxWaitSlices; ++slice) {
                const VkResult wres = api_.vkWaitForFences(
                    device_, 1, &frames_[prev_slot].in_flight, VK_TRUE, kDefaultFenceWaitTimeoutNs
                );
                if (wres == VK_SUCCESS) {
                    mark_graphics_slot_completed(prev_slot);
                    waited = true;
                    break;
                }
                if (wres != VK_TIMEOUT) {
                    release_unused_present_sync();
                    if (wres == VK_ERROR_DEVICE_LOST) {
                        device_lost_ = true;
                    }
                    fatal_error_ = true;
                    out_error = "vkWaitForFences(image owner) failed (VkResult "
                        + std::to_string(static_cast<int>(wres)) + ").";
                    return PresentStatus::FatalError;
                }
            }
            if (!waited) {
                release_unused_present_sync();
                fatal_error_ = true;
                out_error = "Timed out waiting for prior graphics submission on reacquired swapchain image.";
                return PresentStatus::FatalError;
            }
        }
    }

    // Per Khronos swapchain_recreation sample: vkAcquireNextImageKHR merely returning an image
    // index is NOT host-side proof that presentation released the image. Track the real
    // acquire_fence (and the graphics fence waiting on frame.image_available); only when either
    // fence actually signals VK_SUCCESS does fallback_proven_generation_id_ advance to >= gen.id.
    const bool reacquired_previously_presented =
        (image_index < gen.image_presented_once.size() && gen.image_presented_once[image_index]);
    if (reacquired_previously_presented) {
        gen.reacquire_proof_acquire_slot_mask |= (1u << current_frame_);
    }

    if (swapchain_maint_mode_ == SwapchainMaintMode::None) {
        render_done = gen.image_render_finished[image_index];
    }

    VkCommandBufferBeginInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const VkResult begin_res = api_.vkBeginCommandBuffer(frame.cmd, &cbi);
    if (begin_res != VK_SUCCESS) {
        release_unused_present_sync();
        if (begin_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkBeginCommandBuffer failed (VkResult "
            + std::to_string(static_cast<int>(begin_res)) + ").";
        return PresentStatus::FatalError;
    }

    if (!record_scene_uploads(frame.cmd, current_frame_, out_error)) {
        release_unused_present_sync();
        fatal_error_ = true;
        return PresentStatus::FatalError;
    }

    const bool had_text_copies = record_shaped_text_uploads(frame.cmd, frame);

    VkClearValue clear{};
    const bool clear_window_bg = scene.canvas_bounds.has_value() || !scene.draw_canvas_grid;
    std::copy_n(clear_window_bg ? scene.window_bg_rgba : scene.grid_pc.bg_rgba, 3, clear.color.float32);
    if (hdr_sdr_white_ > 0.0f) for (int c = 0; c < 3; ++c)
        clear.color.float32[c] = preview::hdr::srgb_to_linear(clear.color.float32[c]) * hdr_sdr_white_;
    clear.color.float32[3] = 1.0f;

    VkRenderPassBeginInfo rpbi{};
    rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpbi.renderPass = render_pass_;
    rpbi.framebuffer = gen.framebuffers[image_index];
    rpbi.renderArea.offset = {0, 0};
    rpbi.renderArea.extent = gen.extent;
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;
    const auto record = [&](SceneSection section) {
        return record_scene(frame.cmd, current_frame_, frame.upload_buffer, gen.extent,
                            scene, offsets, preview_draw, out_error, section,
                            section != SceneSection::Viewer && canvas_subpixels.level != 0u);
    };
    const GridPushConstants viewer_background{};
    if (compose_viewer) {
        record_viewer_uploads(frame, *scene.maximized_viewer);
        VkClearValue viewer_clear{};
        std::copy_n(viewer_background.bg_rgba, 3, viewer_clear.color.float32);
        viewer_clear.color.float32[3] = 1.0f;
        VkRenderPassBeginInfo group = rpbi;
        group.renderPass = viewer_pass_;
        group.framebuffer = frame.viewer.framebuffer;
        group.pClearValues = &viewer_clear;
        api_.vkCmdBeginRenderPass(frame.cmd, &group, VK_SUBPASS_CONTENTS_INLINE);
        if (!record(SceneSection::Viewer)) {
            release_unused_present_sync();
            fatal_error_ = true;
            return PresentStatus::FatalError;
        }
        api_.vkCmdEndRenderPass(frame.cmd);
        VkImageMemoryBarrier sample{};
        sample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        sample.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        sample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        sample.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        sample.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        sample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        sample.image = frame.viewer.images.front().image;
        sample.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        api_.vkCmdPipelineBarrier(frame.cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &sample);
    } else if (scene.maximized_viewer) {
        std::copy_n(viewer_background.bg_rgba, 3, clear.color.float32);
    }
    api_.vkCmdBeginRenderPass(frame.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

    const SceneSection section = compose_viewer ? SceneSection::Editor
        : (scene.maximized_viewer ? SceneSection::Viewer : SceneSection::All);
    if (!record(section)) {
        release_unused_present_sync();
        fatal_error_ = true;
        return PresentStatus::FatalError;
    }
    if (compose_viewer) record_viewer_composite(frame, gen.extent, *scene.maximized_viewer);
    api_.vkCmdEndRenderPass(frame.cmd);
    const VkResult end_res = api_.vkEndCommandBuffer(frame.cmd);
    if (end_res != VK_SUCCESS) {
        release_unused_present_sync();
        if (end_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkEndCommandBuffer failed (VkResult "
            + std::to_string(static_cast<int>(end_res)) + ").";
        return PresentStatus::FatalError;
    }

    const VkResult reset_f_res = api_.vkResetFences(device_, 1, &frame.in_flight);
    if (reset_f_res != VK_SUCCESS) {
        release_unused_present_sync();
        if (reset_f_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        fatal_error_ = true;
        out_error = "vkResetFences failed (VkResult "
            + std::to_string(static_cast<int>(reset_f_res)) + ").";
        return PresentStatus::FatalError;
    }

    const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.waitSemaphoreCount = 1;
    submit.pWaitSemaphores = &frame.image_available;
    submit.pWaitDstStageMask = &wait_stage;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &frame.cmd;
    submit.signalSemaphoreCount = 1;
    submit.pSignalSemaphores = &render_done;

    const VkResult sub_res = api_.vkQueueSubmit(graphics_queue_, 1, &submit, frame.in_flight);
    if (sub_res != VK_SUCCESS) {
        release_unused_present_sync();
        if (sub_res == VK_ERROR_DEVICE_LOST) {
            device_lost_ = true;
        }
        // Fence was reset above and will never signal; latch fatal error so we never hang on retry.
        fatal_error_ = true;
        out_error = "vkQueueSubmit failed (VkResult " + std::to_string(static_cast<int>(sub_res)) + ").";
        return PresentStatus::FatalError;
    }

    frame.submitted = true;
    gen.graphics_slot_mask |= (1u << current_frame_);
    if (reacquired_previously_presented) {
        // Graphics submission waited on frame.image_available for a previously successfully
        // presented image of `gen`. When frames_[current_frame_].in_flight signals VK_SUCCESS,
        // fallback_proven_generation_id_ advances to >= gen.id.
        gen.reacquire_proof_slot_mask |= (1u << current_frame_);
    }
    commit_scene_uploads();
    if (image_index < gen.image_last_graphics_slot.size()) {
        gen.image_last_graphics_slot[image_index] = current_frame_;
    }
    if (preview_renderer_.is_initialized()) {
        preview_renderer_.notify_frame_submitted(current_frame_, frame.in_flight);
    }
    commit_shaped_text_frame(had_text_copies);

    VkPresentInfoKHR pres{};
    pres.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pres.waitSemaphoreCount = 1;
    pres.pWaitSemaphores = &render_done;
    pres.swapchainCount = 1;
    pres.pSwapchains = &gen.swapchain;
    pres.pImageIndices = &image_index;

#if defined(VK_KHR_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    VkSwapchainPresentFenceInfoKHR khr_pf{};
    khr_pf.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_KHR;
    khr_pf.swapchainCount = 1;
    khr_pf.pFences = &present_fence;
    if (swapchain_maint_mode_ == SwapchainMaintMode::Khr) {
        pres.pNext = &khr_pf;
    }
#endif
#if defined(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) && defined(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME)
    VkSwapchainPresentFenceInfoEXT ext_pf{};
    ext_pf.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_FENCE_INFO_EXT;
    ext_pf.swapchainCount = 1;
    ext_pf.pFences = &present_fence;
    if (swapchain_maint_mode_ == SwapchainMaintMode::Ext) {
        pres.pNext = &ext_pf;
    }
#endif

    const VkResult pr = api_.vkQueuePresentKHR(present_queue_, &pres);
    current_frame_ = (current_frame_ + 1u) % kMaxFramesInFlight;

    if (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) {
        gen.had_present_enqueue = true;
        if (image_index < gen.image_presented_once.size()) {
            gen.image_presented_once[image_index] = true;
        }
        if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
            gen.pending_presents.push_back(PendingPresent{present_fence, render_done});
        }

        reap_retired_swapchains(false);

        if (acq == VK_SUBOPTIMAL_KHR || pr == VK_SUBOPTIMAL_KHR) {
            // Only force a retry/recreate on suboptimal if surface extent genuinely differs from
            // the swapchain extent (prevents spin loops on drivers with persistent suboptimal hints).
            VkSurfaceCapabilitiesKHR latest_caps{};
            const bool caps_ok = (api_.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &latest_caps) == VK_SUCCESS);
            const bool extent_mismatch = caps_ok
                && latest_caps.currentExtent.width != UINT32_MAX
                && (latest_caps.currentExtent.width != gen.extent.width
                    || latest_caps.currentExtent.height != gen.extent.height);
            if (extent_mismatch || framebuffer_resized_.load(std::memory_order_acquire)) {
                framebuffer_resized_.store(true, std::memory_order_release);
                return is_stop_requested() ? PresentStatus::Cancelled : PresentStatus::RetryNeeded;
            }
        }
        return PresentStatus::Presented;
    }

    // Per Khronos Vulkan spec for vkQueuePresentKHR + VkSwapchainPresentFenceInfoKHR/EXT:
    //   - Proven enqueued errors: VK_ERROR_OUT_OF_DATE_KHR, VK_ERROR_SURFACE_LOST_KHR, and
    //     VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT still consider the queue operations
    //     enqueued, so render_done wait executes and present_fence IS guaranteed to signal.
    //   - Guaranteed NOT enqueued: VK_ERROR_OUT_OF_HOST_MEMORY and VK_ERROR_OUT_OF_DEVICE_MEMORY
    //     leave referenced sync primitives unaffected (present_fence will never signal -> safe to
    //     recycle without waiting; render_done still carries graphics_queue_'s signal -> hold until
    //     graphics_slot_mask == 0 / device idle).
    //   - Terminal VK_ERROR_DEVICE_LOST: device is lost; retain present resources in
    //     uncertain_presents for destruction during teardown without waiting.
    //   - Terminal uncertain catch-all (any other VkResult, e.g. VK_ERROR_UNKNOWN): enqueue is
    //     NOT guaranteed, so present_fence MUST NEVER be waited on with UINT64_MAX; retain
    //     {present_fence, render_done} in uncertain_presents through device teardown after
    //     vkDeviceWaitIdle / device loss as a safe conventional fallback.
    bool proven_enqueued_error = (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_ERROR_SURFACE_LOST_KHR);
#if defined(VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT)
    if (pr == VK_ERROR_FULL_SCREEN_EXCLUSIVE_MODE_LOST_EXT) {
        proven_enqueued_error = true;
    }
#endif
    if (proven_enqueued_error) {
        gen.had_present_enqueue = true;
        if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
            gen.pending_presents.push_back(PendingPresent{present_fence, render_done});
        }
        if (pr == VK_ERROR_OUT_OF_DATE_KHR) {
            framebuffer_resized_.store(true, std::memory_order_release);
            reap_retired_swapchains(false);
            return is_stop_requested() ? PresentStatus::Cancelled : PresentStatus::RetryNeeded;
        }
        fatal_error_ = true;
        out_error = (pr == VK_ERROR_SURFACE_LOST_KHR)
            ? std::string("vkQueuePresentKHR reported VK_ERROR_SURFACE_LOST_KHR.")
            : ("vkQueuePresentKHR failed with enqueued error (VkResult "
                + std::to_string(static_cast<int>(pr)) + ").");
        return PresentStatus::FatalError;
    }

    if (pr == VK_ERROR_OUT_OF_HOST_MEMORY || pr == VK_ERROR_OUT_OF_DEVICE_MEMORY) {
        if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
            recycle_present_fence(present_fence, false);
            if (render_done != VK_NULL_HANDLE) {
                gen.orphaned_signaled_semaphores.push_back(render_done);
            }
        }
        fatal_error_ = true;
        out_error = "vkQueuePresentKHR failed with out-of-memory (VkResult "
            + std::to_string(static_cast<int>(pr)) + ").";
        return PresentStatus::FatalError;
    }

    if (pr == VK_ERROR_DEVICE_LOST) {
        device_lost_ = true;
        gen.had_uncertain_present = true;
        if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
            gen.uncertain_presents.push_back(PendingPresent{present_fence, render_done});
        }
        fatal_error_ = true;
        out_error = "vkQueuePresentKHR reported VK_ERROR_DEVICE_LOST.";
        return PresentStatus::FatalError;
    }

    // Terminal uncertain present error: enqueue not guaranteed by spec. Never push into
    // pending_presents (which shutdown() waits on with UINT64_MAX); keep resources alive in
    // uncertain_presents until conventional device-idle/loss teardown destroys the generation.
    gen.had_uncertain_present = true;
    if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
        gen.uncertain_presents.push_back(PendingPresent{present_fence, render_done});
    }
    fatal_error_ = true;
    out_error = "vkQueuePresentKHR failed with uncertain enqueue state (VkResult "
        + std::to_string(static_cast<int>(pr)) + ").";
    return PresentStatus::FatalError;
}

bool VulkanRenderer::present_frame(const FrameScene& scene, std::string& out_error) {
    return present_frame(scene, nullptr, out_error);
}

bool VulkanRenderer::present_frame(
    const FrameScene& scene,
    const preview::PreviewDrawParams* preview_draw,
    std::string& out_error
) {
    // Bounded retry loop preserving compatibility for callers expecting bool present_frame().
    for (int attempt = 0; attempt < 3; ++attempt) {
        const PresentStatus st = present_frame_ex(scene, preview_draw, out_error);
        switch (st) {
            case PresentStatus::Presented:
            case PresentStatus::SkippedMinimized:
            case PresentStatus::Cancelled:
                return true;
            case PresentStatus::RetryNeeded:
                continue;
            case PresentStatus::PreviewError:
            case PresentStatus::FatalError:
                return false;
        }
    }
    return true;
}

OffscreenCaptureResult VulkanRenderer::render_offscreen_tiles_bgra8(
    uint32_t total_width,
    uint32_t total_height,
    const std::vector<OffscreenCaptureTile>& tiles
) {
    OffscreenCaptureResult out{};
    if (is_stop_requested()) {
        out.cancelled = true;
        return out;
    }
    if (!is_initialized() || fatal_error_ || device_lost_ || render_pass_ == VK_NULL_HANDLE) {
        out.error = "Vulkan renderer is not ready for offscreen viewport export.";
        return out;
    }
    if (total_width == 0u || total_height == 0u || tiles.empty()) {
        out.error = "Offscreen viewport export has empty dimensions.";
        return out;
    }

    const bool is_bgra = (render_pass_format_ == VK_FORMAT_B8G8R8A8_UNORM
        || render_pass_format_ == VK_FORMAT_B8G8R8A8_SRGB);
    const bool is_rgba = (render_pass_format_ == VK_FORMAT_R8G8B8A8_UNORM
        || render_pass_format_ == VK_FORMAT_R8G8B8A8_SRGB);
    const bool is_scrgb = render_pass_format_ == VK_FORMAT_R16G16B16A16_SFLOAT;
    const uint32_t readback_pixel_bytes = is_scrgb ? 8u : 4u;
    if (!is_bgra && !is_rgba && !is_scrgb) {
        out.error = "Current Vulkan surface format is not supported for offscreen PNG export.";
        return out;
    }

    constexpr uint64_t kMaxExportBytes = 256ULL * 1024ULL * 1024ULL;
    const uint64_t total_bytes = static_cast<uint64_t>(total_width) * static_cast<uint64_t>(total_height) * 4ULL;
    if (total_bytes == 0u || total_bytes > kMaxExportBytes
        || total_bytes > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        out.error = "Exported viewport dimensions ("
            + std::to_string(total_width) + "x" + std::to_string(total_height)
            + ") exceed the 256 MiB offscreen export limit.";
        return out;
    }

    VkPhysicalDeviceProperties props{};
    api_.vkGetPhysicalDeviceProperties(physical_device_, &props);
    const uint32_t max_fb_w = std::min(
        max_image_dimension_2d_,
        props.limits.maxFramebufferWidth > 0u ? props.limits.maxFramebufferWidth : 4096u
    );
    const uint32_t max_fb_h = std::min(
        max_image_dimension_2d_,
        props.limits.maxFramebufferHeight > 0u ? props.limits.maxFramebufferHeight : 4096u
    );

    uint32_t max_tile_w = 0u;
    uint32_t max_tile_h = 0u;
    for (const OffscreenCaptureTile& t : tiles) {
        if (t.width == 0u || t.height == 0u
            || t.dst_x > total_width || t.dst_y > total_height
            || t.width > total_width - t.dst_x || t.height > total_height - t.dst_y) {
            out.error = "Offscreen viewport export tile bounds are out of range.";
            return out;
        }
        if (t.width > max_fb_w || t.height > max_fb_h) {
            out.error = "Offscreen viewport export tile exceeds Vulkan device framebuffer limits.";
            return out;
        }
        max_tile_w = std::max(max_tile_w, t.width);
        max_tile_h = std::max(max_tile_h, t.height);

    }

    // Drain any in-flight graphics submissions so slot 0 of preview_renderer_ is completely idle.
    for (uint32_t s = 0; s < kMaxFramesInFlight; ++s) {
        while (frames_[s].submitted && frames_[s].in_flight != VK_NULL_HANDLE) {
            const VkResult wr = api_.vkWaitForFences(
                device_, 1, &frames_[s].in_flight, VK_TRUE, kDefaultFenceWaitTimeoutNs
            );
            if (wr == VK_SUCCESS) {
                mark_graphics_slot_completed(s);
                break;
            }
            if (wr == VK_TIMEOUT) {
                if (is_stop_requested()) {
                    out.cancelled = true;
                    return out;
                }
                continue;
            }
            if (wr == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
            }
            out.error = "vkWaitForFences failed before offscreen export (VkResult "
                + std::to_string(static_cast<int>(wr)) + ").";
            return out;
        }
    }
    reap_retired_swapchains(false);

    if (preview_renderer_.is_initialized()) {
        preview_renderer_.begin_frame(0u);
    }

    if (!prepare_scene_previews(0u, out.error)) return out;
    for (const auto& tile : tiles) {
        for (const auto& draw : tile.scene.preview_draws) {
            if (draw.generation == 0u || preview_generation(draw.texture_slot) != draw.generation) {
                out.error = "An image preview was unavailable during offscreen capture.";
                return out;
            }
        }
    }

    struct OffscreenScope {
        const VulkanDispatch& api;
        VkDevice device = VK_NULL_HANDLE;
        VkCommandPool pool = VK_NULL_HANDLE;
        VkRenderPass render_pass = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory image_mem = VK_NULL_HANDLE;
        VkImageView image_view = VK_NULL_HANDLE;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkBuffer readback_buf = VK_NULL_HANDLE;
        VkDeviceMemory readback_mem = VK_NULL_HANDLE;
        void* readback_mapped = nullptr;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;

        ~OffscreenScope() {
            if (device == VK_NULL_HANDLE) return;
            if (fence != VK_NULL_HANDLE) api.vkDestroyFence(device, fence, nullptr);
            if (cmd != VK_NULL_HANDLE && pool != VK_NULL_HANDLE) {
                api.vkFreeCommandBuffers(device, pool, 1, &cmd);
            }
            if (readback_mapped && readback_mem != VK_NULL_HANDLE) {
                api.vkUnmapMemory(device, readback_mem);
            }
            if (readback_buf != VK_NULL_HANDLE) api.vkDestroyBuffer(device, readback_buf, nullptr);
            if (readback_mem != VK_NULL_HANDLE) api.vkFreeMemory(device, readback_mem, nullptr);
            if (framebuffer != VK_NULL_HANDLE) api.vkDestroyFramebuffer(device, framebuffer, nullptr);
            if (image_view != VK_NULL_HANDLE) api.vkDestroyImageView(device, image_view, nullptr);
            if (image != VK_NULL_HANDLE) api.vkDestroyImage(device, image, nullptr);
            if (image_mem != VK_NULL_HANDLE) api.vkFreeMemory(device, image_mem, nullptr);
            if (render_pass != VK_NULL_HANDLE) api.vkDestroyRenderPass(device, render_pass, nullptr);
        }
    } res{api_, device_, command_pool_};

    // 1. Render-pass-compatible offscreen VkRenderPass (identical format & sample count to render_pass_,
    //    transitioning directly to TRANSFER_SRC_OPTIMAL on end so all existing pipelines bind untouched).
    {
        VkAttachmentDescription color{};
        color.format = render_pass_format_;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        color.finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        VkAttachmentReference ref{};
        ref.attachment = 0;
        ref.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;

        VkSubpassDependency deps[2]{};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;

        VkRenderPassCreateInfo rpci{};
        rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpci.attachmentCount = 1;
        rpci.pAttachments = &color;
        rpci.subpassCount = 1;
        rpci.pSubpasses = &sub;
        rpci.dependencyCount = 2;
        rpci.pDependencies = deps;

        const VkResult r = api_.vkCreateRenderPass(device_, &rpci, nullptr, &res.render_pass);
        if (r != VK_SUCCESS) {
            out.error = "vkCreateRenderPass(offscreen) failed (VkResult "
                + std::to_string(static_cast<int>(r)) + ").";
            return out;
        }
    }

    // 2. Device-local offscreen tile image, image view, and framebuffer.
    {
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.extent = {max_tile_w, max_tile_h, 1u};
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.format = render_pass_format_;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;

        const VkResult r = api_.vkCreateImage(device_, &ici, nullptr, &res.image);
        if (r != VK_SUCCESS) {
            out.error = "vkCreateImage(offscreen) failed (VkResult "
                + std::to_string(static_cast<int>(r)) + ").";
            return out;
        }

        VkMemoryRequirements req{};
        api_.vkGetImageMemoryRequirements(device_, res.image, &req);
        uint32_t mem_idx = 0;
        if (!find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, mem_idx)
            && !find_memory_type(req.memoryTypeBits, 0, mem_idx)) {
            out.error = "Failed finding Vulkan memory type for offscreen export image.";
            return out;
        }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_idx;
        if (api_.vkAllocateMemory(device_, &mai, nullptr, &res.image_mem) != VK_SUCCESS
            || api_.vkBindImageMemory(device_, res.image, res.image_mem, 0) != VK_SUCCESS) {
            out.error = "Failed allocating Vulkan memory for offscreen export image.";
            return out;
        }

        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = res.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = render_pass_format_;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.layerCount = 1;
        if (api_.vkCreateImageView(device_, &ivci, nullptr, &res.image_view) != VK_SUCCESS) {
            out.error = "vkCreateImageView(offscreen) failed.";
            return out;
        }

        VkFramebufferCreateInfo fbci{};
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = res.render_pass;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &res.image_view;
        fbci.width = max_tile_w;
        fbci.height = max_tile_h;
        fbci.layers = 1;
        if (api_.vkCreateFramebuffer(device_, &fbci, nullptr, &res.framebuffer) != VK_SUCCESS) {
            out.error = "vkCreateFramebuffer(offscreen) failed.";
            return out;
        }
    }

    // All graphics slots are idle. Each tile uses frame 0 for glyph staging and vertex upload.
    FrameSync& capture_frame = frames_[0];
    const VkDeviceSize readback_bytes =
        static_cast<VkDeviceSize>(max_tile_w) * static_cast<VkDeviceSize>(max_tile_h) * readback_pixel_bytes;
    std::string cached_err;
    if (!create_buffer(
            readback_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            res.readback_buf,
            res.readback_mem,
            cached_err)) {
        if (!create_buffer(
                readback_bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                res.readback_buf,
                res.readback_mem,
                out.error)) {
            return out;
        }
    }
    if (api_.vkMapMemory(device_, res.readback_mem, 0, readback_bytes, 0, &res.readback_mapped) != VK_SUCCESS) {
        out.error = "vkMapMemory(offscreen readback) failed.";
        return out;
    }

    // 4. Dedicated command buffer and fence.
    {
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = command_pool_;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (api_.vkAllocateCommandBuffers(device_, &cbai, &res.cmd) != VK_SUCCESS) {
            out.error = "vkAllocateCommandBuffers(offscreen) failed.";
            return out;
        }
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (api_.vkCreateFence(device_, &fci, nullptr, &res.fence) != VK_SUCCESS) {
            out.error = "vkCreateFence(offscreen) failed.";
            return out;
        }
    }

    std::vector<uint8_t> full_bgra(static_cast<size_t>(total_bytes));

    for (const OffscreenCaptureTile& tile : tiles) {
        if (is_stop_requested()) {
            out.cancelled = true;
            return out;
        }

        const FrameScene& scene = tile.scene;
        TextShaper::SubpixelParams grayscale{};
        if (!prepare_shaped_text_for_frame(scene, 0u, out.error, grayscale)) return out;
        const auto offsets = scene_buffer_offsets(scene);
        if (!ensure_upload_capacity(capture_frame, offsets.end, out.error)) return out;
        write_scene_vertices(scene, offsets, capture_frame.upload_mapped);

        if (api_.vkResetCommandBuffer(res.cmd, 0) != VK_SUCCESS) {
            out.error = "vkResetCommandBuffer(offscreen) failed.";
            return out;
        }

        VkCommandBufferBeginInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (api_.vkBeginCommandBuffer(res.cmd, &cbi) != VK_SUCCESS) {
            out.error = "vkBeginCommandBuffer(offscreen) failed.";
            return out;
        }

        if (!record_scene_uploads(res.cmd, 0u, out.error)) return out;
        const bool had_text_copies = record_shaped_text_uploads(res.cmd, capture_frame);

        VkClearValue clear{};
        std::copy_n(scene.draw_canvas_grid ? scene.grid_pc.bg_rgba : scene.window_bg_rgba, 3, clear.color.float32);
        clear.color.float32[3] = 1.0f;

        VkRenderPassBeginInfo rpbi{};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = res.render_pass;
        rpbi.framebuffer = res.framebuffer;
        rpbi.renderArea.offset = {0, 0};
        rpbi.renderArea.extent = {tile.width, tile.height};
        rpbi.clearValueCount = 1;
        rpbi.pClearValues = &clear;
        api_.vkCmdBeginRenderPass(res.cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        if (!record_scene(res.cmd, 0u, capture_frame.upload_buffer, rpbi.renderArea.extent, scene, offsets, nullptr, out.error)) {
            return out;
        }
        api_.vkCmdEndRenderPass(res.cmd);

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = tile.width;
        region.bufferImageHeight = tile.height;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {tile.width, tile.height, 1u};
        api_.vkCmdCopyImageToBuffer(
            res.cmd,
            res.image,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            res.readback_buf,
            1,
            &region
        );

        VkBufferMemoryBarrier host_barrier{};
        host_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        host_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        host_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        host_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        host_barrier.buffer = res.readback_buf;
        host_barrier.offset = 0;
        host_barrier.size = static_cast<VkDeviceSize>(tile.width) * static_cast<VkDeviceSize>(tile.height) * readback_pixel_bytes;
        api_.vkCmdPipelineBarrier(
            res.cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_HOST_BIT,
            0,
            0, nullptr,
            1, &host_barrier,
            0, nullptr
        );

        if (api_.vkEndCommandBuffer(res.cmd) != VK_SUCCESS) {
            out.error = "vkEndCommandBuffer(offscreen) failed.";
            return out;
        }
        if (api_.vkResetFences(device_, 1, &res.fence) != VK_SUCCESS) {
            out.error = "vkResetFences(offscreen) failed.";
            return out;
        }

        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &res.cmd;
        const VkResult sub_res = api_.vkQueueSubmit(graphics_queue_, 1, &submit, res.fence);
        if (sub_res != VK_SUCCESS) {
            if (sub_res == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
            }
            out.error = "vkQueueSubmit(offscreen) failed (VkResult "
                + std::to_string(static_cast<int>(sub_res)) + ").";
            return out;
        }

        commit_shaped_text_frame(had_text_copies);
        if (preview_renderer_.is_initialized()) preview_renderer_.notify_frame_submitted(0u, res.fence);

        // Wait until this tile's GPU submission completes before reading back or destroying resources.
        for (;;) {
            const VkResult wr = api_.vkWaitForFences(
                device_, 1, &res.fence, VK_TRUE, kDefaultFenceWaitTimeoutNs
            );
            if (wr == VK_SUCCESS) {
                break;
            }
            if (wr == VK_TIMEOUT) {
                continue;
            }
            if (wr == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
                fatal_error_ = true;
            }
            out.error = "vkWaitForFences(offscreen) failed (VkResult "
                + std::to_string(static_cast<int>(wr)) + ").";
            return out;
        }

        commit_scene_uploads();
        if (preview_renderer_.is_initialized()) {
            // Fence has signaled; immediately release slot 0's in-flight tracking on preview_renderer_.
            preview_renderer_.begin_frame(0u);
        }

        const auto* src_pixels = reinterpret_cast<const uint8_t*>(res.readback_mapped);
        const size_t src_row_bytes = static_cast<size_t>(tile.width) * readback_pixel_bytes;
        const size_t dst_stride = static_cast<size_t>(total_width) * 4u;
        for (uint32_t y = 0u; y < tile.height; ++y) {
            const uint8_t* src_row = src_pixels + static_cast<size_t>(y) * src_row_bytes;
            uint8_t* dst_row = full_bgra.data()
                + static_cast<size_t>(tile.dst_y + y) * dst_stride
                + static_cast<size_t>(tile.dst_x) * 4u;
            if (is_scrgb) {
                const auto* half = reinterpret_cast<const uint16_t*>(src_row);
                const float white = std::max(1.0f, hdr_sdr_white_);
                for (size_t x = 0; x < tile.width; ++x) {
                    for (unsigned c = 0; c < 3; ++c) {
                        const float linear = DirectX::PackedVector::XMConvertHalfToFloat(half[4*x + 2-c]);
                        dst_row[4*x + c] = uint8_t(std::lround(255 * preview::hdr::linear_to_srgb(linear / white)));
                    }
                    dst_row[4*x + 3] = 255;
                }
            } else if (is_bgra) {
                for (uint32_t x = 0u; x < tile.width; ++x) {
                    const size_t off = static_cast<size_t>(x) * 4u;
                    dst_row[off + 0u] = src_row[off + 0u];
                    dst_row[off + 1u] = src_row[off + 1u];
                    dst_row[off + 2u] = src_row[off + 2u];
                    dst_row[off + 3u] = 255u;
                }
            } else {
                for (uint32_t x = 0u; x < tile.width; ++x) {
                    const size_t off = static_cast<size_t>(x) * 4u;
                    dst_row[off + 0u] = src_row[off + 2u];
                    dst_row[off + 1u] = src_row[off + 1u];
                    dst_row[off + 2u] = src_row[off + 0u];
                    dst_row[off + 3u] = 255u;
                }
            }
        }
    }

    out.ok = true;
    out.width = total_width;
    out.height = total_height;
    out.bgra_pixels = std::move(full_bgra);
    return out;
}

void VulkanRenderer::shutdown() {
    stop_requested_.store(true, std::memory_order_release);
    preview_uploads_ = {};

    if (device_ != VK_NULL_HANDLE) {
        if (!device_lost_) {
            // 1. Wait on any pending vkAcquireNextImageKHR fences (including acquire-without-submit
            //    failure paths) AND, with VK_KHR/EXT_swapchain_maintenance1, wait on ALL past
            //    enqueued present fences across active and retired swapchains BEFORE destroying
            //    any acquire/present semaphore or swapchain. Per Khronos spec, vkDeviceWaitIdle
            //    does NOT formally guarantee pending WSI acquire or present release.
            std::vector<VkFence> wsi_fences;
            for (const FrameSync& f : frames_) {
                if (f.acquire_state == AcquireFenceState::Pending && f.acquire_fence != VK_NULL_HANDLE) {
                    wsi_fences.push_back(f.acquire_fence);
                }
            }
            if (swapchain_maint_mode_ != SwapchainMaintMode::None) {
                auto collect_present_fences = [&](const SwapchainGeneration& gen) {
                    for (const PendingPresent& pp : gen.pending_presents) {
                        if (pp.fence != VK_NULL_HANDLE) {
                            wsi_fences.push_back(pp.fence);
                        }
                    }
                };
                if (active_swapchain_.has_value()) {
                    collect_present_fences(*active_swapchain_);
                }
                for (const auto& gen : retired_swapchains_) {
                    collect_present_fences(gen);
                }
            }

            if (!wsi_fences.empty()) {
                // Wait until every proven-enqueued WSI acquire fence and maintenance1 present fence
                // signals (or device loss/error) before destroying swapchains or WSI semaphores.
                // Terminal uncertain present fences are stored separately in uncertain_presents and
                // are NEVER waited on here. Note: a wedged GPU driver can still block inside Vulkan
                // wait/destroy calls; no hard wall-clock timeout against driver hangs is implied.
                const VkResult wr = api_.vkWaitForFences(
                    device_,
                    static_cast<uint32_t>(wsi_fences.size()),
                    wsi_fences.data(),
                    VK_TRUE,
                    UINT64_MAX
                );
                if (wr == VK_ERROR_DEVICE_LOST) {
                    device_lost_ = true;
                } else if (wr != VK_SUCCESS) {
                    fatal_error_ = true;
                }
            }
        }

        // 2. Drain graphics/compute command buffers and preview resources without issuing a
        //    redundant vkDeviceWaitIdle when preview_renderer_.shutdown() already performs one.
        //    This also acts as the safe conventional teardown fallback before destroying any
        //    terminal-uncertain present resources (uncertain_presents) or, on unextended
        //    Vulkan 1.1 (swapchain_maint_mode_ == None), traditional driver-idle teardown
        //    (explicitly NOT a formal Vulkan spec proof of present-semaphore release).
        if (preview_renderer_.is_initialized()) {
            preview_renderer_.shutdown();
        } else if (!device_lost_ && api_.vkDeviceWaitIdle) {
            const VkResult idle_res = api_.vkDeviceWaitIdle(device_);
            if (idle_res == VK_ERROR_DEVICE_LOST) {
                device_lost_ = true;
            } else if (idle_res != VK_SUCCESS) {
                fatal_error_ = true;
            }
        }

        if (active_swapchain_.has_value()) {
            destroy_swapchain_generation(*active_swapchain_, false);
            active_swapchain_.reset();
        }
        for (auto& gen : retired_swapchains_) {
            destroy_swapchain_generation(gen, false);
        }
        retired_swapchains_.clear();

        for (VkFence f : free_present_fences_) {
            if (f != VK_NULL_HANDLE) {
                api_.vkDestroyFence(device_, f, nullptr);
            }
        }
        free_present_fences_.clear();
        for (VkSemaphore s : free_present_semaphores_) {
            if (s != VK_NULL_HANDLE) {
                api_.vkDestroySemaphore(device_, s, nullptr);
            }
        }
        free_present_semaphores_.clear();

        for (auto& f : frames_) {
            destroy_viewer_frame(f.viewer);
            if (f.upload_mapped) {
                api_.vkUnmapMemory(device_, f.upload_memory);
                f.upload_mapped = nullptr;
            }
            if (f.upload_buffer != VK_NULL_HANDLE) api_.vkDestroyBuffer(device_, f.upload_buffer, nullptr);
            if (f.upload_memory != VK_NULL_HANDLE) api_.vkFreeMemory(device_, f.upload_memory, nullptr);
            if (f.text_staging_mapped) {
                api_.vkUnmapMemory(device_, f.text_staging_memory);
                f.text_staging_mapped = nullptr;
            }
            if (f.text_staging_buffer != VK_NULL_HANDLE) api_.vkDestroyBuffer(device_, f.text_staging_buffer, nullptr);
            if (f.text_staging_memory != VK_NULL_HANDLE) api_.vkFreeMemory(device_, f.text_staging_memory, nullptr);
            if (f.image_available != VK_NULL_HANDLE) api_.vkDestroySemaphore(device_, f.image_available, nullptr);
            if (f.acquire_fence != VK_NULL_HANDLE) api_.vkDestroyFence(device_, f.acquire_fence, nullptr);
            if (f.in_flight != VK_NULL_HANDLE) api_.vkDestroyFence(device_, f.in_flight, nullptr);
            f = FrameSync{};
        }
        if (viewer_pass_) api_.vkDestroyRenderPass(device_, viewer_pass_, nullptr);
        viewer_pass_ = VK_NULL_HANDLE;
        viewer_frames_retiring_ = false;

        destroy_main_pipelines();

        if (desc_pool_ != VK_NULL_HANDLE) { api_.vkDestroyDescriptorPool(device_, desc_pool_, nullptr); desc_pool_ = VK_NULL_HANDLE; }
        text_desc_set_ = VK_NULL_HANDLE;
        shaped_text_desc_set_ = VK_NULL_HANDLE;
        if (text_desc_layout_ != VK_NULL_HANDLE) { api_.vkDestroyDescriptorSetLayout(device_, text_desc_layout_, nullptr); text_desc_layout_ = VK_NULL_HANDLE; }
        if (font_sampler_ != VK_NULL_HANDLE) { api_.vkDestroySampler(device_, font_sampler_, nullptr); font_sampler_ = VK_NULL_HANDLE; }
        if (shaped_font_view_ != VK_NULL_HANDLE) { api_.vkDestroyImageView(device_, shaped_font_view_, nullptr); shaped_font_view_ = VK_NULL_HANDLE; }
        if (shaped_font_image_ != VK_NULL_HANDLE) { api_.vkDestroyImage(device_, shaped_font_image_, nullptr); shaped_font_image_ = VK_NULL_HANDLE; }
        if (shaped_font_memory_ != VK_NULL_HANDLE) { api_.vkFreeMemory(device_, shaped_font_memory_, nullptr); shaped_font_memory_ = VK_NULL_HANDLE; }
        if (font_view_ != VK_NULL_HANDLE) { api_.vkDestroyImageView(device_, font_view_, nullptr); font_view_ = VK_NULL_HANDLE; }
        if (font_image_ != VK_NULL_HANDLE) { api_.vkDestroyImage(device_, font_image_, nullptr); font_image_ = VK_NULL_HANDLE; }
        if (font_memory_ != VK_NULL_HANDLE) { api_.vkFreeMemory(device_, font_memory_, nullptr); font_memory_ = VK_NULL_HANDLE; }

        if (command_pool_ != VK_NULL_HANDLE) { api_.vkDestroyCommandPool(device_, command_pool_, nullptr); command_pool_ = VK_NULL_HANDLE; }
        if (render_pass_ != VK_NULL_HANDLE) { api_.vkDestroyRenderPass(device_, render_pass_, nullptr); render_pass_ = VK_NULL_HANDLE; }

        if (api_.vkDestroyDevice) api_.vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }

    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        api_.vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        if (api_.vkDestroyInstance) api_.vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
    api_.unload();

    hwnd_ = nullptr;
    invalidate_text_display_settings();
    physical_device_ = VK_NULL_HANDLE;
    graphics_queue_ = VK_NULL_HANDLE;
    present_queue_ = VK_NULL_HANDLE;
    has_surface_maint1_khr_ = false;
    has_surface_maint1_ext_ = false;
    swapchain_maint_mode_ = SwapchainMaintMode::None;
    render_pass_format_ = VK_FORMAT_UNDEFINED;
    swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    swapchain_extent_ = {};
    next_swapchain_gen_id_ = 0;
    fallback_proven_generation_id_ = 0;
    storm_extent_tracking_ = false;
    storm_last_extent_ = {};
    current_frame_ = 0;
    max_image_dimension_2d_ = 4096u;
    fatal_error_ = false;
    device_lost_ = false;
    framebuffer_resized_.store(false, std::memory_order_release);

    shaped_font_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    shaped_atlas_w_ = 0;
    shaped_atlas_h_ = 0;
    shelf_x_ = 0;
    shelf_y_ = 0;
    shelf_row_h_ = 0;
    text_shaper_.shutdown();
    text_shaper_failed_ = false;
    shaped_atlas_failed_ = false;
    warned_nonfatal_text_ = false;
    pending_nonfatal_warning_.clear();
    fallback_ascii_metrics_ = FontAtlas{};
    shaped_cache_.clear();
    uncommitted_evicted_shaped_cache_.reset();
    last_lcd_capacity_failure_.reset();
    has_uncommitted_shaped_ = false;
    uncommitted_saved_shelf_x_ = 0;
    uncommitted_saved_shelf_y_ = 0;
    uncommitted_saved_shelf_h_ = 0;
    uncommitted_keys_.clear();
    text_staging_cpu_.clear();
    text_staging_cpu_.shrink_to_fit();
    pending_text_copies_.clear();
    prepared_shaped_canvas_glyphs_.clear();
    prepared_shaped_chrome_glyphs_.clear();
    prepared_fallback_canvas_glyphs_.clear();
    prepared_fallback_chrome_glyphs_.clear();
    prepared_canvas_shaped_offsets_.clear();
    prepared_canvas_fallback_offsets_.clear();
    prepared_chrome_shaped_offsets_.clear();
    prepared_chrome_fallback_offsets_.clear();
}

} // namespace cn::app
