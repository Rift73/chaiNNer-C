#pragma once

#include <vulkan/vulkan.h>
#include <span>

namespace cn::app {

inline VkSurfaceFormatKHR select_preview_surface(std::span<const VkSurfaceFormatKHR> formats,
        VkFormat previous, bool hdr_enabled) noexcept {
    if (hdr_enabled) {
        for (const auto& offered : formats)
            if (offered.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                offered.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT) return offered;
    }
    if (formats.size() == 1 && formats.front().format == VK_FORMAT_UNDEFINED &&
        formats.front().colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
        return {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
    for (const auto& offered : formats)
        if (previous != VK_FORMAT_UNDEFINED && previous != VK_FORMAT_R16G16B16A16_SFLOAT &&
            offered.format == previous && offered.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return offered;
    for (VkFormat choice : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                            VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB})
        for (const auto& offered : formats)
            if (offered.format == choice && offered.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return offered;
    for (const auto& offered : formats)
        if (offered.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) return offered;
    return {VK_FORMAT_UNDEFINED, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR};
}
} // namespace cn::app
