#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <vulkan/vulkan.h>

#include <filesystem>
#include <optional>
#include <string>

namespace cn::app {

// The render worker owns the module and dispatch for the lifetime of its Vulkan handles.
// A supplied manifest names the private bundled software driver. Otherwise use the system loader.
class VulkanDispatch {
public:
    VulkanDispatch() = default;
    ~VulkanDispatch();
    VulkanDispatch(const VulkanDispatch&) = delete;
    VulkanDispatch& operator=(const VulkanDispatch&) = delete;

    bool load(const std::optional<std::filesystem::path>& software_icd_manifest, std::string& out_error);
    bool bind_instance(VkInstance instance, std::string& out_error);
    bool bind_device(VkDevice device, std::string& out_error);
    void unload() noexcept;

#define CN_VK_GLOBAL(name) PFN_##name name = nullptr;
#define CN_VK_INSTANCE(name) PFN_##name name = nullptr;
#define CN_VK_DEVICE(name) PFN_##name name = nullptr;
#include "render/vulkan_commands.inc"
#undef CN_VK_DEVICE
#undef CN_VK_INSTANCE
#undef CN_VK_GLOBAL

private:
    HMODULE module_ = nullptr;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr_ = nullptr;
};

} // namespace cn::app
