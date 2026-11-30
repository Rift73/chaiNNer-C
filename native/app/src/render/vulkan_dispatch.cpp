#include "render/vulkan_dispatch.hpp"

#include "core/json.hpp"

#include <array>
#include <cstdint>
#include <fstream>
#include <string_view>

namespace cn::app {
namespace {

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

std::filesystem::path software_library_path(
    const std::filesystem::path& manifest,
    std::string& out_error
) {
    auto invalid_manifest = [&]() -> std::filesystem::path {
        out_error = "Could not read a bundled Vulkan DLL from '" + path_to_utf8(manifest) + "'.";
        return {};
    };
    if (!manifest.is_absolute()) return invalid_manifest();

    std::ifstream file(manifest, std::ios::binary);
    if (!file) return invalid_manifest();
    std::array<char, 4096> contents;
    file.read(contents.data(), static_cast<std::streamsize>(contents.size()));
    if (!file.eof() || file.bad()) return invalid_manifest();

    const auto json = parse_json(std::string_view(contents.data(), static_cast<size_t>(file.gcount())));
    const auto* icd = json.ok ? json.value.find("ICD") : nullptr;
    const auto* library = icd ? icd->find("library_path") : nullptr;
    if (!library || !library->is_string()) return invalid_manifest();
    const auto& name = library->as_string();
    if (name.empty() || name.find('\0') != std::string::npos) return invalid_manifest();

    std::wstring wide_name(name.size(), L'\0');
    const int count = ::MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, name.data(), static_cast<int>(name.size()),
        wide_name.data(), static_cast<int>(wide_name.size())
    );
    if (count <= 0) return invalid_manifest();
    wide_name.resize(static_cast<size_t>(count));

    // The packaged manifest and DLL are siblings. Allow a leading dot-directory prefix.
    const auto relative = std::filesystem::path(wide_name).lexically_normal();
    if (relative.has_root_path() || relative.has_parent_path() || relative.extension() != L".dll") {
        return invalid_manifest();
    }
    return manifest.parent_path() / relative;
}

template<class Function>
bool bind_command(Function& destination, PFN_vkVoidFunction address, const char* name, std::string& out_error) {
    destination = reinterpret_cast<Function>(address);
    if (destination) return true;
    out_error = std::string("Vulkan implementation does not provide ") + name + ".";
    return false;
}

} // namespace

VulkanDispatch::~VulkanDispatch() {
    unload();
}

bool VulkanDispatch::load(
    const std::optional<std::filesystem::path>& software_icd_manifest,
    std::string& out_error
) {
    unload();

    // Private mode calls SwiftShader's public entry point directly. Loading vulkan-1.dll here
    // would let the system loader discover drivers and layers before it can select a CPU device.
    std::filesystem::path library = L"vulkan-1.dll";
    DWORD flags = LOAD_LIBRARY_SEARCH_SYSTEM32;
    if (software_icd_manifest) {
        library = software_library_path(*software_icd_manifest, out_error);
        if (library.empty()) return false;
        flags |= LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR;
    }

    module_ = ::LoadLibraryExW(library.c_str(), nullptr, flags);
    if (!module_) {
        const DWORD error = ::GetLastError();
        out_error = "Could not load '" + path_to_utf8(library) + "' (Windows error "
            + std::to_string(error) + ").";
        return false;
    }

    get_instance_proc_addr_ = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        reinterpret_cast<std::uintptr_t>(::GetProcAddress(module_, "vkGetInstanceProcAddr"))
    );
    if (!get_instance_proc_addr_) {
        out_error = "'" + path_to_utf8(library) + "' does not export vkGetInstanceProcAddr.";
        return false;
    }

#define CN_VK_GLOBAL(name) \
    if (!bind_command(name, get_instance_proc_addr_(VK_NULL_HANDLE, #name), #name, out_error)) return false;
#define CN_VK_INSTANCE(name)
#define CN_VK_DEVICE(name)
#include "render/vulkan_commands.inc"
#undef CN_VK_DEVICE
#undef CN_VK_INSTANCE
#undef CN_VK_GLOBAL
    return true;
}

bool VulkanDispatch::bind_instance(VkInstance instance, std::string& out_error) {
#define CN_VK_GLOBAL(name)
#define CN_VK_INSTANCE(name) \
    if (!bind_command(name, get_instance_proc_addr_(instance, #name), #name, out_error)) return false;
#define CN_VK_DEVICE(name)
#include "render/vulkan_commands.inc"
#undef CN_VK_DEVICE
#undef CN_VK_INSTANCE
#undef CN_VK_GLOBAL
    return true;
}

bool VulkanDispatch::bind_device(VkDevice device, std::string& out_error) {
#define CN_VK_GLOBAL(name)
#define CN_VK_INSTANCE(name)
#define CN_VK_DEVICE(name) \
    if (!bind_command(name, vkGetDeviceProcAddr(device, #name), #name, out_error)) return false;
#include "render/vulkan_commands.inc"
#undef CN_VK_DEVICE
#undef CN_VK_INSTANCE
#undef CN_VK_GLOBAL
    return true;
}

void VulkanDispatch::unload() noexcept {
    if (!module_) return;
    ::FreeLibrary(module_);
    module_ = nullptr;
    get_instance_proc_addr_ = nullptr;
#define CN_VK_GLOBAL(name) name = nullptr;
#define CN_VK_INSTANCE(name) name = nullptr;
#define CN_VK_DEVICE(name) name = nullptr;
#include "render/vulkan_commands.inc"
#undef CN_VK_DEVICE
#undef CN_VK_INSTANCE
#undef CN_VK_GLOBAL
}

} // namespace cn::app
