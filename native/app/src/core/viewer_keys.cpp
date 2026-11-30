#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/viewer_keys.hpp"

namespace cn::app {

bool is_app_shortcut_over_viewer(unsigned vk, bool ctrl, bool shift, bool alt) noexcept {
    if (alt) return false;
    if (!ctrl) return !shift && (vk == VK_F5 || vk == VK_F6 || vk == VK_F7);
    if (vk == VK_OEM_PLUS || vk == VK_ADD) return true;
    if (shift) return vk == 'S' || vk == 'E' || vk == 'R';
    return vk == 'N' || vk == 'O' || vk == 'S' || vk == 'R' || (vk >= '0' && vk <= '9') || vk == VK_NUMPAD0
        || vk == VK_OEM_MINUS || vk == VK_SUBTRACT;
}

} // namespace cn::app
