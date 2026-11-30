#pragma once

#include <windows.h>
#include <algorithm>
#include <cwchar>
#include <vector>

namespace cn::app {

struct WindowsDisplayColor {
    bool hdr = false;
    float sdr_white = 1.0f;  // Windows SDR white relative to 80 cd/m².
};

inline WindowsDisplayColor window_display_color(HWND window) {
    MONITORINFOEXW info{};
    info.cbSize = sizeof(info);
    if (!GetMonitorInfoW(MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST), &info)) return {};
    for (int attempt = 0; attempt != 2; ++attempt) {
        UINT32 np = 0, nm = 0;
        if (GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &np, &nm) != ERROR_SUCCESS) return {};
        std::vector<DISPLAYCONFIG_PATH_INFO> paths(np);
        std::vector<DISPLAYCONFIG_MODE_INFO> modes(nm);
        const auto status = QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &np, paths.data(), &nm, modes.data(), nullptr);
        if (status == ERROR_INSUFFICIENT_BUFFER) continue;
        if (status != ERROR_SUCCESS) return {};
        for (UINT32 i = 0; i < np; ++i) {
            const auto& path = paths[i];
            DISPLAYCONFIG_SOURCE_DEVICE_NAME name{};
            name.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, sizeof(name), path.sourceInfo.adapterId, path.sourceInfo.id};
            if (DisplayConfigGetDeviceInfo(&name.header) != ERROR_SUCCESS ||
                std::wcscmp(name.viewGdiDeviceName, info.szDevice) != 0) continue;
            WindowsDisplayColor result;
            const auto adapter = path.targetInfo.adapterId;
            const auto target = path.targetInfo.id;
#if defined(NTDDI_WIN11_GA) && NTDDI_VERSION >= NTDDI_WIN11_GA
            DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO_2 modern{};
            modern.header = {DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO_2, sizeof(modern), adapter, target};
            if (DisplayConfigGetDeviceInfo(&modern.header) == ERROR_SUCCESS) {
                result.hdr = modern.activeColorMode == DISPLAYCONFIG_ADVANCED_COLOR_MODE_HDR;
            } else
#endif
            {
                DISPLAYCONFIG_GET_ADVANCED_COLOR_INFO color{};
                color.header = {DISPLAYCONFIG_DEVICE_INFO_GET_ADVANCED_COLOR_INFO, sizeof(color), adapter, target};
                if (DisplayConfigGetDeviceInfo(&color.header) == ERROR_SUCCESS)
                    result.hdr = color.advancedColorEnabled && !color.wideColorEnforced;
            }
            if (result.hdr) {
                DISPLAYCONFIG_SDR_WHITE_LEVEL white{};
                white.header = {DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL, sizeof(white), adapter, target};
                if (DisplayConfigGetDeviceInfo(&white.header) == ERROR_SUCCESS && white.SDRWhiteLevel)
                    result.sdr_white = std::clamp(white.SDRWhiteLevel / 1000.0f, 1.0f, 125.0f);
            }
            return result;
        }
        break;
    }
    return {};
}
} // namespace cn::app
