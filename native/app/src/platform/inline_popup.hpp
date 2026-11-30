#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "preview/preview_viewport.hpp"

#include <cmath>
#include <functional>
#include <optional>

namespace cn::app {

struct InlinePopupPlacement {
    preview::PaneRect field;
    float scale;
};

using QueryInlinePopupPlacement = std::function<InlinePopupPlacement(UINT zoom_command)>;

inline RECT inline_popup_screen_rect(HWND owner, const preview::PaneRect& field) {
    RECT rect{std::lround(field.x0), std::lround(field.y0), std::lround(field.x1), std::lround(field.y1)};
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<POINT*>(&rect), 2);
    return rect;
}

inline std::optional<RECT> inline_popup_work_area(HWND owner, const RECT& screen_field) {
    RECT client{}, area{};
    if (!::GetClientRect(owner, &client)) return std::nullopt;
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<POINT*>(&client), 2);
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    const auto fits = [&](HMONITOR handle) {
        return ::GetMonitorInfoW(handle, &monitor) && ::IntersectRect(&area, &client, &monitor.rcWork);
    };
    if (fits(::MonitorFromRect(&screen_field, MONITOR_DEFAULTTONEAREST))
        || fits(::MonitorFromWindow(owner, MONITOR_DEFAULTTONEAREST))) return area;
    return std::nullopt;
}

inline void dispatch_popup_message(const MSG& message) {
    ::TranslateMessage(&message);
    ::DispatchMessageW(&message);
}

// Keep the owner responsive to its normal worker messages while an owned popover has
// keyboard focus. A pointer press dismisses the popover before reaching the next control.
template<class Dispatch>
std::optional<MSG> pump_inline_popup(HWND& popup, const RECT& trigger, Dispatch dispatch) {
    MSG message{};
    while (popup) {
        const BOOL queued = ::GetMessageW(&message, nullptr, 0, 0);
        if (queued <= 0) {
            if (queued == 0) ::PostQuitMessage(static_cast<int>(message.wParam));
            break;
        }
        const bool inside = popup && (message.hwnd == popup || ::IsChild(popup, message.hwnd));
        const bool pointer = message.message == WM_LBUTTONDOWN || message.message == WM_RBUTTONDOWN
            || message.message == WM_MBUTTONDOWN || message.message == WM_NCLBUTTONDOWN;
        if (!inside && (pointer || message.message == WM_CLOSE || message.message == WM_SYSCOMMAND)) {
            if (popup) ::SendMessageW(popup, WM_CLOSE, 0, 0);
            return !pointer || !::PtInRect(&trigger, message.pt) ? std::optional<MSG>{message} : std::nullopt;
        }
        if (inside) dispatch(message);
        else dispatch_popup_message(message);
    }
    if (popup) ::DestroyWindow(popup);
    return std::nullopt;
}

} // namespace cn::app
