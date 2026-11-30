#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <windowsx.h>

#include "platform/editor_menu_bar.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

namespace cn::app {

inline std::optional<RECT> editor_renderer_screen_rect(HWND owner) noexcept {
    if (!owner || !::IsWindow(owner) || ::IsIconic(owner) || !::IsWindowVisible(owner)) {
        return std::nullopt;
    }
    RECT area = editor_content_client_rect(owner);
    if (::IsRectEmpty(&area)) return std::nullopt;
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<POINT*>(&area), 2);
    return area;
}

// A renderer modal may reflow as the page zoom changes. Keep its window
// inside the part of the owner's client area visible on the current monitor.
inline RECT centered_editor_modal_bounds(HWND owner, unsigned css_dpi, int height, int vertical_inset) noexcept {
    const auto px = [css_dpi](int dip) { return ::MulDiv(dip, static_cast<int>(css_dpi), 96); };
    RECT area = editor_content_client_rect(owner);
    if (::IsRectEmpty(&area)) {
        area = {0, 0, px(1600), px(1000)};
    }
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<POINT*>(&area), 2);
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    RECT visible{};
    if (::GetMonitorInfoW(::MonitorFromWindow(owner, MONITOR_DEFAULTTONEAREST), &monitor)
        && ::IntersectRect(&visible, &area, &monitor.rcWork)) {
        area = visible;
    }
    const auto width = static_cast<int>(area.right - area.left);
    const auto available_h = static_cast<int>(area.bottom - area.top);
    const int modal_w = std::max(1, std::min({std::max(px(480), width - px(32)), px(750), width}));
    const int modal_h = std::max(1, std::min({std::max(px(360), available_h - px(vertical_inset)),
        px(height), available_h}));
    const LONG left = area.left + (width - modal_w) / 2;
    const LONG top = area.top + (available_h - modal_h) / 2;
    return {left, top, left + modal_w, top + modal_h};
}

// Settings keeps the stock height and grows horizontally for its installed package tabs.
inline std::optional<RECT> settings_modal_bounds(HWND owner, unsigned css_dpi, int preferred_width = 0) noexcept {
    const auto area = editor_renderer_screen_rect(owner);
    if (!area) return std::nullopt;
    RECT client = *area;
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    if (::GetMonitorInfoW(::MonitorFromWindow(owner, MONITOR_DEFAULTTONEAREST), &monitor)
        && !::IntersectRect(&client, &*area, &monitor.rcWork)) return std::nullopt;
    const int effective_dpi = static_cast<int>(css_dpi ? css_dpi : 96u);
    const auto px = [effective_dpi](int dip) noexcept {
        return ::MulDiv(dip, effective_dpi, 96);
    };
    const int client_w = static_cast<int>(client.right - client.left);
    const int client_h = static_cast<int>(client.bottom - client.top);
    const int modal_w = std::max(1, std::min(std::max(px(750), preferred_width), client_w));
    const int modal_h = std::max(1, std::min({client_h - px(120), px(600), client_h}));
    const LONG left = client.left + (client_w - modal_w + 1) / 2;
    const LONG top = client.top + (client_h - modal_h + 1) / 2;
    return RECT{left, top, left + modal_w, top + modal_h};
}

inline void round_editor_modal_window(HWND window, unsigned css_dpi) noexcept {
    RECT bounds{};
    if (!::GetWindowRect(window, &bounds) || ::IsRectEmpty(&bounds)) return;
    const int width = bounds.right - bounds.left;
    const int height = bounds.bottom - bounds.top;
    // Chakra Modal's md radius is 6 CSS pixels.
    const int diameter = std::min({width, height, ::MulDiv(12, static_cast<int>(css_dpi), 96)});
    // CreateRoundRectRgn leaves out the right column and bottom row, so the bounds are one pixel larger.
    const HRGN corners = ::CreateRoundRectRgn(0, 0, width + 1, height + 1, diameter, diameter);
    if (corners && !::SetWindowRgn(window, corners, ::IsWindowVisible(window))) ::DeleteObject(corners);
}

// The Chakra Modal's box shadow: shadows.lg on a light theme and shadows.dark-lg on a dark one,
// in CSS pixels of the dialog's scale.
struct ModalShadow {
    bool light = false;
    unsigned css_dpi = 96;
    bool operator==(const ModalShadow&) const = default;
};

// Dim and intercept only the renderer client. The owner can still show its
// native menu during WSI updates and while a renderer modal has focus.
// The dim and the dialog's shadow are one per-pixel-alpha surface, painted when the
// geometry or the shadow changes; a fade step changes only the window's constant alpha.
class EditorModalBackdrop {
public:
    static constexpr BYTE kRestingOpacity = 122;

    EditorModalBackdrop() = default;
    ~EditorModalBackdrop() { close(); }
    EditorModalBackdrop(const EditorModalBackdrop&) = delete;
    EditorModalBackdrop& operator=(const EditorModalBackdrop&) = delete;

    bool open(HWND owner, HWND modal, HINSTANCE instance, ModalShadow shadow, BYTE opacity = kRestingOpacity) {
        WNDCLASSW win_class{};
        win_class.lpszClassName = L"ChaiNNerCEditorModalBackdrop";
        win_class.hInstance = instance;
        win_class.lpfnWndProc = wnd_proc;
        win_class.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        if (!::RegisterClassW(&win_class) && ::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return false;
        window_ = ::CreateWindowExW(WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
            win_class.lpszClassName, L"", WS_POPUP, 0, 0, 0, 0, owner, nullptr, instance, modal);
        if (!window_) return false;
        shadow_ = shadow;
        opacity_ = opacity;
        if (!sync_bounds(owner, modal)) {
            close();
            return false;
        }
        return true;
    }

    // Repaints the surface only when the owner's client size or the dialog's place in it changed.
    // Returns false when the surface could not be painted or shown.
    bool sync_bounds(HWND owner, HWND modal) {
        if (!window_ || !::IsWindow(window_)) return false;
        const auto client = editor_renderer_screen_rect(owner);
        RECT dialog{};
        if (!client || !::GetWindowRect(modal, &dialog)) {
            ::ShowWindow(window_, SW_HIDE);
            return true;
        }
        const SIZE size{client->right - client->left, client->bottom - client->top};
        RECT relative = dialog;
        ::OffsetRect(&relative, -client->left, -client->top);
        if (!pixels_ || size.cx != size_.cx || size.cy != size_.cy || !::EqualRect(&relative, &dialog_)) {
            size_ = size;
            dialog_ = relative;
            if (!paint_surface()) return false;
        }
        origin_ = {client->left, client->top};
        if (!present(true)) return false;
        return ::SetWindowPos(window_, modal, 0, 0, 0, 0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_SHOWWINDOW) != FALSE;
    }

    // A theme or scale change repaints the surface once.
    bool set_shadow(ModalShadow shadow) {
        if (shadow == shadow_) return true;
        shadow_ = shadow;
        return !window_ || !pixels_ || (paint_surface() && present(true));
    }

    void close() {
        if (window_ && ::IsWindow(window_)) ::DestroyWindow(window_);
        window_ = nullptr;
        release_surface();
    }

    // The opacity is the dim's alpha, from 0 to kRestingOpacity; the painted surface stays as it is.
    bool set_opacity(BYTE opacity) noexcept {
        if (!window_) return false;
        opacity_ = opacity;
        return !pixels_ || present(false);
    }

    bool owns_window(HWND window) const noexcept { return window && window == window_; }

private:
    struct ShadowLayer {
        float offset_y;
        float blur;
        float spread;
        float alpha;
    };

    struct RoundedBox {
        float left;
        float top;
        float right;
        float bottom;
        float radius;

        // Whether a pixel centre lies inside.
        bool contains(float x, float y) const noexcept {
            if (x < left || x >= right || y < top || y >= bottom) return false;
            const float cx = std::clamp(x, left + radius, right - radius);
            const float cy = std::clamp(y, top + radius, bottom - radius);
            return (x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius * radius;
        }
    };

    // Chakra's theme foundations: shadows.lg and shadows.dark-lg (all x offsets are 0).
    static constexpr ShadowLayer kLightLayers[] = {{10.0f, 15.0f, -3.0f, 0.10f}, {4.0f, 6.0f, -2.0f, 0.05f}};
    static constexpr ShadowLayer kDarkLayers[] = {
        {0.0f, 0.0f, 1.0f, 0.10f}, {5.0f, 10.0f, 0.0f, 0.20f}, {15.0f, 40.0f, 0.0f, 0.40f}};
    // Chakra Modal's md radius.
    static constexpr float kCornerRadiusCss = 6.0f;

    // The part of each pixel row or column inside [low, high], blurred by a Gaussian of the given deviation.
    static void interval_coverage(std::vector<float>& out, int count, float low, float high, float sigma) {
        out.resize(static_cast<size_t>(count));
        const float scale = 1.0f / (sigma * std::numbers::sqrt2_v<float>);
        for (int i = 0; i < count; ++i) {
            const float center = static_cast<float>(i) + 0.5f;
            out[static_cast<size_t>(i)] = 0.5f * (std::erf((high - center) * scale) - std::erf((low - center) * scale));
        }
    }

    bool paint_surface() {
        if (size_.cx <= 0 || size_.cy <= 0) return false;
        if (!pixels_ || surface_size_.cx != size_.cx || surface_size_.cy != size_.cy) {
            release_surface();
            dc_ = ::CreateCompatibleDC(nullptr);
            if (!dc_) return false;
            BITMAPINFO info{};
            info.bmiHeader.biSize = sizeof(info.bmiHeader);
            info.bmiHeader.biWidth = size_.cx;
            info.bmiHeader.biHeight = -size_.cy;
            info.bmiHeader.biPlanes = 1;
            info.bmiHeader.biBitCount = 32;
            info.bmiHeader.biCompression = BI_RGB;
            void* bits = nullptr;
            bitmap_ = ::CreateDIBSection(dc_, &info, DIB_RGB_COLORS, &bits, nullptr, 0);
            if (!bitmap_ || !bits) {
                release_surface();
                return false;
            }
            previous_ = ::SelectObject(dc_, bitmap_);
            pixels_ = static_cast<uint32_t*>(bits);
            surface_size_ = size_;
        }

        const float px = static_cast<float>(shadow_.css_dpi ? shadow_.css_dpi : 96u) / 96.0f;
        const float radius = kCornerRadiusCss * px;
        const float dim = static_cast<float>(kRestingOpacity) / 255.0f;
        const auto layers = shadow_.light ? std::span<const ShadowLayer>(kLightLayers)
                                          : std::span<const ShadowLayer>(kDarkLayers);
        const RoundedBox dialog{static_cast<float>(dialog_.left), static_cast<float>(dialog_.top),
            static_cast<float>(dialog_.right), static_cast<float>(dialog_.bottom), radius};
        std::vector<std::vector<float>> columns(layers.size());
        std::vector<std::vector<float>> rows(layers.size());
        std::vector<RoundedBox> rings(layers.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            const auto& layer = layers[i];
            const float spread = layer.spread * px;
            // A CSS blur radius is twice the Gaussian's standard deviation.
            const float sigma = layer.blur * px * 0.5f;
            const float offset = layer.offset_y * px;
            rings[i] = {dialog.left - spread, dialog.top + offset - spread, dialog.right + spread,
                dialog.bottom + offset + spread, radius + spread};
            if (sigma <= 0.0f) continue;
            interval_coverage(columns[i], size_.cx, rings[i].left, rings[i].right, sigma);
            interval_coverage(rows[i], size_.cy, rings[i].top, rings[i].bottom, sigma);
        }
        for (int y = 0; y < size_.cy; ++y) {
            uint32_t* row = pixels_ + static_cast<size_t>(y) * static_cast<size_t>(size_.cx);
            const float cy = static_cast<float>(y) + 0.5f;
            for (int x = 0; x < size_.cx; ++x) {
                const float cx = static_cast<float>(x) + 0.5f;
                float clear = 1.0f - dim;
                // Like a CSS box shadow, nothing is drawn under the dialog itself.
                if (!dialog.contains(cx, cy)) {
                    for (size_t i = 0; i < layers.size(); ++i) {
                        // A sharp layer follows the dialog's rounded corners exactly; a blurred one is
                        // the product of its blurred row and column extents.
                        const float coverage = layers[i].blur <= 0.0f ? (rings[i].contains(cx, cy) ? 1.0f : 0.0f)
                            : columns[i][static_cast<size_t>(x)] * rows[i][static_cast<size_t>(y)];
                        clear *= 1.0f - layers[i].alpha * coverage;
                    }
                }
                // Premultiplied black: only the alpha byte is set, and it never falls below the dim.
                const auto alpha = static_cast<uint32_t>(std::lround((1.0f - clear) * 255.0f));
                row[x] = std::clamp<uint32_t>(alpha, kRestingOpacity, 255u) << 24;
            }
        }
        return true;
    }

    bool present(bool geometry) noexcept {
        // The constant alpha scales the whole surface and never falls to 0, so the backdrop stays hit-testable.
        const int constant = std::clamp(::MulDiv(opacity_, 255, kRestingOpacity), 1, 255);
        BLENDFUNCTION blend{AC_SRC_OVER, 0, static_cast<BYTE>(constant), AC_SRC_ALPHA};
        if (!geometry) {
            return ::UpdateLayeredWindow(window_, nullptr, nullptr, nullptr, nullptr, nullptr, 0, &blend, ULW_ALPHA)
                != FALSE;
        }
        POINT source{0, 0};
        return ::UpdateLayeredWindow(window_, nullptr, &origin_, &size_, dc_, &source, 0, &blend, ULW_ALPHA) != FALSE;
    }

    void release_surface() noexcept {
        if (dc_ && previous_) ::SelectObject(dc_, previous_);
        if (bitmap_) ::DeleteObject(bitmap_);
        if (dc_) ::DeleteDC(dc_);
        dc_ = nullptr;
        bitmap_ = nullptr;
        previous_ = nullptr;
        pixels_ = nullptr;
        surface_size_ = {};
    }

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* create = reinterpret_cast<const CREATESTRUCTW*>(lp);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(create->lpCreateParams));
        } else if (msg == WM_MOUSEACTIVATE) {
            return MA_NOACTIVATE;
        } else if (msg == WM_CANCELMODE) {
            if (::GetCapture() == hwnd) ::ReleaseCapture();
            return 0;
        } else if (msg == WM_DESTROY || ((msg == WM_ENABLE || msg == WM_SHOWWINDOW) && !wp)) {
            if (::GetCapture() == hwnd) ::ReleaseCapture();
        } else if (msg == WM_LBUTTONDOWN || msg == WM_LBUTTONDBLCLK || msg == WM_LBUTTONUP) {
            const bool release = msg == WM_LBUTTONUP;
            const HWND capture = ::GetCapture();
            if (release ? capture != hwnd : capture != nullptr) return 0;

            POINT point{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
            const bool has_screen_point = ::ClientToScreen(hwnd, &point) != FALSE;
            if (release) ::ReleaseCapture();
            const HWND modal = reinterpret_cast<HWND>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
            // Captured release can land anywhere. Resolve the window under the cursor, including rounded edges.
            if (!has_screen_point || !::IsWindowVisible(modal) || !::IsWindowEnabled(modal)
                || ::WindowFromPoint(point) != hwnd) return 0;
            if (release) {
                ::PostMessageW(modal, WM_CLOSE, 0, 0);
            } else {
                ::SetCapture(hwnd);
            }
            return 0;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    HWND window_ = nullptr;
    ModalShadow shadow_{};
    BYTE opacity_ = kRestingOpacity;
    POINT origin_{};
    SIZE size_{};
    RECT dialog_{};
    HDC dc_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ previous_ = nullptr;
    uint32_t* pixels_ = nullptr;
    SIZE surface_size_{};
};

} // namespace cn::app
