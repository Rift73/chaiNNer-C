#pragma once

#include "core/app_log.hpp"
#include "platform/editor_modal_layout.hpp"

#include <dwmapi.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <string>
#include <string_view>

namespace cn::app::editor_modal_motion {

using Clock = std::chrono::steady_clock;

struct Fade {
    Clock::time_point started;
    float initial_opacity;
    bool exiting;
};

struct Sample {
    float opacity;
    bool finished;
};

// A fully transparent layered window would pass pointer input through.
inline constexpr BYTE kMinimumAlpha = 1;

inline bool enabled() noexcept {
    BOOL animate = TRUE;
    (void)::SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &animate, 0);
    return animate != FALSE;
}

inline float start_opacity(bool exiting, float applied_opacity) noexcept {
    return exiting ? applied_opacity : 0.0f;
}

// Only surfaces the canvas renderer redraws every frame read the scale; a window with GDI content
// fades its alpha alone, so no fade step lays it out or repaints it.
inline float card_scale(float opacity) noexcept {
    // Chakra animates both properties on the same curve, including when entry is interrupted.
    return std::lerp(0.95f, 1.0f, opacity);
}

inline float bezier_ease(float position, float x1, float y1, float x2, float y2) noexcept {
    const auto cubic = [](float t, float first, float second) noexcept {
        const float u = 1.0f - t;
        return t * (3.0f * u * (u * first + t * second) + t * t);
    };
    if (position <= 0.0f || position >= 1.0f) return position;
    float lo = 0.0f;
    float hi = 1.0f;
    for (int i = 0; i < 14; ++i) {
        const float t = (lo + hi) * 0.5f;
        if (cubic(t, x1, x2) < position) lo = t;
        else hi = t;
    }
    return cubic((lo + hi) * 0.5f, y1, y2);
}

inline Sample sample(const Fade& fade, Clock::time_point now, float enter_ms = 200.0f) noexcept {
    const float elapsed_ms = std::chrono::duration<float, std::milli>(now - fade.started).count();
    const float progress = std::clamp(elapsed_ms / (fade.exiting ? 100.0f : enter_ms), 0.0f, 1.0f);
    const float eased = fade.exiting ? bezier_ease(progress, 0.4f, 0.0f, 1.0f, 1.0f)
                                    : bezier_ease(progress, 0.0f, 0.0f, 0.2f, 1.0f);
    return {std::lerp(fade.initial_opacity, fade.exiting ? 0.0f : 1.0f, eased), progress == 1.0f};
}

inline bool set_layered(HWND window, bool layered) noexcept {
    ::SetLastError(ERROR_SUCCESS);
    const LONG_PTR style = ::GetWindowLongPtrW(window, GWL_EXSTYLE);
    if (style == 0 && ::GetLastError() != ERROR_SUCCESS) return false;
    const LONG_PTR flag = WS_EX_LAYERED;
    const LONG_PTR next = layered ? style | flag : style & ~flag;
    if (next == style) return true;
    ::SetLastError(ERROR_SUCCESS);
    return ::SetWindowLongPtrW(window, GWL_EXSTYLE, next) != 0 || ::GetLastError() == ERROR_SUCCESS;
}

inline BYTE hit_testable_alpha(float opacity, BYTE full) noexcept {
    return static_cast<BYTE>(std::max(static_cast<long>(kMinimumAlpha),
        std::lround(opacity * static_cast<float>(full))));
}

inline bool apply_opacity(HWND window, float opacity) noexcept {
    return ::SetLayeredWindowAttributes(window, 0, hit_testable_alpha(opacity, 255), LWA_ALPHA) != FALSE;
}

inline bool apply_opacity(HWND window, EditorModalBackdrop& backdrop, float opacity) noexcept {
    return backdrop.set_opacity(hit_testable_alpha(opacity, EditorModalBackdrop::kRestingOpacity))
        && apply_opacity(window, opacity);
}

// Shows the window at its final geometry and paints it and its children before returning, so the
// fade that follows changes only the layer's alpha and its clock starts after the paint.
// It then waits for the compositor's next pass, so a newly shown window is on screen before its fade starts.
inline void present_first_frame(HWND window) noexcept {
    if (!::IsWindowVisible(window)) ::ShowWindow(window, SW_SHOW);
    ::RedrawWindow(window, nullptr, nullptr,
        RDW_ERASE | RDW_INVALIDATE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW);
    (void)::DwmFlush();
}

// Times one enter fade of a dialog. The fade's clock starts at the first tick after the painted
// first frame, once the message loop has finished the work the open queued behind it.
struct EnterClock {
    Clock::time_point requested{};
    Clock::time_point painted{};
    bool pending = false;

    void request() noexcept {
        requested = Clock::now();
        pending = false;
    }

    void paint_finished() noexcept {
        painted = Clock::now();
        pending = true;
    }

    // Returns true when this tick starts the clock; the caller then waits for the next tick.
    bool start(Fade& fade, std::string_view dialog) {
        if (!pending) return false;
        pending = false;
        fade.started = Clock::now();
        const auto ms = [this](Clock::time_point at) {
            return std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(at - requested).count());
        };
        write_app_log(std::string(dialog) + " open: first frame painted after " + ms(painted)
            + " ms, fade clock started after " + ms(fade.started) + " ms");
        return true;
    }
};

// The window stays layered at full alpha after a fade. Removing the style discards the layer's
// contents, and the compositor can show the window before the repaint that follows completes.
inline bool restore_opacity(HWND window) noexcept {
    ::SetLastError(ERROR_SUCCESS);
    const LONG_PTR style = ::GetWindowLongPtrW(window, GWL_EXSTYLE);
    if (style == 0 && ::GetLastError() != ERROR_SUCCESS) return false;
    if ((style & WS_EX_LAYERED) == 0) return true;
    return ::SetLayeredWindowAttributes(window, 0, 255, LWA_ALPHA) != FALSE;
}

inline bool restore_opacity(HWND window, EditorModalBackdrop& backdrop) noexcept {
    (void)backdrop.set_opacity(EditorModalBackdrop::kRestingOpacity);
    return restore_opacity(window);
}

} // namespace cn::app::editor_modal_motion
