#pragma once

#include "platform/windows_wheel_delta.hpp"
#include "platform/pane_scroll_tick.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>

namespace cn::app {

// One per scrollport. Direct scrolling or replacing the layout cancels the pending wheel target.
class PaneWheelScroll {
public:
    PaneWheelScroll() = default;
    PaneWheelScroll(const PaneWheelScroll&) = delete;
    PaneWheelScroll& operator=(const PaneWheelScroll&) = delete;

    int wheel(HWND timer_owner, UINT_PTR timer_id, int position_px, int limit_px, int page_px,
              int wheel_delta) noexcept {
        return rounded(wheel_motion(timer_owner, timer_id, position_px, limit_px, page_px, wheel_delta, true));
    }

    double wheel_subpixel(HWND timer_owner, UINT_PTR timer_id, double position_px, double limit_px, double page_px,
                          int wheel_delta) noexcept {
        return wheel_motion(timer_owner, timer_id, position_px, limit_px, page_px, wheel_delta, false);
    }

    int advance(int position_px, int limit_px) noexcept {
        return rounded(advance_subpixel(position_px, limit_px));
    }

    double advance_subpixel(double position_px, double limit_px) noexcept {
        if (!tick_.consume()) return position_px;
        const Sample current = sample(Clock::now(), limit_px);
        if (current.finished) {
            tick_.stop();
        } else if (!tick_.request()) {
            return std::clamp(*target_px_, 0.0, std::max(0.0, limit_px));
        }
        return current.position;
    }

    void cancel() noexcept {
        tick_.stop();
        target_px_.reset();
    }

private:
    double wheel_motion(HWND timer_owner, UINT_PTR timer_id, double position_px, double limit_px, double page_px,
                        int wheel_delta, bool round_to_pixel) noexcept {
        if (limit_px <= 0.0) {
            cancel();
            return 0.0;
        }

        const auto movement = windows_wheel_delta(wheel_delta);
        if (movement.amount == 0.0) return position_px;
        const UINT dpi = timer_owner ? ::GetDpiForWindow(timer_owner) : 0;
        const double device_scale = dpi == 0 ? 1.0 : dpi / 96.0;
        const double delta = movement.amount * (movement.by_page ? 0.875 * page_px : device_scale);

        const auto now = Clock::now();
        const double target = target_px_.value_or(position_px);
        const double next = std::clamp(target + delta, 0.0, limit_px);
        const Sample current = tick_.active() ? sample(now, limit_px) : Sample{target, 0.0, true};
        const double remaining = next - current.position;
        if (!smooth_scroll_enabled() || std::abs(remaining) < 0.01
            || (round_to_pixel && current.finished && rounded(next) == rounded(current.position))) {
            tick_.stop();
            target_px_ = next;
            return next;
        }
        if (next == target && !current.finished) {
            return tick_.request() ? current.position : next;
        }

        // Chromium wheel duration is 200 ms up to 120 px, then ramps down to 100 ms at 480 px.
        const double ramp = std::clamp((std::abs(remaining) - 120.0) / 360.0, 0.0, 1.0);
        double duration = std::lerp(0.2, 0.1, ramp);
        if (remaining * current.velocity > 0.0 && std::abs(current.velocity) >= 0.01) {
            duration = std::min(duration, 2.5 * remaining / current.velocity);
        }
        if (duration < 0.01 || !(tick_.active() ? tick_.request() : tick_.start(timer_owner, timer_id))) {
            tick_.stop();
            target_px_ = next;
            return next;
        }
        started_ = now;
        initial_px_ = current.position;
        target_px_ = next;
        duration_ = duration;
        // Preserve the speed already on screen when another wheel message arrives.
        initial_slope_ = std::clamp(current.velocity * duration / remaining, -1000.0, 1000.0);
        return current.position;
    }

    using Clock = std::chrono::steady_clock;

    struct Sample {
        double position;
        double velocity;
        bool finished;
    };

    static bool smooth_scroll_enabled() noexcept {
        BOOL enabled = TRUE;
        return ::SystemParametersInfoW(SPI_GETCLIENTAREAANIMATION, 0, &enabled, 0)
            ? enabled != FALSE : ::GetSystemMetrics(SM_REMOTESESSION) == 0;
    }

    static int rounded(double pixels) noexcept { return static_cast<int>(std::lround(pixels)); }

    static double bezier(double t, double first, double second) noexcept {
        const double u = 1.0 - t;
        return t * (3.0 * u * (first * u + second * t) + t * t);
    }

    static double derivative(double t, double first, double second) noexcept {
        const double u = 1.0 - t;
        return 3.0 * (first * u * u + 2.0 * (second - first) * u * t + (1.0 - second) * t * t);
    }

    Sample sample(Clock::time_point now, double limit_px) const noexcept {
        const double limit = std::max(limit_px, 0.0);
        const double target = *target_px_;
        const double progress = std::chrono::duration<double>(now - started_).count() / duration_;
        if (progress >= 1.0 || limit == 0.0) return {std::clamp(target, 0.0, limit), 0.0, true};
        if (progress <= 0.0) {
            return {std::clamp(initial_px_, 0.0, limit), initial_slope_ * (target - initial_px_) / duration_, false};
        }

        constexpr double x1 = 0.42, x2 = 0.58;
        double lo = 0.0, hi = 1.0;
        for (int i = 0; i < 18; ++i) {
            const double mid = (lo + hi) * 0.5;
            if (bezier(mid, x1, x2) < progress) lo = mid;
            else hi = mid;
        }
        const double t = (lo + hi) * 0.5;
        const double y1 = x1 * initial_slope_;
        const double position = std::lerp(initial_px_, target, bezier(t, y1, 1.0));
        const double velocity = derivative(t, y1, 1.0) / derivative(t, x1, x2) * (target - initial_px_) / duration_;
        const double bounded = std::clamp(position, 0.0, limit);
        return {bounded, bounded == position ? velocity : 0.0, false};
    }

    PaneScrollTick tick_;
    Clock::time_point started_{};
    double initial_px_ = 0.0;
    double duration_ = 0.0;
    double initial_slope_ = 0.0;
    std::optional<double> target_px_;
};

} // namespace cn::app
