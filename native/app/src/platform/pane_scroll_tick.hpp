#pragma once

#include <windows.h>

#include <atomic>
#include <new>

namespace cn::app {

// Posts one ordinary WM_TIMER at a time so nested window message pumps can dispatch it.
class PaneScrollTick {
public:
    PaneScrollTick() = default;
    PaneScrollTick(const PaneScrollTick&) = delete;
    PaneScrollTick& operator=(const PaneScrollTick&) = delete;
    ~PaneScrollTick() { stop(); }

    bool active() const noexcept { return window_ != nullptr; }

    bool start(HWND window, UINT_PTR id) noexcept {
        if (!window) return false;
        stop();
        wait_ = Wait::create(window, id);
        window_ = window;
        id_ = id;
        if (!wait_) return start_legacy_timer();
        due_ = refresh_delay(window);
        return request();
    }

    bool consume() noexcept {
        return active() && (!wait_ || wait_->consume());
    }

    bool request() noexcept {
        if (!active()) return false;
        if (!wait_ || wait_->arm(due_)) return true;
        detach_wait();
        return start_legacy_timer();
    }

    void stop() noexcept {
        if (window_ && !wait_) ::KillTimer(window_, id_);
        window_ = nullptr;
        // A hidden or invalid pane may receive a tick and cancel without consuming it.
        // The next gesture must start with a fresh wait even on the same HWND and timer ID.
        detach_wait();
    }

private:
    struct Wait {
        enum class Phase { Idle, Armed, Posted, Failed, Detached };

        const HWND window;
        const UINT_PTR id;
        const HANDLE timer;
        PTP_WAIT registration = nullptr;
        std::atomic<unsigned> references{1};
        std::atomic<Phase> phase{Phase::Idle};

        Wait(HWND hwnd, UINT_PTR timer_id, HANDLE handle) noexcept : window(hwnd), id(timer_id), timer(handle) {}
        ~Wait() {
            if (registration) ::CloseThreadpoolWait(registration);
            ::CloseHandle(timer);
        }

        static Wait* create(HWND hwnd, UINT_PTR id) noexcept {
            const HANDLE timer = ::CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_MODIFY_STATE | SYNCHRONIZE);
            if (!timer) return nullptr;
            auto* wait = new (std::nothrow) Wait(hwnd, id, timer);
            if (!wait) {
                ::CloseHandle(timer);
                return nullptr;
            }
            wait->registration = ::CreateThreadpoolWait(fire, wait, nullptr);
            if (wait->registration) return wait;
            delete wait;
            return nullptr;
        }

        bool arm(const LARGE_INTEGER& due) noexcept {
            Phase expected = Phase::Idle;
            if (!phase.compare_exchange_strong(expected, Phase::Armed)) {
                return expected == Phase::Armed || expected == Phase::Posted;
            }
            if (!::SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
                phase.store(Phase::Idle);
                return false;
            }
            // The callback owns this reference until the one-shot wait completes. Detaching
            // never waits for it or accesses the pane from a worker.
            references.fetch_add(1, std::memory_order_relaxed);
            ::SetThreadpoolWait(registration, timer, nullptr);
            return true;
        }

        bool consume() noexcept {
            Phase expected = Phase::Posted;
            return phase.compare_exchange_strong(expected, Phase::Idle) || expected == Phase::Failed;
        }

        void release() noexcept {
            if (references.fetch_sub(1, std::memory_order_acq_rel) == 1) delete this;
        }

        static void CALLBACK fire(PTP_CALLBACK_INSTANCE, void* context, PTP_WAIT, TP_WAIT_RESULT) noexcept {
            auto* wait = static_cast<Wait*>(context);
            Phase expected = Phase::Armed;
            if (wait->phase.compare_exchange_strong(expected, Phase::Posted)
                && !::PostMessageW(wait->window, WM_TIMER, wait->id, 0)
                && !::SendNotifyMessageW(wait->window, WM_TIMER, wait->id, 0)) {
                expected = Phase::Posted;
                // If both delivery paths fail, use the legacy timer on the next UI request.
                wait->phase.compare_exchange_strong(expected, Phase::Failed);
            }
            wait->release();
        }
    };

    static LARGE_INTEGER refresh_delay(HWND window) noexcept {
        constexpr DWORD ticks_per_second = 10'000'000u; // 100 ns ticks.
        DWORD hz = 60;
        MONITORINFOEXW info{};
        info.cbSize = static_cast<DWORD>(sizeof(info));
        DEVMODEW mode{};
        mode.dmSize = static_cast<WORD>(sizeof(mode));
        const auto monitor = ::MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
        if (monitor && ::GetMonitorInfoW(monitor, reinterpret_cast<MONITORINFO*>(&info))
            && ::EnumDisplaySettingsW(info.szDevice, ENUM_CURRENT_SETTINGS, &mode)
            && mode.dmDisplayFrequency > 1 && mode.dmDisplayFrequency <= ticks_per_second) {
            hz = mode.dmDisplayFrequency;
        }
        LARGE_INTEGER due{};
        due.QuadPart = -static_cast<LONGLONG>((ticks_per_second + hz / 2u) / hz);
        return due;
    }

    bool start_legacy_timer() noexcept {
        if (::SetTimer(window_, id_, 16, nullptr)) return true;
        window_ = nullptr;
        return false;
    }

    void detach_wait() noexcept {
        if (!wait_) return;
        wait_->phase.store(Wait::Phase::Detached);
        wait_->release();
        wait_ = nullptr;
    }

    HWND window_ = nullptr;
    UINT_PTR id_ = 0;
    LARGE_INTEGER due_{};
    Wait* wait_ = nullptr;
};

} // namespace cn::app
