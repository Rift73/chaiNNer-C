#pragma once

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace cn::app {

class HttpCancelToken;

struct SystemUsageReading {
    std::string label;
    double percent = 0;
    bool operator==(const SystemUsageReading&) const = default;
};

// Latest-value telemetry poller for the shell header, matching stock SystemStats.tsx.
// Polls authoritative GET /system-usage on an owned, ready loopback backend every 2500ms
// while visible and enabled (port != 0 && enabled). Displays no readings before a successful
// /system-usage response, retains last good readings across temporary errors from the same
// backend, clears immediately on hide/disable or backend source change, and cancels/rests
// safely with zero background work when inactive or shut down.
class ShellSystemUsage {
public:
    ~ShellSystemUsage();

    void set_source(uint16_t port, bool enabled, std::function<void()> notify);
    std::vector<SystemUsageReading> snapshot() const;
    void shutdown() noexcept;

private:
    void poll();

    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::thread worker_;
    std::shared_ptr<HttpCancelToken> request_;
    std::function<void()> notify_;
    std::vector<SystemUsageReading> latest_;
    uint64_t generation_ = 0;
    uint16_t port_ = 0;
    bool enabled_ = false;
    bool stopping_ = false;
};

} // namespace cn::app
