#include "platform/shell_system_usage.hpp"

#include "backend/http_client.hpp"
#include "core/json.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr auto kPollInterval = std::chrono::milliseconds(2500);
constexpr auto kMinRetryInterval = std::chrono::milliseconds(250);
constexpr int kConnectTimeoutMs = 700;
constexpr int kRecvTimeoutMs = 1800;
constexpr size_t kMaxResponseBytes = 16u * 1024u;
constexpr size_t kMaxLabelBytes = 96u;
constexpr size_t kMaxReadings = 16u;

std::optional<std::vector<SystemUsageReading>> read_backend_usage(
    uint16_t port,
    HttpCancelToken& cancel
) {
    const HttpResponse response = loopback_http_request(
        port, "GET", "/system-usage", {}, kConnectTimeoutMs, kRecvTimeoutMs, &cancel, kMaxResponseBytes
    );
    if (!response.ok || response.cancelled || response.status_code != 200) {
        return std::nullopt;
    }
    const auto parsed = parse_json(response.body);
    if (!parsed.ok || !parsed.value.is_array()) {
        return std::nullopt;
    }
    const auto& items = parsed.value.as_array();
    std::vector<SystemUsageReading> result;
    result.reserve(std::min(items.size(), kMaxReadings));
    for (const auto& item : items) {
        if (!item.is_object()) continue;
        const auto* label = item.find("label");
        const auto* percent = item.find("percent");
        if (!label || !label->is_string() || !percent || !percent->is_number()
            || label->as_string().empty() || label->as_string().size() > kMaxLabelBytes
            || !std::isfinite(percent->as_number())) {
            continue;
        }
        result.push_back({label->as_string(), std::clamp(percent->as_number(), 0.0, 100.0)});
        if (result.size() == kMaxReadings) break;
    }
    if (!items.empty() && result.empty()) {
        return std::nullopt;
    }
    return result;
}

} // namespace

ShellSystemUsage::~ShellSystemUsage() { shutdown(); }

void ShellSystemUsage::set_source(uint16_t port, bool enabled, std::function<void()> notify) {
    std::function<void()> notify_clear;
    bool wake_worker = false;
    {
        std::lock_guard lock(mutex_);
        if (stopping_) return;

        const bool next_enabled = enabled && port != 0u;
        const uint16_t next_port = next_enabled ? port : uint16_t{0};
        if (port_ == next_port && enabled_ == next_enabled) {
            if (notify) notify_ = std::move(notify);
            return;
        }

        port_ = next_port;
        enabled_ = next_enabled;
        ++generation_;

        if (notify) {
            notify_ = std::move(notify);
        }

        const bool had_readings = !latest_.empty();
        latest_.clear();
        if (had_readings) {
            notify_clear = notify_;
        }

        if (request_) {
            request_->cancel();
        }

        if (next_enabled) {
            if (!worker_.joinable()) {
                try {
                    worker_ = std::thread([this] { poll(); });
                } catch (const std::system_error&) {
                    // Leave the renderer usable with no usage rings and allow a later retry.
                    port_ = 0u;
                    enabled_ = false;
                    ++generation_;
                }
            }
            wake_worker = enabled_;
        } else {
            wake_worker = worker_.joinable();
        }
    }
    if (wake_worker) cv_.notify_one();
    if (notify_clear) notify_clear();
}

std::vector<SystemUsageReading> ShellSystemUsage::snapshot() const {
    std::lock_guard lock(mutex_);
    return latest_;
}

void ShellSystemUsage::shutdown() noexcept {
    std::thread worker;
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        enabled_ = false;
        port_ = 0u;
        ++generation_;
        latest_.clear();
        if (request_) {
            request_->cancel();
        }
        worker = std::move(worker_);
    }
    cv_.notify_one();
    if (worker.joinable()) worker.join();
    std::lock_guard lock(mutex_);
    request_.reset();
    notify_ = {};
    stopping_ = false;
}

void ShellSystemUsage::poll() {
    std::unique_lock lock(mutex_);
    for (;;) {
        cv_.wait(lock, [this] { return stopping_ || (enabled_ && port_ != 0u); });
        if (stopping_) return;

        const uint64_t generation = generation_;
        const uint16_t port = port_;
        auto cancel = std::make_shared<HttpCancelToken>();
        request_ = cancel;
        const auto started = std::chrono::steady_clock::now();
        lock.unlock();

        auto result = read_backend_usage(port, *cancel);

        lock.lock();
        if (request_ == cancel) {
            request_.reset();
        }
        if (stopping_) return;
        if (generation != generation_) continue;

        std::function<void()> notify_update;
        if (result && latest_ != *result) {
            latest_ = std::move(*result);
            notify_update = notify_;
        }
        const auto now = std::chrono::steady_clock::now();
        const auto next = result
            ? std::max(started + kPollInterval, now + kMinRetryInterval)
            : (now + kPollInterval);

        if (notify_update) {
            lock.unlock();
            notify_update();
            lock.lock();
            if (stopping_) return;
            if (generation != generation_) continue;
        }

        cv_.wait_until(lock, next, [&] { return stopping_ || generation != generation_; });
        if (stopping_) return;
    }
}

} // namespace cn::app
