#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {

// Incremental HTTP/1.1 Transfer-Encoding: chunked decoder.
class ChunkedDecoder {
public:
    enum class Status : uint8_t {
        NeedMore,
        Done,
        Error,
    };

    // Feeds raw bytes from the socket; invokes on_data for decoded payload slices.
    Status feed(std::string_view input, const std::function<void(std::string_view)>& on_data);
    void reset();

private:
    enum class State : uint8_t {
        ReadSizeLine,
        ReadChunkData,
        ReadChunkCrlf,
        ReadTrailers,
        Finished,
        Failed,
    };

    State state_ = State::ReadSizeLine;
    std::string line_buf_;
    size_t remaining_chunk_bytes_ = 0;
    size_t crlf_needed_ = 0;
};

// Thread-safe cancellation handle.
// cancel() ONLY calls shutdown() on the active socket under mutex_ so blocked worker I/O wakes
// promptly without handle-reuse races; the worker thread always unbinds and closes the socket
// exactly once across all normal and error paths.
class HttpCancelToken {
public:
    HttpCancelToken() = default;
    ~HttpCancelToken() = default;
    HttpCancelToken(const HttpCancelToken&) = delete;
    HttpCancelToken& operator=(const HttpCancelToken&) = delete;

    void reset();
    void cancel();
    bool is_cancelled() const noexcept { return cancelled_.load(std::memory_order_acquire); }
    // The flag itself, for work that is not an HTTP request of this client (a download, an unpacking).
    const std::atomic<bool>& flag() const noexcept { return cancelled_; }

    // Internal use by http_client.cpp.
    bool bind_socket(uintptr_t sock);
    void unbind_socket(uintptr_t sock);

private:
    std::atomic<bool> cancelled_{false};
    std::mutex mutex_;
    uintptr_t active_socket_ = static_cast<uintptr_t>(~uintptr_t{0});
};

struct HttpResponse {
    bool ok = false;
    bool cancelled = false;
    bool body_too_large = false;
    int status_code = 0;
    std::string body;
    std::string error;
    std::vector<std::pair<std::string, std::string>> headers;

    std::string header_value(std::string_view lower_name) const;
};

// Ensures Winsock2 is initialized (no-op on POSIX).
bool ensure_network_init();

// Allocates an ephemeral free TCP port on 127.0.0.1. Returns 0 on failure.
uint16_t pick_free_loopback_port();

// Executes a loopback HTTP/1.1 request to 127.0.0.1:<port>.
// timeout_ms <= 0 means no receive timeout (wait until response or cancel_token).
// max_response_bytes > 0 bounds Content-Length (checked BEFORE reserve) and cumulative
// chunked/non-chunked body bytes (used by preview fetches; 0 leaves general endpoints unbounded).
// Refuses truncated bodies or incomplete chunked streams (ok = false).
HttpResponse loopback_http_request(
    uint16_t port,
    std::string_view method,
    std::string_view path,
    std::string_view json_body,
    int connect_timeout_ms,
    int recv_timeout_ms,
    HttpCancelToken* cancel_token = nullptr,
    size_t max_response_bytes = 0
);

// Streams a loopback SSE endpoint (GET 127.0.0.1:<port><path>), invoking on_chunk
// immediately as decoded payload bytes arrive. on_stream_open (if non-empty) runs ONLY
// after a verified HTTP 200 stream response header is received from the backend.
bool loopback_http_stream_sse(
    uint16_t port,
    std::string_view path,
    int connect_timeout_ms,
    HttpCancelToken& cancel_token,
    const std::function<void(std::string_view)>& on_chunk,
    std::string& out_error,
    const std::function<void()>& on_stream_open = {}
);

} // namespace cn::app
