#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "backend/http_client.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cstring>
#include <optional>

namespace cn::app {
namespace {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kInvalidNativeSocket = INVALID_SOCKET;
inline void close_native_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::closesocket(s);
    }
}
inline void shutdown_native_socket(NativeSocket s) noexcept {
    if (s != INVALID_SOCKET) {
        ::shutdown(s, SD_BOTH);
    }
}
#else
using NativeSocket = int;
constexpr NativeSocket kInvalidNativeSocket = -1;
inline void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::close(s);
    }
}
inline void shutdown_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
    }
}
#endif

// RAII socket owner: guarantees the worker thread ALWAYS unbinds under cancel_token's mutex
// and closes the socket exactly once across all normal, error, and cancellation paths.
class ScopedBoundSocket {
public:
    ScopedBoundSocket(NativeSocket sock, HttpCancelToken* token) noexcept
        : sock_(sock), token_(token) {}
    ~ScopedBoundSocket() { close_now(); }
    ScopedBoundSocket(const ScopedBoundSocket&) = delete;
    ScopedBoundSocket& operator=(const ScopedBoundSocket&) = delete;

    ScopedBoundSocket(ScopedBoundSocket&& other) noexcept
        : sock_(other.sock_), token_(other.token_), bound_(other.bound_) {
        other.sock_ = kInvalidNativeSocket;
        other.token_ = nullptr;
        other.bound_ = false;
    }

    bool bind() {
        if (!token_) return true;
        bound_ = token_->bind_socket(static_cast<uintptr_t>(sock_));
        return bound_;
    }

    void close_now() noexcept {
        if (sock_ == kInvalidNativeSocket) return;
        if (bound_ && token_) {
            token_->unbind_socket(static_cast<uintptr_t>(sock_));
            bound_ = false;
        }
        close_native_socket(sock_);
        sock_ = kInvalidNativeSocket;
    }

    NativeSocket get() const noexcept { return sock_; }
    bool valid() const noexcept { return sock_ != kInvalidNativeSocket; }

private:
    NativeSocket sock_ = kInvalidNativeSocket;
    HttpCancelToken* token_ = nullptr;
    bool bound_ = false;
};

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

bool set_nonblocking(NativeSocket s, bool nb) noexcept {
#ifdef _WIN32
    u_long mode = nb ? 1ul : 0ul;
    return ::ioctlsocket(s, static_cast<long>(FIONBIO), &mode) == 0;
#else
    int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) return false;
    return ::fcntl(s, F_SETFL, nb ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK)) == 0;
#endif
}

bool set_recv_timeout(NativeSocket s, int timeout_ms) noexcept {
#ifdef _WIN32
    const DWORD tv = timeout_ms > 0 ? static_cast<DWORD>(timeout_ms) : 0u;
    return ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv)) == 0;
#else
    timeval tv{};
    if (timeout_ms > 0) {
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
    }
    return ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0;
#endif
}

ScopedBoundSocket connect_loopback(
    uint16_t port,
    int connect_timeout_ms,
    HttpCancelToken* cancel_token,
    std::string& error
) {
    if (!ensure_network_init()) {
        error = "Network stack initialization failed.";
        return {kInvalidNativeSocket, nullptr};
    }
    if (cancel_token && cancel_token->is_cancelled()) {
        error = "Request cancelled.";
        return {kInvalidNativeSocket, nullptr};
    }

    NativeSocket raw = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (raw == kInvalidNativeSocket) {
        error = "Failed to create loopback TCP socket.";
        return {kInvalidNativeSocket, nullptr};
    }

    ScopedBoundSocket sock(raw, cancel_token);
    if (!sock.bind()) {
        error = "Request cancelled.";
        return {kInvalidNativeSocket, nullptr};
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    set_nonblocking(sock.get(), true);
    const int rc = ::connect(sock.get(), reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
    if (rc != 0) {
#ifdef _WIN32
        const int err = ::WSAGetLastError();
        const bool in_progress = (err == WSAEWOULDBLOCK || err == WSAEINPROGRESS);
#else
        const int err = errno;
        const bool in_progress = (err == EINPROGRESS || err == EWOULDBLOCK);
#endif
        if (!in_progress) {
            error = "Could not connect to backend on 127.0.0.1:" + std::to_string(port);
            return {kInvalidNativeSocket, nullptr};
        }

        const int total_ms = connect_timeout_ms > 0 ? connect_timeout_ms : 3000;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(total_ms);

        for (;;) {
            if (cancel_token && cancel_token->is_cancelled()) {
                error = "Request cancelled.";
                return {kInvalidNativeSocket, nullptr};
            }
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                error = "Timed out connecting to backend on 127.0.0.1:" + std::to_string(port);
                return {kInvalidNativeSocket, nullptr};
            }
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            const long slice_ms = static_cast<long>(std::min<long long>(rem_ms, 100));

            fd_set write_fds;
            fd_set err_fds;
            FD_ZERO(&write_fds);
            FD_ZERO(&err_fds);
            FD_SET(sock.get(), &write_fds);
            FD_SET(sock.get(), &err_fds);

            timeval tv{};
            tv.tv_sec = slice_ms / 1000;
            tv.tv_usec = (slice_ms % 1000) * 1000;

            const int sel = ::select(static_cast<int>(sock.get()) + 1, nullptr, &write_fds, &err_fds, &tv);
            if (sel < 0) {
                error = (cancel_token && cancel_token->is_cancelled())
                    ? "Request cancelled."
                    : ("Socket error connecting to backend on 127.0.0.1:" + std::to_string(port));
                return {kInvalidNativeSocket, nullptr};
            }
            if (sel == 0) {
                continue;
            }
            if (FD_ISSET(sock.get(), &err_fds)) {
                error = "Backend connection refused on 127.0.0.1:" + std::to_string(port);
                return {kInvalidNativeSocket, nullptr};
            }
            if (FD_ISSET(sock.get(), &write_fds)) {
                int so_err = 0;
                socklen_t so_len = sizeof(so_err);
                if (::getsockopt(sock.get(), SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&so_err), &so_len) != 0 || so_err != 0) {
                    error = "Backend connection refused on 127.0.0.1:" + std::to_string(port);
                    return {kInvalidNativeSocket, nullptr};
                }
                break;
            }
        }
    }

    set_nonblocking(sock.get(), false);
    return sock;
}

bool send_all(NativeSocket sock, std::string_view data) noexcept {
    size_t sent_total = 0;
    while (sent_total < data.size()) {
        const int chunk = static_cast<int>(std::min<size_t>(data.size() - sent_total, 65536u));
        const int n = ::send(sock, data.data() + sent_total, chunk, 0);
        if (n <= 0) return false;
        sent_total += static_cast<size_t>(n);
    }
    return true;
}

bool parse_http_headers(
    std::string_view header_block,
    int& out_status,
    std::vector<std::pair<std::string, std::string>>& out_headers
) {
    const size_t first_eol = header_block.find("\r\n");
    const std::string_view status_line = (first_eol == std::string_view::npos)
        ? header_block
        : header_block.substr(0, first_eol);

    const size_t sp1 = status_line.find(' ');
    if (sp1 == std::string_view::npos) return false;
    size_t pos = sp1 + 1;
    while (pos < status_line.size() && status_line[pos] == ' ') ++pos;
    int code = 0;
    const auto res = std::from_chars(status_line.data() + pos, status_line.data() + status_line.size(), code);
    if (res.ec != std::errc{}) return false;
    out_status = code;

    if (first_eol == std::string_view::npos) return true;
    size_t line_start = first_eol + 2;
    while (line_start < header_block.size()) {
        size_t line_end = header_block.find("\r\n", line_start);
        if (line_end == std::string_view::npos) line_end = header_block.size();
        const std::string_view line = header_block.substr(line_start, line_end - line_start);
        if (const size_t colon = line.find(':'); colon != std::string_view::npos) {
            std::string name = to_lower_ascii(trim_ascii(line.substr(0, colon)));
            std::string val(trim_ascii(line.substr(colon + 1)));
            out_headers.emplace_back(std::move(name), std::move(val));
        }
        line_start = line_end + 2;
    }
    return true;
}

} // namespace

void ChunkedDecoder::reset() {
    state_ = State::ReadSizeLine;
    line_buf_.clear();
    remaining_chunk_bytes_ = 0;
    crlf_needed_ = 0;
}

ChunkedDecoder::Status ChunkedDecoder::feed(
    std::string_view input,
    const std::function<void(std::string_view)>& on_data
) {
    size_t pos = 0;
    while (pos < input.size()) {
        switch (state_) {
            case State::Finished:
                return Status::Done;
            case State::Failed:
                return Status::Error;
            case State::ReadSizeLine: {
                const char c = input[pos++];
                if (c == '\n') {
                    if (!line_buf_.empty() && line_buf_.back() == '\r') {
                        line_buf_.pop_back();
                    }
                    std::string_view sv = line_buf_;
                    if (const size_t semi = sv.find(';'); semi != std::string_view::npos) {
                        sv = sv.substr(0, semi);
                    }
                    sv = trim_ascii(sv);
                    size_t chunk_len = 0;
                    const auto res = std::from_chars(sv.data(), sv.data() + sv.size(), chunk_len, 16);
                    line_buf_.clear();
                    if (res.ec != std::errc{} || res.ptr != sv.data() + sv.size()) {
                        state_ = State::Failed;
                        return Status::Error;
                    }
                    if (chunk_len == 0) {
                        state_ = State::ReadTrailers;
                    } else {
                        remaining_chunk_bytes_ = chunk_len;
                        state_ = State::ReadChunkData;
                    }
                } else {
                    if (line_buf_.size() > 1024) {
                        state_ = State::Failed;
                        return Status::Error;
                    }
                    line_buf_.push_back(c);
                }
                break;
            }
            case State::ReadChunkData: {
                const size_t take = std::min(remaining_chunk_bytes_, input.size() - pos);
                if (take > 0) {
                    on_data(input.substr(pos, take));
                    pos += take;
                    remaining_chunk_bytes_ -= take;
                }
                if (remaining_chunk_bytes_ == 0) {
                    crlf_needed_ = 2;
                    state_ = State::ReadChunkCrlf;
                }
                break;
            }
            case State::ReadChunkCrlf: {
                const char c = input[pos++];
                if (crlf_needed_ == 2 && c == '\r') {
                    --crlf_needed_;
                } else if (c == '\n') {
                    crlf_needed_ = 0;
                    state_ = State::ReadSizeLine;
                } else {
                    state_ = State::Failed;
                    return Status::Error;
                }
                break;
            }
            case State::ReadTrailers: {
                const char c = input[pos++];
                if (c == '\n') {
                    if (!line_buf_.empty() && line_buf_.back() == '\r') {
                        line_buf_.pop_back();
                    }
                    if (line_buf_.empty()) {
                        state_ = State::Finished;
                        return Status::Done;
                    }
                    line_buf_.clear();
                } else {
                    line_buf_.push_back(c);
                }
                break;
            }
        }
    }
    return state_ == State::Finished ? Status::Done : Status::NeedMore;
}

void HttpCancelToken::reset() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_.store(false, std::memory_order_release);
    active_socket_ = static_cast<uintptr_t>(~uintptr_t{0});
}

void HttpCancelToken::cancel() {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_.store(true, std::memory_order_release);
    const uintptr_t sentinel = static_cast<uintptr_t>(~uintptr_t{0});
    if (active_socket_ != sentinel) {
        // Only shutdown under lock; never close from another thread. The owning worker
        // unbinds and closes the socket exactly once after waking up.
        shutdown_native_socket(static_cast<NativeSocket>(active_socket_));
    }
}

bool HttpCancelToken::bind_socket(uintptr_t sock) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (cancelled_.load(std::memory_order_acquire)) {
        return false;
    }
    active_socket_ = sock;
    return true;
}

void HttpCancelToken::unbind_socket(uintptr_t sock) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (active_socket_ == sock) {
        active_socket_ = static_cast<uintptr_t>(~uintptr_t{0});
    }
}

std::string HttpResponse::header_value(std::string_view lower_name) const {
    for (const auto& [k, v] : headers) {
        if (k == lower_name) return v;
    }
    return {};
}

bool ensure_network_init() {
#ifdef _WIN32
    static const bool ok = []() {
        WSADATA wsa{};
        return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
    }();
    return ok;
#else
    return true;
#endif
}

uint16_t pick_free_loopback_port() {
    if (!ensure_network_init()) return 0;
    NativeSocket sock = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == kInvalidNativeSocket) return 0;

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    uint16_t port = 0;
    if (::bind(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) {
        sockaddr_in bound{};
        socklen_t len = sizeof(bound);
        if (::getsockname(sock, reinterpret_cast<sockaddr*>(&bound), &len) == 0) {
            port = ntohs(bound.sin_port);
        }
    }
    close_native_socket(sock);
    return port;
}

HttpResponse loopback_http_request(
    uint16_t port,
    std::string_view method,
    std::string_view path,
    std::string_view json_body,
    int connect_timeout_ms,
    int recv_timeout_ms,
    HttpCancelToken* cancel_token,
    size_t max_response_bytes
) {
    HttpResponse resp;
    ScopedBoundSocket sock = connect_loopback(port, connect_timeout_ms, cancel_token, resp.error);
    if (!sock.valid()) {
        resp.cancelled = cancel_token && cancel_token->is_cancelled();
        return resp;
    }

    if (recv_timeout_ms > 0) {
        set_recv_timeout(sock.get(), recv_timeout_ms);
    }

    std::string req;
    req.reserve(256 + json_body.size());
    req.append(method);
    req.push_back(' ');
    req.append(path);
    req.append(" HTTP/1.1\r\nHost: 127.0.0.1:");
    req.append(std::to_string(port));
    req.append("\r\nConnection: close\r\n");
    if (!json_body.empty()) {
        req.append("Content-Type: application/json\r\nContent-Length: ");
        req.append(std::to_string(json_body.size()));
        req.append("\r\n");
    } else if (method == "POST") {
        req.append("Content-Length: 0\r\n");
    }
    req.append("\r\n");
    req.append(json_body);

    if (!send_all(sock.get(), req)) {
        resp.cancelled = cancel_token && cancel_token->is_cancelled();
        resp.error = resp.cancelled ? "Request cancelled." : "Failed sending HTTP request to backend.";
        return resp;
    }

    std::string raw;
    char buf[8192];
    bool headers_parsed = false;
    bool is_chunked = false;
    bool chunked_done = false;
    std::optional<size_t> content_length;
    ChunkedDecoder chunked;

    auto fail_body_limit = [&](const char* msg) -> HttpResponse {
        resp.body.clear();
        resp.body_too_large = true;
        resp.error = msg;
        return resp;
    };

    auto append_nonchunked = [&](std::string_view slice, bool& done_out) -> bool {
        if (content_length.has_value()) {
            const size_t remaining = (*content_length > resp.body.size())
                ? (*content_length - resp.body.size())
                : 0u;
            const size_t take = std::min(slice.size(), remaining);
            if (max_response_bytes > 0u
                && (resp.body.size() > max_response_bytes || take > (max_response_bytes - resp.body.size()))) {
                return false;
            }
            if (take > 0u) {
                resp.body.append(slice.data(), take);
            }
            if (resp.body.size() >= *content_length) {
                done_out = true;
            }
            return true;
        }
        if (max_response_bytes > 0u
            && (resp.body.size() > max_response_bytes || slice.size() > (max_response_bytes - resp.body.size()))) {
            return false;
        }
        resp.body.append(slice);
        return true;
    };

    for (;;) {
        if (cancel_token && cancel_token->is_cancelled()) {
            resp.cancelled = true;
            resp.error = "Request cancelled.";
            return resp;
        }
        const int n = ::recv(sock.get(), buf, sizeof(buf), 0);
        if (n < 0) {
            resp.cancelled = cancel_token && cancel_token->is_cancelled();
            resp.error = resp.cancelled ? "Request cancelled." : "Backend connection read error or timeout.";
            return resp;
        }
        if (n == 0) {
            break;
        }

        if (!headers_parsed) {
            raw.append(buf, static_cast<size_t>(n));
            const size_t header_end = raw.find("\r\n\r\n");
            if (header_end == std::string::npos) {
                if (raw.size() > 65536u) {
                    resp.error = "Backend HTTP response header too large.";
                    return resp;
                }
                continue;
            }
            if (!parse_http_headers(std::string_view(raw).substr(0, header_end), resp.status_code, resp.headers)) {
                resp.error = "Malformed HTTP response header from backend.";
                return resp;
            }
            headers_parsed = true;
            const std::string te = to_lower_ascii(resp.header_value("transfer-encoding"));
            is_chunked = (te.find("chunked") != std::string::npos);
            if (!is_chunked) {
                const std::string cl = resp.header_value("content-length");
                if (!cl.empty()) {
                    size_t len = 0;
                    const auto res = std::from_chars(cl.data(), cl.data() + cl.size(), len);
                    if (res.ec != std::errc{} || res.ptr != cl.data() + cl.size()) {
                        resp.error = "Invalid Content-Length header from backend.";
                        return resp;
                    }
                    // Check Content-Length bound strictly BEFORE reserving memory.
                    if (max_response_bytes > 0u && len > max_response_bytes) {
                        return fail_body_limit("Backend HTTP response Content-Length exceeds configured maximum byte limit.");
                    }
                    content_length = len;
                    resp.body.reserve(len);
                }
            }

            const std::string_view initial_body(raw.data() + header_end + 4, raw.size() - (header_end + 4));
            if (is_chunked) {
                bool chunk_exceeded = false;
                const auto st = chunked.feed(initial_body, [&](std::string_view d) {
                    if (chunk_exceeded) return;
                    if (max_response_bytes > 0u
                        && (resp.body.size() > max_response_bytes || d.size() > (max_response_bytes - resp.body.size()))) {
                        chunk_exceeded = true;
                        return;
                    }
                    resp.body.append(d);
                });
                if (chunk_exceeded) {
                    return fail_body_limit("Backend chunked HTTP response body exceeds configured maximum byte limit.");
                }
                if (st == ChunkedDecoder::Status::Done) {
                    chunked_done = true;
                    break;
                }
                if (st == ChunkedDecoder::Status::Error) {
                    resp.error = "Invalid chunked encoding from backend.";
                    return resp;
                }
            } else {
                bool body_done = false;
                if (!append_nonchunked(initial_body, body_done)) {
                    return fail_body_limit("Backend HTTP response body exceeds configured maximum byte limit.");
                }
                if (body_done) {
                    break;
                }
            }
            raw.clear();
        } else {
            const std::string_view slice(buf, static_cast<size_t>(n));
            if (is_chunked) {
                bool chunk_exceeded = false;
                const auto st = chunked.feed(slice, [&](std::string_view d) {
                    if (chunk_exceeded) return;
                    if (max_response_bytes > 0u
                        && (resp.body.size() > max_response_bytes || d.size() > (max_response_bytes - resp.body.size()))) {
                        chunk_exceeded = true;
                        return;
                    }
                    resp.body.append(d);
                });
                if (chunk_exceeded) {
                    return fail_body_limit("Backend chunked HTTP response body exceeds configured maximum byte limit.");
                }
                if (st == ChunkedDecoder::Status::Done) {
                    chunked_done = true;
                    break;
                }
                if (st == ChunkedDecoder::Status::Error) {
                    resp.error = "Invalid chunked encoding from backend.";
                    return resp;
                }
            } else {
                bool body_done = false;
                if (!append_nonchunked(slice, body_done)) {
                    return fail_body_limit("Backend HTTP response body exceeds configured maximum byte limit.");
                }
                if (body_done) {
                    break;
                }
            }
        }
    }

    if (cancel_token && cancel_token->is_cancelled()) {
        resp.cancelled = true;
        resp.error = "Request cancelled.";
        return resp;
    }
    if (!headers_parsed) {
        resp.error = "Backend closed connection before HTTP response.";
        return resp;
    }
    if (is_chunked && !chunked_done) {
        resp.error = "Truncated chunked HTTP response from backend.";
        return resp;
    }
    if (!is_chunked && content_length.has_value() && resp.body.size() < *content_length) {
        resp.error = "Truncated HTTP response body from backend.";
        return resp;
    }

    resp.ok = true;
    return resp;
}

bool loopback_http_stream_sse(
    uint16_t port,
    std::string_view path,
    int connect_timeout_ms,
    HttpCancelToken& cancel_token,
    const std::function<void(std::string_view)>& on_chunk,
    std::string& out_error,
    const std::function<void()>& on_stream_open
) {
    ScopedBoundSocket sock = connect_loopback(port, connect_timeout_ms, &cancel_token, out_error);
    if (!sock.valid()) {
        return false;
    }

    std::string req;
    req.append("GET ");
    req.append(path);
    req.append(" HTTP/1.1\r\nHost: 127.0.0.1:");
    req.append(std::to_string(port));
    req.append("\r\nAccept: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");

    if (!send_all(sock.get(), req)) {
        out_error = cancel_token.is_cancelled() ? "SSE stream closed." : "Failed sending SSE request.";
        return false;
    }

    std::string raw_hdr;
    bool headers_parsed = false;
    bool is_chunked = false;
    int status_code = 0;
    std::vector<std::pair<std::string, std::string>> headers;
    ChunkedDecoder chunked;

    std::vector<char> buf(65536u);
    for (;;) {
        const int n = ::recv(sock.get(), buf.data(), static_cast<int>(buf.size()), 0);
        if (n <= 0) {
            break;
        }
        if (!headers_parsed) {
            raw_hdr.append(buf.data(), static_cast<size_t>(n));
            const size_t hend = raw_hdr.find("\r\n\r\n");
            if (hend == std::string::npos) {
                if (raw_hdr.size() > 65536u) {
                    out_error = "SSE response header too large.";
                    return false;
                }
                continue;
            }
            if (!parse_http_headers(std::string_view(raw_hdr).substr(0, hend), status_code, headers)) {
                out_error = "Malformed SSE response header.";
                return false;
            }
            if (status_code != 200) {
                out_error = "SSE endpoint returned HTTP " + std::to_string(status_code);
                return false;
            }
            headers_parsed = true;
            for (const auto& [k, v] : headers) {
                if (k == "transfer-encoding" && to_lower_ascii(v).find("chunked") != std::string::npos) {
                    is_chunked = true;
                } else if (k == "content-type" && to_lower_ascii(v).find("text/event-stream") == std::string::npos) {
                    out_error = "SSE endpoint returned unexpected Content-Type: " + v;
                    return false;
                }
            }
            if (on_stream_open) {
                on_stream_open();
            }
            const std::string_view rem(raw_hdr.data() + hend + 4, raw_hdr.size() - (hend + 4));
            if (!rem.empty()) {
                if (is_chunked) {
                    const auto st = chunked.feed(rem, on_chunk);
                    if (st == ChunkedDecoder::Status::Error) {
                        out_error = "Invalid chunked encoding on SSE stream.";
                        return false;
                    }
                    if (st == ChunkedDecoder::Status::Done) break;
                } else {
                    on_chunk(rem);
                }
            }
            raw_hdr.clear();
        } else {
            const std::string_view slice(buf.data(), static_cast<size_t>(n));
            if (is_chunked) {
                const auto st = chunked.feed(slice, on_chunk);
                if (st == ChunkedDecoder::Status::Error) {
                    out_error = "Invalid chunked encoding on SSE stream.";
                    return false;
                }
                if (st == ChunkedDecoder::Status::Done) break;
            } else {
                on_chunk(slice);
            }
        }
    }

    return headers_parsed;
}

} // namespace cn::app
