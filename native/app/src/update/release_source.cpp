#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>

#include "update/release_source.hpp"

#include "atomic_file.hpp"
#include "update/install_files.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

struct InternetCloser {
    void operator()(HINTERNET handle) const noexcept { ::WinHttpCloseHandle(handle); }
};
using Internet = std::unique_ptr<void, InternetCloser>;

std::wstring wide(std::string_view text) {
    return utf8_path(text).native();
}

[[noreturn]] void http_failure(std::string_view what, const std::string& url) {
    throw std::runtime_error(std::string(what) + " " + url + " (Windows error " + std::to_string(::GetLastError()) + ").");
}

std::string environment(const wchar_t* name) {
    wchar_t* value = nullptr;
    size_t length = 0;
    if (_wdupenv_s(&value, &length, name) != 0 || value == nullptr) return {};
    const std::string text = path_utf8(fs::path(value));
    std::free(value);
    return text;
}

// decodeURIComponent: %XX escapes are bytes of UTF-8 text.
std::wstring percent_decoded(std::string_view text) {
    std::string bytes;
    for (size_t i = 0; i < text.size(); ++i) {
        if (text[i] != '%') {
            bytes += text[i];
            continue;
        }
        const auto digit = [&](size_t at) -> int {
            if (at >= text.size()) return -1;
            const char c = text[at];
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        const int high = digit(i + 1u);
        const int low = digit(i + 2u);
        if (high < 0 || low < 0) throw std::runtime_error("The proxy's user or password has a malformed % escape.");
        bytes += static_cast<char>(high * 16 + low);
        i += 2u;
    }
    return wide(bytes);
}

std::optional<NamedProxy> environment_proxy() {
    // Windows reads environment variable names in any case, as pip's lower-case then upper-case lookup.
    std::string value = environment(L"https_proxy");
    if (value.empty()) value = environment(L"all_proxy");
    return read_named_proxy(value, environment(L"no_proxy"));
}

class WinHttpSource final : public HttpSource {
public:
    WinHttpSource() : proxy_(environment_proxy()) {
        const HINTERNET session = proxy_
            ? ::WinHttpOpen(L"chaiNNer-C", WINHTTP_ACCESS_TYPE_NAMED_PROXY, proxy_->server.c_str(),
                            proxy_->bypass.empty() ? WINHTTP_NO_PROXY_BYPASS : proxy_->bypass.c_str(), 0)
            : ::WinHttpOpen(L"chaiNNer-C", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                            WINHTTP_NO_PROXY_BYPASS, 0);
        if (session == nullptr) http_failure("WinHTTP cannot start for", "https");
        session_.reset(session);
    }

    HttpResponse get(const std::string& url, unsigned timeout_ms) override {
        const Internet request = open(url, timeout_ms, L"Accept: application/vnd.github+json\r\n");
        HttpResponse response = status_of(request.get(), url);
        response.body = read_body(request.get(), url, nullptr, [](uint64_t, uint64_t) {});
        return response;
    }

    void download(const std::string& url, const fs::path& file, const std::function<void(double)>& progress,
                  const std::atomic<bool>& cancel) override {
        const Internet request = open(url, 60'000, nullptr);
        const HttpResponse response = status_of(request.get(), url);
        if (response.status < 200 || response.status >= 300) {
            throw std::runtime_error("Failed to download " + url + ": " + std::to_string(response.status) + " "
                                     + response.status_text);
        }
        const HANDLE raw = ::CreateFileW(cn::files::write_path(file).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
        if (raw == INVALID_HANDLE_VALUE) http_failure("Cannot create " + path_utf8(file) + " for", url);
        struct FileCloser {
            HANDLE file;
            ~FileCloser() { ::CloseHandle(file); }
        } closer{raw};
        read_body(request.get(), url, &cancel, [&](uint64_t done, uint64_t total) {
            if (total > 0) progress(static_cast<double>(done) / static_cast<double>(total));
        }, raw);
    }

private:
    Internet open(const std::string& url, unsigned timeout_ms, const wchar_t* headers) {
        const std::wstring wide_url = wide(url);
        URL_COMPONENTS parts{};
        parts.dwStructSize = sizeof(parts);
        parts.dwHostNameLength = static_cast<DWORD>(-1);
        parts.dwUrlPathLength = static_cast<DWORD>(-1);
        parts.dwExtraInfoLength = static_cast<DWORD>(-1);
        if (!::WinHttpCrackUrl(wide_url.c_str(), 0, 0, &parts) || parts.nScheme != INTERNET_SCHEME_HTTPS) {
            throw std::runtime_error("Not an HTTPS address: " + url);
        }
        const std::wstring host(parts.lpszHostName, parts.dwHostNameLength);
        const std::wstring path = std::wstring(parts.lpszUrlPath, parts.dwUrlPathLength)
            + std::wstring(parts.lpszExtraInfo, parts.dwExtraInfoLength);
        const int timeout = static_cast<int>(timeout_ms);
        if (!::WinHttpSetTimeouts(session_.get(), timeout, timeout, timeout, timeout)) http_failure("Cannot time", url);
        connection_.reset(::WinHttpConnect(session_.get(), host.c_str(), parts.nPort, 0));
        if (!connection_) http_failure("Cannot connect to", url);
        Internet request(::WinHttpOpenRequest(connection_.get(), L"GET", path.c_str(), nullptr, WINHTTP_NO_REFERER,
                                              WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
        if (!request) http_failure("Cannot request", url);
        if (proxy_ && !proxy_->user.empty()) {
            if (!::WinHttpSetOption(request.get(), WINHTTP_OPTION_PROXY_USERNAME, proxy_->user.data(),
                                    static_cast<DWORD>(proxy_->user.size()))
                || !::WinHttpSetOption(request.get(), WINHTTP_OPTION_PROXY_PASSWORD, proxy_->password.data(),
                                       static_cast<DWORD>(proxy_->password.size()))) {
                http_failure("Cannot give the proxy's user for", url);
            }
        }
        if (!::WinHttpSendRequest(request.get(), headers == nullptr ? WINHTTP_NO_ADDITIONAL_HEADERS : headers,
                                  headers == nullptr ? 0 : static_cast<DWORD>(-1L), WINHTTP_NO_REQUEST_DATA, 0, 0, 0)
            || !::WinHttpReceiveResponse(request.get(), nullptr)) {
            http_failure("Failed to fetch", url);
        }
        return request;
    }

    static HttpResponse status_of(HINTERNET request, const std::string& url) {
        HttpResponse response;
        DWORD status = 0;
        DWORD size = sizeof(status);
        if (!::WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                                   WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX)) {
            http_failure("No status from", url);
        }
        response.status = status;
        std::array<wchar_t, 256> text{};
        DWORD text_size = static_cast<DWORD>(text.size() * sizeof(wchar_t));
        if (::WinHttpQueryHeaders(request, WINHTTP_QUERY_STATUS_TEXT, WINHTTP_HEADER_NAME_BY_INDEX, text.data(),
                                  &text_size, WINHTTP_NO_HEADER_INDEX)) {
            response.status_text = path_utf8(fs::path(std::wstring(text.data(), text_size / sizeof(wchar_t))));
        }
        return response;
    }

    // The body: into `file` when given, else returned.
    static std::string read_body(HINTERNET request, const std::string& url, const std::atomic<bool>* cancel,
                                 const std::function<void(uint64_t, uint64_t)>& progress, HANDLE file = nullptr) {
        uint64_t total = 0;
        std::array<wchar_t, 32> length{};
        DWORD length_size = static_cast<DWORD>(length.size() * sizeof(wchar_t));
        if (::WinHttpQueryHeaders(request, WINHTTP_QUERY_CONTENT_LENGTH, WINHTTP_HEADER_NAME_BY_INDEX, length.data(),
                                  &length_size, WINHTTP_NO_HEADER_INDEX)) {
            total = std::wcstoull(length.data(), nullptr, 10);
        }
        std::string body;
        std::vector<char> buffer(1u << 16);
        uint64_t done = 0;
        while (true) {
            if (cancel != nullptr && cancel->load()) throw std::runtime_error("The download was cancelled.");
            DWORD read = 0;
            if (!::WinHttpReadData(request, buffer.data(), static_cast<DWORD>(buffer.size()), &read)) {
                http_failure("The download stopped from", url);
            }
            if (read == 0) break;
            if (file != nullptr) {
                DWORD written = 0;
                if (!::WriteFile(file, buffer.data(), read, &written, nullptr) || written != read) {
                    http_failure("Cannot write the download of", url);
                }
            } else {
                body.append(buffer.data(), read);
            }
            done += read;
            progress(done, total);
        }
        if (total > 0 && done != total) {
            throw std::runtime_error("The download of " + url + " ended early.");
        }
        return body;
    }

    std::optional<NamedProxy> proxy_;
    Internet session_;
    Internet connection_;
};

// encodeURIComponent
std::string encode_component(std::string_view text) {
    constexpr char kHex[] = "0123456789ABCDEF";
    std::string encoded;
    for (const char c : text) {
        const auto byte = static_cast<unsigned char>(c);
        if ((byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || (byte >= '0' && byte <= '9')
            || std::string_view("-_.!~*'()").find(c) != std::string_view::npos) {
            encoded += c;
        } else {
            encoded += '%';
            encoded += kHex[byte >> 4u];
            encoded += kHex[byte & 0x0fu];
        }
    }
    return encoded;
}

} // namespace

std::optional<NamedProxy> read_named_proxy(std::string_view value, std::string_view no_proxy) {
    if (value.empty()) return std::nullopt;
    if (const size_t scheme = value.find("://"); scheme != std::string_view::npos) value.remove_prefix(scheme + 3u);
    // The URL's authority ends at its path, query or fragment.
    value = value.substr(0, value.find_first_of("/?#"));
    NamedProxy proxy;
    if (const size_t at = value.rfind('@'); at != std::string_view::npos) {
        const std::string_view credentials = value.substr(0, at);
        const size_t colon = credentials.find(':');
        proxy.user = percent_decoded(credentials.substr(0, colon));
        if (colon != std::string_view::npos) proxy.password = percent_decoded(credentials.substr(colon + 1u));
        value.remove_prefix(at + 1u);
    }
    proxy.server = wide(value);
    // Chromium's bypass rules are separated by commas, WinHTTP's by semicolons.
    for (size_t start = 0; start <= no_proxy.size();) {
        const size_t end = std::min(no_proxy.find(',', start), no_proxy.size());
        std::string_view host = no_proxy.substr(start, end - start);
        while (!host.empty() && host.front() == ' ') host.remove_prefix(1);
        while (!host.empty() && host.back() == ' ') host.remove_suffix(1);
        if (!host.empty()) proxy.bypass += (proxy.bypass.empty() ? L"" : L";") + wide(host);
        start = end + 1u;
    }
    return proxy;
}

std::unique_ptr<HttpSource> make_winhttp_source() {
    return std::make_unique<WinHttpSource>();
}

JsonValue fetch_json(HttpSource& source, const std::string& url, unsigned timeout_ms) {
    const HttpResponse response = source.get(url, timeout_ms);
    if (response.status < 200 || response.status >= 300) {
        throw std::runtime_error("Failed to fetch " + url + ": " + std::to_string(response.status) + " "
                                 + response.status_text);
    }
    JsonParseResult parsed = parse_json(response.body);
    if (!parsed.ok) throw std::runtime_error("GitHub's answer from " + url + " is not JSON: " + parsed.error);
    return std::move(parsed.value);
}

Release fetch_latest_release(HttpSource& source, unsigned timeout_ms) {
    return parse_release(fetch_json(source, std::string(kGitHubApi) + "/releases/latest", timeout_ms));
}

std::optional<GitHubRelease> latest_update_if_available(HttpSource& source, std::string_view version,
                                                        const BuildStamp& build) {
    const Release latest = fetch_latest_release(source, 5000);
    const JsonValue commit = fetch_json(source, std::string(kGitHubApi) + "/commits/" + encode_component(latest.tag_name), 5000);
    GitHubRelease release = github_release(latest, commit);
    if (!is_update_available(release, version, build)) return std::nullopt;
    return release;
}

} // namespace cn::app::update
