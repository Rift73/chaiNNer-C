#pragma once

#include "update/release_rules.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app::update {

inline constexpr std::string_view kGitHubApi = "https://api.github.com/repos/Rift73/chaiNNer-C";

struct HttpResponse {
    unsigned status = 0;
    std::string status_text;
    std::string body;
};

// HTTPS for the update (and any later download of the app's own): the tests give one that reads
// local files, so no test uses the network.
class HttpSource {
public:
    virtual ~HttpSource() = default;
    // A GET of `url` (GitHub's API) within `timeout_ms`; throws when no answer comes.
    virtual HttpResponse get(const std::string& url, unsigned timeout_ms) = 0;
    // Downloads `url`, following its redirects, into `file` (created or replaced); `progress` receives
    // 0 to 1 when the size is known. Throws when it fails or `cancel` is set.
    virtual void download(const std::string& url, const std::filesystem::path& file,
                          const std::function<void(double)>& progress, const std::atomic<bool>& cancel) = 0;
};

// A proxy as pip reads https_proxy (else all_proxy): host:port without scheme or path, its user and password
// percent-decoded, and no_proxy's hosts as WinHTTP's bypass list. Throws on a malformed percent escape.
struct NamedProxy {
    std::wstring server;
    std::wstring user;
    std::wstring password;
    std::wstring bypass;
};
std::optional<NamedProxy> read_named_proxy(std::string_view value, std::string_view no_proxy);

// WinHTTP with the system's proxy settings (automatic proxy), or the proxy https_proxy or all_proxy names.
std::unique_ptr<HttpSource> make_winhttp_source();

// The JSON GitHub answers at `url`; throws "Failed to fetch <url>: <status> <text>" on a status that
// is not 2xx, and when the answer is not JSON.
JsonValue fetch_json(HttpSource& source, const std::string& url, unsigned timeout_ms);

// GitHub's latest release of chaiNNer-C.
Release fetch_latest_release(HttpSource& source, unsigned timeout_ms);

// The start-up and Help menu check (github.ts getLatestVersionIfUpdateAvailable): the latest release
// and its tag's commit, within 5 s each; the release when it is an update for this build.
std::optional<GitHubRelease> latest_update_if_available(HttpSource& source, std::string_view version,
                                                        const BuildStamp& build);

} // namespace cn::app::update
