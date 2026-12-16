#pragma once

#include "core/json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app::update {

// The fields of a GitHub release asset the update reads (src/main/updater.ts ReleaseAsset).
struct ReleaseAsset {
    std::string name;
    uint64_t size = 0;
    std::string digest;
    std::string browser_download_url;
};

// GitHub's latest release, as the update reads it (updater.ts Release).
struct Release {
    std::string tag_name;
    std::string name;
    std::string html_url;
    std::vector<ReleaseAsset> assets;
};

// Reads GitHub's JSON of a release; throws when it is not one.
Release parse_release(const JsonValue& json);

// The platforms the releases have a zip for; other platforms have none.
enum class Platform { Windows, Linux, Other };

// The release's zip for this platform and architecture; throws "<tag> has no zip for <platform> <arch>.".
const ReleaseAsset& find_release_asset(const Release& release, Platform platform, std::string_view arch);

// The SHA-256 GitHub reports for an asset, as lowercase hex; throws when it reports none.
std::string expected_sha256(const ReleaseAsset& asset);

// A version as semver.coerce reads one: the first "N[.N[.N]]" in the text, missing parts 0.
struct Version {
    uint64_t major = 0;
    uint64_t minor = 0;
    uint64_t patch = 0;

    std::string text() const;
    auto operator<=>(const Version&) const = default;
};

// Throws "Invalid version '<text>'" when the text holds no number.
Version parse_version(std::string_view text);

// The build's fingerprint (src/common/version.ts BuildInfo): a re-release keeps its tag, so its
// git tree and commit date tell it apart. A build made outside git has empty values.
struct BuildStamp {
    std::string tree;
    std::string date;
    bool dirty = false;
    bool packaged = false;
};

// How the app log names this build: "build <first 12 of the tree> of <date>" ("build made outside
// git" when the tree or date is empty), then ", with uncommitted changes" and ", not a packaged
// release" where they apply.
std::string build_description(const BuildStamp& build);

// Not packaged, built with uncommitted changes or outside git: no automatic update check.
bool is_development_build(const BuildStamp& build);

// An ISO 8601 instant ("2026-10-16T12:00:00+08:00", "...Z", optional fractions) in UTC
// milliseconds, or nothing when it is not one.
std::optional<int64_t> parse_instant_ms(std::string_view text);

// The latest release and the tree and date of the commit its tag points to (github.ts GitHubRelease).
struct GitHubRelease {
    std::string version;
    std::string name;
    std::string url;
    std::string tree;
    std::string date;
};

// Releases are re-released under the same tag, so the same version is an update when its tree
// differs and it was committed later. A development build's tree means nothing: newer versions only.
bool is_update_available(const GitHubRelease& release, std::string_view version, const BuildStamp& build);

// "Don't show again for this release" stores this key: ignoring one re-release keeps the next.
std::string update_key(const GitHubRelease& release);

std::string release_title(const GitHubRelease& release, std::string_view version);

// The release found from GitHub's latest release and its tag's commit JSON; throws when the commit
// has no date or the tag is no version.
GitHubRelease github_release(const Release& latest, const JsonValue& tag_commit);

} // namespace cn::app::update
