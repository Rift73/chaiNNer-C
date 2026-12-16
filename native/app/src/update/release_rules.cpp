#include "update/release_rules.hpp"

#include <cctype>
#include <stdexcept>

namespace cn::app::update {
namespace {

std::string string_field(const JsonValue& object, std::string_view key) {
    const JsonValue* value = object.find(key);
    return value != nullptr && value->is_string() ? value->as_string() : std::string{};
}

bool is_digit(char c) {
    return c >= '0' && c <= '9';
}

// The digits at `pos` (at most 16, as semver.coerce reads them), advancing `pos`.
std::optional<uint64_t> read_number(std::string_view text, size_t& pos) {
    const size_t start = pos;
    uint64_t value = 0;
    while (pos < text.size() && is_digit(text[pos]) && pos - start < 16u) {
        value = value * 10u + static_cast<uint64_t>(text[pos] - '0');
        ++pos;
    }
    if (pos == start) return std::nullopt;
    return value;
}

// Days from 1970-01-01 to the civil date (proleptic Gregorian).
int64_t days_from_civil(int64_t y, int64_t m, int64_t d) {
    y -= m <= 2 ? 1 : 0;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const int64_t yoe = y - era * 400;
    const int64_t doy = (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const int64_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

std::optional<int> fixed_digits(std::string_view text, size_t pos, size_t count) {
    if (pos + count > text.size()) return std::nullopt;
    int value = 0;
    for (size_t i = pos; i < pos + count; ++i) {
        if (!is_digit(text[i])) return std::nullopt;
        value = value * 10 + (text[i] - '0');
    }
    return value;
}

} // namespace

Release parse_release(const JsonValue& json) {
    if (!json.is_object()) {
        throw std::runtime_error("GitHub's answer is not a release.");
    }
    Release release;
    release.tag_name = string_field(json, "tag_name");
    release.name = string_field(json, "name");
    release.html_url = string_field(json, "html_url");
    if (release.tag_name.empty()) {
        throw std::runtime_error("GitHub's answer is not a release: it has no tag_name.");
    }
    if (const JsonValue* assets = json.find("assets"); assets != nullptr && assets->is_array()) {
        for (const JsonValue& item : assets->as_array()) {
            if (!item.is_object()) continue;
            ReleaseAsset asset;
            asset.name = string_field(item, "name");
            const JsonValue* size = item.find("size");
            asset.size = size != nullptr && size->is_number() ? static_cast<uint64_t>(size->as_int64()) : 0u;
            asset.digest = string_field(item, "digest");
            asset.browser_download_url = string_field(item, "browser_download_url");
            release.assets.push_back(std::move(asset));
        }
    }
    return release;
}

const ReleaseAsset& find_release_asset(const Release& release, Platform platform, std::string_view arch) {
    const std::string_view suffix = platform == Platform::Windows ? "-win-x64.zip"
        : platform == Platform::Linux                             ? "-linux-x64.zip"
                                                                  : "";
    if (!suffix.empty() && arch == "x64") {
        for (const ReleaseAsset& asset : release.assets) {
            if (asset.name.ends_with(suffix)) return asset;
        }
    }
    const char* name = platform == Platform::Windows ? "win32" : platform == Platform::Linux ? "linux" : "darwin";
    throw std::runtime_error(release.tag_name + " has no zip for " + name + " " + std::string(arch) + ".");
}

std::string expected_sha256(const ReleaseAsset& asset) {
    const std::string& digest = asset.digest;
    constexpr std::string_view kPrefix = "sha256:";
    bool ok = digest.size() == kPrefix.size() + 64u;
    std::string hex;
    for (size_t i = 0; ok && i < kPrefix.size(); ++i) {
        ok = std::tolower(static_cast<unsigned char>(digest[i])) == kPrefix[i];
    }
    for (size_t i = kPrefix.size(); ok && i < digest.size(); ++i) {
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(digest[i])));
        ok = is_digit(c) || (c >= 'a' && c <= 'f');
        hex += c;
    }
    if (!ok) {
        throw std::runtime_error("GitHub reports no SHA-256 for " + asset.name + ", so it cannot be checked.");
    }
    return hex;
}

std::string Version::text() const {
    return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
}

Version parse_version(std::string_view text) {
    for (size_t pos = 0; pos < text.size(); ++pos) {
        if (!is_digit(text[pos]) || (pos > 0 && is_digit(text[pos - 1]))) continue;
        size_t at = pos;
        Version version;
        version.major = *read_number(text, at);
        if (at < text.size() && is_digit(text[at])) continue;
        uint64_t* parts[] = {&version.minor, &version.patch};
        for (uint64_t* part : parts) {
            size_t next = at + 1u;
            if (at >= text.size() || text[at] != '.') break;
            const auto number = read_number(text, next);
            if (!number || (next < text.size() && is_digit(text[next]))) break;
            *part = *number;
            at = next;
        }
        return version;
    }
    throw std::runtime_error("Invalid version '" + std::string(text) + "'");
}

std::string build_description(const BuildStamp& build) {
    std::string text = build.tree.empty() || build.date.empty() ? "build made outside git"
                                                                : "build " + build.tree.substr(0, 12) + " of " + build.date;
    if (build.dirty) text += ", with uncommitted changes";
    if (!build.packaged) text += ", not a packaged release";
    return text;
}

bool is_development_build(const BuildStamp& build) {
    return !build.packaged || build.dirty || build.tree.empty() || build.date.empty();
}

std::optional<int64_t> parse_instant_ms(std::string_view text) {
    const auto year = fixed_digits(text, 0, 4);
    const auto month = fixed_digits(text, 5, 2);
    const auto day = fixed_digits(text, 8, 2);
    const auto hour = fixed_digits(text, 11, 2);
    const auto minute = fixed_digits(text, 14, 2);
    const auto second = fixed_digits(text, 17, 2);
    if (!year || !month || !day || !hour || !minute || !second || text[4] != '-' || text[7] != '-'
        || text[10] != 'T' || text[13] != ':' || text[16] != ':' || *month < 1 || *month > 12 || *day < 1
        || *day > 31 || *hour > 24 || *minute > 59 || *second > 59) {
        return std::nullopt;
    }
    size_t pos = 19;
    int64_t millis = 0;
    if (pos < text.size() && text[pos] == '.') {
        ++pos;
        int64_t scale = 100;
        const size_t start = pos;
        while (pos < text.size() && is_digit(text[pos])) {
            millis += (text[pos] - '0') * scale;
            scale /= 10;
            ++pos;
        }
        if (pos == start) return std::nullopt;
    }
    int64_t offset_minutes = 0;
    if (pos < text.size() && text[pos] == 'Z') {
        ++pos;
    } else if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) {
        const auto off_hour = fixed_digits(text, pos + 1, 2);
        const auto off_minute = fixed_digits(text, pos + 4, 2);
        if (!off_hour || !off_minute || text[pos + 3] != ':') return std::nullopt;
        offset_minutes = (*off_hour * 60 + *off_minute) * (text[pos] == '+' ? 1 : -1);
        pos += 6;
    } else {
        return std::nullopt;
    }
    if (pos != text.size()) return std::nullopt;
    const int64_t days = days_from_civil(*year, *month, *day);
    const int64_t seconds = ((days * 24 + *hour) * 60 + *minute - offset_minutes) * 60 + *second;
    return seconds * 1000 + millis;
}

bool is_update_available(const GitHubRelease& release, std::string_view version, const BuildStamp& build) {
    const Version current = parse_version(version);
    try {
        if (parse_version(release.version) > current) return true;
    } catch (const std::runtime_error&) {
        // versionGt: a release whose version cannot be read is not newer
        return false;
    }
    const auto released = parse_instant_ms(release.date);
    const auto built = parse_instant_ms(build.date);
    return !is_development_build(build) && release.version == current.text() && release.tree != build.tree
        && released && built && *released > *built;
}

std::string update_key(const GitHubRelease& release) {
    return release.version + "@" + release.tree;
}

std::string release_title(const GitHubRelease& release, std::string_view version) {
    return release.version == parse_version(version).text()
        ? release.name + ", re-released " + release.date.substr(0, 10)
        : release.name;
}

GitHubRelease github_release(const Release& latest, const JsonValue& tag_commit) {
    const JsonValue* commit = tag_commit.is_object() ? tag_commit.find("commit") : nullptr;
    const JsonValue* committer = commit != nullptr && commit->is_object() ? commit->find("committer") : nullptr;
    const JsonValue* date = committer != nullptr && committer->is_object() ? committer->find("date") : nullptr;
    if (date == nullptr || !date->is_string() || date->as_string().empty()) {
        throw std::runtime_error("The commit of " + latest.tag_name + " has no date");
    }
    const JsonValue* tree = commit->find("tree");
    const JsonValue* sha = tree != nullptr && tree->is_object() ? tree->find("sha") : nullptr;
    if (sha == nullptr || !sha->is_string()) {
        throw std::runtime_error("The commit of " + latest.tag_name + " has no tree");
    }
    GitHubRelease release;
    release.version = parse_version(latest.tag_name).text();
    release.name = latest.name.empty() ? latest.tag_name : latest.name;
    release.url = latest.html_url;
    release.tree = sha->as_string();
    release.date = date->as_string();
    return release;
}

} // namespace cn::app::update
