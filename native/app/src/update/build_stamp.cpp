#include "update/build_stamp.hpp"

#include "update/install_files.hpp"
#include "update/install_records.hpp"

#include <string_view>

namespace cn::app::update {
namespace {

#include "build_stamp.inc"

// The value after `key` in kBuildStamp (which cmake/build_stamp.cmake writes with every key), up to
// the next space.
constexpr std::string_view stamp_value(std::string_view key) {
    const size_t start = kBuildStamp.find(key) + key.size();
    return kBuildStamp.substr(start, kBuildStamp.find(' ', start) - start);
}

constexpr std::string_view kBuildTree = stamp_value(" tree=");
constexpr std::string_view kBuildDate = stamp_value(" date=");
constexpr bool kBuildDirty = stamp_value(" dirty=") == "true";

} // namespace

BuildStamp current_build_stamp(const std::filesystem::path& install) {
    return {std::string(kBuildTree), std::string(kBuildDate), kBuildDirty,
            entry_exists(install / utf8_path(kReleaseFiles))};
}

} // namespace cn::app::update
