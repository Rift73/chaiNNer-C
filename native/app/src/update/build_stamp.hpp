#pragma once

#include "update/release_rules.hpp"

#include <filesystem>

namespace cn::app::update {

// This program's fingerprint, embedded at build time (cmake/build_stamp.cmake). A program counts
// as packaged when its folder holds the release-files.txt a release ships.
BuildStamp current_build_stamp(const std::filesystem::path& install);

} // namespace cn::app::update
