#pragma once

#include "update/staging.hpp"

#include <filesystem>
#include <optional>

namespace cn::app {

// The install this program runs from: its folder, its file name and `<folder>\update-result.json`.
// Throws when the program's file name cannot be read.
update::InstallContext running_install_context(const std::filesystem::path& exe_dir);

// The first thing a start does, before any window or backend (src/main/main.ts): an update that did
// not finish is shown, resumed or kept. Nothing when the start goes on; else the exit code it ends
// with. A window session ends with 0 and goes on after "Keep this release"; a command-line run
// (`window_session` false) ends with 1 whenever the update stopped it, as a failed run does.
std::optional<int> pass_unfinished_update_gate(const std::filesystem::path& exe_dir, bool window_session);

} // namespace cn::app
