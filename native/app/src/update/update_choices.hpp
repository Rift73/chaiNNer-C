#pragma once

#include "core/settings.hpp"
#include "update/release_rules.hpp"

#include <string_view>

// What the user chose about the update check, read from and written to the settings as the
// Electron interface keeps them (src/renderer/components/Header/AppInfo.tsx).
namespace cn::app::update {

// `settings.storage` key of "Don't show again for this release" (useStored('ignored-update')): it
// holds update_key of the release last ignored.
inline constexpr std::string_view kIgnoredUpdateKey = "ignored-update";

// The automatic check about 10 s after the window is ready: only when "check for updates on
// start-up" is on and this is a release build.
bool checks_at_start(bool check_for_updates_on_startup, const BuildStamp& build);

// Whether the user chose not to be shown this release again; the Help menu's check shows it anyway.
bool is_update_ignored(const ChainnerSettings& settings, const GitHubRelease& release);

// "Don't show again for this release".
void ignore_update(ChainnerSettings& settings, const GitHubRelease& release);

} // namespace cn::app::update
