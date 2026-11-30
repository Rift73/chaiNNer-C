#pragma once

#include "update/staging.hpp"

#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace cn::app::update {

// Whether an installer holds the install's lock, or not, or what is wrong with a lock file no
// installer holds and that cannot be removed.
struct LockHeld {};
struct LockFree {};
struct LockProblem {
    std::string problem;
};
using LockState = std::variant<LockHeld, LockFree, LockProblem>;

LockState lock_state(const std::filesystem::path& install, const UpdateHost& host);

// Where each entry of the journal's plan stands in the install.
std::vector<EntryState> entry_states(const std::filesystem::path& install, const Journal& journal);

// What the start tells the user before the app ends (updater.ts UpdateMessage).
struct StartupNotice {
    enum class Action {
        // Shown, then the app ends.
        Quit,
        // Shown, then resume_update starts the installer again and the app ends.
        Resume,
        // Asked: "Keep this release" runs keep_this_release and the app starts; "Quit" ends it.
        AskKeep,
    };
    Action action = Action::Quit;
    std::string title;
    std::string text;
    // Resume: the line recorded for this start; AskKeep: the update's zip.
    std::string progress;
    std::string zip;
};

// Run at every start, before anything else: an update that did not finish keeps the app from
// starting on a half-swapped install. Nothing when the app may start (no journal: what an update
// left is cleared; a journal that is not whole while nothing was moved aside; an install that already
// holds the new release); the app then reports the result file. Otherwise the notice, and the app
// ends (or, for AskKeep with "Keep this release", starts).
std::optional<StartupNotice> check_unfinished_update(const InstallContext& context, const UpdateHost& host);

// After a Resume notice is closed: records this start in the journal, checks it for the installer
// and starts the installer. The installer starts the app again.
void resume_update(const InstallContext& context, const UpdateHost& host, const StartupNotice& notice);

// "Keep this release": removes what is left of the interrupted update and reports it as installed.
void keep_this_release(const InstallContext& context, const UpdateHost& host, const StartupNotice& notice);

// The buttons of an AskKeep notice, in order; the second is the default and the cancel.
inline constexpr const char* kKeepThisRelease = "Keep this release";
inline constexpr const char* kQuit = "Quit";

} // namespace cn::app::update
