#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "update/startup_gate.hpp"

#include "atomic_file.hpp"
#include "update/install_files.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <stdexcept>

namespace cn::app::update {
namespace fs = std::filesystem;
namespace {

fs::path in(const fs::path& folder, std::string_view name) {
    return folder / utf8_path(name);
}

// Removes, at a start, a file or folder an update left; a failure is warned.
void remove_at_start(const UpdateHost& host, const fs::path& path) {
    try {
        remove_entry(path);
    } catch (const std::exception& error) {
        host.warn("Unable to remove " + path_utf8(path) + ", which an update left: " + error.what());
    }
}

void rename_entry(const fs::path& from, const fs::path& to) {
    if (!::MoveFileExW(cn::files::write_path(from).c_str(), cn::files::write_path(to).c_str(), 0)) {
        throw std::runtime_error(path_utf8(from) + " cannot be renamed to " + path_utf8(to) + " (Windows error "
                                 + std::to_string(::GetLastError()) + ")");
    }
}

// Removes what an update left in the install: its journal and files, .update-done, .update-new
// unless a running process stages there, the lock unless an installer holds it. An entry of
// .update-old goes when the install has its counterpart and is put back when it has none (with
// `delete_old`, all go: the new release is in place).
void clear_update(const fs::path& target, bool delete_old, const UpdateHost& host) {
    const std::optional<StagedList> list =
        entry_exists(in(target, kStagedList)) ? read_staged_list(target, host) : std::nullopt;
    const bool staging = list && list->owner.pid != host.own.pid && host.is_running(list->owner);
    const fs::path old = in(target, kUpdateOld);
    const fs::path done = in(target, kUpdateDone);
    // what a whole update replaced and could not rename away: renamed away now (renamed first, so a
    // removal cut short never leaves it unmarked), never put back
    if (entry_exists(in(old, kReplacedMark))) {
        remove_at_start(host, done);
        try {
            rename_entry(old, done);
        } catch (const std::exception& error) {
            host.warn(std::string("What the last update replaced cannot be removed yet: ") + error.what());
        }
    }
    if (entry_exists(old) && !entry_exists(in(old, kReplacedMark))) {
        for (const std::string& name : folder_entries(old)) {
            if (!delete_old && !entry_exists(in(target, name))) {
                try {
                    rename_entry(in(old, name), in(target, name));
                    host.warn("Put " + name + " back into " + path_utf8(target) + " from " + std::string(kUpdateOld) + ".");
                } catch (const std::exception& error) {
                    host.warn("Unable to put " + name + " back from " + std::string(kUpdateOld) + ": " + error.what());
                }
            }
        }
        remove_at_start(host, old);
    }
    std::vector<std::string> files{std::string(kUpdateDone), std::string(kInstalledList), std::string(kJournal),
                                   std::string(kJournal) + ".tmp", std::string(kNotice), std::string(kProbe),
                                   std::string(kProbeScript), "update-probe.sh", std::string(kInstallerScript),
                                   std::string(kInstallerRunner), "finish-update.sh"};
    if (!staging) {
        files.emplace_back(kUpdateNew);
        files.emplace_back(kStagedList);
        files.push_back(std::string(kStagedList) + ".tmp");
    }
    if (std::holds_alternative<LockFree>(lock_state(target, host))) files.emplace_back(kLock);
    for (const std::string& file : files) remove_at_start(host, in(target, file));
    remove_cut_download(target, host);
}

bool entry_is(const fs::path& base, const std::string& name, const std::vector<StagedFile>& recorded) {
    if (!entry_exists(in(base, name))) return false;
    const std::vector<StagedFile> actual = list_entry(base, name);
    const auto key = [](const StagedFile& file) {
        return file.path + "\t" + std::to_string(file.size) + "\t" + file.sha256;
    };
    std::set<std::string> want;
    for (const StagedFile& file : recorded) want.insert(key(file));
    return actual.size() == want.size()
        && std::all_of(actual.begin(), actual.end(), [&](const StagedFile& file) { return want.contains(key(file)); });
}

std::vector<StagedFile> files_of(const std::vector<StagedFile>& files, const std::string& name) {
    std::vector<StagedFile> found;
    for (const StagedFile& file : files) {
        if (file.path == name || file.path.starts_with(name + "/")) found.push_back(file);
    }
    return found;
}

// Whose copy of an entry a folder can be: none (-), the installed release's, the staged one's, or
// another. An entry the same in both releases is either copy, and the state decides which it is.
std::vector<std::string> whose(const fs::path& base, const std::string& name,
                               const std::optional<std::vector<StagedFile>>& old_copy,
                               const std::optional<std::vector<StagedFile>>& new_copy) {
    if (!entry_exists(in(base, name))) return {"-"};
    std::vector<std::string> could;
    if (old_copy && entry_is(base, name, *old_copy)) could.emplace_back("old");
    if (new_copy && entry_is(base, name, *new_copy)) could.emplace_back("new");
    if (could.empty()) could.emplace_back("other");
    return could;
}

// The states an update makes of an entry (whether the installed and the staged release have it;
// whose copy is in the install, in .update-old and in the staged release's folder), and where that
// leaves it. Forward and undo pass the same states.
const std::map<std::string, EntryState>& producible() {
    static const std::map<std::string, EntryState> states{
        {"11 old - new", EntryState::Start}, {"11 - old new", EntryState::Mid}, {"11 new old -", EntryState::End},
        {"10 old - -", EntryState::Start},   {"10 - old -", EntryState::End},   {"01 - - new", EntryState::Start},
        {"01 new - -", EntryState::End},
    };
    return states;
}

struct Staged {};
struct Producible {};
struct Unproven {
    std::string why;
};
using InstallProof = std::variant<Staged, Producible, Unproven>;

// Whether every entry of the update is in a state the update itself could have produced, byte for
// byte (updater.ts proveInstall). After the swap only the install itself counts.
InstallProof prove_install(const fs::path& target, const Journal& journal, bool swapped) {
    std::vector<StagedFile> installed;
    StagedList staged;
    try {
        installed = parse_staged_list(read_text_file(in(target, kInstalledList))).files;
        staged = parse_staged_list(read_text_file(in(target, kStagedList)));
    } catch (const std::exception& error) {
        return Unproven{std::string("the update's records of the two releases cannot be read (Error: ") + error.what() + ")"};
    }
    const fs::path old = in(target, kUpdateOld);
    const fs::path staged_root = target / utf8_path(journal.staged);
    std::vector<std::vector<std::string>> installs;
    std::vector<bool> other;
    for (const PlanEntry& entry : journal.entries) {
        const std::optional<std::vector<StagedFile>> was =
            entry.old_release ? std::optional(files_of(installed, entry.name)) : std::nullopt;
        const std::optional<std::vector<StagedFile>> will =
            entry.new_release ? std::optional(files_of(staged.files, entry.name)) : std::nullopt;
        const std::vector<std::string> install = whose(target, entry.name, was, will);
        installs.push_back(install);
        const auto has = [&](std::string_view copy) { return std::find(install.begin(), install.end(), copy) != install.end(); };
        if (swapped) {
            other.push_back(!has(entry.new_release ? "new" : "-"));
            continue;
        }
        const std::vector<std::string> aside = whose(old, entry.name, was, std::nullopt);
        const std::vector<std::string> next = whose(staged_root, entry.name, std::nullopt, will);
        const std::string kind = std::string(entry.old_release ? "1" : "0") + (entry.new_release ? "1" : "0");
        bool made = false;
        for (const std::string& i : install) {
            for (const std::string& o : aside) {
                for (const std::string& n : next) {
                    made = made || producible().contains(kind + " " + i + " " + o + " " + n);
                }
            }
        }
        other.push_back(!made);
    }
    // every entry of the staged release in the install, byte for byte (e.g. its zip unpacked by hand):
    // the update is in place, whatever else lies about
    bool all_new = true;
    for (size_t i = 0; i < journal.entries.size(); ++i) {
        if (journal.entries[i].new_release
            && std::find(installs[i].begin(), installs[i].end(), "new") == installs[i].end()) {
            all_new = false;
        }
    }
    if (all_new) return Staged{};
    std::vector<std::string> changed;
    for (size_t i = 0; i < journal.entries.size(); ++i) {
        if (other[i]) changed.push_back(journal.entries[i].name);
    }
    if (!changed.empty()) {
        std::string names;
        for (const std::string& name : changed) names += (names.empty() ? "" : ", ") + name;
        return Unproven{names + (changed.size() == 1u ? " is" : " are") + " neither the update's nor either release's"};
    }
    return Producible{};
}

} // namespace

LockState lock_state(const fs::path& install, const UpdateHost& host) {
    const fs::path lock = in(install, kLock);
    if (!entry_exists(lock)) return LockFree{};
    // an installer holds it open with no sharing
    const HANDLE handle = ::CreateFileW(cn::files::write_path(lock).c_str(), GENERIC_READ | GENERIC_WRITE,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle != INVALID_HANDLE_VALUE) {
        ::CloseHandle(handle);
        return LockFree{};
    }
    const DWORD code = ::GetLastError();
    if (code == ERROR_SHARING_VIOLATION) return LockHeld{};
    host.warn(path_utf8(lock) + " cannot be opened, and no installer holds it (Windows error " + std::to_string(code) + ")");
    try {
        remove_entry(lock);
        return LockFree{};
    } catch (const std::exception& error) {
        return LockProblem{path_utf8(lock) + " is left from an update and cannot be removed (Error: " + error.what()
                           + "). Delete it, then start chaiNNer-C again."};
    }
}

std::vector<EntryState> entry_states(const fs::path& install, const Journal& journal) {
    std::vector<EntryState> states;
    for (const PlanEntry& entry : journal.entries) {
        states.push_back(entry_state(entry, entry_exists(in(install, entry.name)),
                                     entry_exists(install / utf8_path(kUpdateOld) / utf8_path(entry.name)),
                                     entry_exists(install / utf8_path(journal.staged) / utf8_path(entry.name))));
    }
    return states;
}

std::optional<StartupNotice> check_unfinished_update(const InstallContext& context, const UpdateHost& host) {
    const fs::path& target = context.install;
    const std::string target_text = path_utf8(target);
    const fs::path journal_file = in(target, kJournal);
    const StartupNotice running{StartupNotice::Action::Quit, "chaiNNer-C is being updated",
                                "An update is being installed into " + target_text
                                    + ". Start chaiNNer-C again once it has finished.",
                                {}, {}};
    const LockState lock = lock_state(target, host);
    if (std::holds_alternative<LockHeld>(lock)) return running;
    if (const auto* problem = std::get_if<LockProblem>(&lock)) {
        return StartupNotice{StartupNotice::Action::Quit, "The update lock is in the way", problem->problem, {}, {}};
    }
    if (!entry_exists(journal_file)) {
        clear_update(target, false, host);
        return std::nullopt;
    }
    Journal journal;
    try {
        journal = parse_journal(read_text_file(journal_file));
    } catch (const std::exception& error) {
        if (entry_exists(in(target, kUpdateOld))) {
            return StartupNotice{StartupNotice::Action::Quit, "The update did not finish",
                                 std::string("Error: ") + error.what() + "\n\n" + finish_steps(target_text, ""), {}, {}};
        }
        clear_update(target, false, host);
        write_update_result(context.result,
                            {false, "", "An update was cut short before it changed anything, so chaiNNer-C is as it was.", ""});
        return std::nullopt;
    }
    if (journal.app.pid != host.own.pid && host.is_running(journal.app)) return running;
    // before any resume or undo: the install, by digest, as the update could have left it
    const InstallProof proof = prove_install(target, journal, journal.swapped);
    if (std::holds_alternative<Staged>(proof)) {
        clear_update(target, true, host);
        write_update_result(context.result, {true, journal.release, "", journal.zip});
        return std::nullopt;
    }
    if (const auto* unproven = std::get_if<Unproven>(&proof)) {
        // Neither release can be completed from such a state, and only the user knows what the
        // install now holds: asked, never kept, resumed or undone by itself. Quit leaves everything
        // as found, so the question comes back at the next start.
        return StartupNotice{
            StartupNotice::Action::AskKeep,
            "The install was changed during an update",
            "An update to " + journal.release + " was interrupted, and " + target_text
                + " was changed since by something other than the update (" + unproven->why
                + "): another release unpacked over it, completely or not, or files changed or removed. chaiNNer-C "
                  "cannot tell which release it now holds, or whether it is whole.\n\nChoose \"Keep this release\" "
                  "if you unpacked a release's zip over that folder completely: what is left of the interrupted "
                  "update is removed, and chaiNNer-C starts. If chaiNNer-C does not start after this, unpack the "
                  "release's zip again, completely. Otherwise choose \"Quit\", unpack the release's zip again, "
                  "completely, over that folder, and start chaiNNer-C.",
            {},
            journal.zip,
        };
    }
    const std::string steps = finish_steps(target_text, journal.zip);
    if (!entry_exists(in(target, kInstallerScript))) {
        return StartupNotice{StartupNotice::Action::Quit, "The update did not finish",
                             "The update's installer is missing from " + target_text + ".\n\n" + steps, {}, {}};
    }
    std::string progress = journal.undo ? "undo:" : "forward:";
    const std::vector<EntryState> states = entry_states(target, journal);
    for (size_t i = 0; i < states.size(); ++i) {
        progress += (i == 0 ? "" : ",") + std::string(entry_state_name(states[i]));
    }
    // an installer that was started and never ran (nothing written since): not started again; one
    // that stopped and said why (failed) is, as often as the install still proves
    if (!journal.resumes.empty() && journal.resumes.back() == progress && !journal.failed_since_resume) {
        return StartupNotice{StartupNotice::Action::Quit, "The update did not finish",
                             "The update to " + journal.release
                                 + " could not be finished: the last attempt changed nothing.\n\n" + steps,
                             {}, {}};
    }
    return StartupNotice{
        StartupNotice::Action::Resume,
        "Finishing the update",
        // a recorded failure may come back: the way by hand, should this attempt stop too
        !journal.failed
            ? "The update to " + journal.release
                  + " was cut short. chaiNNer-C finishes it once you close this message, and starts again by itself."
            : "The update to " + journal.release + " did not finish: the last attempt stopped (" + *journal.failed
                  + "). chaiNNer-C tries again once you close this message, and starts again by itself.\n\nIf it "
                    "stops again: "
                  + steps,
        progress,
        journal.zip,
    };
}

void resume_update(const InstallContext& context, const UpdateHost& host, const StartupNotice& notice) {
    append_text_file(in(context.install, kJournal), "resume\t" + notice.progress + "\nchecked\n");
    host.spawn_installer(in(context.install, kInstallerScript), host.own.pid);
}

void keep_this_release(const InstallContext& context, const UpdateHost& host, const StartupNotice& notice) {
    clear_update(context.install, true, host);
    write_update_result(context.result, {true, "the release unpacked by hand", "", notice.zip});
}

} // namespace cn::app::update
