#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

// Programs left running from the install, which keep the installer from replacing its files: the
// installer waits up to 10 minutes for every process whose executable lies under the install, or
// whose command line names `<install>\resources` (installer_scripts.inc, from updater.ts). The app
// checks only the executable part; the command-line part is left to the installer's own wait.
namespace cn::app::update {

struct RunningProcess {
    uint32_t pid = 0;
    std::filesystem::path executable;
};

// The processes of `running` that would keep the installer waiting: those whose executable lies
// under `install` (letter case and slash kind aside), but not this app (`own_pid`) and not its
// backend's job (`backend_processes`), which the app ends before the installer starts. A preview
// viewer is a child of a backend worker but leaves that job to outlive the app, so the job, not
// the parent, tells the backend's processes from a viewer.
std::vector<RunningProcess> programs_blocking_update(const std::vector<RunningProcess>& running,
                                                     const std::filesystem::path& install, uint32_t own_pid,
                                                     const std::vector<uint32_t>& backend_processes);

struct OpenProgram {
    // The executable's file name.
    std::string name;
    // The title of its first visible window with one, or empty.
    std::string window_title;
};

// What the user is told: which programs to close, then to choose Update now again.
std::string open_programs_message(const std::vector<OpenProgram>& programs);

// Throws with open_programs_message when a program other than this app and its backend's job runs
// from `install`, or when Windows does not list the processes. A process whose executable cannot
// be read is not counted: it is not one the user started from this install.
void refuse_update_while_programs_open(const std::filesystem::path& install,
                                       const std::vector<uint32_t>& backend_processes);

} // namespace cn::app::update
