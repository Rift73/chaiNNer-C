#pragma once

#include "update/install_records.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace cn::app::update {

// A process's start time as both installers record it (.NET ticks of its UTC start, as
// `(Get-Process -Id <pid>).StartTime.ToUniversalTime().Ticks` gives), or empty when it does not run.
std::string process_start_time(uint64_t pid);

// This process, as the records name it.
ProcessMark own_process_mark();

// What the update asks of the PC: the tests give their own, so no test starts PowerShell or reads
// another process.
struct UpdateHost {
    ProcessMark own;
    // Whether the process still runs; a mark without a start time never does.
    std::function<bool(const ProcessMark&)> is_running;
    // Throws, saying why, when the installer cannot run on this PC (a policy that stops PowerShell
    // scripts): runs the probe script as the installer would run, from the install.
    std::function<void(const std::filesystem::path& install)> probe_installer;
    // Starts the installer script, detached, to run once the process `wait_for` has ended; throws
    // when it does not start.
    std::function<void(const std::filesystem::path& script, uint64_t wait_for)> spawn_installer;
    // A problem the update works around (a leftover it cannot remove), for the log.
    std::function<void(std::string_view)> warn;
};

// The real PC: this process's mark, Windows' process list, PowerShell from the system folder.
// `warn` receives what the log should keep.
UpdateHost system_update_host(std::function<void(std::string_view)> warn);

} // namespace cn::app::update
