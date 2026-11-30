#pragma once

#include "update/release_source.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>

namespace cn::app {

// The integrated Python's archive (src/main/python/integratedPython.ts): where it is downloaded from,
// its SHA-256 and the interpreter's version.
struct PythonArchive {
    std::string url;
    std::string sha256;
    std::string version;
};

// The archive native/python-stack.lock.txt records, read from it by the build.
const PythonArchive& integrated_python_archive();

enum class PythonSetupStage : uint8_t {
    Download,
    Extract,
};

// The interpreter below the folder the archive is unpacked in: `<python_root>\python\python.exe`.
std::filesystem::path integrated_python_exe(const std::filesystem::path& python_root);

// What checking an interpreter found (version.ts checkPython and integratedPython.ts): it ran and is
// Python `version` or newer; it ran and is older (the only case in which it is replaced); or it did not run
// (could not start, took longer than 60 s, exited with an error, printed no version).
enum class PythonCheck : uint8_t {
    Usable,
    Older,
    DidNotRun,
};

// Held around the whole of a Python setup in `python_root` (the check, the leftovers' removal and the install), so
// that a second process or thread never removes or moves what the first is downloading, unpacking or replacing: a
// named mutex keyed on the folder's full path, which Windows releases when its holder ends. A holder may take it
// again. When another holds it, `waiting` is called once and the lock waits for it; throws when it cannot be made,
// or when `cancel` is set while it waits.
class PythonSetupLock {
public:
    PythonSetupLock(const std::filesystem::path& python_root, const std::function<void()>& waiting,
                    const std::atomic<bool>& cancel);
    PythonSetupLock(const PythonSetupLock&) = delete;
    PythonSetupLock& operator=(const PythonSetupLock&) = delete;
    ~PythonSetupLock();

private:
    void* mutex_ = nullptr;
};

// Runs `python_exe` with its standard library to read its version, which is compared to `version`.
PythonCheck check_python(const std::filesystem::path& python_exe, std::string_view version);

// Renames the interpreter's folder that a replacement cut off left aside back into place when no interpreter
// is in place, with the installed packages that had been moved into the unpacked folder; true when it did.
// Holds the PythonSetupLock of `python_root`. Throws when it cannot.
bool restore_set_aside_python(const std::filesystem::path& python_root);

// Removes what a setup cut off in `python_root` left: the download, the unpacked folder that was not
// renamed into place and, once an interpreter is in place, the folder set aside (restore_set_aside_python
// first). Holds the PythonSetupLock of `python_root`. Throws when it cannot.
void remove_python_setup_leftovers(const std::filesystem::path& python_root);

// Installs the integrated Python in `python_root`: removes the leftovers of an earlier setup, downloads
// `archive`, checks its SHA-256, unpacks it into a folder beside the interpreter's and, once `usable`
// accepts the unpacked interpreter, replaces the one there (missing or older): the old folder is renamed
// aside, the new one renamed into place (both tried 10 times 500 ms apart), and the old one removed only
// once `usable` accepts the new one in place; otherwise the old one is renamed back. When only python.exe is
// missing from a folder of `archive`'s minor version (its python3XY.dll is there), the folder's
// Lib\site-packages is moved into the new folder first, and back with the old one on a failure. A setup cut off at any
// point leaves no interpreter that looks whole, and the next remove_python_setup_leftovers puts it right.
// `progress` receives each stage's share done (0 to 1). Holds the PythonSetupLock of `python_root`. Throws, saying
// why, also when `cancel` is set.
void install_integrated_python(update::HttpSource& source, const std::filesystem::path& python_root,
                               const PythonArchive& archive,
                               const std::function<bool(const std::filesystem::path&)>& usable,
                               const std::function<void(PythonSetupStage, double)>& progress,
                               const std::atomic<bool>& cancel);

} // namespace cn::app
