#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "backend/python_setup.hpp"

#include "atomic_file.hpp"
#include "core/hash_base64.hpp"
#include "update/install_files.hpp"
#include "update/tar_reader.hpp"

#include <array>
#include <charconv>
#include <memory>
#include <stdexcept>
#include <vector>

namespace cn::app {
namespace fs = std::filesystem;
namespace {

// kPythonVersion, kPythonArchiveUrl and kPythonArchiveSha256, from native/python-stack.lock.txt
#include "python_archive.inc"

// Beside the interpreter's folder, in the folder the archive is unpacked in.
constexpr std::wstring_view kDownloadName = L"python-download.tar.gz";
constexpr std::wstring_view kUnpackingName = L"python-unpacking";
// The interpreter's folder while a new one replaces it.
constexpr std::wstring_view kSetAsideName = L"python-old";
// The setup steps that are not cancelled wait for another setup without a limit.
const std::atomic<bool> kNeverCancelled{false};

struct HandleCloser {
    void operator()(HANDLE handle) const noexcept { ::CloseHandle(handle); }
};
using Handle = std::unique_ptr<void, HandleCloser>;

// "3.14.8" as its three numbers; false when it is not that form.
bool parse_version(std::string_view text, std::array<unsigned, 3>& out) {
    const char* at = text.data();
    const char* end = text.data() + text.size();
    for (size_t i = 0; i < out.size(); ++i) {
        if (i > 0) {
            if (at == end || *at != '.') return false;
            ++at;
        }
        const auto [next, error] = std::from_chars(at, end, out[i]);
        if (error != std::errc() || next == at) return false;
        at = next;
    }
    return at == end;
}

// The runtime library of Python `version` that the archive has beside python.exe: python314.dll for 3.14.x.
// Its name holds the minor version (python3.dll, the stable ABI's, is in every 3.x), so a folder with it is of
// that minor version, without running anything from it.
std::wstring runtime_library_name(std::string_view version) {
    std::array<unsigned, 3> numbers{};
    if (!parse_version(version, numbers)) throw std::invalid_argument("Not a Python version: " + std::string(version));
    return L"python" + std::to_wstring(numbers[0]) + std::to_wstring(numbers[1]) + L".dll";
}

// Renames the folder `from` to `to`, trying 10 times 500 ms apart while something (a scanner) holds a file in
// it, as the install script does; throws when it still cannot.
void rename_folder(const fs::path& from, const fs::path& to) {
    DWORD error = ERROR_SUCCESS;
    for (int attempt = 0; attempt < 10; ++attempt) {
        if (attempt > 0) ::Sleep(500);
        if (::MoveFileExW(cn::files::write_path(from).c_str(), cn::files::write_path(to).c_str(),
                          MOVEFILE_WRITE_THROUGH)) {
            return;
        }
        error = ::GetLastError();
    }
    throw std::runtime_error("Cannot rename " + update::path_utf8(from) + " to " + update::path_utf8(to)
                             + " (Windows error " + std::to_string(error) + ").");
}

} // namespace

const PythonArchive& integrated_python_archive() {
    static const PythonArchive archive{std::string(kPythonArchiveUrl), std::string(kPythonArchiveSha256),
                                       std::string(kPythonVersion)};
    return archive;
}

fs::path integrated_python_exe(const fs::path& python_root) {
    return python_root / L"python" / L"python.exe";
}

PythonCheck check_python(const fs::path& python_exe, std::string_view version) {
    std::array<unsigned, 3> wanted{};
    if (!parse_version(version, wanted)) throw std::invalid_argument("Not a Python version: " + std::string(version));

    SECURITY_ATTRIBUTES inherit{};
    inherit.nLength = sizeof(inherit);
    inherit.bInheritHandle = TRUE;
    HANDLE read_raw = nullptr;
    HANDLE write_raw = nullptr;
    if (!::CreatePipe(&read_raw, &write_raw, &inherit, 1u << 16)) {
        throw std::runtime_error("Cannot create a pipe to check Python (Windows error " + std::to_string(::GetLastError())
                                 + ").");
    }
    const Handle read_end(read_raw);
    Handle write_end(write_raw);
    if (!::SetHandleInformation(read_raw, HANDLE_FLAG_INHERIT, 0)) {
        throw std::runtime_error("Cannot keep the pipe to check Python (Windows error "
                                 + std::to_string(::GetLastError()) + ").");
    }

    // isolated (-I): the version of the interpreter and its standard library, not of what PYTHONPATH adds
    std::wstring command = L"\"" + python_exe.native()
        + L"\" -I -c \"import sys; print(*sys.version_info[:3], sep='.')\"";
    STARTUPINFOEXW startup{};
    startup.StartupInfo.cb = sizeof(startup);
    startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    startup.StartupInfo.hStdOutput = write_raw;
    startup.StartupInfo.hStdError = write_raw;
    // only the pipe is inherited, never another handle of this process (another thread's child's pipe)
    SIZE_T size = 0;
    ::InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
    std::vector<unsigned char> attributes(size);
    startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
    if (!::InitializeProcThreadAttributeList(startup.lpAttributeList, 1, 0, &size)
        || !::UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, &write_raw,
                                        sizeof(write_raw), nullptr, nullptr)) {
        throw std::runtime_error("Cannot list the handles the Python check inherits (Windows error "
                                 + std::to_string(::GetLastError()) + ").");
    }
    PROCESS_INFORMATION process{};
    const BOOL started = ::CreateProcessW(python_exe.c_str(), command.data(), nullptr, nullptr, TRUE,
                                          CREATE_NO_WINDOW | EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr,
                                          &startup.StartupInfo, &process);
    ::DeleteProcThreadAttributeList(startup.lpAttributeList);
    if (!started) return PythonCheck::DidNotRun;
    ::CloseHandle(process.hThread);
    const Handle child(process.hProcess);
    write_end.reset();

    // the pipe holds all it writes (a version, or an error): it ends before its output is read
    if (::WaitForSingleObject(child.get(), 60'000) != WAIT_OBJECT_0) {
        ::TerminateProcess(child.get(), 1);
        return PythonCheck::DidNotRun;
    }
    DWORD exit_code = 1;
    if (!::GetExitCodeProcess(child.get(), &exit_code) || exit_code != 0) return PythonCheck::DidNotRun;
    std::string output;
    std::array<char, 256> buffer{};
    DWORD read = 0;
    while (::ReadFile(read_raw, buffer.data(), static_cast<DWORD>(buffer.size()), &read, nullptr) && read > 0) {
        output.append(buffer.data(), read);
    }
    while (!output.empty() && (output.back() == '\n' || output.back() == '\r')) output.pop_back();
    std::array<unsigned, 3> found{};
    // an output that is not a version does not say the interpreter is older
    if (!parse_version(output, found)) return PythonCheck::DidNotRun;
    return found >= wanted ? PythonCheck::Usable : PythonCheck::Older;
}

PythonSetupLock::PythonSetupLock(const fs::path& python_root, const std::function<void()>& waiting,
                                 const std::atomic<bool>& cancel) {
    // the same folder reached by another spelling is the same lock
    std::wstring key = fs::weakly_canonical(fs::absolute(python_root)).make_preferred().native();
    ::CharLowerBuffW(key.data(), static_cast<DWORD>(key.size()));
    const std::string digest = md5_hex(update::path_utf8(key));
    const std::wstring name = L"Local\\chaiNNer-C.PythonSetup." + std::wstring(digest.begin(), digest.end());
    mutex_ = ::CreateMutexW(nullptr, FALSE, name.c_str());
    if (!mutex_) {
        throw std::runtime_error("Cannot make the lock of the Python setup in " + update::path_utf8(python_root)
                                 + " (error " + std::to_string(::GetLastError()) + ").");
    }
    DWORD wait = ::WaitForSingleObject(mutex_, 0);
    if (wait == WAIT_TIMEOUT) waiting();
    // an abandoned lock is held: its holder ended, and what it left is a cut-off setup's leftovers
    while (wait == WAIT_TIMEOUT && !cancel.load()) wait = ::WaitForSingleObject(mutex_, 100);
    if (wait != WAIT_OBJECT_0 && wait != WAIT_ABANDONED) {
        const DWORD error = ::GetLastError();
        ::CloseHandle(mutex_);
        if (wait == WAIT_TIMEOUT) {
            throw std::runtime_error("The wait for another chaiNNer-C's Python setup in "
                                     + update::path_utf8(python_root) + " was cancelled.");
        }
        throw std::runtime_error("Cannot take the lock of the Python setup in " + update::path_utf8(python_root)
                                 + " (error " + std::to_string(error) + ").");
    }
}

PythonSetupLock::~PythonSetupLock() {
    ::ReleaseMutex(mutex_);
    ::CloseHandle(mutex_);
}

bool restore_set_aside_python(const fs::path& python_root) {
    const PythonSetupLock lock(python_root, [] {}, kNeverCancelled);
    const fs::path aside = python_root / kSetAsideName;
    const fs::path target = integrated_python_exe(python_root).parent_path();
    if (!update::entry_exists(aside) || update::entry_exists(integrated_python_exe(python_root))) return false;
    // the installed packages carried into the unpacked folder go back to the folder they came from
    const fs::path carried = integrated_python_exe(python_root / kUnpackingName).parent_path() / L"Lib" / L"site-packages";
    const fs::path packages = aside / L"Lib" / L"site-packages";
    if (!update::entry_exists(packages) && update::entry_exists(carried)) {
        fs::create_directories(cn::files::write_path(packages.parent_path()));
        rename_folder(carried, packages);
    }
    // a folder there without its interpreter is not a Python
    update::remove_entry(target);
    rename_folder(aside, target);
    return true;
}

void remove_python_setup_leftovers(const fs::path& python_root) {
    const PythonSetupLock lock(python_root, [] {}, kNeverCancelled);
    restore_set_aside_python(python_root);
    update::remove_entry(python_root / kSetAsideName);
    update::remove_entry(python_root / kDownloadName);
    update::remove_entry(python_root / kUnpackingName);
}

void install_integrated_python(update::HttpSource& source, const fs::path& python_root, const PythonArchive& archive,
                               const std::function<bool(const fs::path&)>& usable,
                               const std::function<void(PythonSetupStage, double)>& progress,
                               const std::atomic<bool>& cancel) {
    const PythonSetupLock lock(python_root, [] {}, cancel);
    remove_python_setup_leftovers(python_root);
    fs::create_directories(cn::files::write_path(python_root));

    const fs::path download = python_root / kDownloadName;
    progress(PythonSetupStage::Download, 0.0);
    source.download(archive.url, download, [&](double done) { progress(PythonSetupStage::Download, done); }, cancel);
    const std::string digest = update::file_sha256(download);
    if (digest != archive.sha256) {
        throw std::runtime_error("The download of " + archive.url + " has the SHA-256 " + digest + ", not the "
                                 + archive.sha256 + " this release records: it is damaged or not the archive this "
                                 "release was built with.");
    }

    progress(PythonSetupStage::Extract, 0.0);
    const fs::path unpacking = python_root / kUnpackingName;
    fs::create_directories(cn::files::write_path(unpacking));
    update::unpack_tar_gz(download, unpacking, [&](double done) { progress(PythonSetupStage::Extract, done); }, cancel);
    const fs::path unpacked = integrated_python_exe(unpacking).parent_path();
    if (!usable(integrated_python_exe(unpacking))) {
        throw std::runtime_error("The unpacked " + update::path_utf8(integrated_python_exe(unpacking))
                                 + " does not start, or is not Python " + archive.version + " or newer.");
    }
    if (cancel.load()) throw std::runtime_error("The unpacking was cancelled.");

    // the old folder stays aside until the new one is in place and passes the check; whatever a cut-off leaves
    // is put right by remove_python_setup_leftovers
    const fs::path target = integrated_python_exe(python_root).parent_path();
    const fs::path aside = python_root / kSetAsideName;
    const bool replacing = update::entry_exists(target);
    // only python.exe gone (a security program removed it) from a folder of the same minor version: its installed
    // packages are kept, as unpacking over the folder kept them (integratedPython.ts); an older interpreter's are
    // packages for another Python and are not carried over
    const bool carry_packages = replacing && !update::entry_exists(integrated_python_exe(python_root))
        && update::entry_exists(target / runtime_library_name(archive.version))
        && update::entry_exists(target / L"Lib" / L"site-packages");
    if (replacing) rename_folder(target, aside);
    try {
        if (carry_packages) {
            update::remove_entry(unpacked / L"Lib" / L"site-packages");
            fs::create_directories(cn::files::write_path(unpacked / L"Lib"));
            rename_folder(aside / L"Lib" / L"site-packages", unpacked / L"Lib" / L"site-packages");
        }
        rename_folder(unpacked, target);
        if (!usable(integrated_python_exe(python_root))) {
            throw std::runtime_error("The installed " + update::path_utf8(integrated_python_exe(python_root))
                                     + " does not start, or is not Python " + archive.version + " or newer.");
        }
    } catch (const std::exception& error) {
        try {
            if (!replacing) {
                update::remove_entry(target);
            } else {
                // the new folder goes back to where it was unpacked, so that carried packages go back with
                // the old folder as after a cut-off
                if (update::entry_exists(target)) rename_folder(target, unpacked);
                restore_set_aside_python(python_root);
            }
        } catch (const std::exception& restore_error) {
            throw std::runtime_error(std::string(error.what()) + " Putting the earlier Python back failed too: "
                                     + restore_error.what());
        }
        throw;
    }
    remove_python_setup_leftovers(python_root);
}

} // namespace cn::app
