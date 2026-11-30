#pragma once

#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace cn::app {

enum class CommandLineMode {
    Window, // open the editor ("chaiNNer [file]" or "chaiNNer open [file]")
    Run,    // "chaiNNer run <chain.chn> [--override <inputs.json>]": run without opening a window
    Help,   // --help or -h: show the usage of the mode it was given with
    Version, // --version: print the product version, as yargs did
    Error,  // refused arguments: `error` says why
};

// The program's arguments as given (paths not yet resolved against the caller's folder).
struct CommandLine {
    CommandLineMode mode = CommandLineMode::Window;
    bool help_for_run = false;

    // Window
    std::vector<std::filesystem::path> open_files;
    bool open_empty = false;
    bool open_example = false;
    bool no_autostart_backend = false;

    // Run
    std::filesystem::path chain_file;
    std::filesystem::path override_file;

    // Both
    std::filesystem::path storage_dir;

    std::string error;
};

// Parses the arguments after the program name. The first argument that is not an option decides the
// command, as the Electron app's parser did: "run" runs a chain, "open" or none opens the editor, and
// anything else is the chain to open. Options the program does not know (Chromium's switches, which
// the Electron app let through) are ignored.
CommandLine parse_command_line(std::span<const std::wstring> args);

// The text --help prints in a console for "run".
extern const char* const kRunUsage;

} // namespace cn::app
