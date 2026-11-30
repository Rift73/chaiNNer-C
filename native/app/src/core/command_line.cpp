#include "core/command_line.hpp"

#include <optional>
#include <string_view>

namespace cn::app {

const char* const kRunUsage =
    "chaiNNer run <file>\n"
    "\n"
    "Run the given chain in the command line without opening the GUI\n"
    "\n"
    "Positionals:\n"
    "  file  The chain to run. This should be a .chn file\n"
    "\n"
    "Options:\n"
    "  --override     An optional JSON file with input overrides. The file is expected to have the\n"
    "                 following structure: `{ \"inputs\": { \"<input id>\": string | number | null } }`.\n"
    "                 Input ids can be obtained in the GUI by right-clicking on an overridable input.\n"
    "                 Note that not all inputs are overridable. Right now, only number, text, file, and\n"
    "                 directory inputs are supported. An override of a connected input replaces its connection\n"
    "                 (the run names each one). Relative file and directory paths are read from the folder\n"
    "                 the command runs in.\n"
    "  --storage-dir  Private backend runtime/storage folder\n"
    "  --help, -h     Show help\n";

namespace {

// "--name value" or "--name=value". nullopt when `arg` is not this option; an empty value when the
// separate form has no argument after it.
std::optional<std::wstring> option_value(
    std::span<const std::wstring> args, size_t& i, std::wstring_view name, bool& missing
) {
    const std::wstring& arg = args[i];
    if (arg == name) {
        if (i + 1 < args.size()) return args[++i];
        missing = true;
        return std::wstring{};
    }
    if (arg.size() > name.size() && arg.starts_with(name) && arg[name.size()] == L'=') {
        return arg.substr(name.size() + 1);
    }
    return std::nullopt;
}

} // namespace

CommandLine parse_command_line(std::span<const std::wstring> args) {
    CommandLine out;
    bool help = false;
    bool version = false;
    bool run = false;
    bool command_seen = false;
    bool chain_seen = false;
    std::string window_only_option;
    std::string refused_option;
    std::string refused_reason;
    bool override_given = false;
    bool override_missing = false;

    for (size_t i = 0; i < args.size(); ++i) {
        const std::wstring& arg = args[i];
        bool missing = false;
        if (arg == L"--help" || arg == L"-h") {
            help = true;
        } else if (arg == L"--version") {
            version = true;
        } else if (arg == L"--example") {
            out.open_example = true;
            if (window_only_option.empty()) window_only_option = "--example";
        } else if (arg == L"--empty") {
            out.open_empty = true;
            if (window_only_option.empty()) window_only_option = "--empty";
        } else if (arg == L"--no-backend") {
            out.no_autostart_backend = true;
            if (window_only_option.empty()) window_only_option = "--no-backend";
        } else if (auto open = option_value(args, i, L"--open", missing)) {
            // A trailing "--open" with nothing after it is ignored, as before.
            if (!open->empty()) out.open_files.emplace_back(*open);
            if (window_only_option.empty()) window_only_option = "--open";
        } else if (auto storage = option_value(args, i, L"--storage-dir", missing)) {
            if (!storage->empty()) out.storage_dir = *storage;
        } else if (auto override_path = option_value(args, i, L"--override", missing)) {
            override_given = true;
            override_missing = override_missing || missing;
            out.override_file = *override_path;
        } else if (option_value(args, i, L"--remoteBackend", missing)
                   || option_value(args, i, L"--remote-backend", missing)) {
            if (refused_option.empty()) {
                refused_option = "--remoteBackend";
                refused_reason = "which always starts its own backend";
            }
        } else if (arg == L"--refresh") {
            if (refused_option.empty()) {
                refused_option = "--refresh";
                refused_reason = "which always starts its own backend";
            }
        } else if (arg == L"--devtools") {
            // Electron's developer tools; the native window has none.
            if (refused_option.empty()) {
                refused_option = "--devtools";
                refused_reason = "which has no developer tools";
            }
        } else if (arg.empty() || arg[0] == L'-') {
            // Unknown switches, such as Chromium's, are not ours.
        } else if (!command_seen) {
            command_seen = true;
            if (arg == L"run") {
                run = true;
            } else if (arg != L"open" && out.open_files.empty()) {
                // As before, a chain named without --open is taken only when no other was named first.
                out.open_files.emplace_back(arg);
            }
        } else if (run) {
            if (!chain_seen) out.chain_file = arg;
            chain_seen = true;
        } else if (out.open_files.empty()) {
            out.open_files.emplace_back(arg);
        }
    }

    auto refuse = [&](std::string message) {
        out.mode = CommandLineMode::Error;
        out.error = std::move(message);
        return out;
    };
    if (help) {
        out.mode = CommandLineMode::Help;
        out.help_for_run = run;
        return out;
    }
    if (version) {
        out.mode = CommandLineMode::Version;
        return out;
    }
    if (!refused_option.empty()) {
        return refuse("The " + refused_option + " option is not available in this version of chaiNNer, "
            + refused_reason + ".");
    }
    if (!run) {
        if (override_given) return refuse("The --override option can only be used with the run command.");
        return out;
    }
    if (!window_only_option.empty()) {
        return refuse("The " + window_only_option + " option cannot be used with the run command.");
    }
    if (!chain_seen) return refuse("Not enough non-option arguments: got 0, need at least 1");
    if (override_missing || (override_given && out.override_file.empty())) {
        return refuse("Not enough arguments following: override");
    }
    out.mode = CommandLineMode::Run;
    return out;
}

} // namespace cn::app
