#pragma once

#include "core/file_worker.hpp"
#include "core/graph_store.hpp"
#include "core/json.hpp"

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>

namespace cn::app {

enum class CliLogLevel { Info, Warning, Error };
// Receives each message of a command-line run. Warnings and errors also go to app.log.
using CliLog = std::function<void(CliLogLevel, std::string_view)>;

struct CliRunOptions {
    std::filesystem::path exe_dir;
    std::optional<std::filesystem::path> storage_dir;
    std::filesystem::path chain_file;                   // resolved against the caller's folder
    std::optional<std::filesystem::path> override_file; // resolved against the caller's folder
    std::filesystem::path caller_dir;                   // the caller's folder, for relative paths in the overrides
    IsolatedSettingsLoadResult settings;                // the editor's settings load
};

// Everything a run needs from disk, read before the backend starts.
struct CliRunInputs {
    ChnDocument document;
    JsonValue override_file = JsonValue::make_object();
};

// Reads the chain and the override file and checks the settings, reporting each step and failure to `log`.
// nullopt when the run cannot go on.
std::optional<CliRunInputs> read_cli_run_inputs(const CliRunOptions& options, const CliLog& log);

// "chaiNNer run": reads the inputs, starts the backend with the editor's manager, loads the chain as
// the editor opens it, applies the overrides, runs it and prints the progress. Ctrl+C or a closed
// console stops the run and the backend. Returns the process exit code: 0 on success, 1 on any failure.
int run_chain_in_cli(const CliRunOptions& options, const CliLog& log);

} // namespace cn::app
