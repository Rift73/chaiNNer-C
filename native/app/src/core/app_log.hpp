#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>

namespace cn::app {

// app.log grows to this size, then moves to app.log.1 (replacing the older copy).
inline constexpr std::uintmax_t kAppLogMaxBytes = 1024u * 1024u;

// The one logs folder, as the Electron app's `<root>\logs`: `<storage dir>\logs` when --storage-dir
// is given, else `<exe dir>\logs` (empty when neither is known). It holds app.log and
// backend-child.log, and is what Help > Open logs folder and the system information show.
std::filesystem::path resolve_isolated_logs_dir(
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir
);

// Sets the log file, normally `resolve_isolated_logs_dir(...) / "app.log"`. Until it is set, write_app_log does nothing.
void set_app_log_path(std::filesystem::path path);

// Appends one UTF-8 line "<local time> <message>" to the log file (line breaks inside the message
// become spaces). Safe to call from any thread; a line that cannot be written goes to the
// debugger output (OutputDebugStringW) instead.
void write_app_log(std::string_view message);

// Appends the line that says which program writes the log: its version and `build`, the text that
// names the build (update::build_description). The interface writes it at each start, a command-line run too.
void write_app_log_start(std::string_view build);

// The last line of a fault (an unhandled exception, std::terminate): appended without the log's lock and without
// allocating, cut to 1 KB, line breaks folded; no rotation. Does nothing until a log file is set.
void write_app_log_fault(std::string_view message) noexcept;

} // namespace cn::app
