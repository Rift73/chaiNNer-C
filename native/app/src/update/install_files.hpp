#pragma once

#include "update/install_records.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// The files an update reads and writes in the install, on Windows' own calls: every path below goes
// through cn::files::write_path, so a release's deep folders (the integrated Python's) are reached
// past MAX_PATH.
namespace cn::app::update {

std::string path_utf8(const std::filesystem::path& path);
std::filesystem::path utf8_path(std::string_view text);

// Whether an archive's entry name (parts split by `/`) stays below the folder it is unpacked in as the
// plain relative path it reads as: no empty, `.` or `..` part (so nothing absolute), no drive or
// backslash, no device name (CON, COM1, ...), no part ending in a dot or space, no control character.
bool is_plain_relative_name(std::string_view name);

// Whether a file or folder is there (existsSync).
bool entry_exists(const std::filesystem::path& path);

// A file's text, without a UTF-8 byte order mark; throws when it cannot be read.
std::string read_text_file(const std::filesystem::path& file);

// Writes `text` to `file` as it is, replacing it; throws when it cannot.
void write_text_file(const std::filesystem::path& file, std::string_view text);

// Appends `text` to `file`; throws when it cannot.
void append_text_file(const std::filesystem::path& file, std::string_view text);

// Writes a file so that it is whole on disk or not there: `<file>.tmp`, flushed, renamed.
void write_durably(const std::filesystem::path& file, std::string_view text);

// Removes a file or folder and all below it; nothing when it is not there. Throws when it cannot.
void remove_entry(const std::filesystem::path& path);

// The SHA-256 of a file as lowercase hex.
std::string file_sha256(const std::filesystem::path& file);

// Throws, saying what to do, when this process cannot create a file in the install: the release
// could be neither unpacked there nor swapped in (e.g. an install in Program Files).
void check_install_writable(const std::filesystem::path& install);

// Every file below `root`, with its size and SHA-256, by its path below `root` with `/`, in the
// order updater.ts lists them (by full path).
std::vector<StagedFile> list_files(const std::filesystem::path& root);

// The files of the top-level entry `name` below `base`, as the records hold them (`name/...`).
std::vector<StagedFile> list_entry(const std::filesystem::path& base, std::string_view name);

// The names of a folder's entries, in the order the system gives them.
std::vector<std::string> folder_entries(const std::filesystem::path& folder);

// The folder of an unpacked release that holds the app: the zip's top folder when it has only one,
// else the zip's root. It must hold `resources` and the program this process runs.
std::filesystem::path find_release_root(const std::filesystem::path& unpacked, std::string_view executable);

} // namespace cn::app::update
