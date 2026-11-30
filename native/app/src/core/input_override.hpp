#pragma once

#include "core/backend_json.hpp"
#include "core/json.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

struct ChnDocument;
class SchemaCatalog;

// An input override file of the command-line run: { "inputs": { "#<node id>:<input id>": string | number | null } }.
// The ids are the editor's "Copy Input Override Id" form.
struct OverrideFileResult {
    bool ok = false;
    JsonValue file; // the file's top-level object
    std::string error;
};

// Parses the file's text (a UTF-8 byte order mark is allowed).
OverrideFileResult parse_override_file_text(std::string_view text);
OverrideFileResult read_override_file(const std::filesystem::path& path);

struct InputOverridesResult {
    bool ok = false;
    std::vector<BackendInputOverride> overrides; // in the order of the chain's nodes
    size_t unused = 0;                           // overrides naming no node of the chain
    std::vector<std::string> replaced_connections; // one line per overridden input that has a connection
    std::string error;
};

// Checks each override against its input's schema as the Electron app's applyOverrides did (only
// number, slider, video seek, text, file and directory inputs take one; null clears an optional
// input) and returns them as run overrides. A relative path given to a file or directory input is made full
// against `caller_dir`, the folder the run was started from. An override of a connected input replaces the
// connection (the old run kept it), as the editor's run with overrides does, and is named in
// `replaced_connections`. Fails on the first override that does not fit.
InputOverridesResult resolve_input_overrides(
    const JsonValue& override_file, const ChnDocument& document, const SchemaCatalog& catalog,
    const std::filesystem::path& caller_dir
);

} // namespace cn::app
