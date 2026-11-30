#pragma once

#include "core/schema_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>

namespace cn::app {

// Immutable release node-catalog manifest path beside the application executable:
//   <exe_dir>/resources/editor/node-catalog.json
// Strictly exe-relative; no per-user cache, environment lookup, or network fetch.
std::filesystem::path offline_catalog_path(const std::filesystem::path& exe_dir);

enum class RunSemanticsStatus : uint8_t {
    Missing, // no embedded runSemantics present (or catalog file missing)
    Ready,   // embedded runSemantics parsed, validated, and non-empty inside catalog.run_semantics()
    Invalid, // embedded runSemantics (or catalog file itself) is malformed, unsupported, or empty
};

struct OfflineCatalogLoadResult {
    bool ok = false;
    bool missing = false; // true when the release manifest file is absent (non-fatal)
    bool complete_editor_catalog = false;
    std::filesystem::path path;
    SchemaCatalog catalog;
    size_t staged_edit_only_count = 0;
    std::string release_version;
    RunSemanticsStatus run_semantics_status = RunSemanticsStatus::Missing;
    std::string run_semantics_error;
    std::string error;
};

// Reads and parses an immutable /nodes JSON manifest (optionally carrying `editorCatalog`
// metadata marking staged schema-only optional-package entries and embedded `runSemantics`
// passthrough semantics) into a native SchemaCatalog.
// Strictly reads the given path with zero donor path discovery; intended to run once off-UI.
OfflineCatalogLoadResult load_offline_catalog_file(const std::filesystem::path& path);

} // namespace cn::app
