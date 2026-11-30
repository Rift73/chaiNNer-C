#pragma once

#include "core/graph_store.hpp"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

struct ParsedHandle {
    std::string node_id;
    int port_id = 0;
};

struct ParsedHandleView {
    std::string_view node_id;
    int port_id = 0;
};

// The returned node ID borrows the handle buffer.
std::optional<ParsedHandleView> parse_edge_handle_view(std::string_view handle) noexcept;

// Matches src/common/util.ts parseSourceHandle / parseTargetHandle for 36-char UUID handles
// and also gracefully parses arbitrary "<id>-<num>" handles.
std::optional<ParsedHandle> parse_edge_handle(std::string_view handle);

// Creates a fresh empty current-format (migration 47, editable/saveable/runnable) document.
ChnDocument make_empty_document();

struct ChnLoadResult {
    bool ok = false;
    ChnDocument document;
    std::string error;
};

// Parses a .chn file string (supports UTF-8 BOM, legacy Base64, modern/historical envelope +
// MD5 checksum verified before mutation, in-memory stock migrations 0..46 into 47,
// and view-only locking for future and unconvertible historical formats).
ChnLoadResult parse_chn_text(std::string_view raw_text);

// Reads and parses a .chn file from disk.
ChnLoadResult read_chn_file(const std::filesystem::path& path);

// Minimal durable snapshot for off-thread JSON encoding, MD5 hashing, and atomic disk write.
// Contains ONLY durable fields needed for serialization — zero undo/redo history or indices.
struct NodeSaveRecord {
    bool has_raw = false;
    JsonValue raw_json;
    bool position_dirty = false;
    bool disabled_dirty = false;

    std::string id;
    std::string schema_id;
    std::string node_type = "regularNode";
    std::string node_name;
    double x = 0.0;
    double y = 0.0;
    double width = 240.0;
    double height = 160.0;
    bool has_width = false;
    bool has_height = false;
    std::optional<double> node_width;
    JsonValue input_height;
    JsonValue output_height = JsonValue::make_object();
    JsonValue image_compare = JsonValue::make_object();
    bool is_disabled = false;
    bool is_locked = false;
    bool is_collapsed = false;
    bool is_passthrough = false;
    JsonValue input_data;
    // Interactive Save selection override: nullopt preserves raw_json (or synthesized false).
    std::optional<bool> selected_override;
};

struct EdgeSaveRecord {
    bool has_raw = false;
    JsonValue raw_json;

    std::string id;
    std::string source;
    std::string source_handle;
    std::string target;
    std::string target_handle;
    std::string edge_type = "main";
    bool animated = false;
    // Interactive Save selection override: nullopt preserves raw_json (or omits "selected").
    std::optional<bool> selected_override;
};

struct ChnSaveSnapshot {
    bool has_envelope = true;
    std::string version = kDefaultSaveVersion;
    std::optional<int> migration = kCurrentMigration;
    bool is_legacy_elements = false;
    bool read_only = false;
    std::string read_only_reason;

    JsonValue envelope_extras = JsonValue::make_object();
    JsonValue content_extras = JsonValue::make_object();
    JsonValue raw_viewport = JsonValue::make_object();
    Viewport viewport;

    std::vector<NodeSaveRecord> nodes;
    std::vector<EdgeSaveRecord> edges;
};

struct ChnSnapshotCaptureResult {
    bool ok = false;
    ChnSaveSnapshot snapshot;
    std::string error;
};

// Optional live UI selection state supplied at interactive Save / Save As / Export boundaries.
// When omitted (nullptr), capture_chn_save_snapshot preserves the noninteractive document save
// contract (original raw_json key spelling/presence and synthesized node defaults).
struct SaveSelectionState {
    // Sorted ascending unique edge IDs currently selected in the editor.
    std::span<const std::string> selected_edge_ids;
};

// Captures durable graph/envelope data and the current display positions on the UI thread.
// This does not stringify, hash or mutate the live node records.
// Refuses view-only legacy or unsupported future-migration documents upfront before queuing I/O.
ChnSnapshotCaptureResult capture_chn_save_snapshot(
    const GraphStore& store,
    const Viewport& viewport,
    const SaveSelectionState* selection = nullptr
);

struct ChnSerializeResult {
    bool ok = false;
    std::string text;
    std::string error;
};

// Encodes and hashes a captured snapshot into a .chn JSON string (safe to run on a worker thread).
ChnSerializeResult serialize_chn_snapshot(
    const ChnSaveSnapshot& snapshot,
    std::optional<std::string> timestamp_override = std::nullopt
);

// Resolves real-path aliases and existing symbolic links for atomic save target preservation
// (matching stock SaveFile.ts symlink preservation). Intended for worker-thread execution.
bool resolve_save_target_path(
    const std::filesystem::path& requested_path,
    std::filesystem::path& out_resolved_path,
    std::string& out_error
);

// Atomically writes an encoded snapshot to disk (safe to run on a worker thread).
// Resolves existing symlinks/aliases before atomic replacement so symlinks are preserved,
// and never falls back to destructive in-place truncation.
struct ChnSaveResult {
    bool ok = false;
    std::filesystem::path resolved_path;
    std::string error;
};
ChnSaveResult write_chn_snapshot_file(
    const std::filesystem::path& path,
    const ChnSaveSnapshot& snapshot
);

// Convenience synchronous wrappers (used by CLI/tests).
ChnSerializeResult serialize_chn(
    const GraphStore& store,
    const Viewport& viewport,
    std::optional<std::string> timestamp_override = std::nullopt
);
ChnSaveResult write_chn_file(
    const std::filesystem::path& path,
    const GraphStore& store,
    const Viewport& viewport
);

// Whether Save As refuses `file` as inside the install folder (src/main/gui/main-window.ts).
bool save_refused_in_install_folder(const std::filesystem::path& file, const std::filesystem::path& exe_dir);

// Whether `file` is `folder` or inside it (src/main/util.ts isInFolder with Windows paths: "." and ".."
// resolved, letters compared case-insensitively). Both paths are absolute.
bool is_in_folder(const std::filesystem::path& file, const std::filesystem::path& folder);

} // namespace cn::app
