#pragma once

#include "authoring/input_values.hpp"
#include "authoring/uuid.hpp"
#include "core/document_open_warning.hpp"
#include "core/graph_store.hpp"
#include "core/json.hpp"
#include "core/schema_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cn::app {

// Stock chaiNNer raw clipboard format name (src/main/clipboard.ts).
inline constexpr const char* kChainClipboardFormatName = "application/chainner.chain";
inline constexpr const wchar_t* kChainClipboardFormatNameW = L"application/chainner.chain";
// Shared serialized UTF-8 byte cap agreed between clipboard writer, reader, and Cut pre-check.
inline constexpr size_t kMaxChainClipboardBytes = 64u * 1024u * 1024u;
inline constexpr double kDefaultDuplicateOffsetX = 48.0;
inline constexpr double kDefaultDuplicateOffsetY = 48.0;

enum class PortDirection : uint8_t {
    Output,
    Input,
};

struct PortRef {
    std::string node_id;
    int port_id = -1;
    PortDirection direction = PortDirection::Output;
    bool operator==(const PortRef&) const noexcept = default;
};

struct ConnectionEndpoints {
    std::string source_node_id;
    int source_output_id = -1;
    std::string target_node_id;
    int target_input_id = -1;
};

// Orders an Output/Input handle pair into (source Output -> target Input).
// Returns std::nullopt if both handles have the same direction.
std::optional<ConnectionEndpoints> normalize_connection_endpoints(
    const PortRef& a,
    const PortRef& b
);

struct ConnectionCheckResult {
    bool valid = false;
    bool already_connected = false;
    bool would_rewire = false;
    std::string existing_edge_id;
    std::string reason;
};

// Validates port direction, owned schema handles, node locks, self/cycle loops,
// duplicate edge IDs, and single-incoming-edge rewire eligibility.
ConnectionCheckResult can_connect(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    const PortRef& from,
    const PortRef& to,
    std::string_view requested_edge_id = {}
);

ConnectionCheckResult can_connect(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    const PortRef& from,
    const PortRef& to,
    std::string_view requested_edge_id = {}
);

// Sorted (graph node index, port ID) pairs on the opposite side of an active
// socket. Uses the same validator as the final single-edge edit.
using ConnectionCandidatePorts = std::vector<std::pair<size_t, int>>;
ConnectionCandidatePorts find_connection_candidate_ports(
    const GraphStore& store, const SchemaCatalog& catalog, const PortRef& anchor
);

struct CompatibleSourcePort {
    size_t source_node_index = 0;
    std::string source_node_id;
    int source_output_id = -1;
    size_t output_schema_index = 0;
    bool already_connected = false;
    bool would_rewire = false;
    std::string existing_edge_id;
};

// Public bulk compatibility query used by AuthoringPanel and benchmarks:
// enumerates all valid source output handles in deterministic node/output order that can
// connect to (target_node_id, target_input_id) using ONE flat downstream CSR reachability
// traversal and precomputed schema type masks/conversions, respecting locks and rewire rules.
std::vector<CompatibleSourcePort> find_compatible_sources(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view target_node_id,
    int target_input_id
);

// Returns stable ordered IDs (in GraphStore::nodes() order) of currently selected nodes
// eligible to move in group drag / nudge: skips locked nodes and skips descendants whose
// selected ancestor already moves (preventing double-movement in world/local coordinates).
std::vector<std::string> collect_movable_selected_node_ids(
    const GraphStore& store, std::string_view grabbed_node = {});

struct WorldRectBox {
    std::string node_id;
    double x = 0.0;
    double y = 0.0;
    double width = 0.0;
    double height = 0.0;
};

// Full-containment marquee selection helper independent of drag direction.
std::vector<std::string> select_nodes_contained_in_rect(
    const std::vector<WorldRectBox>& boxes,
    double x0,
    double y0,
    double x1,
    double y1
);

struct ClipboardExportResult {
    bool ok = false;
    bool invertible_for_cut = false; // true iff native Paste accepts all exported nodes & internal edges losslessly
    std::string json;
    size_t node_count = 0;
    size_t edge_count = 0;
    std::string error;
    std::string cut_refusal_reason;
};

// Exports selected nodes (and internal edges between them) into stock
// application/chainner.chain UTF-8 JSON ({ "nodes", "edges", "migration" }).
// - Non-destructive Copy (require_invertible_cut == false) works even on view-only documents
//   and preserves opaque imported edge metadata without fabricating missing handles.
// - Destructive Cut (require_invertible_cut == true) additionally enforces an editable chain (a locked node is
//   cut with its lock, as the old app cut it),
//   shared kMaxChainClipboardBytes/NUL bounds, migration eligibility, and full native-Paste
//   invertibility of every selected node and internal edge before returning ok == true.
ClipboardExportResult export_subgraph_to_clipboard(
    const GraphStore& store,
    const std::vector<std::string>& node_ids,
    bool require_invertible_cut = false
);

// Convenience wrapper returning serialized stock application/chainner.chain UTF-8 JSON for Copy.
// Returns std::nullopt if no valid selected nodes exist or serialization exceeds bounds.
std::optional<std::string> serialize_subgraph_to_clipboard_json(
    const GraphStore& store,
    const std::vector<std::string>& node_ids
);

struct ClipboardChainInspection {
    bool valid = false;
    size_t node_count = 0;
    size_t edge_count = 0;
    double min_x = 0.0;
    double min_y = 0.0;
    double max_x = 0.0;
    double max_y = 0.0;
    std::string error;
};

// Non-mutating validation and world-bounds inspection of stock application/chainner.chain JSON.
// Migrates supported older modern payloads via core/migrations.hpp on a temporary copy and resolves
// lost ancestors when determinable from payload, optional target store, or positionAbsolute.
ClipboardChainInspection inspect_clipboard_chain_json(
    std::string_view utf8_json,
    const GraphStore* target_store = nullptr
);

struct ClipboardPastePlacement {
    // If set, aligns the pasted subgraph's resolved world (min_x, min_y) to this point.
    std::optional<std::pair<double, double>> target_world_pos;
    // Translation relative to the original graph positions for ordinary clipboard paste.
    std::pair<double, double> offset{kDefaultDuplicateOffsetX, kDefaultDuplicateOffsetY};
};

enum class NodeAuthoringProperty : uint8_t {
    Name,
    Collapsed,
    Disabled,
    Passthrough,
    Inputs,
    ImageCompare,
    NodeWidth,
    InputHeight,
    OutputHeight,
    NodeType,
};

// Serializable intent-level authoring edit applied against GraphStore's authoritative vectors.
struct AuthoringEdit {
    enum class Kind : uint8_t {
        AddNode,
        SetNodeInput,
        ResetNodeInput,
        ConnectPorts,
        DisconnectEdge,
        DisconnectInput,
        DeleteNodes,
        SetNodeLocked,
        Batch,
        DuplicateNodes,
        PasteClipboardChain,
        SetNodeProperty,
        ResetNode,
        AddEdgeBreakpoint,
        RemoveEdgeBreakpoint,
        InsertNodeOnEdge,
        AddImageViewer,
        ClearStoredPath,
        ExtractInputValue,
    };

    Kind kind = Kind::AddNode;
    uint64_t coalesce_id = 0; // non-zero session ID coalesces consecutive SetNodeInput transactions

    // AddNode / DuplicateNodes / PasteClipboardChain payload
    std::string schema_id;
    std::string node_type;       // optional node type override (e.g. "breakPoint"); empty defaults to schema.kind
    double x = 0.0;
    double y = 0.0;
    bool has_position = false;   // InsertNodeOnEdge: when true, atomically moves target_node_id to (x, y)
    std::string node_id;         // optional caller-supplied UUID/ID; empty generates a Windows UUID v4
    bool select_new_node = true; // deselects existing nodes and selects created node(s)
    bool initial_locked = false;
    std::vector<std::pair<int, JsonValue>> initial_inputs;

    // SetNodeInput / ResetNodeInput / DisconnectInput / SetNodeLocked payload
    std::string target_node_id;
    int input_id = -1;
    std::optional<JsonValue> value; // nullopt or JsonValue(nullptr) clears an optional/clearable input
    bool locked = false;
    NodeAuthoringProperty property = NodeAuthoringProperty::Name;
    bool reset_inputs = false;
    bool reset_connections = false;

    // ConnectPorts / DisconnectEdge / AddEdgeBreakpoint / InsertNodeOnEdge payload
    std::string source_node_id;
    int source_output_id = -1;
    PortDirection source_direction = PortDirection::Output;
    PortDirection target_direction = PortDirection::Input;
    std::string edge_id; // optional for ConnectPorts/RemoveEdgeBreakpoint; required for DisconnectEdge/AddEdgeBreakpoint/InsertNodeOnEdge
    bool replace_identical_connection = false; // A completed canvas gesture creates a fresh wire.
    std::string left_edge_id;  // optional caller-supplied ID for left split edge
    std::string right_edge_id; // optional caller-supplied ID for right split edge

    // DeleteNodes / DuplicateNodes payload
    std::vector<std::string> node_ids;
    std::vector<std::string> edge_ids; // additional explicitly selected edges for DeleteNodes
    bool include_inbound_edges = false; // DuplicateNodes: true for Ctrl+Shift+D

    // PasteClipboardChain / deterministic replay payload
    std::string clipboard_json;
    std::string deterministic_seed;

    // Batch payload
    std::vector<AuthoringEdit> sub_edits;

    static AuthoringEdit make_add_node(
        std::string schema_id,
        double x,
        double y,
        std::string node_id = {},
        bool select_new_node = true,
        std::vector<std::pair<int, JsonValue>> initial_inputs = {}
    );
    static AuthoringEdit make_add_image_viewer(const PortRef& source, double x, double y);
    static AuthoringEdit make_extract_input_value(std::string node_id, int input_id);
    static AuthoringEdit make_set_node_input(
        std::string node_id,
        int input_id,
        JsonValue value,
        uint64_t coalesce_id = 0
    );
    static AuthoringEdit make_clear_node_input(
        std::string node_id,
        int input_id,
        uint64_t coalesce_id = 0
    );
    static AuthoringEdit make_clear_stored_path(std::string node_id, int input_id);
    static AuthoringEdit make_reset_node_input(std::string node_id, int input_id);
    static AuthoringEdit make_connect_ports(
        std::string source_node_id,
        int source_output_id,
        std::string target_node_id,
        int target_input_id,
        std::string edge_id = {}
    );
    static AuthoringEdit make_connect_ports(
        const PortRef& from,
        const PortRef& to,
        std::string edge_id = {}
    );
    static AuthoringEdit make_disconnect_edge(std::string edge_id);
    static AuthoringEdit make_disconnect_input(std::string node_id, int input_id);
    static AuthoringEdit make_delete_nodes(
        std::vector<std::string> node_ids, std::vector<std::string> edge_ids = {});
    static std::optional<AuthoringEdit> make_delete_selection(
        const GraphStore& store, std::span<const std::string> edge_ids);
    static AuthoringEdit make_set_node_locked(std::string node_id, bool locked);
    static AuthoringEdit make_set_node_property(
        std::string node_id, NodeAuthoringProperty property, JsonValue value, uint64_t coalesce_id = 0
    );
    static AuthoringEdit make_reset_node(std::string node_id, bool inputs, bool connections);
    static AuthoringEdit make_add_edge_breakpoint(
        std::string edge_id,
        double x,
        double y,
        std::string breakpoint_node_id = {},
        std::string left_edge_id = {},
        std::string right_edge_id = {}
    );
    static AuthoringEdit make_remove_edge_breakpoint(
        std::string breakpoint_node_id,
        std::string joined_edge_id = {}
    );
    static AuthoringEdit make_insert_node_on_edge(
        std::string edge_id,
        std::string node_id,
        int target_input_id,
        int source_output_id,
        std::optional<std::pair<double, double>> new_position = std::nullopt,
        std::string left_edge_id = {},
        std::string right_edge_id = {}
    );
    static AuthoringEdit make_batch(std::vector<AuthoringEdit> edits, uint64_t coalesce_id = 0);
    static AuthoringEdit make_duplicate_nodes(
        std::vector<std::string> node_ids,
        bool include_inbound_edges = false,
        double offset_x = kDefaultDuplicateOffsetX,
        double offset_y = kDefaultDuplicateOffsetY,
        bool select_created = true,
        std::string deterministic_seed = {}
    );
    static AuthoringEdit make_paste_clipboard_chain(
        std::string clipboard_json,
        double offset_x = kDefaultDuplicateOffsetX,
        double offset_y = kDefaultDuplicateOffsetY,
        bool select_created = true,
        std::string deterministic_seed = {}
    );

    JsonValue to_json() const;
    static std::optional<AuthoringEdit> from_json(const JsonValue& json);
};

// Atomic reversible delta step (holds ONLY the affected node/edge/field delta, never a whole-graph snapshot).
struct AuthoringStep {
    enum class Kind : uint8_t {
        InsertNode,
        RemoveNode,
        InsertEdge,
        RemoveEdge,
        SetNodeInput,
        SetNodeSelected,
        SetNodeLocked,
        SetNodeProperty,
        MoveNode,
    };

    Kind kind = Kind::InsertNode;

    // InsertNode / RemoveNode / InsertEdge / RemoveEdge
    size_t index = 0;
    NodeRecord node;
    EdgeRecord edge;
    bool restore_exact = false; // true on exact inverses of destructive removals so loaded metadata/edges restore losslessly

    // SetNodeInput / SetNodeSelected / SetNodeLocked
    std::string node_id;
    int input_id = -1;

    // SetNodeInput symmetric old/new state (restores exact value, presence, key order, and raw_json)
    bool had_old_value = false;
    JsonValue old_value;
    bool has_new_value = false;
    JsonValue new_value;
    bool old_raw_had_data = true;
    bool new_raw_had_data = true;
    bool old_raw_had_input_data = true;
    bool new_raw_had_input_data = true;
    std::optional<size_t> old_key_index;
    std::optional<size_t> new_key_index;
    std::optional<size_t> old_raw_key_index;
    std::optional<size_t> new_raw_key_index;

    // SetNodeSelected symmetric old/new state (transient UI selection only; never written to raw_json)
    bool old_selected = false;
    bool new_selected = false;

    // SetNodeLocked symmetric old/new state
    bool old_locked = false;
    bool new_locked = false;
    bool old_raw_had_is_locked = false;
    bool new_raw_had_is_locked = false;
    bool old_raw_is_locked = false;
    bool new_raw_is_locked = false;

    // SetNodeProperty uses old_value/new_value for the effective fields and preserves the
    // actual raw value and its key position independently (including an absent key).
    NodeAuthoringProperty property = NodeAuthoringProperty::Name;
    JsonValue old_raw_property;
    JsonValue new_raw_property;

    // MoveNode symmetric old/new state (used by atomic InsertNodeOnEdge drag-drop)
    double old_x = 0.0;
    double old_y = 0.0;
    double new_x = 0.0;
    double new_y = 0.0;
    bool old_position_dirty = false;
    bool new_position_dirty = true;

    AuthoringStep inverted() const;
    JsonValue to_json() const;
    static std::optional<AuthoringStep> from_json(const JsonValue& json);
};

// Serializable, idempotently replayable, strictly reversible authoring transaction.
// Stored alongside existing GraphCommand in GraphStore's unified undo/redo stack.
struct AuthoringTransaction {
    uint64_t coalesce_id = 0;
    std::vector<AuthoringStep> steps;

    bool empty() const noexcept { return steps.empty(); }
    AuthoringTransaction inverted() const;

    // Merges a consecutive single-input SetNodeInput transaction sharing the same non-zero coalesce_id,
    // node_id, and input_id (keeping the original old_* state and adopting the latest new_* state).
    // If the merged delta returns to the exact original state, `steps` is cleared (empty() == true)
    // so the caller can pop the redundant undo entry.
    bool try_coalesce_with(const AuthoringTransaction& next);

    JsonValue to_json() const;
    static std::optional<AuthoringTransaction> from_json(const JsonValue& json);
};

struct AuthoringApplyResult {
    bool ok = false;
    bool changed = false;
    bool only_edge_identity_changed = false;
    AuthoringTransaction transaction;

    // Convenience outputs for callers (e.g. newly assigned UUIDs, replaced/removed IDs).
    std::string created_node_id;
    std::string created_edge_id;
    std::vector<std::string> created_node_ids;
    std::vector<std::string> created_edge_ids;
    std::vector<std::string> replaced_edge_ids;
    std::vector<std::string> removed_node_ids;
    std::vector<std::string> removed_edge_ids;
    std::string error;
    std::vector<DocumentOpenWarning> clipboard_warnings = {};
};

enum class TransactionReplayMode : uint8_t {
    Strict,       // Validates graph invariants for external/forward transaction replay
    ExactHistory, // Used by GraphStore undo/redo to replay already-validated history entries losslessly
};

// Append a change to a normalized property, preserving both typed and raw values on undo.
void append_node_property_difference(AuthoringTransaction& transaction, const NodeRecord& old_node,
                                     const NodeRecord& new_node, NodeAuthoringProperty property);

bool can_extract_input_value(const GraphStore& store, const SchemaCatalog& catalog,
                             std::string_view node_id, int input_id);

// Validates the full edit before mutation (zero full-graph scratch copies), applies directly to
// GraphStore's existing nodes/edges vectors, and returns the exact minimal reversible transaction.
// current_store may supply the committed indices and runtime facts for a single edit when it owns
// these vectors. In-place batch steps use the evolving vectors directly.
// On failure, nodes and edges are guaranteed unmodified.
AuthoringApplyResult apply_authoring_edit(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringEdit& edit,
    const SchemaCatalog& catalog,
    const GraphStore* current_store = nullptr
);

// Apply mounted stock dropdown corrections, optionally as part of an authoring transaction.
void reconcile_dependent_dropdowns(
    std::span<NodeRecord> nodes,
    std::span<const size_t> candidates,
    const SchemaCatalog& catalog,
    ConnectionTypes& types,
    AuthoringTransaction* transaction = nullptr
);

// Single-parse stock application/chainner.chain paste directly onto GraphStore's vectors:
// parses utf8_json once (zero payload copy), computes coherent placement from resolved world bounds,
// filters arbitrary foreign edges deterministically without fabricating port 0, and returns the
// minimal reversible transaction. On failure, nodes and edges are guaranteed unmodified.
AuthoringApplyResult apply_paste_clipboard_chain(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    std::string_view utf8_json,
    const ClipboardPastePlacement& placement,
    bool select_created = true,
    std::string_view deterministic_seed = {},
    const SchemaCatalog* catalog = nullptr,
    bool complete_catalog = false
);

// Applies a serialized or inverted AuthoringTransaction directly to GraphStore's nodes/edges vectors.
// Used for undo, redo, and deterministic replay. Idempotent if the transaction's post-state is already
// present (returns ok=true, changed=false). On validation failure, guarantees zero mutation.
AuthoringApplyResult apply_authoring_transaction(
    std::vector<NodeRecord>& nodes,
    std::vector<EdgeRecord>& edges,
    const AuthoringTransaction& tx,
    TransactionReplayMode mode = TransactionReplayMode::Strict
);

} // namespace cn::app
