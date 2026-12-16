#pragma once

#include "core/chain_snapshot.hpp"
#include "core/document_open_warning.hpp"
#include "core/json.hpp"
#include "core/runtime_output_types.hpp"
#include "core/viewport.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace cn::app {

class SchemaCatalog;
struct AuthoringEdit;
struct AuthoringTransaction;
struct AuthoringApplyResult;
struct ClipboardPastePlacement;

// Exact currentMigration count from src/common/migrations.ts (5 legacy + 42 modern).
inline constexpr int kCurrentMigration = 47;
inline constexpr const char* kDefaultSaveVersion = "0.25.0";
inline constexpr std::string_view kNoteSchemaId = "chainner:utility:note";
inline constexpr std::string_view kPassThroughSchemaId = "chainner:utility:pass_through";
inline constexpr std::string_view kBreakpointNodeType = "breakPoint";

inline bool is_note_schema(std::string_view schema_id) noexcept {
    return schema_id == kNoteSchemaId;
}

inline bool is_breakpoint_node_type(std::string_view node_type) noexcept {
    return node_type == kBreakpointNodeType;
}

struct NodeRecord;
inline bool is_breakpoint_node(const NodeRecord& node) noexcept;

struct NodeRecord {
    std::string id;
    std::string schema_id;
    std::string node_type = "regularNode";
    std::string node_name;    // optional user-renamed title (data.nodeName)
    std::string parent_node;  // optional legacy iterator parentNode id

    double x = 0.0;
    double y = 0.0;
    double width = 240.0;
    double height = 160.0;
    bool has_width = false;
    bool has_height = false;

    // Stock data.nodeWidth, data.inputHeight, data.outputHeight & data.imageCompare.
    std::optional<double> node_width;
    JsonValue input_height = JsonValue::make_object();
    JsonValue output_height = JsonValue::make_object();
    JsonValue image_compare = JsonValue::make_object();

    bool selected = false;
    bool is_disabled = false;
    bool is_locked = false;
    bool is_collapsed = false;
    bool is_passthrough = false;

    // Parsed inputData map (stringified inputId -> JSON value).
    JsonValue input_data = JsonValue::make_object();

    // Preserved original node JSON object for lossless Save / Save As of unaffected
    // fields and unknown properties. Empty for newly synthesized nodes.
    JsonValue raw_json = JsonValue::make_object();

    // Fine-grained edit flags so unaffected nodes serialize 100% untouched.
    bool position_dirty = false;
    bool disabled_dirty = false;
    // Transient UI selection history: true once this node's selection changed in the
    // current document so interactive Save writes "selected": false on deselected nodes
    // while leaving untouched nodes and canonical dirty tracking unaffected.
    bool selection_touched = false;
};

inline bool is_breakpoint_node(const NodeRecord& node) noexcept {
    return is_breakpoint_node_type(node.node_type);
}

struct EdgeRecord {
    std::string id;
    std::string source;
    std::string source_handle;
    std::string target;
    std::string target_handle;
    std::string edge_type = "main";
    bool animated = false;

    // Parsed numeric port IDs (extracted from "<nodeId>-<portId>").
    int source_output_id = 0;
    int target_input_id = 0;

    // Preserved original edge JSON object for lossless Save / Save As.
    JsonValue raw_json = JsonValue::make_object();

    // Parsed initial selection state from .chn (used to restore edge selection on load).
    bool selected = false;
    // Transient UI selection history: true once this edge participated in interactive
    // selection in the current document so interactive Save writes "selected": false if
    // later deselected while leaving untouched edges and canonical dirty tracking unaffected.
    bool selection_touched = false;
};

struct DocumentEnvelope {
    bool has_envelope = true;
    std::string version = kDefaultSaveVersion;
    std::optional<int> migration = kCurrentMigration;
    std::string original_timestamp;
    std::string original_checksum;
    bool tampered_with = false;
    bool is_legacy_elements = false;

    // Unsafe legacy or future-migration formats are explicitly view-only so they are never
    // silently upgraded, corrupted on save, or mis-executed on the current backend.
    bool read_only = false;
    std::string read_only_reason;

    // Preserved envelope & content metadata WITHOUT duplicating node/edge arrays.
    // "content", "nodes", "edges", "viewport" hold null slot placeholders to preserve exact key order.
    JsonValue envelope_extras = JsonValue::make_object();
    JsonValue content_extras = JsonValue::make_object();
    JsonValue raw_viewport = JsonValue::make_object();

    std::string source_path;
    std::string display_name = "Untitled";
    bool is_synthetic_example = false;

    bool can_edit_and_save() const noexcept { return !read_only; }
    bool can_run() const noexcept {
        return !read_only && has_envelope && !is_legacy_elements
            && migration.has_value() && *migration == kCurrentMigration;
    }
};

struct ChnDocument {
    DocumentEnvelope envelope;
    std::vector<NodeRecord> nodes;
    std::vector<EdgeRecord> edges;
    Viewport initial_viewport;
    bool has_unsaved_repairs = false;
};

// Every graph mutation is a serializable, replayable command applied to the single flat GraphStore.
struct NodeMoveEntry {
    std::string node_id;
    double old_x = 0.0;
    double old_y = 0.0;
    double new_x = 0.0;
    double new_y = 0.0;
};

struct NodeDisableEntry {
    std::string node_id;
    bool old_disabled = false;
    bool new_disabled = false;
};

struct GraphCommand {
    enum class Type : uint8_t {
        MoveNodes,
        SelectNodes,
        SetNodeDisabled,
        AuthoringTransaction,
    };

    Type type = Type::MoveNodes;
    uint64_t coalesce_id = 0; // non-zero session ID coalesces consecutive MoveNodes / input edits

    // MoveNodes payload
    std::vector<NodeMoveEntry> moves;

    // SelectNodes payload
    std::vector<std::string> old_selection;
    std::vector<std::string> new_selection;

    // SetNodeDisabled payload (single-node fields kept for compatibility; `disables` supports atomic multi-node toggle)
    std::string target_node_id;
    bool old_disabled = false;
    bool new_disabled = false;
    std::vector<NodeDisableEntry> disables;

    // AuthoringTransaction payload (minimal reversible delta; nullptr for other command types)
    std::shared_ptr<const cn::app::AuthoringTransaction> authoring_tx;

    static GraphCommand make_authoring(cn::app::AuthoringTransaction tx);

    JsonValue to_json() const;
    static std::optional<GraphCommand> from_json(const JsonValue& json);

    // Produces the inverse command for undo/redo.
    std::optional<GraphCommand> inverted() const;
};

// Compact flat CSR adjacency index built lazily on GraphStore and shared across
// hit-testing, layout, port inspection, and bulk connection compatibility queries.
struct GraphTopologyIndex {
    static constexpr uint32_t kInvalidNodeIndex = ~0u;

    // Outgoing edges for node u are out_edges[out_offset[u] .. out_offset[u + 1]).
    // Values are indices into GraphStore::edges() in original edge order.
    std::vector<uint32_t> out_offset;
    std::vector<uint32_t> out_edges;

    // Incoming edges for node v are in_edges[in_offset[v] .. in_offset[v + 1]).
    // Values are indices into GraphStore::edges() in original edge order.
    std::vector<uint32_t> in_offset;
    std::vector<uint32_t> in_edges;

    // Resolved endpoint node indices per edge (size == edges.size()), kInvalidNodeIndex if dangling.
    std::vector<uint32_t> edge_source_node;
    std::vector<uint32_t> edge_target_node;

    // Lazy reachability for graph-dependent dropdown predicates, derived from this topology.
    uint64_t dropdown_catalog_generation = 0;
    std::vector<uint8_t> dropdown_reachability;
};

// The single authoritative flat graph store.
// Renderers and platform layers receive ONLY const GraphStore& and never mutate it.
class GraphStore {
public:
    GraphStore();
    GraphStore(const GraphStore& other);
    GraphStore& operator=(const GraphStore& other);
    GraphStore(GraphStore&& other);
    GraphStore& operator=(GraphStore&& other);

    // Explicit document initialization (replaces store contents, assigns a new document_id,
    // resets undo/redo and marks the initial state token as saved).
    void load_document(ChnDocument doc);
    std::vector<DocumentOpenWarning> revalidate_editor_catalog(const SchemaCatalog& catalog);

    // Applies a serializable mutation command to the flat store. Returns true if state changed.
    bool apply(const GraphCommand& cmd, bool record_undo = true);

    // Bounded O(K) reversible move gesture for interactive canvas drags:
    // previews live coordinates without touching undo/redo until finish_move_gesture(),
    // preserving redo history and saved revision on net-zero drags or cancel_move_gesture().
    bool begin_move_gesture(const std::vector<std::string>& node_ids, uint64_t session_id = 0, int display_grid = 0);
    bool update_move_gesture(double dx, double dy);
    bool finish_move_gesture(bool record_undo = true);
    bool cancel_move_gesture();
    void discard_move_gesture() noexcept;
    bool has_active_move_gesture() const noexcept { return active_move_gesture_.active; }

    // Validates and applies a typed authoring edit directly against the flat store,
    // committing its minimal reversible AuthoringTransaction into the unified undo/redo history.
    // The optional ascending selection IDs belong to the current history checkpoint.
    AuthoringApplyResult apply_authoring(
        const AuthoringEdit& edit,
        const SchemaCatalog& catalog,
        bool record_undo = true,
        std::span<const std::string> checkpoint_edge_selection = {}
    );

    // Single-parse stock clipboard chain paste directly into the unified undo/redo history
    // (avoids separate inspect+paste double-parsing and 64 MiB payload copying).
    AuthoringApplyResult paste_clipboard_chain(
        std::string_view utf8_json,
        const ClipboardPastePlacement& placement,
        bool select_created = true,
        bool record_undo = true,
        std::string_view deterministic_seed = {},
        const SchemaCatalog* catalog = nullptr,
        bool complete_catalog = false
    );

    bool can_undo() const noexcept { return !undo_stack_.empty(); }
    bool can_redo() const noexcept { return !redo_stack_.empty(); }
    bool undo(std::vector<std::string>* restored_rewire_selection = nullptr);
    bool redo();

    // Marks the current state saved (synchronous callers).
    void mark_saved(std::string path, std::string display_name);

    // Marks an asynchronously snapshotted state as saved iff expected_doc_id still matches the
    // active document. Compares live graph content against the immutable canonical snapshot that
    // was written to disk so concurrent edits, undo/redo, repeated values, and Save As preserve
    // exact dirty state.
    bool mark_saved(
        uint64_t expected_doc_id,
        uint64_t snapshotted_state_token,
        std::shared_ptr<const CanonicalChainSnapshot> snapshotted_canonical,
        std::string path,
        std::string display_name,
        bool update_path = true
    );

    // Read-only accessors (used by renderer, layout, serializer, backend JSON builder)
    const std::vector<NodeRecord>& nodes() const noexcept { return nodes_; }
    const std::vector<EdgeRecord>& edges() const noexcept { return edges_; }
    const DocumentEnvelope& envelope() const noexcept { return envelope_; }
    // A preference change alone leaves the dirty indicator as it was. The next graph mutation,
    // load, or completed save compares the positions at the current grid spacing.
    void set_display_grid(int grid) noexcept { display_grid_ = grid > 0 ? grid : 0; }
    int display_grid() const noexcept { return display_grid_; }
    // Captures an immutable canonical snapshot on demand (O(1) shared baseline when clean,
    // O(N + E) structural copy when dirty; never called on ordinary edits or pointer moves).
    std::shared_ptr<const CanonicalChainSnapshot> capture_canonical_snapshot() const;
    // Compares the current live graph directly against a captured snapshot without sorting or
    // serializing JSON (O(1) when comparing against the current baseline pointer).
    bool matches_canonical_snapshot(const CanonicalChainSnapshot& snapshot) const;
    uint64_t instance_id() const noexcept { return instance_id_; }
    uint64_t document_id() const noexcept { return document_id_; }
    uint64_t current_state_token() const noexcept { return current_state_token_; }
    std::optional<uint64_t> saved_state_token() const noexcept { return saved_state_token_; }
    uint64_t revision() const noexcept { return revision_; }
    // Fine-grained monotonic change counters so downstream caches avoid false invalidation:
    //   topology_revision: node/edge add/remove, lock toggle, load_document
    //   layout_revision:   node/edge add/remove, node rename, edits affecting card or port layout, load_document
    //   content_revision:  topology + SetNodeInput + SetNodeDisabled
    //   geometry_revision: layout + MoveNodes
    //   selection_revision: SelectNodes + selection changes from node add/remove
    uint64_t topology_revision() const noexcept { return topology_revision_; }
    uint64_t layout_revision() const noexcept { return layout_revision_; }
    uint64_t content_revision() const noexcept { return content_revision_; }
    uint64_t geometry_revision() const noexcept { return geometry_revision_; }
    uint64_t selection_revision() const noexcept { return selection_revision_; }
    uint64_t runtime_output_revision() const noexcept { return runtime_output_revision_; }
    const RuntimeOutputTypes* runtime_output_types(std::string_view node_id) const noexcept;
    uint64_t bind_runtime_output_types(std::string_view node_id, bool temporary = false);
    bool update_runtime_output_types(std::string_view node_id, uint64_t generation,
                                     RuntimeOutputTypes types);
    bool invalidate_runtime_output_types(std::span<const std::string_view> roots);
    void clear_runtime_output_types(bool temporary_only = false, std::vector<std::string>* changed_nodes = nullptr);
    bool reconcile_dropdowns_for_output_changes(std::span<const std::string> sources, const SchemaCatalog& catalog);
    bool is_dirty() const noexcept { return cached_is_dirty_; }
    size_t undo_depth() const noexcept { return undo_stack_.size(); }
    size_t redo_depth() const noexcept { return redo_stack_.size(); }

    const NodeRecord* find_node(std::string_view id) const noexcept;
    std::optional<size_t> find_node_index(std::string_view id) const noexcept;

    // Lazy O(N + E) flat CSR adjacency index cached for the current topology_revision().
    const GraphTopologyIndex& topology_index() const;

    // Resolves legacy parentNode positions. A display grid projects each local position before summing it.
    void resolve_world_position(size_t node_index, double& out_x, double& out_y, int display_grid = 0) const noexcept;

    // O(1) maintained selection accessors (ascending node index order).
    const std::vector<size_t>& selected_node_indices() const noexcept { return selected_indices_; }
    bool has_selection() const noexcept { return !selected_indices_.empty(); }
    const NodeRecord* primary_selected_node() const noexcept;
    std::string_view primary_selected_node_id() const noexcept;
    std::vector<std::string> selected_node_ids() const;

    // Marks the specified live edges as having participated in interactive selection
    // via a lazy topology-scoped edge index (O(|edge_ids|) after index build; transient UI
    // metadata only — never dirties the document or enters undo history).
    void mark_edges_selection_touched(std::span<const std::string> edge_ids);

private:
    struct RepeatedConnection {
        std::shared_ptr<const AuthoringTransaction> transaction;
        size_t removal_index = 0; // Index in forward replay after the preceding renewals.
        bool restore_selection = false;
    };

    struct UndoEntry {
        GraphCommand command;
        uint64_t before_token = 0;
        uint64_t after_token = 0;
        // Pre-edit dirty flags captured for MoveNodes / SetNodeDisabled so undo and
        // out-and-back coalesced drags leave loaded raw_json dirty flags untouched.
        std::vector<bool> old_position_dirty;
        std::vector<bool> old_disabled_dirty;
        std::vector<std::string> replaced_edge_selection;
        std::vector<RepeatedConnection> prior_repeated_connections;
    };

    struct ActiveMoveGesture {
        bool active = false;
        uint64_t session_id = 0;
        uint64_t pre_gesture_token = 0;
        int display_grid = 0;
        std::vector<NodeMoveEntry> entries;
        std::vector<bool> old_position_dirty;
    };

    void rebuild_index();
    void rebuild_edge_index() const;
    void rebuild_selected_indices();
    void rebuild_topology_index() const;
    void refresh_dirty_node(std::string_view node_id);
    void adjust_live_edge(const EdgeRecord& edge, int delta);
    void recompute_dirty_nodes_against_saved();
    void recompute_dirty_edges_against_saved() noexcept;
    void update_cached_is_dirty();
    void update_index_for_transaction(const cn::app::AuthoringTransaction& tx);
    void on_transaction_applied(const cn::app::AuthoringTransaction& tx);
    void on_edge_order_changed() noexcept;
    void append_dropdown_recipients(std::span<const size_t> sources, const SchemaCatalog& catalog,
                                    std::vector<size_t>& candidates);
    void reconcile_dropdown_edits(cn::app::AuthoringTransaction& tx, const SchemaCatalog& catalog);
    void clear_tentative_coalesce_redo() noexcept;
    void commit_history_command(
        GraphCommand cmd,
        bool record_undo,
        std::vector<bool> old_position_dirty = {},
        std::vector<bool> old_disabled_dirty = {},
        std::vector<std::string> replaced_edge_selection = {}
    );
    bool apply_impl(const GraphCommand& cmd, bool exact_history = false);
    static void append_repeated_connection_steps(AuthoringTransaction& transaction,
        std::span<const RepeatedConnection> changes, bool inverse);
    static void append_repeated_connection_selection(
        std::span<const RepeatedConnection> changes, std::vector<std::string>& ids);
    bool reapply_connection_checkpoint(std::vector<std::string>* restored_selection = nullptr);
    bool replay_history(const GraphCommand& cmd, const UndoEntry& entry, bool undo);

    DocumentEnvelope envelope_;
    std::vector<NodeRecord> nodes_;
    std::vector<EdgeRecord> edges_;
    std::unordered_map<std::string, size_t, TransparentStringHash, std::equal_to<>> index_by_id_;
    std::vector<size_t> selected_indices_;

    // Incremental O(K) dirty tracking against the immutable saved baseline snapshot:
    //   - `dirty_node_ids_` holds only node IDs whose live canonical projection differs from `saved_snapshot_`.
    //   - `live_edge_counts_` maintains the live canonical edge endpoint multiset in O(1) per edge mutation.
    //   - `dirty_edge_key_count_` counts distinct edge endpoint keys whose live count != saved count.
    std::shared_ptr<const CanonicalChainSnapshot> saved_snapshot_;
    std::unordered_set<std::string, TransparentStringHash, std::equal_to<>> dirty_node_ids_;
    CanonicalEdgeMultiset live_edge_counts_;
    size_t dirty_edge_key_count_ = 0u;
    bool has_duplicate_live_node_ids_ = false;
    bool duplicate_nodes_dirty_ = false;
    bool cached_is_dirty_ = false;
    int display_grid_ = 0;
    int compared_display_grid_ = 0;

    mutable GraphTopologyIndex topology_index_;
    mutable bool topology_index_valid_ = false;
    mutable std::unordered_map<std::string, size_t, TransparentStringHash, std::equal_to<>> edge_index_by_id_;
    mutable bool edge_index_valid_ = false;
    mutable bool has_duplicate_live_edge_ids_ = false;

    std::vector<UndoEntry> undo_stack_;
    std::vector<UndoEntry> redo_stack_;
    // The live wire IDs/order may differ from the last logically distinct history state.
    std::vector<RepeatedConnection> repeated_connections_;
    ActiveMoveGesture active_move_gesture_;
    uint64_t tentative_coalesce_id_ = 0;
    GraphCommand::Type tentative_coalesce_type_ = GraphCommand::Type::MoveNodes;
    std::vector<UndoEntry> tentative_coalesce_redo_;

    uint64_t instance_id_ = 0;
    uint64_t document_id_ = 1;
    uint64_t next_state_token_ = 2;
    uint64_t current_state_token_ = 1;
    std::optional<uint64_t> saved_state_token_ = 1;
    uint64_t revision_ = 0;
    uint64_t topology_revision_ = 0;
    uint64_t layout_revision_ = 0;
    uint64_t content_revision_ = 0;
    uint64_t geometry_revision_ = 0;
    uint64_t selection_revision_ = 0;
    struct RuntimeNode {
        uint64_t generation = 0;
        RuntimeOutputTypes types;
        bool temporary = false;
        bool operator==(const RuntimeNode&) const = default;
    };
    std::unordered_map<std::string, RuntimeNode, TransparentStringHash, std::equal_to<>> runtime_nodes_;
    uint64_t next_runtime_generation_ = 0;
    uint64_t runtime_output_revision_ = 0;
};

// The node ids of the last settled chain. A node that leaves the chain by any edit, undo, redo or document
// replacement is reported once, in the order the chain held it; a node that keeps its id is never reported.
// Called after a document replacement is complete, so reopening a chain with the same ids reports nothing.
class SettledNodeIds {
public:
    std::vector<std::string> take_departed(const GraphStore& store);

private:
    uint64_t topology_revision_ = 0;
    std::vector<std::string> ids_;
};

} // namespace cn::app
