#pragma once

#include "core/document_open_warning.hpp"
#include "core/json.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cn::app {

struct ChnDocument;
struct EdgeRecord;
struct AuthoringTransaction;
struct NodeSchema;
class GraphStore;
class SchemaCatalog;

struct EditorPortKey {
    size_t node_idx = 0;
    int port_id = 0;
    bool operator==(const EditorPortKey&) const noexcept = default;
};

struct EditorPortKeyHash {
    size_t operator()(const EditorPortKey& key) const noexcept {
        const size_t h1 = std::hash<size_t>{}(key.node_idx);
        const size_t h2 = std::hash<int>{}(key.port_id);
        return h1 ^ (h2 + 0x9e3779b97f4a7c15ull + (h1 << 6) + (h1 >> 2));
    }
};

// An editor edge with parsed handles and indices into the document records.
struct ProjectedEditorEdge {
    size_t source = 0;
    int source_output_id = 0;
    size_t target = 0;
    int target_input_id = 0;
    size_t record_index = 0;
};

struct DroppedEditorEdge {
    std::optional<size_t> source_node;
    std::optional<size_t> target_node;
    std::string reason;
};

using InputOverridesByPort = std::unordered_map<int, std::optional<JsonValue>>;
using InputOverridesByNode = std::unordered_map<size_t, InputOverridesByPort>;

enum class EdgeProjectionPurpose { Document, Run };

std::vector<ProjectedEditorEdge> project_editor_edges(
    std::span<const EdgeRecord> raw_edges,
    const std::unordered_map<std::string_view, size_t>& node_index_by_id,
    std::span<const NodeSchema* const> schemas,
    std::vector<DroppedEditorEdge>& dropped,
    EdgeProjectionPurpose purpose,
    const InputOverridesByNode& overrides = {},
    const std::vector<uint8_t>* scope = nullptr
);

bool document_has_missing_editor_schemas(const ChnDocument& document, const SchemaCatalog& catalog) noexcept;
// Prepare the accepted in-memory document. When a partial catalog lacks a schema,
// leave the graph intact until a later open with complete schema information.
// Staged-only schemas never authorize repairs to authored values or port IDs.
std::vector<DocumentOpenWarning> normalize_editor_document(
    ChnDocument& document, const SchemaCatalog& catalog, bool complete_catalog
);

std::vector<DocumentOpenWarning> prepare_editor_catalog_revalidation(
    const GraphStore& store, const SchemaCatalog& catalog, AuthoringTransaction& transition
);

} // namespace cn::app
