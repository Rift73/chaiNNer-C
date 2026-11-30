#include "core/chain_snapshot.hpp"

#include "core/graph_store.hpp"
#include "core/settings.hpp"

#include <cmath>
#include <cstdint>

namespace cn::app {
namespace {

// Lightweight non-owning projection of one optional durable JSON property.
// Enables one single shared projection routine to serve both owned snapshot capture
// (load/save) and zero-allocation live-vs-saved comparison on single-node edits/moves.
struct FieldView {
    enum class Kind : uint8_t {
        Absent,
        JsonPtr,
        Bool,
        Number,
        String,
        EmptyObject,
    };

    Kind kind = Kind::Absent;
    const JsonValue* ptr = nullptr;
    bool bool_val = false;
    double num_val = 0.0;
    std::string_view str_val;

    static FieldView from_ptr(const JsonValue* p) noexcept {
        if (!p) return {};
        FieldView f;
        f.kind = Kind::JsonPtr;
        f.ptr = p;
        return f;
    }
    static FieldView from_bool(bool b) noexcept {
        FieldView f;
        f.kind = Kind::Bool;
        f.bool_val = b;
        return f;
    }
    static FieldView from_number(double n) noexcept {
        FieldView f;
        f.kind = Kind::Number;
        f.num_val = n;
        return f;
    }
    static FieldView from_string(std::string_view s) noexcept {
        FieldView f;
        f.kind = Kind::String;
        f.str_val = s;
        return f;
    }
    static FieldView empty_object() noexcept {
        FieldView f;
        f.kind = Kind::EmptyObject;
        return f;
    }
};

struct CanonicalNodeView {
    FieldView id;
    FieldView type;
    FieldView pos_x;
    FieldView pos_y;

    FieldView schema_id;
    FieldView input_data;
    FieldView input_height;
    FieldView output_height;
    FieldView node_width;
    FieldView image_compare;
    FieldView is_disabled;
    FieldView is_locked;
    FieldView is_collapsed;
    FieldView is_passthrough;
    FieldView node_name;
};

// Single authoritative durable projection matching BOTH src/common/nodes/chainSnapshot.ts AND
// save_file.cpp build_node_json_from_snapshot(). For loaded nodes (`raw_json` non-empty),
// reads exact key presence/values from `raw_json` (retaining absent vs explicit false / "" / {}
// distinctions and leaving unknown fields untouched in `raw_json`), applying the same
// authored edits and local display positions as the file snapshot.
CanonicalNodeView project_node_view(const NodeRecord& n, int display_grid) noexcept {
    CanonicalNodeView v;
    const double x = display_grid > 0 ? snap_coordinate_to_grid(n.x, display_grid) : n.x;
    const double y = display_grid > 0 ? snap_coordinate_to_grid(n.y, display_grid) : n.y;
    const bool has_raw = n.raw_json.is_object() && !n.raw_json.as_object().empty();
    if (has_raw) {
        v.id = FieldView::from_ptr(n.raw_json.find("id"));
        v.type = FieldView::from_ptr(n.raw_json.find("type"));

        if (n.position_dirty || (display_grid > 0 && (x != n.x || y != n.y))) {
            v.pos_x = FieldView::from_number(x);
            v.pos_y = FieldView::from_number(y);
        } else if (const JsonValue* pos = n.raw_json.find("position"); pos && pos->is_object()) {
            v.pos_x = FieldView::from_ptr(pos->find("x"));
            v.pos_y = FieldView::from_ptr(pos->find("y"));
        }

        if (const JsonValue* data = n.raw_json.find("data"); data && data->is_object()) {
            v.schema_id = FieldView::from_ptr(data->find("schemaId"));
            v.input_data = FieldView::from_ptr(data->find("inputData"));
            v.input_height = FieldView::from_ptr(data->find("inputHeight"));
            v.output_height = FieldView::from_ptr(data->find("outputHeight"));
            v.node_width = FieldView::from_ptr(data->find("nodeWidth"));
            v.image_compare = FieldView::from_ptr(data->find("imageCompare"));

            if (n.disabled_dirty) {
                if (n.is_disabled) {
                    v.is_disabled = FieldView::from_bool(true);
                } else if (data->contains("isDisabled")) {
                    v.is_disabled = FieldView::from_bool(false);
                }
            } else {
                v.is_disabled = FieldView::from_ptr(data->find("isDisabled"));
            }

            v.is_locked = FieldView::from_ptr(data->find("isLocked"));
            v.is_collapsed = FieldView::from_ptr(data->find("isCollapsed"));
            v.is_passthrough = FieldView::from_ptr(data->find("isPassthrough"));
            v.node_name = FieldView::from_ptr(data->find("nodeName"));
        }
        return v;
    }

    // Newly synthesized node without imported raw_json: mirrors save_file.cpp
    // build_node_json_from_snapshot() exactly.
    v.id = FieldView::from_string(n.id);
    v.type = FieldView::from_string(n.node_type);
    v.pos_x = FieldView::from_number(x);
    v.pos_y = FieldView::from_number(y);
    v.schema_id = FieldView::from_string(n.schema_id);
    v.input_data = n.input_data.is_object()
        ? FieldView::from_ptr(&n.input_data)
        : FieldView::empty_object();

    if (n.input_height.is_object() && !n.input_height.as_object().empty()) {
        v.input_height = FieldView::from_ptr(&n.input_height);
    }
    if (n.output_height.is_object() && !n.output_height.as_object().empty()) {
        v.output_height = FieldView::from_ptr(&n.output_height);
    }
    if (n.node_width.has_value() && std::isfinite(*n.node_width)) {
        v.node_width = FieldView::from_number(*n.node_width);
    }
    if (n.image_compare.is_object() && !n.image_compare.as_object().empty()) {
        v.image_compare = FieldView::from_ptr(&n.image_compare);
    }
    if (n.is_disabled) v.is_disabled = FieldView::from_bool(true);
    if (n.is_locked) v.is_locked = FieldView::from_bool(true);
    if (n.is_collapsed) v.is_collapsed = FieldView::from_bool(true);
    if (n.is_passthrough) v.is_passthrough = FieldView::from_bool(true);
    if (!n.node_name.empty()) v.node_name = FieldView::from_string(n.node_name);
    return v;
}

std::optional<JsonValue> materialize_field(const FieldView& f) {
    switch (f.kind) {
        case FieldView::Kind::Absent:
            return std::nullopt;
        case FieldView::Kind::JsonPtr:
            return *f.ptr;
        case FieldView::Kind::Bool:
            return JsonValue(f.bool_val);
        case FieldView::Kind::Number:
            if (!std::isfinite(f.num_val)) {
                return JsonValue(nullptr);
            }
            return JsonValue(f.num_val == 0.0 ? 0.0 : f.num_val);
        case FieldView::Kind::String:
            return JsonValue(f.str_val);
        case FieldView::Kind::EmptyObject:
            return JsonValue::make_object();
    }
    return std::nullopt;
}

bool field_matches(const FieldView& f, const std::optional<JsonValue>& saved) noexcept {
    switch (f.kind) {
        case FieldView::Kind::Absent:
            return !saved.has_value();
        case FieldView::Kind::JsonPtr:
            return saved.has_value() && (*f.ptr == *saved);
        case FieldView::Kind::Bool:
            return saved.has_value() && saved->is_bool() && saved->as_bool() == f.bool_val;
        case FieldView::Kind::Number:
            if (!saved.has_value()) return false;
            if (!std::isfinite(f.num_val)) {
                return saved->is_null() || (saved->is_number() && !std::isfinite(saved->as_number()));
            }
            return saved->is_number() && std::isfinite(saved->as_number()) && saved->as_number() == f.num_val;
        case FieldView::Kind::String:
            return saved.has_value() && saved->is_string() && saved->as_string() == f.str_val;
        case FieldView::Kind::EmptyObject:
            return saved.has_value() && saved->is_object() && saved->as_object().empty();
    }
    return false;
}

bool opt_json_equal(const std::optional<JsonValue>& a, const std::optional<JsonValue>& b) noexcept {
    if (a.has_value() != b.has_value()) return false;
    return !a.has_value() || (*a == *b);
}

size_t mix_hash(size_t seed, size_t value) noexcept {
    seed ^= value + static_cast<size_t>(0x9e3779b97f4a7c15ULL) + (seed << 6u) + (seed >> 2u);
    return seed;
}

bool edge_multisets_equal(
    const CanonicalEdgeMultiset& a,
    size_t a_total,
    const CanonicalEdgeMultiset& b,
    size_t b_total
) noexcept {
    if (a_total != b_total || a.size() != b.size()) {
        return false;
    }
    for (const auto& [key, cnt] : a) {
        const auto it = b.find(key);
        if (it == b.end() || it->second != cnt) {
            return false;
        }
    }
    return true;
}

CanonicalNodeState project_canonical_node(const NodeRecord& node, int display_grid) {
    const CanonicalNodeView v = project_node_view(node, display_grid);
    CanonicalNodeState out;
    out.id = materialize_field(v.id);
    out.type = materialize_field(v.type);
    out.pos_x = materialize_field(v.pos_x);
    out.pos_y = materialize_field(v.pos_y);
    out.schema_id = materialize_field(v.schema_id);
    out.input_data = materialize_field(v.input_data);
    out.input_height = materialize_field(v.input_height);
    out.output_height = materialize_field(v.output_height);
    out.node_width = materialize_field(v.node_width);
    out.image_compare = materialize_field(v.image_compare);
    out.is_disabled = materialize_field(v.is_disabled);
    out.is_locked = materialize_field(v.is_locked);
    out.is_collapsed = materialize_field(v.is_collapsed);
    out.is_passthrough = materialize_field(v.is_passthrough);
    out.node_name = materialize_field(v.node_name);
    return out;
}

} // namespace

bool CanonicalNodeState::operator==(const CanonicalNodeState& rhs) const noexcept {
    return opt_json_equal(pos_x, rhs.pos_x)
        && opt_json_equal(pos_y, rhs.pos_y)
        && opt_json_equal(is_disabled, rhs.is_disabled)
        && opt_json_equal(is_locked, rhs.is_locked)
        && opt_json_equal(is_collapsed, rhs.is_collapsed)
        && opt_json_equal(is_passthrough, rhs.is_passthrough)
        && opt_json_equal(node_name, rhs.node_name)
        && opt_json_equal(node_width, rhs.node_width)
        && opt_json_equal(id, rhs.id)
        && opt_json_equal(type, rhs.type)
        && opt_json_equal(schema_id, rhs.schema_id)
        && opt_json_equal(input_height, rhs.input_height)
        && opt_json_equal(output_height, rhs.output_height)
        && opt_json_equal(image_compare, rhs.image_compare)
        && opt_json_equal(input_data, rhs.input_data);
}

size_t CanonicalEdgeHash::operator()(const CanonicalEdgeEntry& e) const noexcept {
    const std::hash<std::string_view> sh;
    size_t h = sh(e.source);
    h = mix_hash(h, e.has_source_handle ? 1u : 0u);
    if (e.has_source_handle) {
        h = mix_hash(h, sh(e.source_handle));
    }
    h = mix_hash(h, sh(e.target));
    h = mix_hash(h, e.has_target_handle ? 1u : 0u);
    if (e.has_target_handle) {
        h = mix_hash(h, sh(e.target_handle));
    }
    return h;
}

bool node_matches_canonical(const NodeRecord& node, const CanonicalNodeState& expected, int display_grid) noexcept {
    const CanonicalNodeView v = project_node_view(node, display_grid);
    // Check fast scalar/drag-hot fields first so pointer moves short-circuit immediately
    // without touching inputData or nested objects.
    return field_matches(v.pos_x, expected.pos_x)
        && field_matches(v.pos_y, expected.pos_y)
        && field_matches(v.is_disabled, expected.is_disabled)
        && field_matches(v.is_locked, expected.is_locked)
        && field_matches(v.is_collapsed, expected.is_collapsed)
        && field_matches(v.is_passthrough, expected.is_passthrough)
        && field_matches(v.node_name, expected.node_name)
        && field_matches(v.node_width, expected.node_width)
        && field_matches(v.id, expected.id)
        && field_matches(v.type, expected.type)
        && field_matches(v.schema_id, expected.schema_id)
        && field_matches(v.input_height, expected.input_height)
        && field_matches(v.output_height, expected.output_height)
        && field_matches(v.image_compare, expected.image_compare)
        && field_matches(v.input_data, expected.input_data);
}

CanonicalEdgeEntry canonicalize_edge_record(const EdgeRecord& edge) {
    CanonicalEdgeEntry entry;
    if (edge.raw_json.is_object() && !edge.raw_json.as_object().empty()) {
        if (const JsonValue* v = edge.raw_json.find("source"); v && v->is_string()) {
            entry.source = v->as_string();
        } else {
            entry.source = edge.source;
        }
        if (const JsonValue* v = edge.raw_json.find("sourceHandle"); v && v->is_string()) {
            entry.has_source_handle = true;
            entry.source_handle = v->as_string();
        }
        if (const JsonValue* v = edge.raw_json.find("target"); v && v->is_string()) {
            entry.target = v->as_string();
        } else {
            entry.target = edge.target;
        }
        if (const JsonValue* v = edge.raw_json.find("targetHandle"); v && v->is_string()) {
            entry.has_target_handle = true;
            entry.target_handle = v->as_string();
        }
        return entry;
    }

    entry.source = edge.source;
    entry.has_source_handle = !edge.source_handle.empty();
    if (entry.has_source_handle) {
        entry.source_handle = edge.source_handle;
    }
    entry.target = edge.target;
    entry.has_target_handle = !edge.target_handle.empty();
    if (entry.has_target_handle) {
        entry.target_handle = edge.target_handle;
    }
    return entry;
}

CanonicalChainSnapshot compute_canonical_chain_snapshot(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    int display_grid
) {
    CanonicalChainSnapshot snap;
    snap.nodes.reserve(nodes.size());
    for (const NodeRecord& n : nodes) {
        CanonicalNodeState state = project_canonical_node(n, display_grid);
        if (!snap.nodes.try_emplace(n.id, std::move(state)).second) {
            snap.duplicate_nodes.emplace_back(n.id, std::move(state));
        }
    }

    snap.edges.reserve(edges.size());
    for (const EdgeRecord& e : edges) {
        ++snap.edges[canonicalize_edge_record(e)];
    }
    snap.total_edge_count = edges.size();
    return snap;
}

bool nodes_match_canonical_snapshot_multiset(
    const std::vector<NodeRecord>& nodes,
    const CanonicalChainSnapshot& expected,
    int display_grid
) {
    if (nodes.size() != expected.total_node_count()) {
        return false;
    }
    std::unordered_map<std::string_view, std::vector<const CanonicalNodeState*>> expected_by_id;
    expected_by_id.reserve(expected.nodes.size());
    for (const auto& [id, state] : expected.nodes) {
        expected_by_id[id].push_back(&state);
    }
    for (const auto& [id, state] : expected.duplicate_nodes) {
        expected_by_id[id].push_back(&state);
    }

    for (const NodeRecord& n : nodes) {
        const auto it = expected_by_id.find(n.id);
        if (it == expected_by_id.end()) {
            return false;
        }
        auto& bucket = it->second;
        bool matched = false;
        for (size_t i = 0; i < bucket.size(); ++i) {
            if (node_matches_canonical(n, *bucket[i], display_grid)) {
                bucket[i] = bucket.back();
                bucket.pop_back();
                matched = true;
                break;
            }
        }
        if (!matched) {
            return false;
        }
    }
    return true;
}

bool graph_matches_canonical_snapshot(
    const std::vector<NodeRecord>& nodes,
    bool has_duplicate_live_node_ids,
    const CanonicalEdgeMultiset& live_edges,
    size_t live_edge_total,
    const CanonicalChainSnapshot& expected,
    int display_grid
) {
    if (nodes.size() != expected.total_node_count()) {
        return false;
    }
    if (!edge_multisets_equal(live_edges, live_edge_total, expected.edges, expected.total_edge_count)) {
        return false;
    }
    if (has_duplicate_live_node_ids || expected.has_duplicate_node_ids()) {
        return nodes_match_canonical_snapshot_multiset(nodes, expected, display_grid);
    }
    for (const NodeRecord& n : nodes) {
        const auto it = expected.nodes.find(n.id);
        if (it == expected.nodes.end() || !node_matches_canonical(n, it->second, display_grid)) {
            return false;
        }
    }
    return true;
}

} // namespace cn::app
