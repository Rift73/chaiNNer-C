#include "core/save_file.hpp"

#include "atomic_file.hpp"
#include "core/hash_base64.hpp"
#include "core/migrations.hpp"
#include "core/settings.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cwctype>
#include <fstream>
#include <sstream>

namespace cn::app {
namespace {

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

ChnLoadResult not_a_chain(std::string_view reason) {
    ChnLoadResult res;
    res.ok = false;
    res.error = "The file is not a chaiNNer chain, or it is damaged: ";
    res.error.append(reason);
    res.error.push_back('.');
    return res;
}

bool parse_semver_triple(std::string_view v, std::array<int, 3>& out) noexcept {
    out = {0, 0, 0};
    size_t i = 0;
    while (i < v.size() && (v[i] < '0' || v[i] > '9')) {
        ++i;
    }
    if (i >= v.size()) return false;
    for (size_t part = 0; part < 3 && i < v.size(); ++part) {
        int val = 0;
        const char* first = v.data() + i;
        while (i < v.size() && v[i] >= '0' && v[i] <= '9') {
            ++i;
        }
        const char* last = v.data() + i;
        if (first == last) break;
        std::from_chars(first, last, val);
        out[part] = val;
        if (i < v.size() && v[i] == '.') {
            ++i;
        } else {
            break;
        }
    }
    return true;
}

bool version_gt(std::string_view lhs, std::string_view rhs) noexcept {
    std::array<int, 3> a{};
    std::array<int, 3> b{};
    if (!parse_semver_triple(lhs, a) || !parse_semver_triple(rhs, b)) {
        return false;
    }
    return a > b;
}

bool is_finite_number(const JsonValue* v) noexcept {
    return v && v->is_number() && std::isfinite(v->as_number());
}

JsonValue extract_object_metadata_with_slots(
    const JsonValue& obj,
    std::initializer_list<std::string_view> slotted_keys
) {
    JsonValue out = JsonValue::make_object();
    if (!obj.is_object()) return out;
    for (const auto& [k, v] : obj.as_object()) {
        bool is_slot = false;
        for (std::string_view sk : slotted_keys) {
            if (k == sk) {
                is_slot = true;
                break;
            }
        }
        if (is_slot) {
            out.set(k, JsonValue(nullptr));
        } else {
            out.set(k, v);
        }
    }
    return out;
}

NodeRecord parse_node_record(const JsonValue& node_json) {
    NodeRecord n;
    n.raw_json = node_json;
    if (const JsonValue* id = node_json.find("id"); id && id->is_string()) {
        n.id = id->as_string();
    }
    if (const JsonValue* type = node_json.find("type"); type && type->is_string()) {
        n.node_type = type->as_string();
    }
    if (const JsonValue* pos = node_json.find("position"); pos && pos->is_object()) {
        if (const JsonValue* px = pos->find("x"); is_finite_number(px)) n.x = px->as_number();
        if (const JsonValue* py = pos->find("y"); is_finite_number(py)) n.y = py->as_number();
    }
    if (const JsonValue* w = node_json.find("width"); is_finite_number(w) && w->as_number() > 20.0) {
        n.width = w->as_number();
        n.has_width = true;
    }
    if (const JsonValue* h = node_json.find("height"); is_finite_number(h) && h->as_number() > 20.0) {
        n.height = h->as_number();
        n.has_height = true;
    }
    if (const JsonValue* sel = node_json.find("selected"); sel && sel->is_bool()) {
        n.selected = sel->as_bool();
    }
    if (const JsonValue* parent = node_json.find("parentNode"); parent && parent->is_string()) {
        n.parent_node = parent->as_string();
    }

    if (const JsonValue* data = node_json.find("data"); data && data->is_object()) {
        if (const JsonValue* sid = data->find("schemaId"); sid && sid->is_string()) {
            n.schema_id = sid->as_string();
        } else if (const JsonValue* old_t = data->find("type"); old_t && old_t->is_string()) {
            if (const JsonValue* cat = data->find("category"); cat && cat->is_string()) {
                n.schema_id = cat->as_string() + ":" + old_t->as_string();
            } else {
                n.schema_id = old_t->as_string();
            }
        }
        if (const JsonValue* nn = data->find("nodeName"); nn && nn->is_string()) {
            n.node_name = nn->as_string();
        }
        if (const JsonValue* dis = data->find("isDisabled"); dis && dis->is_bool()) {
            n.is_disabled = dis->as_bool();
        }
        if (const JsonValue* lock = data->find("isLocked"); lock && lock->is_bool()) {
            n.is_locked = lock->as_bool();
        }
        if (const JsonValue* col = data->find("isCollapsed"); col && col->is_bool()) {
            n.is_collapsed = col->as_bool();
        }
        if (const JsonValue* pt = data->find("isPassthrough"); pt && pt->is_bool()) {
            n.is_passthrough = pt->as_bool();
        }
        if (const JsonValue* nw = data->find("nodeWidth"); is_finite_number(nw) && nw->as_number() > 20.0) {
            n.node_width = nw->as_number();
            if (!n.has_width) {
                n.width = nw->as_number();
                n.has_width = true;
            }
        }
        if (const JsonValue* ih = data->find("inputHeight"); ih && ih->is_object()) {
            n.input_height = *ih;
        }
        if (const JsonValue* oh = data->find("outputHeight"); oh && oh->is_object()) {
            n.output_height = *oh;
        }
        if (const JsonValue* ic = data->find("imageCompare"); ic && ic->is_object()) {
            n.image_compare = *ic;
        }
        if (const JsonValue* parent = data->find("parentNode"); parent && parent->is_string() && n.parent_node.empty()) {
            n.parent_node = parent->as_string();
        }
        if (const JsonValue* ind = data->find("inputData"); ind && ind->is_object()) {
            n.input_data = *ind;
        }
    }
    return n;
}

EdgeRecord parse_edge_record(const JsonValue& edge_json, bool infer_missing_endpoints) {
    EdgeRecord e;
    e.raw_json = edge_json;
    if (const JsonValue* v = edge_json.find("id"); v && v->is_string()) e.id = v->as_string();
    if (const JsonValue* v = edge_json.find("source"); v && v->is_string()) e.source = v->as_string();
    if (const JsonValue* v = edge_json.find("target"); v && v->is_string()) e.target = v->as_string();
    if (const JsonValue* v = edge_json.find("sourceHandle"); v && v->is_string()) e.source_handle = v->as_string();
    if (const JsonValue* v = edge_json.find("targetHandle"); v && v->is_string()) e.target_handle = v->as_string();
    if (const JsonValue* v = edge_json.find("type"); v && v->is_string()) e.edge_type = v->as_string();
    if (const JsonValue* v = edge_json.find("animated"); v && v->is_bool()) e.animated = v->as_bool();
    if (const JsonValue* v = edge_json.find("selected"); v && v->is_bool()) e.selected = v->as_bool();

    if (!e.source_handle.empty()) {
        if (const auto parsed = parse_edge_handle(e.source_handle); parsed.has_value()) {
            if (infer_missing_endpoints && e.source.empty()) e.source = parsed->node_id;
            e.source_output_id = parsed->port_id;
        }
    }
    if (!e.target_handle.empty()) {
        if (const auto parsed = parse_edge_handle(e.target_handle); parsed.has_value()) {
            if (infer_missing_endpoints && e.target.empty()) e.target = parsed->node_id;
            e.target_input_id = parsed->port_id;
        }
    }
    return e;
}

JsonValue build_node_json_from_snapshot(const NodeSaveRecord& n) {
    if (n.has_raw) {
        // Patch authored edits and the captured display position on imported nodes.
        // Other keys retain their original presence and value.
        JsonValue obj = n.raw_json;

        if (n.disabled_dirty) {
            if (JsonValue* data = obj.find("data"); data && data->is_object()) {
                if (n.is_disabled) {
                    data->set("isDisabled", true);
                } else if (data->contains("isDisabled")) {
                    data->set("isDisabled", false);
                }
            }
        }

        if (n.position_dirty) {
            JsonValue pos = (obj.find("position") && obj.find("position")->is_object())
                ? *obj.find("position")
                : JsonValue::make_object();
            pos.set("x", n.x);
            pos.set("y", n.y);
            obj.set("position", std::move(pos));
        }

        if (n.selected_override.has_value()) {
            obj.set("selected", *n.selected_override);
        }

        return obj;
    }

    // Newly constructed node without imported raw JSON.
    JsonValue obj = JsonValue::make_object();
    JsonValue data = JsonValue::make_object();
    data.set("schemaId", n.schema_id);
    data.set("inputData", n.input_data.is_object() ? n.input_data : JsonValue::make_object());
    data.set("id", n.id);
    if (!n.node_name.empty()) data.set("nodeName", n.node_name);
    if (n.is_disabled) data.set("isDisabled", true);
    if (n.is_locked) data.set("isLocked", true);
    if (n.is_collapsed) data.set("isCollapsed", true);
    if (n.is_passthrough) data.set("isPassthrough", true);
    if (n.node_width.has_value() && std::isfinite(*n.node_width)) {
        data.set("nodeWidth", *n.node_width);
    }
    if (n.input_height.is_object() && !n.input_height.as_object().empty()) {
        data.set("inputHeight", n.input_height);
    }
    if (n.output_height.is_object() && !n.output_height.as_object().empty()) {
        data.set("outputHeight", n.output_height);
    }
    if (n.image_compare.is_object() && !n.image_compare.as_object().empty()) {
        data.set("imageCompare", n.image_compare);
    }
    obj.set("data", std::move(data));
    obj.set("id", n.id);

    JsonValue pos = JsonValue::make_object();
    pos.set("x", n.x);
    pos.set("y", n.y);
    obj.set("position", std::move(pos));
    obj.set("type", n.node_type);
    obj.set("selected", n.selected_override.value_or(false));
    if (n.has_height) obj.set("height", n.height);
    if (n.has_width) obj.set("width", n.width);
    return obj;
}

JsonValue build_edge_json_from_snapshot(const EdgeSaveRecord& e) {
    if (e.has_raw) {
        if (!e.selected_override.has_value()) {
            return e.raw_json;
        }
        JsonValue obj = e.raw_json;
        obj.set("selected", *e.selected_override);
        return obj;
    }
    JsonValue obj = JsonValue::make_object();
    obj.set("id", e.id);
    obj.set("sourceHandle", e.source_handle);
    obj.set("targetHandle", e.target_handle);
    obj.set("source", e.source);
    obj.set("target", e.target);
    obj.set("type", e.edge_type);
    obj.set("animated", e.animated);
    obj.set("data", JsonValue::make_object());
    if (e.selected_override.has_value()) {
        obj.set("selected", *e.selected_override);
    }
    return obj;
}

} // namespace

ChnDocument make_empty_document() {
    ChnDocument doc;
    doc.envelope.has_envelope = true;
    doc.envelope.version = kDefaultSaveVersion;
    doc.envelope.migration = kCurrentMigration;
    doc.envelope.read_only = false;
    doc.envelope.tampered_with = false;
    doc.envelope.is_legacy_elements = false;
    doc.envelope.is_synthetic_example = false;
    doc.envelope.source_path.clear();
    doc.envelope.display_name = "Untitled";
    return doc;
}

std::optional<ParsedHandleView> parse_edge_handle_view(std::string_view handle) noexcept {
    if (handle.size() > 37 && handle[36] == '-') {
        int port = 0;
        const char* first = handle.data() + 37;
        const char* last = handle.data() + handle.size();
        const auto res = std::from_chars(first, last, port);
        if (res.ec == std::errc{} && res.ptr == last) {
            return ParsedHandleView{handle.substr(0, 36), port};
        }
    }
    const size_t dash = handle.rfind('-');
    if (dash == std::string_view::npos || dash == 0 || dash + 1 >= handle.size()) {
        return std::nullopt;
    }
    int port = 0;
    const char* first = handle.data() + dash + 1;
    const char* last = handle.data() + handle.size();
    const auto res = std::from_chars(first, last, port);
    if (res.ec != std::errc{} || res.ptr != last) {
        return std::nullopt;
    }
    return ParsedHandleView{handle.substr(0, dash), port};
}

std::optional<ParsedHandle> parse_edge_handle(std::string_view handle) {
    const auto parsed = parse_edge_handle_view(handle);
    if (!parsed) return std::nullopt;
    return ParsedHandle{std::string(parsed->node_id), parsed->port_id};
}

ChnLoadResult parse_chn_text(std::string_view raw_text) {
    // Strip UTF-8 BOM matching src/main/util.ts readTextFile().
    if (raw_text.size() >= 3
        && static_cast<unsigned char>(raw_text[0]) == 0xEFu
        && static_cast<unsigned char>(raw_text[1]) == 0xBBu
        && static_cast<unsigned char>(raw_text[2]) == 0xBFu) {
        raw_text.remove_prefix(3);
    }

    // Match SaveFile.ts: if the first non-whitespace byte is not '{', Base64-decode it.
    std::string decoded_storage;
    std::string_view json_text = raw_text;
    {
        size_t first_non_ws = 0;
        while (first_non_ws < raw_text.size()
            && (raw_text[first_non_ws] == ' ' || raw_text[first_non_ws] == '\t'
                || raw_text[first_non_ws] == '\r' || raw_text[first_non_ws] == '\n')) {
            ++first_non_ws;
        }
        if (first_non_ws < raw_text.size() && raw_text[first_non_ws] != '{') {
            auto decoded = base64_decode(raw_text);
            if (!decoded.has_value()) {
                return not_a_chain("it is not JSON");
            }
            decoded_storage = std::move(*decoded);
            json_text = decoded_storage;
        }
    }

    JsonParseResult parsed = parse_json(json_text);
    if (!parsed.ok) {
        return not_a_chain("it is not JSON");
    }
    if (!parsed.value.is_object()) {
        return not_a_chain("it holds no chain");
    }

    JsonValue& root = parsed.value;
    ChnDocument doc;

    const JsonValue* version_v = root.find("version");
    const bool has_version = version_v && version_v->is_string() && !version_v->as_string().empty();

    JsonValue* content_ptr = nullptr;
    if (has_version) {
        doc.envelope.has_envelope = true;
        doc.envelope.version = version_v->as_string();
        doc.envelope.envelope_extras = extract_object_metadata_with_slots(root, {"content"});

        if (const JsonValue* mig = root.find("migration"); mig && !mig->is_null()) {
            const auto parsed_mig = parse_migration_version(*mig);
            if (!parsed_mig.has_value()) {
                return not_a_chain("its migration version is invalid");
            }
            doc.envelope.migration = *parsed_mig;
        } else {
            doc.envelope.migration = std::nullopt;
        }
        if (const JsonValue* ts = root.find("timestamp"); ts && ts->is_string()) {
            doc.envelope.original_timestamp = ts->as_string();
        }
        content_ptr = root.find("content");
        if (!content_ptr || !content_ptr->is_object()) {
            return not_a_chain("it holds no chain");
        }
        // Verify original checksum against unmodified content BEFORE any in-memory migrations.
        if (const JsonValue* chk = root.find("checksum")) {
            if (chk->is_string()) {
                doc.envelope.original_checksum = chk->as_string();
                const std::string computed = md5_hex(content_ptr->stringify_js());
                doc.envelope.tampered_with = (doc.envelope.original_checksum != computed);
            } else {
                doc.envelope.tampered_with = true;
            }
        } else {
            doc.envelope.tampered_with = version_gt(doc.envelope.version, "0.6.1")
                || doc.envelope.migration.value_or(0) > 4;
        }
    } else {
        doc.envelope.has_envelope = false;
        doc.envelope.version.clear();
        doc.envelope.migration = std::nullopt;
        content_ptr = &root;
    }

    JsonValue& content = *content_ptr;

    const auto source_migration = doc.envelope.migration
        ? doc.envelope.migration : (has_version ? stock_migration_for_version(doc.envelope.version) : std::optional<int>{0});
    if (!source_migration) return not_a_chain("its version cannot identify a stock migration");
    doc.envelope.migration = *source_migration;
    if (*source_migration > kCurrentMigration) {
        doc.envelope.read_only = true;
        doc.envelope.read_only_reason =
            "Chain uses newer migration " + std::to_string(*source_migration)
            + " (this build supports up to " + std::to_string(kCurrentMigration) + "); opened view-only.";
    } else if (*source_migration < kCurrentMigration) {
        const auto migrated = migrate_chn_content(content, *source_migration);
        if (!migrated.ok) {
            if (!migrated.requires_view_only) return not_a_chain(migrated.error);
            doc.envelope.read_only = true;
            doc.envelope.read_only_reason = migrated.error;
        } else {
            doc.envelope.has_envelope = true;
            doc.envelope.migration = migrated.target_migration;
            doc.envelope.envelope_extras.set("migration", migrated.target_migration);
            if (*source_migration < kMinSupportedModernMigration) {
                doc.envelope.version = kDefaultSaveVersion;
                doc.envelope.envelope_extras.set("version", kDefaultSaveVersion);
            }
        }
    }

    // Legacy pre-v0.5 format: { elements: [...], position: [x, y], zoom: z }
    if (const JsonValue* elements = content.find("elements"); elements && elements->is_array() && !content.contains("nodes")) {
        doc.envelope.is_legacy_elements = true;
        doc.envelope.read_only = true;
        if (doc.envelope.read_only_reason.empty()) {
            doc.envelope.read_only_reason = "The legacy chain could not be migrated without losing data.";
        }
        for (const auto& elem : elements->as_array()) {
            if (!elem.is_object()) continue;
            if (elem.contains("source") && elem.contains("target")) {
                doc.edges.push_back(parse_edge_record(elem, /*infer_missing_endpoints=*/true));
            } else if (elem.contains("id")) {
                doc.nodes.push_back(parse_node_record(elem));
            }
        }
        if (const JsonValue* pos = content.find("position"); pos && pos->is_array() && pos->as_array().size() >= 2) {
            if (is_finite_number(&pos->as_array()[0]) && is_finite_number(&pos->as_array()[1])) {
                doc.initial_viewport.x = pos->as_array()[0].as_number();
                doc.initial_viewport.y = pos->as_array()[1].as_number();
            }
        }
        if (const JsonValue* z = content.find("zoom"); is_finite_number(z) && z->as_number() > 0.0) {
            doc.initial_viewport.zoom = z->as_number();
        }
        return {true, std::move(doc), {}};
    }

    // Store only content metadata keys with null placeholders for nodes/edges/viewport (zero duplication).
    doc.envelope.content_extras = extract_object_metadata_with_slots(content, {"nodes", "edges", "viewport"});

    const JsonValue* nodes_v = content.find("nodes");
    if (!nodes_v || !nodes_v->is_array()) {
        return not_a_chain("it has no list of nodes");
    }
    const JsonValue* edges_v = content.find("edges");
    if (!edges_v || !edges_v->is_array()) {
        return not_a_chain("it has no list of connections");
    }

    const auto& nodes_arr = nodes_v->as_array();
    doc.nodes.reserve(nodes_arr.size());
    for (size_t i = 0; i < nodes_arr.size(); ++i) {
        const JsonValue& nj = nodes_arr[i];
        if (!nj.is_object()) {
            return not_a_chain("its node " + std::to_string(i + 1) + " has no id or node type");
        }
        const JsonValue* id_v = nj.find("id");
        const JsonValue* data_v = nj.find("data");
        if (!id_v || !id_v->is_string() || !data_v || !data_v->is_object()) {
            return not_a_chain("its node " + std::to_string(i + 1) + " has no id or node type");
        }
        const JsonValue* sid_v = data_v->find("schemaId");
        const JsonValue* legacy_type_v = data_v->find("type");
        if ((!sid_v || !sid_v->is_string()) && (!legacy_type_v || !legacy_type_v->is_string())) {
            return not_a_chain("its node " + std::to_string(i + 1) + " has no id or node type");
        }
        doc.nodes.push_back(parse_node_record(nj));
    }

    const auto& edges_arr = edges_v->as_array();
    doc.edges.reserve(edges_arr.size());
    for (size_t i = 0; i < edges_arr.size(); ++i) {
        const JsonValue& ej = edges_arr[i];
        if (!ej.is_object()) {
            return not_a_chain("its connection " + std::to_string(i + 1) + " is not a connection");
        }
        doc.edges.push_back(parse_edge_record(ej, doc.envelope.read_only));
    }

    // Viewport: matches SaveFile.ts checkSaveData() fallback {x:0, y:0, zoom:1}.
    doc.initial_viewport = Viewport{0.0, 0.0, 1.0};
    if (const JsonValue* vp = content.find("viewport"); vp && vp->is_object()) {
        doc.envelope.raw_viewport = *vp;
        const JsonValue* vx = vp->find("x");
        const JsonValue* vy = vp->find("y");
        const JsonValue* vz = vp->find("zoom");
        if (is_finite_number(vx) && is_finite_number(vy) && is_finite_number(vz) && vz->as_number() > 0.0) {
            doc.initial_viewport.x = vx->as_number();
            doc.initial_viewport.y = vy->as_number();
            doc.initial_viewport.zoom = vz->as_number();
        }
    }

    return {true, std::move(doc), {}};
}

ChnLoadResult read_chn_file(const std::filesystem::path& path) {
    // Use the same Windows path normalization as atomic saves, while retaining the authored path.
    const auto disk_path = cn::files::write_path(path);
    errno = 0;
    std::ifstream file(disk_path, std::ios::binary);
    if (!file) {
        if (errno == ENOENT) {
            std::error_code ec;
            const auto absolute_path = std::filesystem::absolute(path, ec);
            return {false, {}, "ENOENT: no such file or directory, open '"
                + path_to_utf8(ec ? path : absolute_path) + "'"};
        }
        return {false, {}, "Unable to open chain file: " + path_to_utf8(path)};
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad()) {
        return {false, {}, "Failed while reading chain file: " + path_to_utf8(path)};
    }

    ChnLoadResult res = parse_chn_text(ss.str());
    if (res.ok) {
        res.document.envelope.source_path = path_to_utf8(path);
        res.document.envelope.display_name = path_to_utf8(path.filename());
    }
    return res;
}

ChnSnapshotCaptureResult capture_chn_save_snapshot(
    const GraphStore& store,
    const Viewport& viewport,
    const SaveSelectionState* selection
) {
    const DocumentEnvelope& env = store.envelope();
    if (!env.can_edit_and_save() || env.is_legacy_elements || !env.has_envelope
        || !env.migration.has_value() || *env.migration != kCurrentMigration) {
        const std::string reason = !env.read_only_reason.empty()
            ? env.read_only_reason
            : "This legacy chain format is view-only and cannot be saved safely without migration.";
        return {false, {}, reason};
    }

    ChnSaveSnapshot snap;
    snap.has_envelope = env.has_envelope;
    snap.version = env.version;
    snap.migration = env.migration;
    snap.is_legacy_elements = env.is_legacy_elements;
    snap.read_only = env.read_only;
    snap.read_only_reason = env.read_only_reason;
    snap.envelope_extras = env.envelope_extras;
    snap.content_extras = env.content_extras;
    snap.raw_viewport = env.raw_viewport;
    snap.viewport = viewport;

    const int display_grid = store.display_grid();
    snap.nodes.reserve(store.nodes().size());
    for (const auto& n : store.nodes()) {
        NodeSaveRecord rec;
        rec.x = display_grid > 0 ? snap_coordinate_to_grid(n.x, display_grid) : n.x;
        rec.y = display_grid > 0 ? snap_coordinate_to_grid(n.y, display_grid) : n.y;
        if (n.raw_json.is_object() && !n.raw_json.as_object().empty()) {
            rec.has_raw = true;
            rec.raw_json = n.raw_json;
            rec.position_dirty = n.position_dirty || (display_grid > 0 && (rec.x != n.x || rec.y != n.y));
            rec.disabled_dirty = n.disabled_dirty;
            if (n.disabled_dirty) {
                rec.is_disabled = n.is_disabled;
            }
        } else {
            rec.has_raw = false;
            rec.id = n.id;
            rec.schema_id = n.schema_id;
            rec.node_type = n.node_type;
            rec.node_name = n.node_name;
            rec.width = n.width;
            rec.height = n.height;
            rec.has_width = n.has_width;
            rec.has_height = n.has_height;
            rec.node_width = n.node_width;
            rec.input_height = n.input_height;
            rec.output_height = n.output_height;
            rec.image_compare = n.image_compare;
            rec.is_disabled = n.is_disabled;
            rec.is_locked = n.is_locked;
            rec.is_collapsed = n.is_collapsed;
            rec.is_passthrough = n.is_passthrough;
            rec.input_data = n.input_data;
        }
        if (selection != nullptr) {
            if (n.selected) {
                rec.selected_override = true;
            } else if (n.selection_touched) {
                rec.selected_override = false;
            } else if (rec.has_raw) {
                if (const JsonValue* raw_sel = n.raw_json.find("selected");
                    raw_sel && raw_sel->is_bool() && raw_sel->as_bool()) {
                    rec.selected_override = false;
                }
            }
        }
        snap.nodes.push_back(std::move(rec));
    }

    const auto prepare_edge_lookup = [](
        std::span<const std::string> source,
        std::vector<std::string_view>& fallback_sorted
    ) -> bool {
        if (source.empty() || std::ranges::is_sorted(source)) {
            return true;
        }
        fallback_sorted.reserve(source.size());
        for (const std::string& id : source) {
            fallback_sorted.push_back(id);
        }
        std::ranges::sort(fallback_sorted);
        return false;
    };

    std::vector<std::string_view> selected_edge_fallback;
    bool selected_edges_sorted = true;
    if (selection != nullptr && !store.edges().empty()) {
        selected_edges_sorted = prepare_edge_lookup(selection->selected_edge_ids, selected_edge_fallback);
    }

    const auto contains_edge_id = [](
        std::span<const std::string> source,
        bool source_is_sorted,
        const std::vector<std::string_view>& fallback_sorted,
        std::string_view id
    ) noexcept -> bool {
        if (source.empty()) {
            return false;
        }
        if (source_is_sorted) {
            const auto proj = [](const std::string& s) noexcept { return std::string_view(s); };
            return std::ranges::binary_search(source, id, {}, proj);
        }
        return std::ranges::binary_search(fallback_sorted, id);
    };

    snap.edges.reserve(store.edges().size());
    for (const auto& e : store.edges()) {
        EdgeSaveRecord rec;
        if (e.raw_json.is_object() && !e.raw_json.as_object().empty()) {
            rec.has_raw = true;
            rec.raw_json = e.raw_json;
        } else {
            rec.has_raw = false;
            rec.id = e.id;
            rec.source = e.source;
            rec.source_handle = e.source_handle;
            rec.target = e.target;
            rec.target_handle = e.target_handle;
            rec.edge_type = e.edge_type;
            rec.animated = e.animated;
        }
        if (selection != nullptr) {
            if (contains_edge_id(selection->selected_edge_ids, selected_edges_sorted, selected_edge_fallback, e.id)) {
                rec.selected_override = true;
            } else if (e.selection_touched || e.selected) {
                rec.selected_override = false;
            } else if (rec.has_raw) {
                if (const JsonValue* raw_sel = e.raw_json.find("selected");
                    raw_sel && raw_sel->is_bool() && raw_sel->as_bool()) {
                    rec.selected_override = false;
                }
            }
        }
        snap.edges.push_back(std::move(rec));
    }

    return {true, std::move(snap), {}};
}

ChnSerializeResult serialize_chn_snapshot(
    const ChnSaveSnapshot& snapshot,
    std::optional<std::string> timestamp_override
) {
    if (snapshot.read_only || snapshot.is_legacy_elements || !snapshot.has_envelope
        || !snapshot.migration.has_value() || *snapshot.migration != kCurrentMigration) {
        const std::string reason = !snapshot.read_only_reason.empty()
            ? snapshot.read_only_reason
            : "This legacy chain format is view-only and cannot be saved safely without migration.";
        return {false, {}, reason};
    }

    // Preserve unknown content keys and original key ordering via content_extras slots.
    JsonValue content = snapshot.content_extras.is_object()
        ? snapshot.content_extras
        : JsonValue::make_object();

    JsonValue nodes_arr = JsonValue::make_array();
    nodes_arr.as_array().reserve(snapshot.nodes.size());
    for (const auto& node : snapshot.nodes) {
        nodes_arr.as_array().push_back(build_node_json_from_snapshot(node));
    }

    JsonValue edges_arr = JsonValue::make_array();
    edges_arr.as_array().reserve(snapshot.edges.size());
    for (const auto& edge : snapshot.edges) {
        edges_arr.as_array().push_back(build_edge_json_from_snapshot(edge));
    }

    JsonValue vp_obj = snapshot.raw_viewport.is_object() ? snapshot.raw_viewport : JsonValue::make_object();
    vp_obj.set("x", snapshot.viewport.x);
    vp_obj.set("y", snapshot.viewport.y);
    vp_obj.set("zoom", snapshot.viewport.zoom);

    content.set("nodes", std::move(nodes_arr));
    content.set("edges", std::move(edges_arr));
    content.set("viewport", std::move(vp_obj));

    // Preserve original envelope metadata (version, migration, unknown keys, key order).
    // Never silently bump migration on an un-migrated historical file.
    JsonValue root = snapshot.envelope_extras.is_object()
        ? snapshot.envelope_extras
        : JsonValue::make_object();

    const std::string version = !snapshot.version.empty() ? snapshot.version : std::string(kDefaultSaveVersion);
    const std::string content_js = content.stringify_js();
    const std::string checksum = md5_hex(content_js);
    const std::string ts = timestamp_override.has_value() ? *timestamp_override : utc_iso_timestamp();

    root.set("version", version);
    root.set("content", std::move(content));
    root.set("timestamp", ts);
    root.set("checksum", checksum);
    root.set("migration", *snapshot.migration);

    return {true, root.stringify_js(), {}};
}

bool resolve_save_target_path(
    const std::filesystem::path& requested_path,
    std::filesystem::path& out_resolved_path,
    std::string& out_error
) {
    if (requested_path.empty()) {
        out_error = "Could not save chain file: destination path is empty.";
        return false;
    }

    std::error_code ec;
    std::filesystem::path cur = std::filesystem::absolute(requested_path, ec);
    if (ec) {
        out_error = "Could not resolve save path '" + path_to_utf8(requested_path) + "': " + ec.message();
        return false;
    }

    // Fast path: existing file or existing symlink whose target exists.
    // std::filesystem::canonical follows both leaf and directory symlinks/junctions so
    // atomic replacement updates the real target file and preserves symbolic links.
    {
        std::error_code canon_ec;
        const std::filesystem::path canon = std::filesystem::canonical(cn::files::write_path(cur), canon_ec);
        if (!canon_ec) {
            std::error_code dir_ec;
            if (std::filesystem::is_directory(canon, dir_ec)) {
                out_error = "Could not save chain file: '" + path_to_utf8(requested_path) + "' is a directory.";
                return false;
            }
            out_resolved_path = canon;
            return true;
        }
    }

    // Follow any dangling/chained leaf symlinks (up to 16 hops) so we write the link target
    // rather than replacing the symlink itself with a regular file.
    constexpr int kMaxSymlinkHops = 16;
    int hops = 0;
    for (;;) {
        const std::filesystem::path probe = cn::files::write_path(cur);
        std::error_code st_ec;
        const auto st = std::filesystem::symlink_status(probe, st_ec);
        if (st_ec || !std::filesystem::is_symlink(st)) {
            break;
        }
        if (++hops > kMaxSymlinkHops) {
            out_error = "Could not save chain file: symbolic link loop detected at '"
                + path_to_utf8(requested_path) + "'.";
            return false;
        }
        std::error_code read_ec;
        const std::filesystem::path link_target = std::filesystem::read_symlink(probe, read_ec);
        if (read_ec || link_target.empty()) {
            out_error = "Could not resolve symbolic link '" + path_to_utf8(cur) + "': " + read_ec.message();
            return false;
        }
        cur = link_target.is_absolute()
            ? link_target.lexically_normal()
            : (cur.parent_path() / link_target).lexically_normal();

        std::error_code hop_canon_ec;
        const std::filesystem::path hop_canon = std::filesystem::canonical(cn::files::write_path(cur), hop_canon_ec);
        if (!hop_canon_ec) {
            std::error_code dir_ec;
            if (std::filesystem::is_directory(hop_canon, dir_ec)) {
                out_error = "Could not save chain file: '" + path_to_utf8(requested_path) + "' points to a directory.";
                return false;
            }
            out_resolved_path = hop_canon;
            return true;
        }
    }

    // Non-existent target file: canonicalize existing parent directory (resolving parent symlinks/aliases).
    const std::filesystem::path parent = cur.parent_path();
    const std::filesystem::path leaf = cur.filename();
    if (leaf.empty() || leaf == "." || leaf == "..") {
        out_error = "Could not save chain file: '" + path_to_utf8(requested_path) + "' is not a valid file path.";
        return false;
    }

    if (!parent.empty()) {
        const std::filesystem::path parent_probe = cn::files::write_path(parent);
        std::error_code p_ec;
        const std::filesystem::path canon_parent = std::filesystem::canonical(parent_probe, p_ec);
        if (!p_ec) {
            out_resolved_path = canon_parent / leaf;
        } else {
            std::error_code wk_ec;
            const std::filesystem::path weak_parent = std::filesystem::weakly_canonical(parent_probe, wk_ec);
            out_resolved_path = (!wk_ec ? weak_parent : parent.lexically_normal()) / leaf;
        }
    } else {
        out_resolved_path = cur.lexically_normal();
    }

    std::error_code dir_ec;
    if (std::filesystem::is_directory(cn::files::write_path(out_resolved_path), dir_ec)) {
        out_error = "Could not save chain file: '" + path_to_utf8(requested_path) + "' is a directory.";
        return false;
    }
    return true;
}

ChnSaveResult write_chn_snapshot_file(
    const std::filesystem::path& path,
    const ChnSaveSnapshot& snapshot
) {
    const ChnSerializeResult ser = serialize_chn_snapshot(snapshot);
    if (!ser.ok) {
        return {false, {}, ser.error};
    }

    std::filesystem::path resolved_target;
    std::string resolve_err;
    if (!resolve_save_target_path(path, resolved_target, resolve_err)) {
        return {false, {}, resolve_err};
    }

    try {
        if (resolved_target.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(cn::files::write_path(resolved_target.parent_path()), ec);
            if (ec) {
                return {
                    false,
                    resolved_target,
                    "Could not create directory for '" + path_to_utf8(resolved_target) + "': " + ec.message()
                };
            }
        }
        const std::span<const uint8_t> bytes(
            reinterpret_cast<const uint8_t*>(ser.text.data()),
            ser.text.size()
        );
        // Atomic temp-file write + POSIX/MoveFileEx replace; never falls back to destructive truncation.
        cn::files::write_atomic(resolved_target, bytes, /*durable=*/true);
        return {true, resolved_target, {}};
    } catch (const cn::files::FileError& err) {
        std::string detail;
        if (!err.windows()) {
            switch (err.error()) {
                case EACCES:
                case EPERM:
                    detail = "permission denied or the file is locked by another program (close lock or use Save As)";
                    break;
                case ENOSPC:
                    detail = "not enough free disk space";
                    break;
                case ENOENT:
                    detail = "target directory does not exist";
                    break;
                case EROFS:
                    detail = "target drive or folder is read-only";
                    break;
                case EINVAL:
                    detail = "invalid file name or path";
                    break;
                default:
                    detail = err.what();
                    break;
            }
        } else {
            detail = err.what();
        }
        return {
            false,
            resolved_target,
            "Could not save chain file '" + path_to_utf8(path) + "': " + detail + "."
        };
    } catch (const std::exception& err) {
        return {
            false,
            resolved_target,
            "Could not save chain file '" + path_to_utf8(path) + "': " + err.what()
        };
    }
}

ChnSerializeResult serialize_chn(
    const GraphStore& store,
    const Viewport& viewport,
    std::optional<std::string> timestamp_override
) {
    const ChnSnapshotCaptureResult cap = capture_chn_save_snapshot(store, viewport);
    if (!cap.ok) {
        return {false, {}, cap.error};
    }
    return serialize_chn_snapshot(cap.snapshot, std::move(timestamp_override));
}

ChnSaveResult write_chn_file(
    const std::filesystem::path& path,
    const GraphStore& store,
    const Viewport& viewport
) {
    const ChnSnapshotCaptureResult cap = capture_chn_save_snapshot(store, viewport);
    if (!cap.ok) {
        return {false, {}, cap.error};
    }
    return write_chn_snapshot_file(path, cap.snapshot);
}

// The reference refuses the folder above a non-portable install, its installer's versioned subfolder; this program
// ships as a zip without one, so the install folder is the program's own folder either way.
bool save_refused_in_install_folder(const std::filesystem::path& file, const std::filesystem::path& exe_dir) {
    return !exe_dir.empty() && is_in_folder(file, exe_dir);
}

bool is_in_folder(const std::filesystem::path& file, const std::filesystem::path& folder) {
    const auto parts = [](const std::filesystem::path& path) {
        std::vector<std::wstring> out;
        for (const auto& part : path.lexically_normal()) {
            std::wstring text = part.native();
            if (text.empty()) continue; // the end of a path with a trailing separator
            for (wchar_t& ch : text) ch = static_cast<wchar_t>(std::towlower(static_cast<std::wint_t>(ch)));
            out.push_back(std::move(text));
        }
        return out;
    };
    const std::vector<std::wstring> inside = parts(file);
    const std::vector<std::wstring> base = parts(folder);
    return base.size() <= inside.size() && std::equal(base.begin(), base.end(), inside.begin());
}

} // namespace cn::app
