#include "core/offline_catalog.hpp"

#include "core/json.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <vector>

namespace cn::app {
namespace {

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

} // namespace

std::filesystem::path offline_catalog_path(const std::filesystem::path& exe_dir) {
    if (exe_dir.empty()) {
        return {};
    }
    return exe_dir / "resources" / "editor" / "node-catalog.json";
}

OfflineCatalogLoadResult load_offline_catalog_file(const std::filesystem::path& path) {
    OfflineCatalogLoadResult res;
    res.path = path;

    auto fail_invalid = [&](std::string msg) -> OfflineCatalogLoadResult {
        res.ok = false;
        res.missing = false;
        res.run_semantics_status = RunSemanticsStatus::Invalid;
        res.run_semantics_error = msg;
        res.error = std::move(msg);
        return res;
    };

    if (path.empty()) {
        res.missing = true;
        res.run_semantics_status = RunSemanticsStatus::Missing;
        res.error = "Offline node catalog path is not configured.";
        return res;
    }

    std::error_code ec;
    const bool exists = std::filesystem::exists(path, ec);
    if (ec) {
        return fail_invalid("Unable to access offline node catalog '" + path_to_utf8(path) + "': " + ec.message());
    }
    if (!exists) {
        res.missing = true;
        res.run_semantics_status = RunSemanticsStatus::Missing;
        res.error = "Offline node catalog not found at " + path_to_utf8(path);
        return res;
    }
    const bool is_regular = std::filesystem::is_regular_file(path, ec);
    if (ec || !is_regular) {
        return fail_invalid("Offline node catalog path is not a regular file: " + path_to_utf8(path));
    }

    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return fail_invalid("Unable to open offline node catalog: " + path_to_utf8(path));
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    if (file.bad()) {
        return fail_invalid("Failed reading offline node catalog: " + path_to_utf8(path));
    }

    std::string raw = ss.str();
    std::string_view text = raw;
    if (text.size() >= 3
        && static_cast<unsigned char>(text[0]) == 0xEFu
        && static_cast<unsigned char>(text[1]) == 0xBBu
        && static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.remove_prefix(3);
    }

    const JsonParseResult parsed = parse_json(text);
    if (!parsed.ok) {
        return fail_invalid("Offline node catalog JSON is invalid (" + path_to_utf8(path) + "): " + parsed.error);
    }

    if (!parsed.value.is_object()) {
        return fail_invalid("Offline node catalog root must be a JSON object: " + path_to_utf8(path));
    }

    // Validate optional `editorCatalog` metadata before loading schemas so corrupt/incompatible
    // staged manifests fail clearly instead of silently misclassifying schema-only entries.
    std::vector<std::string> staged_edit_only_ids;
    std::string release_version;
    const JsonValue* editor_meta = parsed.value.find("editorCatalog");
    if (editor_meta) {
        if (!editor_meta->is_object()) {
            return fail_invalid("Offline node catalog 'editorCatalog' field must be an object: " + path_to_utf8(path));
        }
        if (const JsonValue* fv = editor_meta->find("formatVersion")) {
            if (!fv->is_number() || !std::isfinite(fv->as_number())
                || std::trunc(fv->as_number()) != fv->as_number()
                || fv->as_number() != 1.0) {
                return fail_invalid("Unsupported offline node catalog editorCatalog.formatVersion: " + path_to_utf8(path));
            }
        }
        if (const JsonValue* rv = editor_meta->find("releaseVersion")) {
            if (!rv->is_string()) {
                return fail_invalid("Offline node catalog editorCatalog.releaseVersion must be a string: " + path_to_utf8(path));
            }
            release_version = rv->as_string();
        }
        if (const JsonValue* staged = editor_meta->find("stagedEditOnlySchemaIds")) {
            if (!staged->is_array()) {
                return fail_invalid(
                    "Offline node catalog editorCatalog.stagedEditOnlySchemaIds must be an array: "
                    + path_to_utf8(path)
                );
            }
            staged_edit_only_ids.reserve(staged->as_array().size());
            for (const auto& item : staged->as_array()) {
                if (!item.is_string() || item.as_string().empty()) {
                    return fail_invalid(
                        "Offline node catalog editorCatalog.stagedEditOnlySchemaIds contains an invalid entry: "
                        + path_to_utf8(path)
                    );
                }
                staged_edit_only_ids.push_back(item.as_string());
            }
        }
    }

    SchemaCatalog loaded;
    if (!loaded.load_from_nodes_response(parsed.value) || loaded.empty()) {
        return fail_invalid("Offline node catalog contains no valid node schemas: " + path_to_utf8(path));
    }

    for (const std::string& sid : staged_edit_only_ids) {
        if (loaded.find(sid) == nullptr) {
            return fail_invalid(
                "Offline node catalog marks unknown schemaId '" + sid
                + "' as staged edit-only: " + path_to_utf8(path)
            );
        }
    }

    // Distinguish missing vs valid vs invalid/unsupported embedded `runSemantics` without
    // double-parsing valid manifests (SchemaCatalog::load_from_nodes_response already loaded it).
    if (const JsonValue* rs = parsed.value.find("runSemantics"); rs == nullptr) {
        res.run_semantics_status = RunSemanticsStatus::Missing;
    } else if (!rs->is_object()) {
        res.run_semantics_status = RunSemanticsStatus::Invalid;
        res.run_semantics_error =
            "Offline node catalog 'runSemantics' field must be a JSON object: " + path_to_utf8(path);
    } else if (!loaded.run_semantics().empty()) {
        res.run_semantics_status = RunSemanticsStatus::Ready;
    } else {
        RunSemanticsManifest probe;
        std::string rs_err;
        if (!probe.load_from_json(*rs, &rs_err)) {
            res.run_semantics_status = RunSemanticsStatus::Invalid;
            res.run_semantics_error =
                "Offline node catalog embedded runSemantics is invalid (" + path_to_utf8(path) + "): " + rs_err;
        } else {
            res.run_semantics_status = RunSemanticsStatus::Invalid;
            res.run_semantics_error =
                "Offline node catalog embedded runSemantics contains no schema entries: " + path_to_utf8(path);
        }
    }

    res.ok = true;
    // A live /nodes capture may be complete for its installed packages alone. Only
    // the staged release catalog can establish that an editor schema is unknown.
    const JsonValue* complete = parsed.value.find("complete");
    const JsonValue* declared_nodes = parsed.value.find("nodes");
    res.complete_editor_catalog = complete && complete->is_bool() && complete->as_bool()
        && editor_meta && editor_meta->contains("formatVersion") && editor_meta->contains("stagedEditOnlySchemaIds")
        && declared_nodes && declared_nodes->is_array() && declared_nodes->as_array().size() == loaded.node_count();
    res.staged_edit_only_count = loaded.edit_only_node_count();
    res.release_version = std::move(release_version);
    res.catalog = std::move(loaded);
    return res;
}

} // namespace cn::app
