#include "core/filter_library_model.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

namespace cn::app {
namespace {

constexpr std::string_view kAnyFunction = "Any Function";

struct ErrorCodeName {
    std::string_view name;
    FilterErrorCode code;
};

constexpr ErrorCodeName kErrorCodes[] = {
    {"download_failed", FilterErrorCode::DownloadFailed},
    {"hash_mismatch", FilterErrorCode::HashMismatch},
    {"extract_failed", FilterErrorCode::ExtractFailed},
    {"load_failed", FilterErrorCode::LoadFailed},
    {"unsupported", FilterErrorCode::Unsupported},
    {"already_provided", FilterErrorCode::AlreadyProvided},
    {"name_taken", FilterErrorCode::NameTaken},
    {"stale_layout", FilterErrorCode::StaleLayout},
    {"bad_layout", FilterErrorCode::BadLayout},
    {"busy", FilterErrorCode::Busy},
    {"in_use", FilterErrorCode::InUse},
    {"bad_record", FilterErrorCode::BadRecord},
    {"forbidden", FilterErrorCode::Forbidden},
    {"cancelled", FilterErrorCode::Cancelled},
};

char lower_ascii(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string lower_text(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(), lower_ascii);
    return out;
}

bool less_ignoring_case(std::string_view a, std::string_view b) {
    const std::string la = lower_text(a);
    const std::string lb = lower_text(b);
    return la != lb ? la < lb : a < b;
}

FilterError bad_reply(std::string key, std::string message) {
    FilterError error;
    error.code = FilterErrorCode::BadReply;
    error.code_text = "bad_reply";
    error.key = std::move(key);
    error.message = std::move(message);
    return error;
}

// Reads the fields of a reply; the first missing or mistyped field becomes the error, with its path.
class Reader {
public:
    std::optional<FilterError> error;

    const JsonValue* field(const JsonValue& object, std::string_view key, const std::string& path) {
        if (error) return nullptr;
        if (!object.is_object()) {
            fail(path, "is not an object");
            return nullptr;
        }
        const JsonValue* value = object.find(key);
        if (!value) fail(join(path, key), "is missing");
        return value;
    }

    std::string text(const JsonValue& object, std::string_view key, const std::string& path, bool nullable = false) {
        const JsonValue* value = field(object, key, path);
        if (!value) return {};
        if (value->is_string()) return value->as_string();
        if (!(nullable && value->is_null())) fail(join(path, key), nullable ? "is not a string or null" : "is not a string");
        return {};
    }

    std::optional<std::string> optional_text(const JsonValue& object, std::string_view key, const std::string& path) {
        if (error || !object.is_object() || !object.find(key)) return std::nullopt;
        return text(object, key, path);
    }

    bool flag(const JsonValue& object, std::string_view key, const std::string& path) {
        const JsonValue* value = field(object, key, path);
        if (!value) return false;
        if (!value->is_bool()) fail(join(path, key), "is not true or false");
        return value->as_bool();
    }

    int64_t integer(const JsonValue& object, std::string_view key, const std::string& path) {
        const JsonValue* value = field(object, key, path);
        if (!value) return 0;
        const double number = value->as_number(std::nan(""));
        if (!value->is_number() || std::floor(number) != number || number < 0) {
            fail(join(path, key), "is not a whole number");
            return 0;
        }
        return value->as_int64();
    }

    const JsonValue::Array* array(const JsonValue& object, std::string_view key, const std::string& path) {
        const JsonValue* value = field(object, key, path);
        if (!value) return nullptr;
        if (!value->is_array()) {
            fail(join(path, key), "is not a list");
            return nullptr;
        }
        return &value->as_array();
    }

    const JsonValue::Object* object_field(const JsonValue& object, std::string_view key, const std::string& path) {
        const JsonValue* value = field(object, key, path);
        if (!value) return nullptr;
        if (!value->is_object()) {
            fail(join(path, key), "is not an object");
            return nullptr;
        }
        return &value->as_object();
    }

    std::vector<std::string> texts(const JsonValue& object, std::string_view key, const std::string& path) {
        std::vector<std::string> out;
        const JsonValue::Array* items = array(object, key, path);
        if (!items) return out;
        out.reserve(items->size());
        for (size_t i = 0; i < items->size() && !error; ++i) {
            if (!(*items)[i].is_string()) {
                fail(item(join(path, key), i), "is not a string");
            } else {
                out.push_back((*items)[i].as_string());
            }
        }
        return out;
    }

    void fail(std::string key, std::string_view what) {
        if (!error) error = bad_reply(key, "The reply's " + (key.empty() ? std::string("body") : key) + " " + std::string(what) + ".");
    }

    static std::string join(const std::string& path, std::string_view key) {
        return path.empty() ? std::string(key) : path + "." + std::string(key);
    }
    static std::string item(const std::string& path, size_t index) {
        return path + "[" + std::to_string(index) + "]";
    }
};

std::optional<FilterStatus> status_of(std::string_view text) {
    if (text == "available") return FilterStatus::Available;
    if (text == "installed") return FilterStatus::Installed;
    if (text == "update") return FilterStatus::Update;
    if (text == "provided") return FilterStatus::Provided;
    if (text == "unsupported") return FilterStatus::Unsupported;
    if (text == "modified") return FilterStatus::Modified;
    return std::nullopt;
}

FilterCatalog read_catalog(Reader& r, const JsonValue& root) {
    FilterCatalog catalog;
    catalog.fetched_at = r.text(root, "fetched_at", "", true);
    catalog.target = r.text(root, "target", "");
    const JsonValue::Array* packages = r.array(root, "packages", "");
    for (size_t i = 0; packages && i < packages->size() && !r.error; ++i) {
        const JsonValue& p = (*packages)[i];
        const std::string at = Reader::item("packages", i);
        FilterCatalogEntry e;
        e.identifier = r.text(p, "identifier", at);
        e.name = r.text(p, "name", at);
        e.type = r.text(p, "type", at);
        e.category = r.text(p, "category", at, true);
        e.description = r.text(p, "description", at, true);
        e.website = r.text(p, "website", at, true);
        e.device = r.texts(p, "device", at);
        const std::string status = r.text(p, "status", at);
        if (!r.error) {
            const std::optional<FilterStatus> known = status_of(status);
            if (!known) r.fail(Reader::join(at, "status"), "is not a known status");
            e.status = known.value_or(FilterStatus::Available);
        }
        e.source = r.text(p, "source", at, true);
        e.reason = r.text(p, "reason", at, true);
        e.unchecked = r.flag(p, "unchecked", at);
        e.pypiname = r.text(p, "pypiname", at, true);
        e.installed_version = r.text(p, "installed_version", at, true);
        e.latest_version = r.text(p, "latest_version", at, true);
        e.dependencies = r.texts(p, "dependencies", at);
        e.suggested_node = r.text(p, "suggested_node", at, true);
        catalog.packages.push_back(std::move(e));
    }
    catalog.refused = r.texts(root, "refused", "");
    return catalog;
}

FilterStage read_stage(Reader& r, const JsonValue& root) {
    FilterStage stage;
    stage.stage_id = r.text(root, "stage_id", "");
    const JsonValue::Array* packages = r.array(root, "packages", "");
    for (size_t i = 0; packages && i < packages->size() && !r.error; ++i) {
        const JsonValue& p = (*packages)[i];
        const std::string at = Reader::item("packages", i);
        FilterStagedPackage pkg;
        pkg.identifier = r.text(p, "identifier", at);
        pkg.name = r.text(p, "name", at);
        pkg.version = r.text(p, "version", at);
        pkg.source = r.text(p, "source", at);
        const JsonValue::Array* functions = r.array(p, "functions", at);
        for (size_t f = 0; functions && f < functions->size() && !r.error; ++f) {
            const JsonValue& fj = (*functions)[f];
            const std::string fat = Reader::item(Reader::join(at, "functions"), f);
            FilterFunction fn;
            fn.id = r.text(fj, "id", fat);
            const JsonValue::Array* params = r.array(fj, "signature", fat);
            for (size_t s = 0; params && s < params->size() && !r.error; ++s) {
                const JsonValue& pj = (*params)[s];
                const std::string pat = Reader::item(Reader::join(fat, "signature"), s);
                FilterParam param;
                param.name = r.text(pj, "name", pat);
                // scan.py's _param also gives annotation, default and kind; the recorded replies only name.
                param.annotation = r.optional_text(pj, "annotation", pat).value_or("");
                if (pj.find("default") && !pj.find("default")->is_null()) {
                    param.default_value = r.text(pj, "default", pat);
                }
                param.kind = r.optional_text(pj, "kind", pat).value_or("");
                fn.signature.push_back(std::move(param));
            }
            fn.returns = r.text(fj, "returns", fat);
            fn.doc = r.text(fj, "doc", fat);
            fn.suggested_node = r.text(fj, "suggested_node", fat);
            fn.suggested_label = r.text(fj, "suggested_label", fat);
            pkg.functions.push_back(std::move(fn));
        }
        pkg.left_out = r.texts(p, "left_out", at);
        pkg.errors = r.texts(p, "errors", at);
        const JsonValue::Array* requires_list = r.array(p, "requires", at);
        for (size_t q = 0; requires_list && q < requires_list->size() && !r.error; ++q) {
            const JsonValue& qj = (*requires_list)[q];
            const std::string qat = Reader::item(Reader::join(at, "requires"), q);
            FilterRequirement req;
            req.requirement = r.text(qj, "requirement", qat);
            req.name = r.text(qj, "name", qat);
            req.status = r.text(qj, "status", qat);
            req.identifier = r.text(qj, "identifier", qat, true);
            pkg.requirements.push_back(std::move(req));
        }
        stage.packages.push_back(std::move(pkg));
    }
    const JsonValue::Array* skipped = r.array(root, "skipped", "");
    for (size_t i = 0; skipped && i < skipped->size() && !r.error; ++i) {
        const std::string at = Reader::item("skipped", i);
        FilterSkipped s;
        s.identifier = r.text((*skipped)[i], "identifier", at);
        s.reason = r.text((*skipped)[i], "reason", at, true);
        stage.skipped.push_back(std::move(s));
    }
    return stage;
}

FilterLayout read_layout(Reader& r, const JsonValue& root) {
    FilterLayout layout;
    layout.revision = r.integer(root, "revision", "");
    const JsonValue::Array* nodes = r.array(root, "nodes", "");
    for (size_t i = 0; nodes && i < nodes->size() && !r.error; ++i) {
        const std::string at = Reader::item("nodes", i);
        FilterNode node;
        node.key = r.text((*nodes)[i], "key", at);
        node.name = r.text((*nodes)[i], "name", at);
        node.builtin = r.flag((*nodes)[i], "builtin", at);
        layout.nodes.push_back(std::move(node));
    }
    layout.reserved = r.texts(root, "reserved", "");
    const JsonValue::Array* placements = r.array(root, "placements", "");
    for (size_t i = 0; placements && i < placements->size() && !r.error; ++i) {
        const JsonValue& pj = (*placements)[i];
        const std::string at = Reader::item("placements", i);
        FilterPlacementEntry place;
        place.id = r.text(pj, "id", at);
        place.node_key = r.text(pj, "node_key", at, true);
        place.node_name = r.text(pj, "node_name", at);
        place.label = r.text(pj, "label", at);
        place.hidden = r.flag(pj, "hidden", at);
        const std::string source = r.text(pj, "source", at);
        if (!r.error && source != "layout" && source != "builtin") r.fail(Reader::join(at, "source"), "is not a known source");
        place.from_layout = source == "layout";
        place.package = r.text(pj, "package", at, true);
        layout.placements.push_back(std::move(place));
    }
    if (const JsonValue::Object* methods = r.object_field(root, "methods", "")) {
        for (const auto& [id, table] : *methods) {
            if (r.error) break;
            const std::string at = Reader::join("methods", id);
            if (!table.is_object()) {
                r.fail(at, "is not an object");
                break;
            }
            FilterMethodPlace place;
            place.family = r.optional_text(table, "family", at);
            place.label = r.optional_text(table, "label", at);
            if (table.find("hide")) place.hide = r.flag(table, "hide", at);
            layout.methods.emplace(id, std::move(place));
        }
    }
    layout.unplaced = r.texts(root, "unplaced", "");
    if (const JsonValue::Object* installed = r.object_field(root, "installed", "")) {
        for (const auto& [identifier, record] : *installed) {
            if (r.error) break;
            const std::string at = Reader::join("installed", identifier);
            FilterInstalledPackage pkg;
            pkg.identifier = identifier;
            // installed.json's record as stored: name, version, functions and files always; an older or a
            // file-installed record may lack the rest.
            const auto has = [&](std::string_view key) { return record.is_object() && record.find(key); };
            pkg.name = r.text(record, "name", at);
            pkg.version = r.text(record, "version", at);
            if (has("type")) pkg.type = r.text(record, "type", at);
            if (has("source")) pkg.source = r.text(record, "source", at);
            if (has("category")) pkg.category = r.text(record, "category", at, true);
            if (has("description")) pkg.description = r.text(record, "description", at, true);
            if (has("website")) pkg.website = r.text(record, "website", at, true);
            if (has("namespace")) pkg.namespace_name = r.text(record, "namespace", at, true);
            if (has("requested")) pkg.requested = r.flag(record, "requested", at);
            if (has("dependencies")) pkg.dependencies = r.texts(record, "dependencies", at);
            if (has("required_by")) pkg.required_by = r.texts(record, "required_by", at);
            pkg.functions = r.texts(record, "functions", at);
            const JsonValue::Array* files = r.array(record, "files", at);
            for (size_t f = 0; files && f < files->size() && !r.error; ++f) {
                const std::string fat = Reader::item(Reader::join(at, "files"), f);
                FilterInstalledFile file;
                file.path = r.text((*files)[f], "path", fat);
                file.sha256 = r.text((*files)[f], "sha256", fat);
                pkg.files.push_back(std::move(file));
            }
            layout.installed.push_back(std::move(pkg));
        }
    }
    const JsonValue::Array* problems = r.array(root, "problems", "");
    for (size_t i = 0; problems && i < problems->size() && !r.error; ++i) {
        const std::string at = Reader::item("problems", i);
        FilterProblem problem;
        problem.code = r.text((*problems)[i], "code", at);
        problem.message = r.text((*problems)[i], "message", at);
        problem.package = r.text((*problems)[i], "package", at, true);
        layout.problems.push_back(std::move(problem));
    }
    return layout;
}

void read_ok_status(Reader& r, const JsonValue& root) {
    const std::string status = r.text(root, "status", "");
    if (!r.error && status != "ok") r.fail("status", "is not \"ok\"");
}

FilterReplyValue read_success(FilterJobKind kind, Reader& r, const JsonValue& root) {
    switch (kind) {
        case FilterJobKind::Catalog:
            return read_catalog(r, root);
        case FilterJobKind::Layout:
            return read_layout(r, root);
        case FilterJobKind::Stage:
        case FilterJobKind::Update:
            return read_stage(r, root);
        case FilterJobKind::Commit: {
            read_ok_status(r, root);
            FilterCommitResult result;
            result.revision = r.integer(root, "revision", "");
            result.installed = r.texts(root, "installed", "");
            result.warnings = r.texts(root, "warnings", "");
            return result;
        }
        case FilterJobKind::Remove: {
            read_ok_status(r, root);
            FilterRemoveResult result;
            result.revision = r.integer(root, "revision", "");
            result.removed = r.texts(root, "removed", "");
            result.warnings = r.texts(root, "warnings", "");
            return result;
        }
        case FilterJobKind::SetLayout: {
            read_ok_status(r, root);
            FilterLayoutWritten result;
            result.revision = r.integer(root, "revision", "");
            result.warnings = r.texts(root, "warnings", "");
            return result;
        }
        case FilterJobKind::Cancel: {
            read_ok_status(r, root);
            FilterCancelResult result;
            result.cancelled = r.text(root, "cancelled", "", true);
            return result;
        }
        case FilterJobKind::Discard:
            read_ok_status(r, root);
            return std::monostate{};
    }
    return std::monostate{};
}

JsonValue string_array(const std::vector<std::string>& items) {
    JsonValue out = JsonValue::make_array();
    out.as_array().reserve(items.size());
    for (const std::string& item : items) out.as_array().emplace_back(item);
    return out;
}

JsonValue optional_json(const std::optional<std::string>& value) {
    return value ? JsonValue(*value) : JsonValue(nullptr);
}

FilterJob job_with_body(FilterJobKind kind, const JsonValue& body) {
    FilterJob job;
    job.kind = kind;
    job.body = body.stringify_js();
    return job;
}


struct ErrorText {
    FilterErrorCode code;
    FilterText text;
};

constexpr ErrorText kErrorTexts[] = {
    {FilterErrorCode::DownloadFailed, {"filterLibrary.errors.download_failed", "The download failed."}},
    {FilterErrorCode::HashMismatch,
     {"filterLibrary.errors.hash_mismatch", "The download does not match the catalog's checksum, so it was not installed."}},
    {FilterErrorCode::ExtractFailed, {"filterLibrary.errors.extract_failed", "The download could not be unpacked."}},
    {FilterErrorCode::LoadFailed, {"filterLibrary.errors.load_failed", "VapourSynth could not load the plugin."}},
    {FilterErrorCode::Unsupported, {"filterLibrary.errors.unsupported", "This package cannot run with this VapourSynth."}},
    {FilterErrorCode::AlreadyProvided, {"filterLibrary.errors.already_provided", "chaiNNer-C already provides this plugin."}},
    {FilterErrorCode::NameTaken, {"filterLibrary.errors.name_taken", "A node of that name exists already."}},
    {FilterErrorCode::StaleLayout,
     {"filterLibrary.errors.stale_layout", "The node layout changed in the meantime. Open the library again and repeat the step."}},
    {FilterErrorCode::BadLayout, {"filterLibrary.errors.bad_layout", "The node layout file cannot be read."}},
    {FilterErrorCode::Busy, {"filterLibrary.errors.busy", "Another filter library job is running. Wait for it to end."}},
    {FilterErrorCode::InUse,
     {"filterLibrary.errors.in_use", "A file is in use by another program. Close the previews and try again."}},
    {FilterErrorCode::BadRecord, {"filterLibrary.errors.bad_record", "The record of installed filters is damaged."}},
    {FilterErrorCode::Forbidden,
     {"filterLibrary.errors.forbidden", "The filter library refused the request: it did not come from chaiNNer-C."}},
    {FilterErrorCode::Cancelled, {"filterLibrary.errors.cancelled", "The install was cancelled."}},
    {FilterErrorCode::Unknown, {"filterLibrary.errors.unknown", "The backend reported an error."}},
    {FilterErrorCode::BadReply, {"filterLibrary.errors.bad_reply", "The backend's reply could not be read."}},
    {FilterErrorCode::Transport, {"filterLibrary.errors.transport", "The backend could not be reached."}},
};

struct ReasonText {
    std::string_view reason;
    FilterText text;
};

// vsrepo_catalog.py's statuses (api3, api_too_new, no_build, no_plugin), install.py's skips
// (provided, not_a_plugin) and probe.py's load results (timeout, crashed).
constexpr ReasonText kReasonTexts[] = {
    {"api3", {"filterLibrary.reasons.api3", "Built for an older VapourSynth"}},
    {"api_too_new", {"filterLibrary.reasons.api_too_new", "Built for a newer VapourSynth"}},
    {"no_build", {"filterLibrary.reasons.no_build", "No build for this system"}},
    {"no_plugin", {"filterLibrary.reasons.no_plugin", "Holds no plugin"}},
    {"provided", {"filterLibrary.reasons.provided", "Already provided by chaiNNer-C"}},
    {"not_a_plugin", {"filterLibrary.reasons.not_a_plugin", "Not a VapourSynth plugin"}},
    {"timeout", {"filterLibrary.reasons.timeout", "Loading it took too long"}},
    {"crashed", {"filterLibrary.reasons.crashed", "It crashed while loading"}},
};

bool contains(const std::vector<std::string>& items, std::string_view item) {
    return std::find(items.begin(), items.end(), item) != items.end();
}

const FilterCatalogEntry* find_entry(const FilterCatalog& catalog, std::string_view identifier) {
    const auto found = std::find_if(catalog.packages.begin(), catalog.packages.end(),
                                    [&](const FilterCatalogEntry& e) { return e.identifier == identifier; });
    return found == catalog.packages.end() ? nullptr : &*found;
}

bool on_shelf(const FilterCatalogEntry& entry, const FilterShelfRow& shelf, const std::vector<std::string>& favourites,
              const std::vector<std::string>& recent) {
    switch (shelf.shelf) {
        case FilterShelf::All: return true;
        case FilterShelf::Installed:
            return filter_section(entry) == FilterSection::Installed || filter_section(entry) == FilterSection::Update;
        case FilterShelf::Favourites: return contains(favourites, entry.identifier);
        case FilterShelf::Recent: return contains(recent, entry.identifier);
        case FilterShelf::Category: return entry.category == shelf.category;
    }
    return false;
}

} // namespace

std::string_view filter_error_code_name(FilterErrorCode code) noexcept {
    for (const ErrorCodeName& entry : kErrorCodes) {
        if (entry.code == code) return entry.name;
    }
    switch (code) {
        case FilterErrorCode::BadReply: return "bad_reply";
        case FilterErrorCode::Transport: return "transport";
        default: return "unknown";
    }
}

FilterEndpoint filter_job_endpoint(const FilterJob& job) {
    switch (job.kind) {
        case FilterJobKind::Catalog:
            return {"GET", std::string("/vapoursynth/filters/catalog?refresh=") + (job.refresh_catalog ? "1" : "0")};
        case FilterJobKind::Layout: return {"GET", "/vapoursynth/filters/layout"};
        case FilterJobKind::Stage: return {"POST", "/vapoursynth/filters/stage"};
        case FilterJobKind::Commit: return {"POST", "/vapoursynth/filters/commit"};
        case FilterJobKind::Discard: return {"POST", "/vapoursynth/filters/discard"};
        case FilterJobKind::Remove: return {"POST", "/vapoursynth/filters/remove"};
        case FilterJobKind::Update: return {"POST", "/vapoursynth/filters/update"};
        case FilterJobKind::SetLayout: return {"POST", "/vapoursynth/filters/layout"};
        case FilterJobKind::Cancel: return {"POST", "/vapoursynth/filters/cancel"};
    }
    return {"GET", "/vapoursynth/filters/layout"};
}

bool filter_job_restarts_worker(FilterJobKind kind) noexcept {
    return kind == FilterJobKind::Commit || kind == FilterJobKind::Remove || kind == FilterJobKind::SetLayout;
}

bool filter_job_reports_progress(FilterJobKind kind) noexcept {
    return kind == FilterJobKind::Stage || kind == FilterJobKind::Update || kind == FilterJobKind::Commit
        || kind == FilterJobKind::Remove;
}

FilterJobReply parse_filter_job_reply(FilterJobKind kind, int status_code, std::string_view body) {
    FilterJobReply reply;
    reply.kind = kind;
    const JsonParseResult parsed = parse_json(body);
    if (!parsed.ok) {
        reply.error = bad_reply("", "The reply is not JSON (HTTP " + std::to_string(status_code) + "): " + parsed.error);
        reply.error.http_status = status_code;
        return reply;
    }
    const JsonValue& root = parsed.value;
    Reader r;
    const JsonValue* status = root.is_object() ? root.find("status") : nullptr;
    const bool error_reply = status && status->is_string()
        && (status->as_string() == "error" || status->as_string() == "cancelled");
    if (error_reply || status_code != 200) {
        if (!root.is_object()) {
            reply.error = bad_reply("", "The reply (HTTP " + std::to_string(status_code) + ") is not an object.");
        } else if (!error_reply) {
            reply.error = bad_reply("status", "The reply of HTTP " + std::to_string(status_code) + " is not an error.");
        } else {
            FilterError error;
            error.code_text = r.text(root, "code", "");
            error.message = r.text(root, "message", "");
            if (const JsonValue* detail = r.field(root, "detail", "")) error.detail = *detail;
            if (r.error) {
                reply.error = std::move(*r.error);
            } else {
                error.code = FilterErrorCode::Unknown;
                for (const ErrorCodeName& entry : kErrorCodes) {
                    if (entry.name == error.code_text) error.code = entry.code;
                }
                reply.error = std::move(error);
            }
        }
        reply.error.http_status = status_code;
        return reply;
    }
    FilterReplyValue value = read_success(kind, r, root);
    if (r.error) {
        reply.error = std::move(*r.error);
        reply.error.http_status = status_code;
        return reply;
    }
    reply.ok = true;
    reply.value = std::move(value);
    return reply;
}

FilterJobReply filter_transport_failure(FilterJobKind kind, std::string_view error, bool cancelled) {
    FilterJobReply reply;
    reply.kind = kind;
    reply.error.code = FilterErrorCode::Transport;
    reply.error.code_text = "transport";
    reply.error.message = cancelled ? std::string("The request was cancelled.")
        : (error.empty() ? std::string("Unable to reach the backend.") : std::string(error));
    return reply;
}

FilterJob make_filter_catalog_job(bool refresh) {
    FilterJob job;
    job.kind = FilterJobKind::Catalog;
    job.refresh_catalog = refresh;
    return job;
}

FilterJob make_filter_layout_job() {
    FilterJob job;
    job.kind = FilterJobKind::Layout;
    return job;
}

FilterJob make_filter_stage_job(const std::vector<std::string>& identifiers, const std::vector<std::string>& files) {
    JsonValue body = JsonValue::make_object();
    if (!identifiers.empty()) body.set("identifiers", string_array(identifiers));
    if (!files.empty()) body.set("files", string_array(files));
    return job_with_body(FilterJobKind::Stage, body);
}

FilterJob make_filter_update_job(const std::vector<std::string>& identifiers) {
    JsonValue body = JsonValue::make_object();
    body.set("identifiers", string_array(identifiers));
    return job_with_body(FilterJobKind::Update, body);
}

FilterJob make_filter_discard_job(std::string_view stage_id) {
    JsonValue body = JsonValue::make_object();
    body.set("stage_id", JsonValue(stage_id));
    return job_with_body(FilterJobKind::Discard, body);
}

FilterJob make_filter_remove_job(const std::vector<std::string>& identifiers, int64_t base_revision,
                                 bool remove_unused_dependencies) {
    JsonValue body = JsonValue::make_object();
    body.set("identifiers", string_array(identifiers));
    body.set("base_revision", JsonValue(base_revision));
    body.set("remove_unused_dependencies", JsonValue(remove_unused_dependencies));
    return job_with_body(FilterJobKind::Remove, body);
}

FilterJob make_filter_cancel_job() {
    FilterJob job;
    job.kind = FilterJobKind::Cancel;
    job.body = "{}";
    return job;
}

FilterSection filter_section(const FilterCatalogEntry& entry) noexcept {
    switch (entry.status) {
        case FilterStatus::Installed:
        case FilterStatus::Provided:
        case FilterStatus::Modified:
            return FilterSection::Installed;
        case FilterStatus::Update:
            return FilterSection::Update;
        case FilterStatus::Unsupported:
            return FilterSection::CannotRun;
        case FilterStatus::Available:
            break;
    }
    return FilterSection::Available;
}

std::vector<const FilterCatalogEntry*> search_filter_catalog(const FilterCatalog& catalog, std::string_view query,
                                                             std::string_view category) {
    std::vector<std::string> terms;
    const std::string lowered = lower_text(query);
    size_t pos = 0;
    while (pos < lowered.size()) {
        const size_t end = std::min(lowered.find(' ', pos), lowered.size());
        if (end > pos) terms.push_back(lowered.substr(pos, end - pos));
        pos = end + 1;
    }
    std::vector<const FilterCatalogEntry*> out;
    for (const FilterCatalogEntry& entry : catalog.packages) {
        if (!category.empty() && entry.category != category) continue;
        const std::string haystack = lower_text(entry.name) + "\n" + lower_text(entry.category) + "\n"
            + lower_text(entry.description);
        const bool all = std::all_of(terms.begin(), terms.end(), [&](const std::string& term) {
            return haystack.find(term) != std::string::npos;
        });
        if (all) out.push_back(&entry);
    }
    return out;
}

std::vector<FilterCategoryCount> filter_categories(const FilterCatalog& catalog) {
    std::vector<FilterCategoryCount> out;
    for (const FilterCatalogEntry& entry : catalog.packages) {
        const auto found = std::find_if(out.begin(), out.end(), [&](const FilterCategoryCount& c) {
            return c.category == entry.category;
        });
        if (found == out.end()) {
            out.push_back({entry.category, 1u});
        } else {
            ++found->count;
        }
    }
    std::sort(out.begin(), out.end(), [](const FilterCategoryCount& a, const FilterCategoryCount& b) {
        return less_ignoring_case(a.category, b.category);
    });
    return out;
}

FilterLibrarySplit split_filter_library(const std::vector<const FilterCatalogEntry*>& entries) {
    FilterLibrarySplit split;
    std::vector<const FilterCatalogEntry*> cannot_run;
    for (const FilterCatalogEntry* entry : entries) {
        switch (filter_section(*entry)) {
            case FilterSection::Installed: split.installed.push_back(entry); break;
            case FilterSection::Update: split.updates.push_back(entry); break;
            case FilterSection::Available: split.available.push_back(entry); break;
            case FilterSection::CannotRun: cannot_run.push_back(entry); break;
        }
    }
    const auto by_name = [](const FilterCatalogEntry* a, const FilterCatalogEntry* b) {
        return less_ignoring_case(a->name, b->name);
    };
    std::sort(split.installed.begin(), split.installed.end(), by_name);
    std::sort(split.updates.begin(), split.updates.end(), by_name);
    std::sort(split.available.begin(), split.available.end(), by_name);
    std::sort(cannot_run.begin(), cannot_run.end(), by_name);
    split.available.insert(split.available.end(), cannot_run.begin(), cannot_run.end());
    return split;
}

FilterText filter_error_text(FilterErrorCode code) noexcept {
    for (const ErrorText& entry : kErrorTexts) {
        if (entry.code == code) return entry.text;
    }
    return filter_error_text(FilterErrorCode::Unknown);
}

FilterText filter_error_text(const FilterError& error) {
    if (error.code == FilterErrorCode::Busy) {
        const JsonValue* job = error.detail.is_object() ? error.detail.find("job") : nullptr;
        const std::string_view name = job && job->is_string() ? std::string_view(job->as_string()) : std::string_view();
        if (name == "run") {
            return {"filterLibrary.errors.busy_run",
                    "A chain is running. Stop it or wait until it ends, then try again."};
        }
        if (name == "recovery") {
            return {"filterLibrary.errors.busy_recovery",
                    "An unfinished install is being undone. Start chaiNNer-C again to finish it."};
        }
    }
    return filter_error_text(error.code);
}

bool filter_error_offers_retry(const FilterError& error) {
    return filter_error_text(error).key == "filterLibrary.errors.busy_run";
}

FilterText filter_reason_text(std::string_view reason) noexcept {
    for (const ReasonText& entry : kReasonTexts) {
        if (entry.reason == reason) return entry.text;
    }
    if (reason.empty()) return {"filterLibrary.reasons.unknown", "Cannot run with this VapourSynth"};
    return {"filterLibrary.reasons.other", "Cannot run here ({{reason}})"};
}

FilterText filter_name_problem_text(FilterNameProblem problem) noexcept {
    switch (problem) {
        case FilterNameProblem::NeedsName: return {"filterLibrary.place.needsName", "Enter a name with a letter or a digit."};
        case FilterNameProblem::Reserved: return {"filterLibrary.place.reserved", "A built-in node has this name."};
        case FilterNameProblem::Taken: return {"filterLibrary.place.taken", "Another node has this name."};
        case FilterNameProblem::None: break;
    }
    return {};
}

std::vector<FilterShelfRow> filter_shelf_rows(const FilterCatalog& catalog, const std::vector<std::string>& favourites,
                                              const std::vector<std::string>& recent) {
    std::vector<FilterShelfRow> rows;
    for (const FilterShelf shelf : {FilterShelf::All, FilterShelf::Installed, FilterShelf::Favourites, FilterShelf::Recent}) {
        FilterShelfRow row;
        row.shelf = shelf;
        row.count = static_cast<size_t>(std::count_if(catalog.packages.begin(), catalog.packages.end(),
            [&](const FilterCatalogEntry& e) { return on_shelf(e, row, favourites, recent); }));
        rows.push_back(std::move(row));
    }
    for (FilterCategoryCount& category : filter_categories(catalog)) {
        FilterShelfRow row;
        row.shelf = FilterShelf::Category;
        row.category = std::move(category.category);
        row.count = category.count;
        rows.push_back(std::move(row));
    }
    return rows;
}

std::vector<const FilterCatalogEntry*> filter_library_cards(const FilterCatalog& catalog, std::string_view query,
                                                            const FilterShelfRow& shelf,
                                                            const std::vector<std::string>& favourites,
                                                            const std::vector<std::string>& recent) {
    std::vector<const FilterCatalogEntry*> hits;
    for (const FilterCatalogEntry* entry : search_filter_catalog(catalog, query)) {
        if (on_shelf(*entry, shelf, favourites, recent)) hits.push_back(entry);
    }
    if (shelf.shelf == FilterShelf::Recent) {
        std::vector<const FilterCatalogEntry*> ordered;
        for (const std::string& identifier : recent) {
            const auto found = std::find_if(hits.begin(), hits.end(),
                                            [&](const FilterCatalogEntry* e) { return e->identifier == identifier; });
            if (found != hits.end()) ordered.push_back(*found);
        }
        return ordered;
    }
    const FilterLibrarySplit split = split_filter_library(hits);
    std::vector<const FilterCatalogEntry*> cards = split.updates;
    cards.insert(cards.end(), split.installed.begin(), split.installed.end());
    cards.insert(cards.end(), split.available.begin(), split.available.end());
    return cards;
}

std::vector<const FilterCatalogEntry*> filter_install_hits(const FilterCatalog& catalog, std::string_view query,
                                                           size_t limit) {
    std::vector<const FilterCatalogEntry*> hits;
    if (query.find_first_not_of(' ') == std::string_view::npos) return hits;
    for (const FilterCatalogEntry* entry : split_filter_library(search_filter_catalog(catalog, query)).available) {
        if (hits.size() == limit) break;
        if (filter_section(*entry) == FilterSection::Available) hits.push_back(entry);
    }
    return hits;
}

std::string filter_selection_after(const std::vector<const FilterCatalogEntry*>& cards, std::string_view selected) {
    if (cards.empty()) return {};
    const bool listed = std::any_of(cards.begin(), cards.end(),
                                    [&](const FilterCatalogEntry* e) { return e->identifier == selected; });
    return listed ? std::string(selected) : cards.front()->identifier;
}

FilterCard filter_card(const FilterCatalogEntry& entry) noexcept {
    FilterCard card;
    switch (entry.status) {
        case FilterStatus::Available:
            card.action = FilterCardAction::Install;
            card.state = {"filterLibrary.card.install", "Install"};
            break;
        case FilterStatus::Installed:
            card.action = FilterCardAction::Installed;
            card.state = {"filterLibrary.card.installed", "Installed"};
            break;
        case FilterStatus::Provided:
            card.action = FilterCardAction::Installed;
            card.state = {"filterLibrary.card.provided", "Included"};
            break;
        case FilterStatus::Modified:
            card.action = FilterCardAction::Installed;
            card.state = {"filterLibrary.card.modified", "Installed (changed)"};
            break;
        case FilterStatus::Update:
            card.action = FilterCardAction::Update;
            card.state = {"filterLibrary.card.update", "Update"};
            card.shows_versions = true;
            break;
        case FilterStatus::Unsupported:
            card.action = FilterCardAction::CannotRun;
            card.state = {"filterLibrary.card.cannotRun", "Cannot run"};
            card.reason = filter_reason_text(entry.reason);
            card.greyed = true;
            break;
    }
    return card;
}

FilterDetails filter_details(const FilterCatalogEntry& entry, const FilterCatalog& catalog, const FilterLayout* layout,
                             const std::vector<std::string>& favourites) {
    FilterDetails details;
    details.name = entry.name;
    details.card = filter_card(entry);
    if (entry.status == FilterStatus::Update) {
        details.version = entry.installed_version + " \xE2\x86\x92 " + entry.latest_version;
    } else {
        details.version = entry.installed_version.empty() ? entry.latest_version : entry.installed_version;
    }
    details.category = entry.category;
    for (const std::string& dependency : entry.dependencies) {
        const FilterCatalogEntry* found = find_entry(catalog, dependency);
        details.needs.push_back(found ? found->name : dependency);
    }
    if (layout) {
        const auto installed = std::find_if(layout->installed.begin(), layout->installed.end(),
                                            [&](const FilterInstalledPackage& p) { return p.identifier == entry.identifier; });
        if (installed != layout->installed.end()) {
            for (const std::string& function : installed->functions) {
                // The effective place (placements) first; a function the scan does not know yet goes by the layout.
                const auto effective = std::find_if(layout->placements.begin(), layout->placements.end(),
                                                    [&](const FilterPlacementEntry& p) { return p.id == function; });
                const auto place = layout->methods.find(function);
                const std::string node = effective != layout->placements.end() ? effective->node_name
                    : place != layout->methods.end() && place->second.family ? *place->second.family
                                                                             : std::string(kAnyFunction);
                if (!contains(details.nodes, node)) details.nodes.push_back(node);
            }
        }
    }
    if (details.nodes.empty() && filter_section(entry) != FilterSection::Installed) {
        details.suggested_node = entry.suggested_node;
    }
    details.website = entry.website;
    details.favourite = contains(favourites, entry.identifier);
    return details;
}

std::vector<std::string> filter_ids_from_json(const JsonValue* value) {
    std::vector<std::string> ids;
    if (!value || !value->is_array()) return ids;
    for (const JsonValue& item : value->as_array()) {
        if (item.is_string() && !item.as_string().empty() && !contains(ids, item.as_string())) {
            ids.push_back(item.as_string());
        }
    }
    return ids;
}

JsonValue filter_ids_to_json(const std::vector<std::string>& ids) {
    return string_array(ids);
}

void toggle_filter_favourite(std::vector<std::string>& favourites, std::string_view identifier) {
    if (identifier.empty()) return;
    const auto found = std::find(favourites.begin(), favourites.end(), identifier);
    if (found == favourites.end()) {
        favourites.emplace_back(identifier);
    } else {
        favourites.erase(found);
    }
}

void push_filter_recent(std::vector<std::string>& recent, std::string_view identifier) {
    if (identifier.empty()) return;
    recent.erase(std::remove(recent.begin(), recent.end(), identifier), recent.end());
    recent.insert(recent.begin(), std::string(identifier));
    if (recent.size() > kFilterRecentLimit) recent.resize(kFilterRecentLimit);
}

const std::vector<FilterFileType>& filter_add_file_types() {
    // install.py stages a plugin (.dll), a script (.py), an archive (.zip, .7z, .rar) or a folder as one package.
    // The first type holds every extension: the picker's default and a drop's check.
    static const std::vector<FilterFileType> types = {
        {{"filterLibrary.addFile.types.all", "Plugins, scripts and archives"}, {L"dll", L"py", L"zip", L"7z", L"rar"}},
        {{"filterLibrary.addFile.types.plugin", "VapourSynth plugin"}, {L"dll"}},
        {{"filterLibrary.addFile.types.script", "Python script"}, {L"py"}},
        {{"filterLibrary.addFile.types.archive", "Archive"}, {L"zip", L"7z", L"rar"}},
    };
    return types;
}

bool filter_file_accepted(std::wstring_view path, bool is_folder) {
    if (is_folder) return !path.empty();
    const size_t dot = path.find_last_of(L'.');
    const size_t slash = path.find_last_of(L"\\/");
    if (dot == std::wstring_view::npos || (slash != std::wstring_view::npos && dot < slash)) return false;
    std::wstring suffix(path.substr(dot + 1u));
    std::transform(suffix.begin(), suffix.end(), suffix.begin(),
                   [](wchar_t c) { return (c >= L'A' && c <= L'Z') ? static_cast<wchar_t>(c - L'A' + L'a') : c; });
    const std::vector<std::wstring>& all = filter_add_file_types().front().extensions;
    return std::find(all.begin(), all.end(), suffix) != all.end();
}

FilterRemoveOffer filter_remove_offer(const FilterCatalogEntry& entry, const FilterLayout* layout) {
    FilterRemoveOffer offer;
    if (!layout || filter_section(entry) == FilterSection::Available || filter_section(entry) == FilterSection::CannotRun
        || entry.status == FilterStatus::Provided) {
        return offer;
    }
    const auto record_of = [&](std::string_view identifier) -> const FilterInstalledPackage* {
        const auto found = std::find_if(layout->installed.begin(), layout->installed.end(),
                                        [&](const FilterInstalledPackage& p) { return p.identifier == identifier; });
        return found == layout->installed.end() ? nullptr : &*found;
    };
    const FilterInstalledPackage* record = record_of(entry.identifier);
    if (!record) return offer;
    offer.offered = true;
    for (const std::string& dependant : record->required_by) {
        if (const FilterInstalledPackage* other = record_of(dependant)) offer.required_by.push_back(other->name);
    }
    for (const std::string& dependency : record->dependencies) {
        const FilterInstalledPackage* dep = record_of(dependency);
        if (!dep || dep->requested) continue;
        const bool only_this = std::all_of(dep->required_by.begin(), dep->required_by.end(),
            [&](const std::string& user) { return user == entry.identifier || !record_of(user); });
        if (only_this) offer.unused_dependencies.push_back(dep->name);
    }
    return offer;
}

std::string filter_remove_confirmation_names(const FilterCatalogEntry& entry, const FilterRemoveOffer& offer,
                                             bool remove_unused_dependencies) {
    std::string names = entry.name;
    if (remove_unused_dependencies) {
        for (const std::string& dependency : offer.unused_dependencies) names += ", " + dependency;
    }
    return names;
}

FilterLoadStep filter_next_load_step(bool backend_ready, bool job_running, bool has_catalog, bool has_layout,
                                     bool catalog_failed) noexcept {
    if (job_running) return FilterLoadStep::None;
    if (!backend_ready) return has_catalog && has_layout ? FilterLoadStep::None : FilterLoadStep::WaitForBackend;
    if (!has_catalog) return catalog_failed ? FilterLoadStep::None : FilterLoadStep::Catalog;
    return has_layout ? FilterLoadStep::None : FilterLoadStep::Layout;
}

namespace {

RgbaColor mix(RgbaColor a, RgbaColor b, float t) noexcept {
    return {a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t, 1.0f};
}

RgbaColor rgb8(int r, int g, int b) noexcept {
    return {static_cast<float>(r) / 255.0f, static_cast<float>(g) / 255.0f, static_cast<float>(b) / 255.0f, 1.0f};
}

constexpr RgbaColor kWhite{1.0f, 1.0f, 1.0f, 1.0f};
constexpr float kDisabledOpacity = 0.4f;   // DependencyDialog kDisabledButtonOpacity

} // namespace

FilterControlPaint filter_control_paint(const ThemePalette& theme, FilterControlKind kind,
                                        const FilterControlState& state) noexcept {
    FilterControlPaint paint;
    paint.surface = theme.chain_editor_bg;
    const size_t level = state.pressed ? 2u : state.hover ? 1u : 0u;
    // SettingsDialog::paint_template_clear: grey fills by state.
    const auto secondary = [&](size_t lvl) {
        constexpr float dark_fill[] = {0.08f, 0.16f, 0.24f};
        const RgbaColor light_fill[] = {theme.shade_100, theme.shade_200, theme.shade_300};
        paint.fill = theme.is_light ? light_fill[lvl] : mix(paint.surface, kWhite, dark_fill[lvl]);
        paint.ink = theme.is_light ? theme.shade_800 : mix(paint.surface, kWhite, 0.92f + 0.08f * dark_fill[lvl]);
    };
    switch (kind) {
        case FilterControlKind::Primary:
            // DependencyDialog's footer Close and Install buttons: accent, the other accent when hovered.
            paint.fill = theme.is_light != (state.hover || state.pressed) ? theme.accent : theme.accent_hover;
            paint.ink = theme.accent_fg;
            break;
        case FilterControlKind::Danger:
            // DependencyDialog's Uninstall buttons.
            paint.fill = theme.is_light ? (level > 0 ? rgb8(197, 48, 48) : rgb8(229, 62, 62))
                                        : (level > 0 ? rgb8(245, 101, 101) : rgb8(252, 129, 129));
            paint.ink = theme.is_light ? kWhite : rgb8(26, 32, 44);
            break;
        case FilterControlKind::Secondary:
            secondary(level);
            break;
        case FilterControlKind::Toggle:
            if (state.checked) {
                paint.fill = theme.is_light ? theme.accent : theme.accent_hover;
                paint.ink = theme.accent_fg;
            } else {
                secondary(level);
            }
            break;
        case FilterControlKind::Field: {
            // SettingsDialog::paint_themed_combo: the editor surface with a faint outline, accent when focused.
            paint.fill = paint.surface;
            paint.ink = theme.is_light ? theme.shade_800 : mix(paint.surface, kWhite, 0.92f);
            const bool hot = state.hover && !state.disabled;
            paint.border = theme.is_light ? (hot ? theme.shade_300 : theme.shade_200)
                                          : mix(paint.surface, kWhite, hot ? 0.24f : 0.16f);
            if (state.focused && !state.disabled) paint.border = theme.accent;
            break;
        }
    }
    if (kind != FilterControlKind::Field) paint.border = paint.fill;
    if (state.disabled) {
        paint.fill = mix(paint.surface, paint.fill, kDisabledOpacity);
        paint.ink = mix(paint.surface, paint.ink, kDisabledOpacity);
        paint.border = mix(paint.surface, paint.border, kDisabledOpacity);
    }
    paint.focus_ring = state.focused && !state.disabled && kind != FilterControlKind::Field;
    return paint;
}

std::vector<std::string> filter_placement_targets(const FilterLayout& layout) {
    std::vector<std::string> out;
    out.reserve(layout.nodes.size() + 1u);
    for (const FilterNode& node : layout.nodes) out.push_back(node.name);
    out.emplace_back(kAnyFunction);
    return out;
}

std::string filter_node_slug(std::string_view name) {
    std::string slug;
    bool pending_gap = false;
    for (const char raw : name) {
        const char c = lower_ascii(raw);
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            if (pending_gap && !slug.empty()) slug.push_back('_');
            pending_gap = false;
            slug.push_back(c);
        } else {
            pending_gap = true;
        }
    }
    return slug;
}

FilterNameProblem check_filter_node_name(std::string_view name, const FilterLayout& layout,
                                         std::string_view except_key) {
    const std::string slug = filter_node_slug(name);
    if (slug.empty()) return FilterNameProblem::NeedsName;
    if (std::any_of(layout.reserved.begin(), layout.reserved.end(),
                    [&](const std::string& reserved) { return filter_node_slug(reserved) == slug; })) {
        return FilterNameProblem::Reserved;
    }
    for (const FilterNode& node : layout.nodes) {
        if (!except_key.empty() && node.key == except_key) continue;
        if (filter_node_slug(node.name) == slug || (!node.builtin && node.key == "u_" + slug)) {
            return node.builtin ? FilterNameProblem::Reserved : FilterNameProblem::Taken;
        }
    }
    return FilterNameProblem::None;
}

FilterPlacement make_filter_placement(const FilterStage& stage, const FilterLayout& layout) {
    FilterPlacement placement;
    placement.stage_id = stage.stage_id;
    placement.base_revision = layout.revision;
    const std::vector<std::string> targets = filter_placement_targets(layout);
    for (const FilterStagedPackage& pkg : stage.packages) {
        for (const FilterFunction& fn : pkg.functions) {
            FilterPlacementRow row;
            row.function_id = fn.id;
            row.package = pkg.identifier;
            row.node = fn.suggested_node;
            row.new_node = std::find(targets.begin(), targets.end(), fn.suggested_node) == targets.end();
            row.label = fn.suggested_label;
            const auto placed = layout.methods.find(fn.id);
            if (placed != layout.methods.end()) {
                row.already_placed = placed->second.family.has_value();
                row.hide = placed->second.hide.value_or(false);
                if (placed->second.label) row.label = *placed->second.label;
            }
            placement.rows.push_back(std::move(row));
        }
    }
    return placement;
}

std::vector<FilterPlacementProblem> validate_filter_placement(const FilterPlacement& placement,
                                                              const FilterLayout& layout) {
    std::vector<FilterPlacementProblem> problems;
    const std::vector<std::string> targets = filter_placement_targets(layout);
    // New node names by slug: rows naming one new node agree on it, two spellings of one slug do not.
    std::vector<std::pair<std::string, std::string>> new_names;
    for (size_t i = 0; i < placement.rows.size(); ++i) {
        const FilterPlacementRow& row = placement.rows[i];
        if (row.already_placed) continue;
        FilterNameProblem problem = FilterNameProblem::None;
        if (!row.new_node) {
            if (std::find(targets.begin(), targets.end(), row.node) == targets.end()) problem = FilterNameProblem::NeedsName;
        } else {
            problem = check_filter_node_name(row.node, layout);
            if (problem == FilterNameProblem::None) {
                const std::string slug = filter_node_slug(row.node);
                const auto same = std::find_if(new_names.begin(), new_names.end(),
                                               [&](const auto& entry) { return entry.first == slug; });
                if (same == new_names.end()) {
                    new_names.emplace_back(slug, row.node);
                } else if (same->second != row.node) {
                    problem = FilterNameProblem::Taken;
                }
            }
        }
        if (problem != FilterNameProblem::None) problems.push_back({i, problem});
    }
    return problems;
}

std::optional<FilterJob> make_filter_commit_job(const FilterPlacement& placement, const FilterLayout& layout) {
    if (!validate_filter_placement(placement, layout).empty()) return std::nullopt;
    JsonValue new_nodes = JsonValue::make_array();
    std::vector<std::string> added;
    JsonValue placements = JsonValue::make_object();
    for (const FilterPlacementRow& row : placement.rows) {
        if (row.already_placed) continue;
        if (row.new_node && std::find(added.begin(), added.end(), row.node) == added.end()) {
            added.push_back(row.node);
            JsonValue node = JsonValue::make_object();
            node.set("name", JsonValue(row.node));
            new_nodes.as_array().push_back(std::move(node));
        }
        JsonValue place = JsonValue::make_object();
        place.set("family", JsonValue(row.node));
        place.set("label", JsonValue(row.label));
        place.set("hide", JsonValue(row.hide));
        placements.set(row.function_id, std::move(place));
    }
    JsonValue body = JsonValue::make_object();
    body.set("stage_id", JsonValue(placement.stage_id));
    body.set("base_revision", JsonValue(placement.base_revision));
    body.set("new_nodes", std::move(new_nodes));
    body.set("placements", std::move(placements));
    return job_with_body(FilterJobKind::Commit, body);
}

FilterStageSummary filter_stage_summary(const FilterStage& stage) {
    FilterStageSummary summary;
    for (const FilterSkipped& skipped : stage.skipped) {
        FilterStageNotice notice;
        notice.package = skipped.identifier;
        notice.text = filter_reason_text(skipped.reason);
        notice.detail = skipped.reason;
        summary.notices.push_back(std::move(notice));
    }
    for (const FilterStagedPackage& pkg : stage.packages) {
        summary.packages.push_back(pkg.name);
        summary.functions += pkg.functions.size();
        for (const FilterRequirement& requirement : pkg.requirements) {
            if (requirement.status == "satisfied") continue;
            summary.notices.push_back({pkg.name, {"filterLibrary.stage.missingRequirement", "Needs {{requirement}}, which is not installed"},
                                       requirement.requirement});
        }
        for (const std::string& error : pkg.errors) {
            summary.notices.push_back({pkg.name, {"filterLibrary.stage.error", "Needs attention"}, error});
        }
        if (!pkg.left_out.empty()) {
            std::string names;
            for (const std::string& name : pkg.left_out) names += (names.empty() ? "" : ", ") + name;
            summary.notices.push_back({pkg.name, {"filterLibrary.stage.leftOut", "Functions that return no clip are left out"},
                                       std::move(names)});
        }
    }
    return summary;
}

size_t filter_placement_choice(const FilterPlacementRow& row, const std::vector<std::string>& targets) {
    if (row.new_node) return targets.size();
    const auto found = std::find(targets.begin(), targets.end(), row.node);
    return found == targets.end() ? targets.size() : static_cast<size_t>(found - targets.begin());
}

void choose_filter_placement(FilterPlacementRow& row, const std::vector<std::string>& targets, size_t choice) {
    if (choice < targets.size()) {
        row.new_node = false;
        row.node = targets[choice];
    } else if (choice == targets.size() && !row.new_node) {
        row.new_node = true;
        row.node.clear();
    }
}

FilterLayoutEdit::FilterLayoutEdit(const FilterLayout& layout)
    : base_revision_(layout.revision), reserved_(layout.reserved), nodes_(layout.nodes), methods_(layout.methods) {}

FilterMethodPlace& FilterLayoutEdit::edit(const std::string& method_id) {
    if (std::find(changed_.begin(), changed_.end(), method_id) == changed_.end()) changed_.push_back(method_id);
    return methods_[method_id];
}

bool FilterLayoutEdit::node_exists(std::string_view name) const {
    return name == kAnyFunction
        || std::any_of(nodes_.begin(), nodes_.end(), [&](const FilterNode& node) { return node.name == name; });
}

bool FilterLayoutEdit::move(const std::string& method_id, const std::string& node_name) {
    if (method_id.empty() || !node_exists(node_name)) return false;
    edit(method_id).family = node_name;
    return true;
}

bool FilterLayoutEdit::rename_entry(const std::string& method_id, std::string label) {
    if (method_id.empty()) return false;
    FilterMethodPlace& place = edit(method_id);
    if (label.empty()) {
        place.label.reset();
    } else {
        place.label = std::move(label);
    }
    return true;
}

bool FilterLayoutEdit::hide(const std::string& method_id, bool hidden) {
    if (method_id.empty()) return false;
    edit(method_id).hide = hidden;
    return true;
}

FilterNameProblem FilterLayoutEdit::rename_node(const std::string& key, const std::string& name) {
    const auto node = std::find_if(nodes_.begin(), nodes_.end(), [&](const FilterNode& n) { return n.key == key; });
    if (node == nodes_.end() || node->builtin) return FilterNameProblem::Reserved;
    FilterLayout current;
    current.nodes = nodes_;
    current.reserved = reserved_;
    const FilterNameProblem problem = check_filter_node_name(name, current, key);
    if (problem != FilterNameProblem::None) return problem;
    node->name = name;
    nodes_changed_ = true;
    return FilterNameProblem::None;
}

FilterNameProblem FilterLayoutEdit::add_node(const std::string& name) {
    FilterLayout current;
    current.nodes = nodes_;
    current.reserved = reserved_;
    const FilterNameProblem problem = check_filter_node_name(name, current);
    if (problem != FilterNameProblem::None) return problem;
    nodes_.push_back({std::string(), name, false});
    nodes_changed_ = true;
    return FilterNameProblem::None;
}

bool FilterLayoutEdit::delete_node(const std::string& key, bool installed_to_any_function,
                                   const std::map<std::string, std::string>& owners) {
    const auto node = std::find_if(nodes_.begin(), nodes_.end(), [&](const FilterNode& n) { return n.key == key; });
    if (key.empty() || node == nodes_.end() || node->builtin) return false;
    const std::string name = node->name;
    nodes_.erase(node);
    nodes_changed_ = true;
    for (auto& [id, place] : methods_) {
        if (!place.family || *place.family != name) continue;
        const bool installed = owners.contains(id) && !owners.at(id).empty();
        if (installed_to_any_function && installed) {
            edit(id).family = std::string(kAnyFunction);
        } else {
            edit(id).family.reset();
        }
    }
    return true;
}

FilterJob FilterLayoutEdit::make_job() const {
    JsonValue nodes = JsonValue::make_array();
    for (const FilterNode& node : nodes_) {
        if (node.builtin) continue;
        JsonValue entry = JsonValue::make_object();
        if (!node.key.empty()) entry.set("key", JsonValue(node.key));
        entry.set("name", JsonValue(node.name));
        nodes.as_array().push_back(std::move(entry));
    }
    JsonValue methods = JsonValue::make_object();
    for (const std::string& id : changed_) {
        const FilterMethodPlace& place = methods_.at(id);
        JsonValue table = JsonValue::make_object();
        table.set("family", optional_json(place.family));
        table.set("label", optional_json(place.label));
        table.set("hide", place.hide ? JsonValue(*place.hide) : JsonValue(nullptr));
        methods.set(id, std::move(table));
    }
    JsonValue body = JsonValue::make_object();
    body.set("base_revision", JsonValue(base_revision_));
    body.set("nodes", std::move(nodes));
    body.set("methods", std::move(methods));
    return job_with_body(FilterJobKind::SetLayout, body);
}

std::vector<FilterManageNode> filter_manage_nodes(const FilterLayout& layout) {
    std::vector<FilterManageNode> out;
    for (const FilterNode& node : layout.nodes) out.push_back({node.key, node.name, !node.builtin, 0u});
    if (std::none_of(out.begin(), out.end(), [](const FilterManageNode& n) { return n.name == kAnyFunction; })) {
        out.push_back({std::string(), std::string(kAnyFunction), false, 0u});
    }
    // A family the node list leaves out (User Functions) is listed after Any Function, so its entries show.
    for (const FilterPlacementEntry& place : layout.placements) {
        auto node = std::find_if(out.begin(), out.end(), [&](const FilterManageNode& n) { return n.name == place.node_name; });
        if (node == out.end()) node = out.insert(out.end(), {place.node_key, place.node_name, false, 0u});
        ++node->entries;
    }
    return out;
}

std::vector<FilterManageEntry> filter_manage_entries(const FilterLayout& layout, std::string_view node_name,
                                                     std::string_view query) {
    std::vector<std::string> terms;
    const std::string lowered = lower_text(query);
    for (size_t pos = 0; pos < lowered.size();) {
        const size_t end = std::min(lowered.find(' ', pos), lowered.size());
        if (end > pos) terms.push_back(lowered.substr(pos, end - pos));
        pos = end + 1;
    }
    std::vector<FilterManageEntry> out;
    for (const FilterPlacementEntry& place : layout.placements) {
        if (terms.empty() && place.node_name != node_name) continue;
        const std::string haystack = lower_text(place.label) + "\n" + lower_text(place.id);
        if (!std::all_of(terms.begin(), terms.end(), [&](const std::string& t) { return haystack.find(t) != std::string::npos; })) {
            continue;
        }
        FilterManageEntry entry;
        entry.id = place.id;
        entry.label = place.label;
        entry.node_name = place.node_name;
        entry.hidden = place.hidden;
        const auto record = std::find_if(layout.installed.begin(), layout.installed.end(),
                                         [&](const FilterInstalledPackage& p) { return p.identifier == place.package; });
        if (!place.package.empty() && record != layout.installed.end()) {
            entry.package_id = place.package;
            entry.package_name = record->name;
        }
        out.push_back(std::move(entry));
    }
    std::sort(out.begin(), out.end(), [](const FilterManageEntry& a, const FilterManageEntry& b) {
        if (a.node_name != b.node_name) return less_ignoring_case(a.node_name, b.node_name);
        return less_ignoring_case(a.label, b.label);
    });
    return out;
}

std::vector<std::string> filter_package_other_entries(const FilterLayout& layout, std::string_view package_id,
                                                      std::string_view entry_id) {
    std::vector<std::string> out;
    for (const FilterPlacementEntry& place : layout.placements) {
        if (!package_id.empty() && place.package == package_id && place.id != entry_id) out.push_back(place.label);
    }
    std::sort(out.begin(), out.end(), less_ignoring_case);
    return out;
}

std::vector<std::string> filter_functions_in_chain(const std::vector<std::string>& ids,
                                                   const std::vector<std::string>& used) {
    std::vector<std::string> out;
    for (const std::string& id : ids) {
        if (contains(used, id) && !contains(out, id)) out.push_back(id);
    }
    return out;
}

std::vector<std::string> filter_node_functions(const FilterLayout& layout, std::string_view node_name) {
    std::vector<std::string> out;
    for (const FilterPlacementEntry& place : layout.placements) {
        if (place.node_name == node_name) out.push_back(place.id);
    }
    return out;
}

FilterEntryActions filter_entry_actions(const FilterManageEntry& entry, bool job_running) noexcept {
    FilterEntryActions actions;
    actions.move = actions.rename = actions.hide = !job_running && !entry.id.empty();
    actions.hide_text = entry.hidden ? FilterText{"filterLibrary.manage.show", "Show"}
                                     : FilterText{"filterLibrary.manage.hide", "Hide"};
    actions.remove = !job_running && !entry.package_id.empty();
    return actions;
}

FilterManageConfirm filter_manage_confirm(const FilterLayout& layout, FilterManageAction action, std::string_view target,
                                          const std::vector<std::string>& used) {
    FilterManageConfirm confirm;
    const auto place = std::find_if(layout.placements.begin(), layout.placements.end(),
                                    [&](const FilterPlacementEntry& p) { return p.id == target; });
    switch (action) {
        case FilterManageAction::Move:
        case FilterManageAction::Hide:
            confirm.in_chain = filter_functions_in_chain({std::string(target)}, used);
            confirm.needed = !confirm.in_chain.empty();
            confirm.name = place != layout.placements.end() ? place->label : std::string(target);
            confirm.question = action == FilterManageAction::Move
                ? FilterText{"filterLibrary.manage.confirmMove",
                             "The open chain uses {{name}}. After the move its node no longer offers it."}
                : FilterText{"filterLibrary.manage.confirmHide",
                             "The open chain uses {{name}}. Hidden, it no longer shows in the node's Method list."};
            break;
        case FilterManageAction::RemoveFilter: {
            if (place == layout.placements.end() || place->package.empty()) break;
            const auto record = std::find_if(layout.installed.begin(), layout.installed.end(),
                                             [&](const FilterInstalledPackage& p) { return p.identifier == place->package; });
            confirm.needed = true;
            confirm.name = record != layout.installed.end() ? record->name : place->package;
            confirm.others = filter_package_other_entries(layout, place->package, place->id);
            confirm.in_chain = filter_functions_in_chain(filter_package_functions(layout, place->package), used);
            confirm.question = confirm.others.empty()
                ? FilterText{"filterLibrary.manage.confirmRemove", "Remove the filter package {{name}}?"}
                : FilterText{"filterLibrary.manage.confirmRemoveOthers",
                             "Remove the filter package {{name}}? These entries go with it: {{others}}."};
            break;
        }
        case FilterManageAction::DeleteNode: {
            confirm.needed = true;
            confirm.name = std::string(target);
            for (const FilterPlacementEntry& p : layout.placements) {
                if (p.node_name != target) continue;
                confirm.others.push_back(p.label);
                if (!p.package.empty()) confirm.offers_any_function = true;
            }
            std::sort(confirm.others.begin(), confirm.others.end(), less_ignoring_case);
            confirm.in_chain = filter_functions_in_chain(filter_node_functions(layout, target), used);
            confirm.question = confirm.others.empty()
                ? FilterText{"filterLibrary.manage.confirmDelete", "Delete the node {{name}}?"}
                : FilterText{"filterLibrary.manage.confirmDeleteEntries",
                             "Delete the node {{name}}? Its entries ({{others}}) go back to the nodes chaiNNer-C ships "
                             "them in."};
            break;
        }
    }
    return confirm;
}

std::vector<std::string> filter_package_functions(const FilterLayout& layout, std::string_view package_id) {
    std::vector<std::string> out;
    for (const FilterPlacementEntry& place : layout.placements) {
        if (!package_id.empty() && place.package == package_id) out.push_back(place.id);
    }
    return out;
}

} // namespace cn::app
