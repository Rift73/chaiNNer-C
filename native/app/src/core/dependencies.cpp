#include "core/dependencies.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <unordered_set>

namespace cn::app {
namespace {

constexpr size_t kMaxConsoleChars = 10000u;

bool is_ascii_digit(char c) noexcept {
    return c >= '0' && c <= '9';
}

char to_lower_ascii_char(char c) noexcept {
    if (c >= 'A' && c <= 'Z') {
        return static_cast<char>(c - 'A' + 'a');
    }
    return c;
}

bool parse_u64_digits(std::string_view sv, size_t& pos, uint64_t& out) noexcept {
    if (pos >= sv.size() || !is_ascii_digit(sv[pos])) {
        return false;
    }
    uint64_t val = 0;
    while (pos < sv.size() && is_ascii_digit(sv[pos])) {
        const uint64_t d = static_cast<uint64_t>(sv[pos] - '0');
        if (val > (UINT64_MAX - d) / 10u) {
            val = UINT64_MAX;
        } else {
            val = val * 10u + d;
        }
        ++pos;
    }
    out = val;
    return true;
}

// dependencyManager.ts formatBytes: Number(n.toPrecision(2)).toString() under 10, else n.toFixed(0).
std::string format_rounded_unit(double n) {
    if (n >= 10.0) return format_js_fixed(n, 0);
    const std::string precision = format_js_precision(n, 2);
    double value = 0.0;
    std::from_chars(precision.data(), precision.data() + precision.size(), value);
    return format_js_number(value);
}

std::string format_python_exe_arg(std::string_view python_exe) {
    if (python_exe.empty()) {
        return "python";
    }
    if (python_exe.find_first_of(" \t") != std::string_view::npos
        && !(python_exe.size() >= 2u && python_exe.front() == '"' && python_exe.back() == '"')) {
        return "\"" + std::string(python_exe) + "\"";
    }
    return std::string(python_exe);
}

} // namespace

double DependencyBackendSnapshot::computed_progress_percent() const noexcept {
    if (!mutation_in_progress) {
        return 0.0;
    }
    size_t total_deps = 0;
    if (packages) {
        for (const auto& pkg : *packages) {
            if (std::find(modifying_packages.begin(), modifying_packages.end(), pkg.id)
                != modifying_packages.end()) {
                total_deps += pkg.dependencies.size();
            }
        }
    }
    const double denom = static_cast<double>(total_deps + 1u);
    const double raw = (overall_progress + individual_progress / denom) * 100.0;
    if (!std::isfinite(raw)) {
        return 0.0;
    }
    return std::clamp(raw, 0.0, 100.0);
}

std::string distribution_name(std::string_view pypi_name) {
    const size_t bracket = pypi_name.find('[');
    if (bracket != std::string_view::npos) {
        pypi_name = pypi_name.substr(0, bracket);
    }
    std::string out;
    out.reserve(pypi_name.size());
    bool in_sep = false;
    for (char c : pypi_name) {
        if (c == '-' || c == '_' || c == '.') {
            if (!in_sep) {
                out.push_back('-');
                in_sep = true;
            }
        } else {
            out.push_back(to_lower_ascii_char(c));
            in_sep = false;
        }
    }
    return out;
}

SemVerTriple coerce_semver(std::string_view v) noexcept {
    SemVerTriple res{};
    size_t pos = 0;
    while (pos < v.size() && !is_ascii_digit(v[pos])) {
        ++pos;
    }
    if (!parse_u64_digits(v, pos, res.major)) {
        return res;
    }
    res.valid = true;
    if (pos < v.size() && v[pos] == '.') {
        size_t next = pos + 1u;
        uint64_t minor = 0;
        if (parse_u64_digits(v, next, minor)) {
            res.minor = minor;
            pos = next;
            if (pos < v.size() && v[pos] == '.') {
                size_t pnext = pos + 1u;
                uint64_t patch = 0;
                if (parse_u64_digits(v, pnext, patch)) {
                    res.patch = patch;
                }
            }
        }
    }
    return res;
}

bool version_gt(std::string_view lhs, std::string_view rhs) noexcept {
    const SemVerTriple a = coerce_semver(lhs);
    const SemVerTriple b = coerce_semver(rhs);
    if (!a.valid || !b.valid) {
        return false;
    }
    if (a.major != b.major) return a.major > b.major;
    if (a.minor != b.minor) return a.minor > b.minor;
    return a.patch > b.patch;
}

bool is_platform_build_label(std::string_view label) noexcept {
    if (label.size() >= 3u && label[0] == 'c' && label[1] == 'u' && is_ascii_digit(label[2])) {
        return true;
    }
    if (label.starts_with("cpu") || label.starts_with("rocm") || label.starts_with("git")) {
        return true;
    }
    return false;
}

bool is_dependency_outdated(std::string_view pinned, std::string_view installed) noexcept {
    if (version_gt(pinned, installed)) {
        return true;
    }
    const size_t plus = pinned.find('+');
    if (plus == std::string_view::npos) {
        return false;
    }
    const std::string_view label = pinned.substr(plus + 1u);
    if (is_platform_build_label(label)) {
        return false;
    }
    return installed != pinned;
}

std::string format_bytes(uint64_t bytes) {
    constexpr double kKB = 1024.0;
    constexpr double kMB = 1024.0 * 1024.0;
    constexpr double kGB = 1024.0 * 1024.0 * 1024.0;
    static constexpr const char* kThinSpace = "\xE2\x80\x89";

    const double b = static_cast<double>(bytes);
    if (b < kKB) {
        return std::to_string(bytes) + kThinSpace + "Byte";
    }
    if (b < kMB) {
        return format_rounded_unit(b / kKB) + kThinSpace + "KB";
    }
    if (b < kGB) {
        return format_rounded_unit(b / kMB) + kThinSpace + "MB";
    }
    return format_rounded_unit(b / kGB) + kThinSpace + "GB";
}

std::string format_size_estimate(const std::vector<PyPiPackage>& dependencies) {
    std::unordered_map<std::string, uint64_t> sizes;
    for (const auto& d : dependencies) {
        const std::string dist = distribution_name(d.pypi_name);
        if (sizes.find(dist) == sizes.end()) {
            sizes.emplace(dist, d.size_estimate);
        }
    }
    uint64_t total = 0;
    for (const auto& entry : sizes) {
        const uint64_t sz = entry.second;
        if (total > UINT64_MAX - sz) {
            total = UINT64_MAX;
        } else {
            total += sz;
        }
    }
    return format_bytes(total);
}

PackageUpdateInfo compute_package_update_info(
    const DependencyPackage& pkg,
    const InstalledPyPiMap& installed
) {
    PackageUpdateInfo info;
    for (const auto& dep : pkg.dependencies) {
        const auto it = installed.find(dep.pypi_name);
        if (it == installed.end() || it->second.empty()) {
            info.missing.push_back(dep);
        } else if (is_dependency_outdated(dep.version, it->second)) {
            info.outdated.push_back(dep);
        }
    }
    return info;
}

AllPackagesOperation compute_all_packages_operation(
    const std::vector<DependencyPackage>& packages,
    const InstalledPyPiMap& installed
) {
    AllPackagesOperation op;
    for (const auto& pkg : packages) {
        if (pkg.dependencies.empty() || pkg.disabled) {
            continue;
        }
        const PackageUpdateInfo info = compute_package_update_info(pkg, installed);
        if (info.can_update()) {
            ++op.can_update_count;
        }
        if (info.can_install()) {
            ++op.can_install_count;
        }
        if (info.can_install() || info.can_update()) {
            op.packages.push_back(&pkg);
            op.dependencies.insert(op.dependencies.end(), info.missing.begin(), info.missing.end());
            op.dependencies.insert(op.dependencies.end(), info.outdated.begin(), info.outdated.end());
        }
    }
    return op;
}

size_t count_available_updates(
    const std::vector<DependencyPackage>& packages,
    const InstalledPyPiMap* installed
) noexcept {
    if (!installed) {
        return 0;
    }
    size_t count = 0;
    for (const auto& pkg : packages) {
        if (pkg.disabled || pkg.dependencies.empty()) {
            continue;
        }
        bool needs_update = false;
        for (const auto& dep : pkg.dependencies) {
            const auto it = installed->find(dep.pypi_name);
            if (it == installed->end() || it->second.empty()
                || is_dependency_outdated(dep.version, it->second)) {
                needs_update = true;
                break;
            }
        }
        if (needs_update) {
            ++count;
        }
    }
    return count;
}

std::string join_english(const std::vector<std::string>& list, std::string_view conj) {
    if (list.empty()) {
        return {};
    }
    if (list.size() == 1u) {
        return list[0];
    }
    if (list.size() == 2u) {
        return list[0] + " " + std::string(conj) + " " + list[1];
    }
    std::string out;
    for (size_t i = 0; i + 1u < list.size(); ++i) {
        if (i > 0u) {
            out += ", ";
        }
        out += list[i];
    }
    out += ", ";
    out.append(conj);
    out += " ";
    out += list.back();
    return out;
}

std::string build_pip_install_command(
    const std::vector<const DependencyPackage*>& packages,
    std::string_view python_exe
) {
    std::vector<std::string> args;
    args.push_back(format_python_exe_arg(python_exe));
    args.emplace_back("-m");
    args.emplace_back("pip");
    args.emplace_back("install");
    args.emplace_back("--upgrade");

    for (const DependencyPackage* pkg : packages) {
        if (!pkg) continue;
        for (const auto& d : pkg->dependencies) {
            if (!d.url.empty()) {
                args.push_back(d.url);
            } else {
                args.push_back(d.pypi_name + "==" + d.version);
            }
        }
    }
    std::unordered_set<std::string> seen_links;
    for (const DependencyPackage* pkg : packages) {
        if (!pkg) continue;
        for (const auto& d : pkg->dependencies) {
            if (!d.find_link.empty() && seen_links.insert(d.find_link).second) {
                args.emplace_back("--extra-index-url");
                args.push_back(d.find_link);
            }
        }
    }

    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0u) cmd.push_back(' ');
        cmd += args[i];
    }
    return cmd;
}

std::string build_pip_uninstall_command(
    const std::vector<const DependencyPackage*>& packages,
    std::string_view python_exe
) {
    std::vector<std::string> args;
    args.push_back(format_python_exe_arg(python_exe));
    args.emplace_back("-m");
    args.emplace_back("pip");
    args.emplace_back("uninstall");

    std::unordered_set<std::string> seen_dists;
    for (const DependencyPackage* pkg : packages) {
        if (!pkg) continue;
        for (const auto& d : pkg->dependencies) {
            const std::string dist = distribution_name(d.pypi_name);
            if (!dist.empty() && seen_dists.insert(dist).second) {
                args.push_back(dist);
            }
        }
    }

    std::string cmd;
    for (size_t i = 0; i < args.size(); ++i) {
        if (i > 0u) cmd.push_back(' ');
        cmd += args[i];
    }
    return cmd;
}

std::vector<DependencyPackage> parse_dependency_packages_response(const JsonValue& json) {
    std::vector<DependencyPackage> out;
    if (!json.is_array()) {
        return out;
    }

    for (const JsonValue& pkg_v : json.as_array()) {
        if (!pkg_v.is_object()) continue;
        const JsonValue* id_v = pkg_v.find("id");
        if (!id_v || !id_v->is_string() || id_v->as_string().empty()) continue;

        DependencyPackage pkg;
        pkg.id = id_v->as_string();
        if (const JsonValue* nv = pkg_v.find("name"); nv && nv->is_string() && !nv->as_string().empty()) {
            pkg.name = nv->as_string();
        } else {
            pkg.name = pkg.id;
        }
        if (const JsonValue* iv = pkg_v.find("icon"); iv && iv->is_string()) {
            pkg.icon = iv->as_string();
        }
        if (const JsonValue* cv = pkg_v.find("color"); cv && cv->is_string()) {
            pkg.color = cv->as_string();
        }
        if (const JsonValue* dv = pkg_v.find("description"); dv && dv->is_string()) {
            pkg.description = dv->as_string();
        }
        if (const JsonValue* dis = pkg_v.find("disabled"); dis && dis->is_bool()) {
            pkg.disabled = dis->as_bool();
        }
        if (const JsonValue* dr = pkg_v.find("disabledReason"); dr && dr->is_string()) {
            pkg.disabled_reason = dr->as_string();
        }

        if (const JsonValue* deps_v = pkg_v.find("dependencies"); deps_v && deps_v->is_array()) {
            for (const JsonValue& d : deps_v->as_array()) {
                if (!d.is_object()) continue;
                const JsonValue* pn = d.find("pypiName");
                const JsonValue* ver = d.find("version");
                if (!pn || !pn->is_string() || pn->as_string().empty()) continue;

                PyPiPackage dep;
                dep.pypi_name = pn->as_string();
                if (const JsonValue* dn = d.find("displayName"); dn && dn->is_string() && !dn->as_string().empty()) {
                    dep.display_name = dn->as_string();
                } else {
                    dep.display_name = dep.pypi_name;
                }
                if (ver && ver->is_string()) {
                    dep.version = ver->as_string();
                }
                if (const JsonValue* fl = d.find("findLink"); fl && fl->is_string()) {
                    dep.find_link = fl->as_string();
                }
                if (const JsonValue* u = d.find("url"); u && u->is_string()) {
                    dep.url = u->as_string();
                }
                if (const JsonValue* sz = d.find("sizeEstimate"); sz && sz->is_number()) {
                    const double val = sz->as_number();
                    if (std::isfinite(val) && val > 0.0) {
                        dep.size_estimate = static_cast<uint64_t>(std::llround(val));
                    }
                }
                if (const JsonValue* au = d.find("autoUpdate"); au && au->is_bool()) {
                    dep.auto_update = au->as_bool();
                }
                pkg.dependencies.push_back(std::move(dep));
            }
        }

        if (const JsonValue* feats_v = pkg_v.find("features"); feats_v && feats_v->is_array()) {
            for (const JsonValue& f : feats_v->as_array()) {
                if (!f.is_object()) continue;
                const JsonValue* fid = f.find("id");
                if (!fid || !fid->is_string() || fid->as_string().empty()) continue;

                PackageFeature feat;
                feat.id = fid->as_string();
                if (const JsonValue* fn = f.find("name"); fn && fn->is_string() && !fn->as_string().empty()) {
                    feat.name = fn->as_string();
                } else {
                    feat.name = feat.id;
                }
                if (const JsonValue* fd = f.find("description"); fd && fd->is_string()) {
                    feat.description = fd->as_string();
                }
                pkg.features.push_back(std::move(feat));
            }
        }

        out.push_back(std::move(pkg));
    }

    return out;
}

bool parse_installed_dependencies_response(const JsonValue& json, InstalledPyPiMap& out_map) {
    if (!json.is_object()) {
        return false;
    }
    InstalledPyPiMap parsed;
    for (const auto& [k, v] : json.as_object()) {
        if (!k.empty() && v.is_string() && !v.as_string().empty()) {
            parsed.emplace(k, v.as_string());
        }
    }
    out_map = std::move(parsed);
    return true;
}

bool parse_features_response(const JsonValue& json, FeatureStateMap& out_map) {
    if (!json.is_array()) {
        return false;
    }
    FeatureStateMap parsed;
    for (const JsonValue& item : json.as_array()) {
        if (!item.is_object()) continue;
        const JsonValue* fid = item.find("featureId");
        const JsonValue* en = item.find("enabled");
        if (!fid || !fid->is_string() || fid->as_string().empty() || !en || !en->is_bool()) {
            continue;
        }
        FeatureState st;
        st.feature_id = fid->as_string();
        if (const JsonValue* pid = item.find("packageId"); pid && pid->is_string()) {
            st.package_id = pid->as_string();
        }
        st.enabled = en->as_bool();
        if (const JsonValue* det = item.find("details"); det && det->is_string()) {
            st.details = det->as_string();
        }
        parsed[st.feature_id] = std::move(st);
    }
    out_map = std::move(parsed);
    return true;
}

bool parse_python_info_response(const JsonValue& json, PythonRuntimeInfo& out_info) {
    if (!json.is_object()) {
        return false;
    }
    const JsonValue* py = json.find("python");
    const JsonValue* ver = json.find("version");
    if (!py || !py->is_string() || py->as_string().empty()
        || !ver || !ver->is_string() || ver->as_string().empty()) {
        return false;
    }
    out_info.loaded = true;
    out_info.python = py->as_string();
    out_info.version = ver->as_string();
    return true;
}

PackagesChangeReply parse_packages_change_reply(
    bool transport_ok,
    int status_code,
    std::string_view body,
    std::string_view transport_error
) {
    PackagesChangeReply reply;
    if (!transport_ok) {
        reply.ok = false;
        reply.message = transport_error.empty()
            ? std::string("Unable to reach the backend.")
            : std::string(transport_error);
        return reply;
    }

    const JsonParseResult parsed = parse_json(body);
    if (parsed.ok && parsed.value.is_object()) {
        const JsonValue* status_v = parsed.value.find("status");
        const JsonValue* msg_v = parsed.value.find("message");
        const JsonValue* desc_v = parsed.value.find("description");
        if (status_v && status_v->is_string()) {
            if (status_v->as_string() == "ok" && status_code >= 200 && status_code < 300) {
                reply.ok = true;
                return reply;
            }
            if (status_v->as_string() == "error") {
                reply.ok = false;
                if (msg_v && msg_v->is_string() && !msg_v->as_string().empty()) {
                    reply.message = msg_v->as_string();
                } else {
                    reply.message = "Backend reported an error (HTTP " + std::to_string(status_code) + ").";
                }
                return reply;
            }
        }
        // Sanic ServerErrorJson fallback ({ message, description, status })
        if (msg_v && msg_v->is_string() && !msg_v->as_string().empty()) {
            reply.ok = false;
            reply.message = msg_v->as_string();
            if (desc_v && desc_v->is_string() && !desc_v->as_string().empty()) {
                reply.message += ": " + desc_v->as_string();
            }
            return reply;
        }
    }

    if (status_code >= 200 && status_code < 300) {
        reply.ok = false;
        reply.message = "Backend returned an unexpected reply.";
    } else {
        reply.ok = false;
        reply.message = "Backend returned HTTP " + std::to_string(status_code) + ".";
    }
    return reply;
}

std::string strip_simple_markdown(std::string_view md) {
    std::string out;
    out.reserve(md.size());

    size_t i = 0;
    bool at_line_start = true;
    while (i < md.size()) {
        if (md[i] == '\r') {
            ++i;
            continue;
        }
        if (md[i] == '\n') {
            out.push_back('\n');
            at_line_start = true;
            ++i;
            continue;
        }
        if (at_line_start && md[i] == '#') {
            size_t j = i;
            while (j < md.size() && md[j] == '#') ++j;
            if (j < md.size() && md[j] == ' ') {
                i = j + 1u;
                at_line_start = false;
                continue;
            }
        }
        at_line_start = false;

        // Markdown link [label](url) -> label
        if (md[i] == '[') {
            const size_t close_br = md.find(']', i + 1u);
            if (close_br != std::string_view::npos
                && close_br + 1u < md.size()
                && md[close_br + 1u] == '(') {
                const size_t close_par = md.find(')', close_br + 2u);
                if (close_par != std::string_view::npos) {
                    out.append(md.substr(i + 1u, close_br - (i + 1u)));
                    i = close_par + 1u;
                    continue;
                }
            }
        }
        // Inline code `text` -> text
        if (md[i] == '`') {
            ++i;
            continue;
        }
        // Bold **text** or __text__
        if (i + 1u < md.size()
            && ((md[i] == '*' && md[i + 1u] == '*') || (md[i] == '_' && md[i + 1u] == '_'))) {
            i += 2u;
            continue;
        }
        out.push_back(md[i]);
        ++i;
    }

    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) {
        out.pop_back();
    }
    return out;
}

void append_dependency_console_line(std::string& console_output, std::string_view message) {
    std::string cleaned;
    cleaned.reserve(message.size());
    for (size_t i = 0; i < message.size(); ++i) {
        if (message[i] == '\r') {
            if (i + 1u < message.size() && message[i + 1u] == '\n') {
                continue;
            }
            cleaned.push_back('\n');
        } else {
            cleaned.push_back(message[i]);
        }
    }
    while (!cleaned.empty() && (cleaned.back() == ' ' || cleaned.back() == '\t' || cleaned.back() == '\n')) {
        cleaned.pop_back();
    }
    console_output.append(cleaned);
    console_output.push_back('\n');
    if (console_output.size() > kMaxConsoleChars) {
        size_t cut = console_output.size() - kMaxConsoleChars;
        // Avoid splitting a multi-byte UTF-8 sequence when slicing the tail.
        while (cut < console_output.size()
               && (static_cast<unsigned char>(console_output[cut]) & 0xC0u) == 0x80u) {
            ++cut;
        }
        console_output.erase(0, cut);
    }
}

} // namespace cn::app
