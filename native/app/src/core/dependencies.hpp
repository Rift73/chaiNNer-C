#pragma once

#include "backend/execution_state.hpp"
#include "core/json.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cn::app {

// Exact stock PyPiPackage schema from backend GET /packages (src/common/common-types.ts).
struct PyPiPackage {
    std::string display_name;
    std::string pypi_name;
    std::string version;
    std::string find_link;
    std::string url;
    uint64_t size_estimate = 0;
    bool auto_update = false;

    bool operator==(const PyPiPackage&) const noexcept = default;
};

// Exact stock Feature schema from backend GET /packages (src/common/common-types.ts).
struct PackageFeature {
    std::string id;
    std::string name;
    std::string description;

    bool operator==(const PackageFeature&) const noexcept = default;
};

// Exact stock Package schema from backend GET /packages for Dependency Manager.
struct DependencyPackage {
    std::string id;
    std::string name;
    std::string icon;
    std::string color;
    std::string description;
    bool disabled = false;
    std::string disabled_reason;
    std::vector<PyPiPackage> dependencies;
    std::vector<PackageFeature> features;

    bool operator==(const DependencyPackage&) const noexcept = default;
};

// Exact stock FeatureState schema from backend GET /features.
struct FeatureState {
    std::string package_id;
    std::string feature_id;
    bool enabled = false;
    std::string details;

    bool operator==(const FeatureState&) const noexcept = default;
};

// Exact stock PythonInfo schema from backend GET /python-info.
struct PythonRuntimeInfo {
    bool loaded = false;
    std::string python;
    std::string version;

    bool operator==(const PythonRuntimeInfo&) const noexcept = default;
};

using InstalledPyPiMap = std::unordered_map<std::string, std::string>;
using FeatureStateMap = std::unordered_map<std::string, FeatureState>;

enum class DependencyInstallMode : uint8_t {
    Normal = 0,
    Copy = 1,
};

enum class DependencyMutationKind : uint8_t {
    None = 0,
    Install = 1,
    Uninstall = 2,
};

// Exact stock PackageUpdateInfo (src/renderer/helpers/dependencyManager.ts).
struct PackageUpdateInfo {
    std::vector<PyPiPackage> missing;
    std::vector<PyPiPackage> outdated;

    bool can_install() const noexcept { return !missing.empty(); }
    bool can_update() const noexcept { return !outdated.empty(); }
};

// Exact stock getAllOperation result (src/renderer/helpers/dependencyManager.ts).
struct AllPackagesOperation {
    std::vector<const DependencyPackage*> packages;
    std::vector<PyPiPackage> dependencies;
    size_t can_update_count = 0;
    size_t can_install_count = 0;

    bool show_all() const noexcept { return (can_update_count + can_install_count) > 1u; }
};

// Immutable-friendly snapshot of BackendManager's dependency state for UI rendering.
struct DependencyBackendSnapshot {
    uint64_t revision = 0;
    uint64_t session_id = 0;
    BackendLifecycle lifecycle = BackendLifecycle::Offline;
    bool owned_backend = false;
    uint16_t port = 0;
    std::string backend_status_text;
    std::string backend_last_error;

    PythonRuntimeInfo python_info;
    std::string python_error;

    bool packages_loaded = false;
    std::string packages_error;
    std::shared_ptr<const std::vector<DependencyPackage>> packages;

    bool installed_loaded = false;
    bool installed_loading = false;
    std::string installed_error;
    std::shared_ptr<const InstalledPyPiMap> installed_pypi;

    bool features_loaded = false;
    bool features_refreshing = false;
    std::string features_error;
    std::shared_ptr<const FeatureStateMap> feature_states;

    bool mutation_in_progress = false;
    DependencyMutationKind mutation_kind = DependencyMutationKind::None;
    std::vector<std::string> modifying_packages;
    double overall_progress = 0.0;    // 0..1 from /setup-sse package-install-status
    double individual_progress = 0.0; // 0..1 from /setup-sse statusProgress
    std::string last_status_message;

    uint64_t console_revision = 0;
    std::string console_output; // bounded trailing 10,000 chars matching stock DependencyContext.tsx

    uint64_t mutation_seq = 0;
    bool last_mutation_succeeded = false;
    std::string last_mutation_error_title;
    std::string last_mutation_error;

    // Exact stock progress percentage formula (DependencyContext.tsx:988-994).
    double computed_progress_percent() const noexcept;
};

struct SemVerTriple {
    uint64_t major = 0;
    uint64_t minor = 0;
    uint64_t patch = 0;
    bool valid = false;
};

// Exact stock distributionName (src/renderer/helpers/dependencyManager.ts & backend dependencies/store.py).
std::string distribution_name(std::string_view pypi_name);

// Exact stock semver coercion & version comparisons (src/common/version.ts).
SemVerTriple coerce_semver(std::string_view v) noexcept;
bool version_gt(std::string_view lhs, std::string_view rhs) noexcept;
bool is_platform_build_label(std::string_view label) noexcept;
bool is_dependency_outdated(std::string_view pinned, std::string_view installed) noexcept;

// Exact stock byte & deduplicated download size formatting (src/renderer/helpers/dependencyManager.ts).
std::string format_bytes(uint64_t bytes);
std::string format_size_estimate(const std::vector<PyPiPackage>& dependencies);

// Stock package update / all-packages / header badge calculations.
PackageUpdateInfo compute_package_update_info(
    const DependencyPackage& pkg,
    const InstalledPyPiMap& installed
);
AllPackagesOperation compute_all_packages_operation(
    const std::vector<DependencyPackage>& packages,
    const InstalledPyPiMap& installed
);
size_t count_available_updates(
    const std::vector<DependencyPackage>& packages,
    const InstalledPyPiMap* installed
) noexcept;

// Exact stock joinEnglish (src/common/util.ts).
std::string join_english(const std::vector<std::string>& list, std::string_view conj = "and");

// Exact stock Manual/Copy pip command builders (src/renderer/contexts/DependencyContext.tsx:84-101).
std::string build_pip_install_command(
    const std::vector<const DependencyPackage*>& packages,
    std::string_view python_exe
);
std::string build_pip_uninstall_command(
    const std::vector<const DependencyPackage*>& packages,
    std::string_view python_exe
);

// Backend HTTP JSON contract parsers (/packages, /installed-dependencies, /features, /python-info).
std::vector<DependencyPackage> parse_dependency_packages_response(const JsonValue& json);
bool parse_installed_dependencies_response(const JsonValue& json, InstalledPyPiMap& out_map);
bool parse_features_response(const JsonValue& json, FeatureStateMap& out_map);
bool parse_python_info_response(const JsonValue& json, PythonRuntimeInfo& out_info);

struct PackagesChangeReply {
    bool ok = false;
    std::string message;
};

// Exact stock Backend.ts:124, 321-328 contract for POST /packages/install & /packages/uninstall.
PackagesChangeReply parse_packages_change_reply(
    bool transport_ok,
    int status_code,
    std::string_view body,
    std::string_view transport_error
);

// Cleans simple stock Markdown (links, bold/italic, inline code, headings) for native Win32 display.
std::string strip_simple_markdown(std::string_view md);

// Appends a cleaned line to console_output and bounds it to the trailing 10,000 bytes (stock cap).
void append_dependency_console_line(std::string& console_output, std::string_view message);

} // namespace cn::app
