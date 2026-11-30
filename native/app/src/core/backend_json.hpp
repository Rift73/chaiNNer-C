#pragma once

#include "core/dependencies.hpp"
#include "core/graph_store.hpp"
#include "core/json.hpp"
#include "core/schema_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {

// The single-catalog form of the bypass mapping used for execution.
std::vector<std::pair<int, int>> resolve_passthrough_mapping(const NodeSchema& schema, const SchemaCatalog& catalog);

// Default release path for a standalone build-time stock-Navi run-semantics manifest
// beside the executable: <exe_dir>/resources/editor/run-semantics.json
// (Packaging may alternatively embed the same object under "runSemantics" inside node-catalog.json.)
std::filesystem::path default_run_semantics_path(const std::filesystem::path& exe_dir);

struct RunSemanticsLoadResult {
    bool ok = false;
    bool missing = false; // true when the manifest file is absent (non-fatal)
    std::filesystem::path path;
    RunSemanticsManifest manifest;
    std::string error;
};

// Reads and validates a run-semantics manifest JSON file (or a /nodes catalog JSON
// with an embedded "runSemantics" object).
RunSemanticsLoadResult load_run_semantics_manifest_file(const std::filesystem::path& path);

enum class BackendRunPartKind : uint8_t { UpTo, Downstream };
inline constexpr std::string_view kClipPreviewSchemaId = "chainner:vapoursynth:preview_clips";

enum class BackendPreviewMode : uint8_t {
    // Normal run or non-gesture preview.
    Ordinary = 0,
    // Transient seek render. May request specific widths and does not publish runtime output types.
    InterimSeek = 1,
    // Complete seek render with every preview tier.
    TerminalSeek = 2,
};

struct BackendRunPart {
    BackendRunPartKind kind = BackendRunPartKind::UpTo;
    std::string node_id;
};

struct BackendInputOverride {
    std::string node_id;
    int input_id = 0;
    std::optional<JsonValue> value; // absent value suppresses this input's default for this run
};

class I18nTranslator;

struct BackendRunOptions {
    // Optional editor schema catalog (e.g., offline catalog containing optional schema-only
    // nodes absent from the live CPU backend). Used during projection/optimization to know
    // schema roles (side effects, required inputs, passthrough shape) so disabled, dead, and
    // safely bypassable optional nodes do not block independent live branches. Unknown arbitrary
    // nodes absent from both catalogs are never assumed side-effect-free or bypassable.
    // All surviving executable nodes are strictly validated and remapped against live_catalog.
    const SchemaCatalog* editor_catalog = nullptr;

    // Optional build-time stock-Navi passthrough semantics manifest (from
    // native/app/tools/extract_run_semantics.cjs). Entries are only trusted when their
    // canonical ordered shape hash matches the node's schema. Falls back to any manifest
    // attached to live_catalog / editor_catalog when null.
    const RunSemanticsManifest* semantics_manifest = nullptr;

    // Optional package settings object sent as POST /run "options":
    // { "<packageId>": { "<settingKey>": bool | number | string } }.
    // Never reads user settings from disk; defaults to "{}" when unset.
    std::optional<JsonValue> package_settings = std::nullopt;

    // Session execution counter supplied to StaticValueInput("execution_number") inputs (>= 1).
    int execution_number = 1;
    std::optional<BackendRunPart> run_part = std::nullopt;
    std::vector<BackendInputOverride> input_overrides = {};
    // Preview Clips is an execution-only sink connected to this UpTo root output.
    std::optional<int> preview_clip_output = std::nullopt;
    // Explicit interim or terminal behavior independent of preview_sizes.
    BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
    // Optional view widths (px) for InterimSeek renders (ignored for TerminalSeek).
    // Absent or empty omits "previewSizes" from the request without fabricating widths.
    std::optional<std::vector<uint32_t>> preview_sizes = std::nullopt;

    // Optional translator for the messages that refuse a run; English when null.
    const I18nTranslator* translator = nullptr;

    // The backend's /features states and the /packages that name the features: a node with a feature that is
    // not enabled refuses the run, as stock checkFeatures (ExecutionContext.tsx). Null states check nothing,
    // as the stock command line (src/main/cli/run.ts) does.
    const FeatureStateMap* feature_states = nullptr;
    const std::vector<DependencyPackage>* packages = nullptr;
};

// Diagnostic for an active saved input repaired during execution projection
// (mirroring stock editorChain.ts replacedInputs and Dropdown.tsx unavailable-option repair).
struct RepairedInputDiagnostic {
    std::string node_id;
    std::string node_name;
    int input_id = 0;
    std::string input_label;
    std::string reason;
};

struct BackendRunDiagnostics {
    // Edges dropped during pre-pruning editorChain projection (non-fitting handles,
    // duplicate edges into one target input, or cycle-closing edges).
    size_t dropped_edges = 0;
    // Active unconnected inputs repaired to schema default or first available dropdown option.
    std::vector<RepairedInputDiagnostic> repaired_inputs;
    // Non-blocking human-readable projection warnings (dropped edges, restored scalar defaults,
    // normalized dependent dropdowns) for host display/logging.
    std::vector<std::string> warnings;
};

struct BackendRunPayloadResult {
    struct SeekOutputs {
        int count = 0;
        int fps = 0;
        std::optional<std::string> source_file = std::nullopt;
    };

    bool ok = false;
    JsonValue request_json; // Full POST /run body: { data, options, sendBroadcastData }
    std::vector<std::string> runnable_node_ids;
    std::unordered_set<std::string> generator_node_ids;
    std::string error;
    BackendRunDiagnostics diagnostics;
    std::unordered_map<std::string, SeekOutputs> seek_outputs = {};
    std::string individual_preview_node = {};
    bool frame_preview = false;
    BackendPreviewMode preview_mode = BackendPreviewMode::Ordinary;
    // Projection can repair inputs or substitute a frame range. These results do not
    // describe the editable node's current inputs.
    std::unordered_set<std::string> runtime_type_exclusions = {};
    std::unordered_map<std::string, uint64_t> runtime_type_generations = {};
    std::unordered_map<std::string, uint64_t> preview_input_signatures = {};
};

// Builds a working execution projection without mutating GraphStore:
// mirrors stock editorChain.ts edge/input projection + Dropdown.tsx dependent-option repair,
// optimizes with known schema roles + shape-verified stock Navi passthrough semantics,
// validates surviving executable nodes against live_catalog (handles, lineage, required/active
// inputs, types, null_unless) before POST, and emits inputs in exact live schema.inputs order.
BackendRunPayloadResult build_backend_run_payload(
    const GraphStore& store,
    const SchemaCatalog& live_catalog,
    const BackendRunOptions& options
);

// Single-catalog convenience overload for existing two-argument callers.
BackendRunPayloadResult build_backend_run_payload(
    const GraphStore& store,
    const SchemaCatalog& catalog
);

struct ExecutionFailure;

// The critical alert of a node list that could not be read, as src/renderer/contexts/BackendContext.tsx:
// a reply that could not be processed has its own title and the error after a blank line; a node list that
// could not be fetched has the alert type's title ("Critical Error") and the error after "Error: ".
struct NodeListFailureText {
    std::string title;
    std::string message;
};
NodeListFailureText node_list_failure_text(const I18nTranslator& translator, std::string_view error, bool fetch_failed);

// Where a failed run's message is shown: the command line lists inputs with "- " (stock
// formatExecutionErrorMessage's default), the window with "• " (ExecutionContext.tsx).
enum class ExecutionFailureForm { CommandLine, Window };

// The message of a failed run as stock formatExecutionErrorMessage: the failing node, the backend's
// message and the node's input values (the backend's message alone when the node is unknown).
std::string format_execution_failure(
    const ExecutionFailure& failure, const SchemaCatalog& catalog, const GraphStore& store, ExecutionFailureForm form
);

// Preview one unwired video source via the stock /run/individual route.
BackendRunPayloadResult build_video_source_preview_payload(
    const GraphStore& store,
    const SchemaCatalog& live_catalog,
    std::string_view node_id,
    const BackendRunOptions& options
);

BackendRunPayloadResult build_automatic_source_preview_payload(
    const GraphStore& store, const SchemaCatalog& live_catalog, std::string_view node_id,
    const BackendRunOptions& options
);

} // namespace cn::app
