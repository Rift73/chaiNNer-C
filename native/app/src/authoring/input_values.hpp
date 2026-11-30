#pragma once

#include "core/graph_store.hpp"
#include "core/json.hpp"
#include "core/schema_catalog.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace cn::app {

class ConnectionTypes;

enum class ColorKind : uint8_t {
    Grayscale,
    Rgb,
    Rgba,
};

// Matches chaiNNer ColorJson ({ "kind": "grayscale"|"rgb"|"rgba", "values": [...] })
// stored as a JSON-encoded string in NodeRecord::input_data for kind=="color" inputs.
struct ColorValue {
    ColorKind kind = ColorKind::Rgb;
    double values[4] = {0.5, 0.5, 0.5, 1.0}; // normalized [0, 1]: [luma] | [r,g,b] | [r,g,b,a]

    int channel_count() const noexcept;
    std::string to_color_json_string() const;
    std::string to_hex_string() const;
    ColorValue converted_to(ColorKind target_kind) const noexcept;

    static std::optional<ColorValue> from_color_json_string(std::string_view json_str);
    static std::optional<ColorValue> from_hex_string(
        std::string_view hex,
        ColorKind target_kind = ColorKind::Rgb
    );

    bool operator==(const ColorValue& rhs) const noexcept;
    bool operator!=(const ColorValue& rhs) const noexcept { return !(*this == rhs); }
};

enum class InputEditorKind : uint8_t {
    Number,
    Slider,
    VideoSeek,
    Text,
    Dropdown,
    File,
    Directory,
    Color,
    Generic,
    StaticValue,
};

InputEditorKind classify_input_kind(std::string_view schema_kind) noexcept;
bool is_value_editable_kind(InputEditorKind kind) noexcept;

// UTF-8 validation & codepoint counting for text and Unicode file/directory paths.
bool is_valid_utf8(std::string_view text) noexcept;
size_t utf8_codepoint_count(std::string_view text) noexcept;

// Number / Slider / VideoSeek helpers matching backend clamp_number + AdvanceNumberInput.
double round_half_up_to_precision(double value, int precision) noexcept;
double clamp_number_for_input(const InputSchema& input, double value) noexcept;
std::optional<double> parse_number_input_text(
    const InputSchema& input,
    std::string_view text,
    bool clamp_to_range = false
);
std::string format_number_for_input(const InputSchema& input, double value);
std::optional<double> slider_fraction_for_value(const InputSchema& input, double value) noexcept;
std::optional<double> slider_value_for_fraction(const InputSchema& input, double fraction) noexcept;
std::optional<double> slider_step_value(const InputSchema& input, double value, int steps) noexcept;

// Dropdown helpers preserving exact JSON string-vs-number value types.
bool inline_dropdown_searchable(const InputSchema& input) noexcept;
bool inline_dropdown_use_list(const InputSchema& input) noexcept;
const DropdownOption* find_dropdown_option(
    const InputSchema& input,
    const JsonValue& value
) noexcept;
const DropdownOption* inline_dropdown_display_option(const InputSchema& input, const JsonValue* effective) noexcept;
std::string_view inline_dropdown_display_label(const InputSchema& input, const JsonValue* effective) noexcept;
std::optional<JsonValue> dropdown_option_value_at(
    const InputSchema& input,
    size_t option_index
);
bool is_unavailable_registry_method(const InputSchema& input, const JsonValue* value) noexcept;

// File & Color helpers.
bool file_matches_input_extensions(
    const InputSchema& input,
    std::string_view utf8_path
);
bool is_color_channel_count_allowed(const InputSchema& input, int channels) noexcept;

// Builds initial inputData object from a schema's non-null defaults (matching SchemaMap.getDefaultInput).
JsonValue build_default_input_data(const NodeSchema& schema);

// Validates and canonicalizes a proposed value for a schema input.
// Pass std::nullopt (or JsonValue(nullptr)) to clear an optional / clearable input.
struct InputValueValidation {
    bool ok = false;
    bool clear_value = false;
    JsonValue canonical_value;
    std::string error;
};

InputValueValidation validate_and_canonicalize_input_value(
    const InputSchema& input,
    const std::optional<JsonValue>& value
);

// Human-readable display formatting for any ordinary input value.
std::string format_input_value_display(const InputSchema& input, const JsonValue& value);

// Zero-copy lookup of a node input's effective JSON value (explicit input_data entry or schema default).
// Returns nullptr when neither is present (or explicit value is null and no default exists).
const JsonValue* resolve_effective_input_value(
    const NodeSchema& schema,
    const JsonValue& input_data,
    int input_id
) noexcept;

// Three-valued local condition evaluation result:
//   Active         - proven satisfied from local input data / schema defaults
//   Inactive       - proven unsatisfied locally (safe to collapse in compact inspector view)
//   RuntimeUnknown - depends on runtime/graph facts (e.g., connected `type` or `iterated` lineage);
//                    kept visible conservatively until proven inactive by a graph-aware resolver.
enum class InputConditionState : uint8_t {
    Active,
    Inactive,
    RuntimeUnknown,
};

// Single source-of-truth three-valued condition evaluator (allocation-free on precomputed schemas).
InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const int* connected_input_ids,
    size_t connected_input_count
);

InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const std::unordered_set<int>& connected_inputs
);

InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    ConnectionTypes& types,
    size_t node_index
);

// Evaluates a schema groupLayout / dropdown option condition against current node inputData and connections.
// Returns true for Active or RuntimeUnknown (visible unless proven Inactive).
bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const std::unordered_set<int>& connected_inputs
);

// Allocation-free overload for flat precomputed schema & CSR hot paths.
bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const int* connected_input_ids,
    size_t connected_input_count
);

bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    ConnectionTypes& types,
    size_t node_index
);

// Complete typed editor descriptor for one input of a node (never capped at 8 inputs).
struct NodeInputSlotInfo {
    int input_id = 0;
    size_t schema_index = 0;
    size_t layout_order = 0;
    std::string label;
    std::string description;
    InputEditorKind kind = InputEditorKind::Generic;
    std::string raw_kind;
    std::string label_style = "default";

    bool optional = false;
    bool has_handle = true;
    bool value_editable_kind = false;
    bool is_connected = false;
    bool is_locked = false;
    bool editable = false; // value_editable_kind && !is_locked && !is_connected
    bool conditionally_active = true;
    bool is_in_optional_list = false;
    std::optional<int> fused_output_id;

    bool has_explicit_value = false;
    JsonValue explicit_value;
    bool has_default = false;
    JsonValue default_value;
    bool has_effective_value = false;
    JsonValue effective_value;
    std::string display_value;

    std::string connected_edge_id;
    std::string connected_source_node_id;
    int connected_source_output_id = -1;

    // Number / Slider / VideoSeek constraints
    std::optional<double> min_value;
    std::optional<double> max_value;
    int precision = 0; // >= 100 means unlimited
    double controls_step = 1.0;
    double slider_step = 1.0;
    std::string unit;
    bool hide_trailing_zeros = true;
    std::string slider_scale = "linear";
    std::string end_min_label;
    std::string end_max_label;

    // Text constraints
    bool multiline = false;
    std::optional<size_t> min_length;
    std::optional<size_t> max_length;
    std::string placeholder;
    bool allow_empty_string = false;
    std::string invalid_pattern;

    // Dropdown metadata (retains exact string vs number option values)
    std::string preferred_style = "dropdown";
    std::vector<DropdownOption> options;
    std::vector<bool> option_active;
    std::vector<DropdownGroup> dropdown_groups;

    // File metadata
    std::string file_kind;
    std::vector<std::string> filetypes;
    bool primary_input = false;

    // Color metadata (empty means all {1, 3, 4} channels allowed)
    std::vector<int> allowed_color_channels;
};

struct NodeOutputSlotInfo {
    int output_id = 0;
    size_t schema_index = 0;
    std::string label;
    std::string description;
    std::string kind = "generic";
    bool has_handle = true;
    std::optional<int> passthrough_of;
    std::vector<std::string> connected_edge_ids;
};

// Compact row descriptor for visible inspector rows: omits schema option/group/description/filetype
// arrays and raw JsonValues so hidden or unselected slots allocate nothing.
struct NodeInputRowSummary {
    int input_id = 0;
    size_t schema_index = 0;
    size_t layout_order = 0;
    std::string label;
    InputEditorKind kind = InputEditorKind::Generic;
    bool optional = false;
    bool has_handle = true;
    bool is_connected = false;
    bool is_locked = false;
    bool editable = false;
    bool conditionally_active = true;
    InputConditionState condition_state = InputConditionState::Active;
    bool has_effective_value = false;
    std::string display_value;
};

// Runtime state for the single selected input in the inspector; static constraints, options,
// dropdown groups, and descriptions are read directly from the immutable SchemaCatalog.
struct NodeSelectedInputState {
    int input_id = -1;
    size_t schema_index = 0;
    std::string label;
    std::string raw_kind;
    InputEditorKind kind = InputEditorKind::Generic;
    bool has_schema = false;
    bool optional = false;
    bool has_handle = true;
    bool value_editable_kind = false;
    bool is_connected = false;
    bool is_locked = false;
    bool editable = false;
    bool conditionally_active = true;
    InputConditionState condition_state = InputConditionState::Active;
    bool has_explicit_value = false;
    bool has_default = false;
    bool has_effective_value = false;
    JsonValue effective_value;
    std::string display_value;
    std::string connected_edge_id;
    std::string connected_source_node_id;
    int connected_source_output_id = -1;
    // Populated ONLY when kind == InputEditorKind::Dropdown (parallel to InputSchema::options).
    std::vector<bool> option_active;
};

struct NodeInspectorProjectionOptions {
    bool include_inactive = false;
    int preferred_selected_input_id = -1;
};

// Compact native inspector projection: shows active/runtime-unknown inputs and any connected
// inactive inputs by default, skipping metadata/display construction for hidden inactive slots.
struct NodeInspectorProjection {
    std::vector<NodeInputRowSummary> rows;
    size_t total_input_count = 0;
    size_t active_input_count = 0;         // Active + RuntimeUnknown rows
    size_t connected_inactive_count = 0;   // Proven-inactive rows kept visible due to incoming edge
    size_t inactive_unconnected_count = 0; // Collapsible inactive inputs
    size_t hidden_input_count = 0;         // Currently omitted from `rows`
    bool showing_inactive = false;
    int resolved_selected_input_id = -1;
    std::optional<NodeSelectedInputState> selected_input;
};

struct NodeInspectorConditionUpdate {
    bool rows_changed = false;
    std::optional<NodeSelectedInputState> selected_input;
};

// Checks runtime-dependent presentation for the visible inspector's one selected node.
NodeInspectorConditionUpdate inspect_runtime_condition_changes(
    const GraphStore& store, const SchemaCatalog& catalog, std::string_view node_id,
    std::span<const NodeInputRowSummary> current_rows, const NodeSelectedInputState* selected_input);

// Performance entry point for UI inspectors: projects only visible rows and inspects only the
// single resolved selected input without copying unused option/description arrays.
NodeInspectorProjection project_node_inspector(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    const NodeInspectorProjectionOptions& options = {}
);

NodeInspectorProjection project_node_inspector(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    const NodeInspectorProjectionOptions& options = {}
);

// Single-input runtime inspection for switching inspector focus without re-projecting all rows.
std::optional<NodeSelectedInputState> inspect_selected_node_input(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
);

std::optional<NodeSelectedInputState> inspect_selected_node_input(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
);

// Inspects ALL inputs of a node in real schema groupLayout order (including inputs beyond the first 8).
std::vector<NodeInputSlotInfo> inspect_node_inputs(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id
);

std::vector<NodeInputSlotInfo> inspect_node_inputs(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id
);

std::optional<NodeInputSlotInfo> inspect_node_input(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
);

std::optional<NodeInputSlotInfo> inspect_node_input(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
);

// Inspects ALL outputs of a node in real schema order.
std::vector<NodeOutputSlotInfo> inspect_node_outputs(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id
);

std::vector<NodeOutputSlotInfo> inspect_node_outputs(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id
);

} // namespace cn::app
