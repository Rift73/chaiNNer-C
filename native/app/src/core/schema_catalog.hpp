#pragma once

#include "core/json.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {

namespace navi { class CatalogFunctions; }

// High-confidence Navi runtime value domains for pure-C++ port compatibility checks.
// Generic or unknown types carry kTypeAny so they are never falsely rejected.
enum PortTypeMask : uint32_t {
    kTypeUnknown        = 0u,
    kTypeNumber         = 1u << 0,
    kTypeString         = 1u << 1,
    kTypeBool           = 1u << 2,
    kTypeImage          = 1u << 3,
    kTypeColor          = 1u << 4,
    kTypeDirectory      = 1u << 5,
    kTypeFile           = 1u << 6,
    kTypeSeed           = 1u << 7,
    kTypeAudio          = 1u << 8,
    kTypeAudioStream    = 1u << 9,
    kTypeVideo          = 1u << 10,
    kTypeVideoClip      = 1u << 11,
    kTypeVsFilter       = 1u << 12,
    kTypePyTorchModel   = 1u << 13,
    kTypePyTorchScript  = 1u << 14,
    kTypeNcnnNetwork    = 1u << 15,
    kTypeOnnxModel      = 1u << 16,
    kTypeTensorRtEngine = 1u << 17,
    kTypeMiGraphX       = 1u << 18,
    kTypeImageMetadata  = 1u << 19,
    kTypeColourInfo     = 1u << 20,
    kTypeSequence       = 1u << 21,
    kTypeAny            = 1u << 31,
};

// Proven channel-count bitmask for Image and Color types (0xFF means unconstrained / unknown).
enum PortChannelMask : uint8_t {
    kChannelsNone  = 0u,
    kChannel1      = 1u << 0, // 1-channel (Grayscale)
    kChannel2      = 1u << 1, // 2-channel
    kChannel3      = 1u << 2, // 3-channel (RGB)
    kChannel4      = 1u << 3, // 4-channel (RGBA)
    kChannelOther  = 1u << 4, // >= 5 channels
    kChannelsAny   = 0xFFu,   // unconstrained / unknown
};

constexpr uint8_t channel_count_to_mask(int channels) noexcept {
    if (channels == 1) return kChannel1;
    if (channels == 2) return kChannel2;
    if (channels == 3) return kChannel3;
    if (channels == 4) return kChannel4;
    if (channels >= 5) return kChannelOther;
    return kChannelsNone;
}

struct InputConversionRule {
    JsonValue type_expr = {};
    JsonValue convert_expr = {};
    uint32_t source_mask = 0u;
    uint32_t target_mask = 0u;
};

struct CatalogStringHash {
    using is_transparent = void;
    size_t operator()(std::string_view sv) const noexcept { return std::hash<std::string_view>{}(sv); }
    size_t operator()(const std::string& s) const noexcept { return std::hash<std::string_view>{}(s); }
};

struct InputCondition {
    std::string kind; // "and" | "or" | "not" | "enum" | "type" | "iterated"
    std::vector<InputCondition> items; // for "and", "or", "not" (1 item for "not")
    int enum_input_id = -1;            // for "enum"
    std::vector<JsonValue> enum_values; // retains exact JSON string vs number values
    int target_input_id = -1;          // for "type" and "iterated"
    JsonValue type_condition;          // for "type"
    bool if_not_connected = false;     // for "type"
    std::string iterated_source;       // for "iterated"
};

struct DropdownOption {
    std::string label; // JSON "option"
    JsonValue value;   // JSON "value" (retains string vs number)
    std::string icon;
    std::string description;
    std::optional<InputCondition> condition;
    JsonValue type_expr = {}; // optional JSON "type" (e.g. "VideoMode::Rgb")
};

struct DropdownGroup {
    std::string label; // empty for unnamed divider
    JsonValue start_at;
};

struct GroupLayoutItem {
    bool is_group = false;
    int id = 0; // input_id when !is_group, group_id when is_group
    std::string kind; // group kind when is_group
    std::string label; // optional options.label (e.g. icon-set)
    std::optional<InputCondition> condition; // options.condition for conditional/required groups
    JsonValue options = JsonValue::make_object();
    std::vector<GroupLayoutItem> items;
};

struct NodeGroupInfo {
    std::string id;
    std::string category;
    std::string name;
    std::vector<std::string> order;
    bool has_name = true; // A present empty name differs from absent metadata.
};

struct SliderNoteOperand {
    enum class Kind : uint8_t { Literal, Min, Max, Value };
    Kind kind = Kind::Literal;
    double literal = 0.0;
};

struct SliderNotePart {
    std::string text;
    std::optional<SliderNoteOperand> number;
    std::optional<SliderNoteOperand> subtract;
};

struct InputSchema {
    int id = 0;
    std::string label;
    std::string kind = "generic";
    bool optional = false;
    bool has_handle = true;
    bool has_default = false;
    JsonValue default_value;

    // Extended schema metadata from live /nodes (all defaulted to preserve aggregate initialization)
    std::string description = {};
    bool hint = false;
    bool suggest = false;
    std::string label_style = "default";
    std::optional<int> fused_output_id = std::nullopt;
    JsonValue type_expr = {};

    // Number / Slider / VideoSeek metadata
    std::optional<double> min_value = std::nullopt;
    std::optional<double> max_value = std::nullopt;
    int precision = 0;
    double controls_step = 1.0;
    double slider_step = 1.0;
    std::string unit = {};
    bool hide_trailing_zeros = true;
    std::string slider_scale = "linear";
    std::string end_min_label = {};
    std::string end_max_label = {};

    // Text metadata
    bool multiline = false;
    std::optional<size_t> min_length = std::nullopt;
    std::optional<size_t> max_length = std::nullopt;
    std::string placeholder = {};
    bool allow_empty_string = false;
    std::string invalid_pattern = {};

    // Dropdown metadata (retains exact string vs number option values)
    std::vector<DropdownOption> options = {};
    std::string preferred_style = "dropdown";
    std::vector<DropdownGroup> dropdown_groups = {};

    // File metadata
    std::string file_kind = {};
    std::vector<std::string> filetypes = {};
    bool primary_input = false;

    // Color metadata (empty means all standard channel counts {1, 3, 4} are accepted)
    std::vector<int> color_channels = {};

    // Static input metadata
    std::string static_value = {};

    // Navi input conversion source types (e.g. number -> string on TextInput)
    std::vector<JsonValue> conversion_types = {};

    // Precomputed high-confidence PortTypeMask (including conversion_types); populated on catalog load/register.
    uint32_t resolved_type_mask = 0u;

    // Navi type definitions attached to this input (e.g. EnumInput declarations).
    std::string type_definitions = {};
    std::optional<int> seek_frames_input_id = std::nullopt;
    std::optional<int> seek_in_input_id = std::nullopt;
    std::optional<int> seek_out_input_id = std::nullopt;
    std::optional<int> seek_frame_count_output_id = std::nullopt;
    std::optional<int> seek_fps_output_id = std::nullopt;

    // Extended stock input semantics (defaulted at end to preserve aggregate initialization).
    bool follows_inputs = false;
    std::vector<InputConversionRule> conversions = {};
    uint32_t declared_type_mask = 0u; // precomputed PortTypeMask WITHOUT conversions
    uint8_t resolved_image_channels = kChannelsAny;
    uint8_t resolved_color_channels = kChannelsAny;
    bool has_placeholder = false;
    bool has_gradient = false;
    // Nonempty for a supported stock noteExpression that always produces text.
    std::vector<SliderNotePart> slider_note = {};
    std::vector<std::array<float, 3>> slider_gradient = {};
    bool has_option_conditions = false;
    bool has_type_option_conditions = false;
    bool registry_method = false;
    JsonValue adapt_expr = {};
};

std::string format_slider_note(const InputSchema& input, double value);

struct OutputSchema {
    int id = 0;
    std::string label;
    std::string kind = "generic";
    bool has_handle = true;
    std::optional<int> passthrough_of;

    // Extended schema metadata from live /nodes
    std::string description = {};
    bool suggest = false;
    JsonValue type_expr = {};

    // Precomputed high-confidence PortTypeMask; populated on catalog load/register.
    uint32_t resolved_type_mask = 0u;

    // Extended stock output semantics (defaulted at end to preserve aggregate initialization).
    std::string never_reason = {};
    uint8_t resolved_image_channels = kChannelsAny;
    uint8_t resolved_color_channels = kChannelsAny;
};

struct FlattenedInputCondition {
    InputCondition condition;
    bool from_conditional_group = true; // true iff enclosing group kind == "conditional"
};

struct PrecomputedInputLayout {
    size_t input_index = 0;     // index into NodeSchema::inputs
    int input_id = 0;
    bool has_handle = true;
    bool in_optional_list = false;
    uint32_t cond_begin = 0;    // slice into NodeSchema::flattened_conditions
    uint32_t cond_count = 0;
};

enum class InputGroupControlKind : uint8_t { Linked, Seed };

struct InputGroupControlSchema {
    int group_id = 0;
    InputGroupControlKind kind = InputGroupControlKind::Linked;
    std::vector<size_t> input_indices;
};

enum class GroupedInputRowKind : uint8_t { IconSet, MenuIcons, FromTo };

struct GroupedInputRowSchema {
    struct Member {
        size_t input_index = 0;
        bool starts_segment = false;
    };
    GroupedInputRowKind kind = GroupedInputRowKind::IconSet;
    std::string label;
    std::vector<Member> members;
};

struct IteratorInputSchema {
    int id = 0;
    std::vector<int> inputs;
    JsonValue sequence_type = {};
};

struct IteratorOutputSchema {
    int id = 0;
    std::vector<int> outputs;
    JsonValue sequence_type = {};
};

struct NodeSpecialSuggestion {
    std::string query;
    std::string name;
    std::optional<int> parse_input;
    std::vector<std::pair<int, JsonValue>> inputs;
};

struct NodeKeyInfo {
    enum class Kind : uint8_t { Enum, Number, Type };
    Kind kind;
    int input_id = -1;
    JsonValue expression;
};

struct NodeSchema {
    std::string schema_id;
    std::string name;
    std::string category;
    std::string kind = "regularNode"; // regularNode | generator | collector
    bool has_side_effects = false;
    std::vector<InputSchema> inputs;
    std::vector<OutputSchema> outputs;

    // Extended schema metadata from live /nodes
    std::string node_group = {};
    std::string description = {};
    std::string icon = {};
    bool deprecated = false;
    std::vector<std::string> keywords = {};
    std::vector<GroupLayoutItem> group_layout = {};
    std::vector<std::string> features = {};

    // Precomputed value-safe layout/key/output metadata (populated once on catalog load/register;
    // all defaulted at the end to preserve aggregate initialization in tests).
    bool precomputed_ready = false;
    bool has_any_conditions = false;
    bool has_any_optional_list = false;
    std::vector<PrecomputedInputLayout> cached_input_layout = {};
    std::vector<InputGroupControlSchema> input_group_controls = {};
    std::vector<int32_t> input_to_group_control = {};
    std::vector<GroupedInputRowSchema> grouped_input_rows = {};
    std::vector<int32_t> grouped_input_row_starts = {}; // indexed by schema input index
    std::optional<std::pair<int, int>> ncnn_file_inputs;
    std::vector<FlattenedInputCondition> flattened_conditions = {};
    std::vector<std::string> input_id_keys = {};       // parallel to inputs: std::to_string(inputs[i].id)
    std::vector<int32_t> input_to_layout_index = {};   // parallel to inputs: index into cached_input_layout or -1
    std::vector<size_t> cached_handle_outputs = {};    // indices into outputs where has_handle == true

    // Iterator lineage metadata from live /nodes (defaulted at end for aggregate-init compatibility).
    std::vector<IteratorInputSchema> iterator_inputs = {};
    std::vector<IteratorOutputSchema> iterator_outputs = {};

    // Precomputed canonical MD5 shape hash matching native/app/tools/extract_run_semantics.cjs.
    std::string passthrough_shape_hash = {};
    std::vector<NodeSpecialSuggestion> suggestions = {};
    std::optional<NodeKeyInfo> key_info = {};

    // Canonical related schema links from /nodes `seeAlso` (defaulted for aggregate-init compatibility).
    std::vector<std::string> see_also = {};
    // Layout entries whose normal dropdown has per-option conditions.
    std::vector<size_t> dependent_dropdown_layouts = {};
    std::vector<int> dependent_dropdown_local_inputs = {};
    std::vector<int> dependent_dropdown_graph_inputs = {};
    bool has_type_input_conditions = false;
    bool has_grouped_conditional_items = false;
    // Precomputed max stock SliderInput value-field width (CSS px) across all slider inputs on this schema.
    float slider_input_width = 0.0f;

    std::optional<size_t> find_output_index(int output_id) const noexcept;
    const OutputSchema* find_output(int output_id) const noexcept;
    std::optional<size_t> find_input_index(int input_id) const noexcept;
    const InputSchema* find_input(int input_id) const noexcept;
    const InputSchema* registry_method_input() const noexcept;
    std::vector<int> ordered_input_ids() const;
    bool uses_recursive_input_layout() const noexcept {
        return !group_layout.empty() && (!precomputed_ready || has_any_optional_list || has_grouped_conditional_items);
    }
};

struct TypeExprChannelMasks {
    bool has_image = false;
    bool has_color = false;
    uint8_t image_channels = kChannelsAny;
    uint8_t color_channels = kChannelsAny;
};

// Pure-C++ port type mask inference & formatting (single source of truth shared by catalog and authoring).
uint32_t infer_input_port_type_mask(const InputSchema& input, const NodeSchema* owner_schema = nullptr);
uint32_t infer_output_port_type_mask(const OutputSchema& output, const NodeSchema* owner_schema = nullptr);
uint32_t infer_type_expr_port_mask(const JsonValue& expr, const NodeSchema* owner_schema = nullptr);
TypeExprChannelMasks infer_type_expr_channels(const JsonValue& expr, const NodeSchema* owner_schema = nullptr);
std::string describe_port_type_mask(uint32_t mask);

namespace detail {
uint32_t port_type_mask_for_name(std::string_view name) noexcept;
std::string_view strip_outer_parens(std::string_view s) noexcept;
std::optional<std::string_view> unwrap_outer_braces(std::string_view s) noexcept;
std::vector<std::string_view> split_top_level(std::string_view s, char delim);
} // namespace detail

// Canonical MD5 fingerprint over a schema's ordered passthrough-relevant semantics
// (schemaId, kind, hasSideEffects, ordered inputs/outputs/iteratorInputs/iteratorOutputs).
// Matches native/app/tools/extract_run_semantics.cjs byte-for-byte.
std::string compute_passthrough_shape_hash(const NodeSchema& schema);

// Shape-hash-verified resolved default type fact for one port, optionally extracted at build time
// by native/app/tools/extract_run_semantics.cjs from stock Navi FunctionDefinition.
struct ManifestPortTypeFact {
    int port_id = 0;
    uint32_t domain_mask = kTypeAny;
    uint8_t image_channels = kChannelsAny;
    uint8_t color_channels = kChannelsAny;
};

struct SchemaPassthroughSemantics {
    std::string shape_hash; // 32-char lowercase MD5 hex
    bool can_passthrough = false;
    // Exact stock PassthroughMap output_id -> input_id mapping in schema.outputs order.
    std::vector<std::pair<int, int>> output_to_input;

    // Optional build-time stock-Navi default port facts (all defaulted for compatibility).
    std::vector<ManifestPortTypeFact> input_defaults = {};
    std::vector<ManifestPortTypeFact> output_defaults = {};

    const ManifestPortTypeFact* find_input_default(int input_id) const noexcept;
    const ManifestPortTypeFact* find_output_default(int output_id) const noexcept;
};

// Compact build-time stock-Navi passthrough semantics manifest generated by
// native/app/tools/extract_run_semantics.cjs. Entries are only trusted when their
// canonical shape_hash matches the live/editor NodeSchema.
class RunSemanticsManifest {
public:
    static constexpr int kFormatVersion = 1;

    // Loads from either a standalone manifest object ({ formatVersion, schemas })
    // or a /nodes catalog JSON object with an embedded "runSemantics" object.
    bool load_from_json(const JsonValue& json, std::string* error = nullptr);
    void clear() noexcept { entries_.clear(); }

    // Inserts any entries from `fallback` whose schema_id is not already present.
    void merge_from(const RunSemanticsManifest& fallback);

    bool empty() const noexcept { return entries_.empty(); }
    size_t entry_count() const noexcept { return entries_.size(); }

    const SchemaPassthroughSemantics* find(std::string_view schema_id) const noexcept;

    // Returns the manifest entry ONLY if schema_id exists AND its shape_hash matches
    // schema's ordered semantic fingerprint.
    const SchemaPassthroughSemantics* find_matching(const NodeSchema& schema) const;

private:
    using EntryMap = std::unordered_map<
        std::string,
        SchemaPassthroughSemantics,
        CatalogStringHash,
        std::equal_to<>>;

    EntryMap entries_;
};

struct CategoryInfo {
    std::string id;
    std::string name;
    std::string color_hex;
    float r = 0.35f;
    float g = 0.42f;
    float b = 0.55f;

    // Extended category metadata from live /nodes
    std::string description = {};
    std::string icon = {};
    std::vector<NodeGroupInfo> groups = {};
    bool has_name = true; // A present empty name differs from absent metadata.
};

// Per-node availability within the active catalog (kept at catalog level so NodeSchema remains
// immutable, shareable across catalogs, and conflict-free with schema field extensions).
enum class NodeAvailability : uint8_t {
    Unknown,                   // schema_id is absent from this catalog (preserved losslessly in documents)
    LiveAvailable,             // registered in the running backend's authoritative live /nodes catalog
    OfflineBase,               // present in the staged offline base catalog (backend not started/live yet)
    StagedEditOnlyPreStart,    // staged schema-only optional-package node (backend not started/live yet)
    EditOnlyUnavailableInLive, // backend is live, but this schema is not installed/registered in live /nodes
};

class SchemaCatalog {
public:
    SchemaCatalog();
    const navi::CatalogFunctions& type_functions() const;

    bool load_from_nodes_response(const JsonValue& json);
    void register_schema(NodeSchema schema);
    void register_category(CategoryInfo category);
    void clear();

    bool empty() const noexcept { return schemas_.empty(); }
    size_t node_count() const noexcept { return schemas_.size(); }
    size_t category_count() const noexcept { return categories_.size(); }
    // Process-wide unique monotonic generation token bumped on every catalog mutation/replacement.
    uint64_t generation() const noexcept { return generation_; }

    // Catalog provenance & per-node availability queries.
    bool has_live_backend() const noexcept { return has_live_backend_; }
    NodeAvailability availability(std::string_view schema_id) const noexcept;
    bool is_live_available(std::string_view schema_id) const noexcept;
    bool is_staged_edit_only(std::string_view schema_id) const noexcept;
    size_t live_node_count() const noexcept { return has_live_backend_ ? live_schema_ids_.size() : 0u; }
    size_t edit_only_node_count() const noexcept;

    // Marks all currently loaded schemas as authoritative live backend registrations.
    void mark_live_backend();
    // Marks the subset of currently loaded schema IDs staged strictly for schema-only editing.
    void set_staged_edit_only_ids(std::vector<std::string> schema_ids);

    // Composes an immutable editor catalog from an optional authoritative live runtime catalog
    // and an optional staged offline catalog without deep-copying NodeSchema/CategoryInfo records:
    //   - Live entries are authoritative over any shared schemaId/categoryId/groupId.
    //   - Offline-only entries stay available as edit-only fallback in canonical order.
    //   - Falls back cleanly to offline if live is null/empty (e.g. cold startup or backend reset).
    static std::shared_ptr<const SchemaCatalog> compose_editor_catalog(
        const std::shared_ptr<const SchemaCatalog>& live_catalog,
        const std::shared_ptr<const SchemaCatalog>& offline_catalog
    );

    const NodeSchema* find(std::string_view schema_id) const noexcept;
    const CategoryInfo* find_category(std::string_view category_id) const noexcept;
    const NodeGroupInfo* find_node_group(std::string_view group_id) const noexcept;

    const std::vector<std::string>& schema_order() const noexcept { return schema_order_; }
    const std::vector<std::string>& category_order() const noexcept { return category_order_; }

    // Human-readable title for a node when schema catalog is not yet loaded.
    static std::string fallback_display_name(std::string_view schema_id);

    // Parses "#RRGGBB" into normalized RGB floats; returns false if invalid.
    static bool parse_hex_color(std::string_view hex, float& r, float& g, float& b) noexcept;

    // Category accent RGB (uses backend category color if loaded, else deterministic fallback).
    void resolve_accent_color(std::string_view schema_id, float& r, float& g, float& b) const noexcept;

    // Optional stock-Navi run semantics manifest embedded in /nodes catalog JSON or set explicitly.
    const RunSemanticsManifest& run_semantics() const noexcept { return run_semantics_; }
    void set_run_semantics(RunSemanticsManifest manifest) { run_semantics_ = std::move(manifest); }

private:
    using SchemaPtr = std::shared_ptr<const NodeSchema>;
    using CategoryPtr = std::shared_ptr<const CategoryInfo>;
    using NodeGroupPtr = std::shared_ptr<const NodeGroupInfo>;

    using SchemaMap = std::unordered_map<std::string, SchemaPtr, CatalogStringHash, std::equal_to<>>;
    using CategoryMap = std::unordered_map<std::string, CategoryPtr, CatalogStringHash, std::equal_to<>>;
    using NodeGroupMap = std::unordered_map<std::string, NodeGroupPtr, CatalogStringHash, std::equal_to<>>;
    using SchemaIdSet = std::unordered_set<std::string, CatalogStringHash, std::equal_to<>>;

    struct CompiledTypes;
    std::shared_ptr<CompiledTypes> compiled_types_;
    SchemaMap schemas_;
    CategoryMap categories_;
    NodeGroupMap node_groups_;
    std::vector<std::string> schema_order_;
    std::vector<std::string> category_order_;
    bool has_live_backend_ = false;
    SchemaIdSet live_schema_ids_;
    SchemaIdSet staged_edit_only_ids_;
    RunSemanticsManifest run_semantics_;
    uint64_t generation_ = 0;
};

} // namespace cn::app
