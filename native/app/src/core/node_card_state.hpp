#pragma once

#include "core/connection_types.hpp"

#include <span>
#include <utility>
#include <variant>

namespace cn::app {

enum class NodeMode : uint8_t { Enabled, Disabled, Skipped };
inline constexpr std::string_view kImageViewerSchemaId = "chainner:image:view";
inline constexpr size_t kInlineTextDisplayBytes = 8192u;

struct NodeModeState {
    NodeMode mode = NodeMode::Enabled;
    bool can_disable = false;
    bool can_skip = false;
    bool inherited_disabled = false;

    bool has_switch() const noexcept { return can_disable || can_skip; }
    bool effectively_disabled() const noexcept { return inherited_disabled || mode == NodeMode::Disabled; }
};

NodeModeState node_mode_state(const NodeRecord& node, const NodeSchema* schema, const SchemaCatalog& catalog);
NodeMode next_node_mode(NodeModeState mode) noexcept;
std::string resolve_node_key_info(const NodeSchema& schema, const NodeRecord& node, size_t index, ConnectionTypes& types);
bool is_nameable_image_input(const NodeSchema& schema, int input_id) noexcept;
std::string_view generic_input_label(const NodeSchema& schema, const NodeRecord& node, const InputSchema& input);
std::string documentation_example_invalid_reason(
    const NodeSchema& schema, const JsonValue& input_data, const SchemaCatalog& catalog);

struct NodeCardState {
    NodeModeState mode;
    std::string invalid_reason;
    std::string key_info;
    struct Socket {
        uint32_t type = kTypeUnknown;
        bool iterated = false;
    };
    struct Input : Socket {
        std::string_view declared_tag;
        bool unbounded_sequence = false;
        bool conditionally_inactive = false;
        bool conditionally_required = false;
        uint32_t connected_value_slot = 0; // One-based index into the card's connected display values.
        uint32_t option_flags_slot = 0; // One-based offset into the card's conditional option flags.
    };
    struct Output : Socket {
        struct Tag {
            enum class Kind : uint8_t { Literal, String, Path };
            enum class Presentation : uint8_t { Full, PathSuffix, Compact };
            std::string text;
            std::string hint;
            Kind kind = Kind::Literal;
            Presentation presentation = Presentation::Full;

            explicit Tag(std::string_view value, Kind value_kind = Kind::Literal) : text(value), kind(value_kind) {}
            Tag(std::string label, std::string description) : text(std::move(label)), hint(std::move(description)) {}
            std::string_view tooltip() const noexcept {
                return kind == Kind::Literal || presentation == Presentation::Compact
                    ? std::string_view(hint) : std::string_view(text);
            }
        };
        bool image_eye = false;
        std::optional<size_t> viewer;
        std::vector<Tag> tags;

        bool eye_enabled(bool can_create_viewer) const noexcept {
            return image_eye && (viewer.has_value() || can_create_viewer);
        }
    };
    // Indexed by the schema input or output index, independent of the visible rows.
    std::vector<Input> input_sockets;
    std::vector<Output> output_sockets;
    uint32_t breakpoint_type_mask = kTypeUnknown;
    int sole_missing_required_input_id = -1;
    std::vector<std::variant<std::string, double>> connected_values;
    std::vector<int> inactive_group_ids; // Sorted for recursive optional-list layouts.
    std::vector<uint8_t> option_flags;

    std::string_view connected_value_display(size_t schema_index) const noexcept;
    std::optional<double> connected_number(size_t schema_index) const noexcept;
    bool conditional_group_active(int group_id) const noexcept;
    std::span<const uint8_t> option_flags_for(size_t schema_index, size_t count) const noexcept;
};

bool image_viewer_available(const SchemaCatalog& catalog) noexcept;
bool can_view_image_output(ConnectionTypes& types, const NodeSchema& schema, const OutputSchema& output,
                           const ConnectionType& current);

// Store-ordered status projection, independent of pan, geometry and execution updates.
class NodeCardStates {
public:
    // Returns store indices for changes to conditional rows, conditional groups, or collapsed key text.
    // The returned span is valid until the next sync or clear.
    std::span<const size_t> sync(const GraphStore& store, const SchemaCatalog& catalog);
    void clear() noexcept;
    const NodeCardState& at(size_t index) const noexcept { return states_[index]; }

private:
    uint64_t instance_ = 0;
    uint64_t document_ = 0;
    uint64_t content_ = 0;
    uint64_t topology_ = 0;
    uint64_t catalog_ = 0;
    uint64_t runtime_output_ = 0;
    std::vector<NodeCardState> states_;
    std::vector<size_t> layout_candidates_;
};

} // namespace cn::app
