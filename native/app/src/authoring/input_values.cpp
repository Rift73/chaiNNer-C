#include "authoring/input_values.hpp"
#include "authoring/number_draft.hpp"

#include "core/connection_types.hpp"
#include "core/path_field_display.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <regex>
#include <unordered_map>

namespace cn::app {
namespace {

constexpr std::array<double, 16> kPow10 = {
    1.0,
    1e1,
    1e2,
    1e3,
    1e4,
    1e5,
    1e6,
    1e7,
    1e8,
    1e9,
    1e10,
    1e11,
    1e12,
    1e13,
    1e14,
    1e15,
};

double normalize_zero(double v) noexcept {
    return (v == 0.0) ? 0.0 : v;
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

int parse_hex_byte(char hi, char lo) noexcept {
    const int h = hex_nibble(hi);
    const int l = hex_nibble(lo);
    if (h < 0 || l < 0) return -1;
    return (h << 4) | l;
}

uint8_t norm_to_u8(double v) noexcept {
    const double clamped = std::clamp(v, 0.0, 1.0);
    const double rounded = std::floor(clamped * 255.0 + 0.5);
    return static_cast<uint8_t>(std::clamp(rounded, 0.0, 255.0));
}

std::string_view trim_ascii(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

bool parse_char_class_atom(std::string_view inner, size_t& pos, uint8_t& out_byte) noexcept {
    if (pos >= inner.size()) return false;
    if (inner[pos] != '\\') {
        out_byte = static_cast<uint8_t>(inner[pos++]);
        return true;
    }
    if (pos + 1 >= inner.size()) return false;
    const char esc = inner[pos + 1];
    if (esc == 'x' && pos + 3 < inner.size()) {
        const int b = parse_hex_byte(inner[pos + 2], inner[pos + 3]);
        if (b < 0) return false;
        out_byte = static_cast<uint8_t>(b);
        pos += 4;
        return true;
    }
    pos += 2;
    switch (esc) {
        case 'n': out_byte = static_cast<uint8_t>('\n'); return true;
        case 'r': out_byte = static_cast<uint8_t>('\r'); return true;
        case 't': out_byte = static_cast<uint8_t>('\t'); return true;
        case 'f': out_byte = static_cast<uint8_t>('\f'); return true;
        case 'v': out_byte = static_cast<uint8_t>('\v'); return true;
        case '0': out_byte = 0u; return true;
        default:
            // Only handle escaped punctuation/literals in the fast ASCII class parser.
            if (esc == 'd' || esc == 'D' || esc == 'w' || esc == 'W' || esc == 's' || esc == 'S' || esc == 'u') {
                return false;
            }
            out_byte = static_cast<uint8_t>(esc);
            return true;
    }
}

// Fast exact matcher for simple bracket character classes such as RelativePathInput's
// `[<>:"|?*\x00-\x1F]`; returns nullopt if pattern is not a simple ASCII char class.
std::optional<bool> try_match_simple_char_class(
    std::string_view text,
    std::string_view pattern,
    std::string& out_match
) {
    if (pattern.size() < 3 || pattern.front() != '[' || pattern.back() != ']') {
        return std::nullopt;
    }
    std::string_view inner = pattern.substr(1, pattern.size() - 2);
    bool negated = false;
    if (!inner.empty() && inner.front() == '^') {
        negated = true;
        inner.remove_prefix(1);
    }
    if (inner.empty()) return std::nullopt;

    std::array<bool, 256> table{};
    size_t pos = 0;
    while (pos < inner.size()) {
        // Reject nested brackets or non-ASCII in fast path.
        if (inner[pos] == '[' || static_cast<uint8_t>(inner[pos]) >= 0x80u) {
            return std::nullopt;
        }
        uint8_t first = 0;
        if (!parse_char_class_atom(inner, pos, first)) {
            return std::nullopt;
        }
        if (pos + 1 < inner.size() && inner[pos] == '-') {
            ++pos;
            uint8_t last = 0;
            if (!parse_char_class_atom(inner, pos, last) || first > last) {
                return std::nullopt;
            }
            for (unsigned int b = first; b <= last; ++b) {
                table[b] = true;
            }
        } else {
            table[first] = true;
        }
    }

    for (unsigned char c : text) {
        const bool hit = negated ? !table[c] : table[c];
        if (hit) {
            out_match.assign(1, static_cast<char>(c));
            return true;
        }
    }
    return false;
}

bool matches_invalid_pattern(std::string_view text, std::string_view pattern, std::string& out_match) {
    if (pattern.empty()) return false;
    if (const auto fast = try_match_simple_char_class(text, pattern, out_match); fast.has_value()) {
        return *fast;
    }
    try {
        const std::regex re(pattern.data(), pattern.size(), std::regex::ECMAScript);
        std::cmatch match;
        if (std::regex_search(text.data(), text.data() + text.size(), match, re)) {
            out_match = match.str(0);
            return true;
        }
    } catch (const std::regex_error&) {
        return false;
    }
    return false;
}

const NodeRecord* find_node_by_id(const std::vector<NodeRecord>& nodes, std::string_view id) noexcept {
    for (const auto& n : nodes) {
        if (n.id == id) return &n;
    }
    return nullptr;
}

const JsonValue* resolve_effective_input_json(
    const NodeSchema& schema,
    const JsonValue& input_data,
    int input_id
) noexcept {
    auto find_in_data = [&](std::string_view key_sv) noexcept -> const JsonValue* {
        if (const JsonValue* saved = input_data.find(key_sv); saved && !saved->is_null()) {
            return saved;
        }
        return nullptr;
    };
    auto find_by_int_id = [&]() noexcept -> const JsonValue* {
        char buf[24]{};
        const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), input_id);
        if (ec != std::errc{}) return nullptr;
        return find_in_data(std::string_view(buf, static_cast<size_t>(ptr - buf)));
    };

    const auto idx = schema.find_input_index(input_id);
    if (idx.has_value()) {
        if (schema.precomputed_ready && *idx < schema.input_id_keys.size()) {
            if (const JsonValue* saved = find_in_data(schema.input_id_keys[*idx])) {
                return saved;
            }
        } else if (const JsonValue* saved = find_by_int_id()) {
            return saved;
        }
        const InputSchema& inp = schema.inputs[*idx];
        if (inp.has_default && !inp.default_value.is_null()) {
            return &inp.default_value;
        }
        return nullptr;
    }
    return find_by_int_id();
}

bool contains_int(const int* ids, size_t count, int value) noexcept {
    for (size_t i = 0; i < count; ++i) {
        if (ids[i] == value) return true;
    }
    return false;
}

InputConditionState kleene_not(InputConditionState s) noexcept {
    switch (s) {
        case InputConditionState::Active: return InputConditionState::Inactive;
        case InputConditionState::Inactive: return InputConditionState::Active;
        case InputConditionState::RuntimeUnknown: return InputConditionState::RuntimeUnknown;
    }
    return InputConditionState::RuntimeUnknown;
}

struct GraphConditionInputs {
    ConnectionTypes& types;
    size_t node;
};

// Single unified three-valued Kleene condition evaluator shared by precomputed and fallback paths.
// Unresolved graph-dependent predicates yield RuntimeUnknown, including through negation.
template <typename IsConnectedFn, typename EvalEnumParentsFn>
InputConditionState eval_condition_tri_impl(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const IsConnectedFn& is_connected,
    const EvalEnumParentsFn& eval_enum_parents,
    int depth,
    const GraphConditionInputs* graph = nullptr
) {
    if (depth > 64) return InputConditionState::RuntimeUnknown;
    if (condition.kind == "and") {
        InputConditionState acc = InputConditionState::Active;
        for (const auto& sub : condition.items) {
            const InputConditionState r = eval_condition_tri_impl(
                sub, schema, input_data, is_connected, eval_enum_parents, depth + 1, graph
            );
            if (r == InputConditionState::Inactive) return InputConditionState::Inactive;
            if (r == InputConditionState::RuntimeUnknown) acc = InputConditionState::RuntimeUnknown;
        }
        return acc;
    }
    if (condition.kind == "or") {
        InputConditionState acc = InputConditionState::Inactive;
        for (const auto& sub : condition.items) {
            const InputConditionState r = eval_condition_tri_impl(
                sub, schema, input_data, is_connected, eval_enum_parents, depth + 1, graph
            );
            if (r == InputConditionState::Active) return InputConditionState::Active;
            if (r == InputConditionState::RuntimeUnknown) acc = InputConditionState::RuntimeUnknown;
        }
        return acc;
    }
    if (condition.kind == "not") {
        if (condition.items.empty()) return InputConditionState::Active;
        return kleene_not(eval_condition_tri_impl(
            condition.items[0], schema, input_data, is_connected, eval_enum_parents, depth + 1, graph
        ));
    }
    if (condition.kind == "enum") {
        const JsonValue* val = resolve_effective_input_json(schema, input_data, condition.enum_input_id);
        if (!val) return InputConditionState::Inactive;
        bool matched = false;
        for (const auto& allowed : condition.enum_values) {
            if (*val == allowed) {
                matched = true;
                break;
            }
        }
        if (!matched) return InputConditionState::Inactive;
        // Match condition.ts: an enum's value only activates dependents if the enum's own enclosing conditions hold.
        return eval_enum_parents(condition.enum_input_id, depth + 1);
    }
    if (condition.kind == "type") {
        if (graph && graph->types.incoming_source(graph->node, condition.target_input_id)) {
            const auto assigned = graph->types.assigned_input(graph->node, condition.target_input_id);
            const auto overlaps = connection_type_overlaps_expr(assigned, condition.type_condition, &schema);
            if (!overlaps.has_value()) return InputConditionState::RuntimeUnknown;
            return *overlaps ? InputConditionState::Active : InputConditionState::Inactive;
        }
        const bool has_val = resolve_effective_input_json(schema, input_data, condition.target_input_id) != nullptr;
        if (!has_val && (graph || !is_connected(condition.target_input_id))) {
            // Unconnected & unvalued with ifNotConnected==false is proven inactive per condition.ts.
            return condition.if_not_connected
                ? InputConditionState::RuntimeUnknown
                : InputConditionState::Inactive;
        }
        if (graph && has_val) {
            const auto assigned = graph->types.assigned_input(graph->node, condition.target_input_id);
            if (!assigned.unavailable) {
                const auto overlaps = connection_type_overlaps_expr(assigned, condition.type_condition, &schema);
                if (overlaps.has_value() && !*overlaps) return InputConditionState::Inactive;
            }
        }
        return InputConditionState::RuntimeUnknown;
    }
    if (condition.kind == "iterated") {
        if (graph) {
            const auto origin = graph->types.input_iterating_schema(graph->node, condition.target_input_id);
            return origin && *origin == condition.iterated_source
                ? InputConditionState::Active
                : InputConditionState::Inactive;
        }
        return is_connected(condition.target_input_id)
            ? InputConditionState::RuntimeUnknown
            : InputConditionState::Inactive;
    }
    return InputConditionState::RuntimeUnknown;
}

InputConditionState eval_condition_precomputed(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const int* connected_ids,
    size_t connected_count,
    int* active_enum_guard,
    size_t& active_enum_count,
    int depth,
    const GraphConditionInputs* graph = nullptr
) {
    auto is_conn = [&](int input_id) noexcept {
        return contains_int(connected_ids, connected_count, input_id);
    };
    auto eval_parents = [&](int enum_input_id, int next_depth) -> InputConditionState {
        const auto idx = schema.find_input_index(enum_input_id);
        if (!idx.has_value() || *idx >= schema.input_to_layout_index.size()) {
            return InputConditionState::Active;
        }
        const int32_t layout_idx = schema.input_to_layout_index[*idx];
        if (layout_idx < 0 || static_cast<size_t>(layout_idx) >= schema.cached_input_layout.size()) {
            return InputConditionState::Active;
        }
        const auto& layout_entry = schema.cached_input_layout[static_cast<size_t>(layout_idx)];
        if (layout_entry.cond_count == 0u) {
            return InputConditionState::Active;
        }
        if (contains_int(active_enum_guard, active_enum_count, enum_input_id)
            || active_enum_count >= 64u) {
            return InputConditionState::Inactive;
        }
        active_enum_guard[active_enum_count++] = enum_input_id;
        InputConditionState parent_state = InputConditionState::Active;
        const uint32_t end = layout_entry.cond_begin + layout_entry.cond_count;
        for (uint32_t ci = layout_entry.cond_begin; ci < end; ++ci) {
            const auto& fc = schema.flattened_conditions[ci];
            if (!fc.from_conditional_group) continue;
            const InputConditionState r = eval_condition_precomputed(
                fc.condition, schema, input_data, connected_ids, connected_count,
                active_enum_guard, active_enum_count, next_depth, graph
            );
            if (r == InputConditionState::Inactive) {
                parent_state = InputConditionState::Inactive;
                break;
            }
            if (r == InputConditionState::RuntimeUnknown) {
                parent_state = InputConditionState::RuntimeUnknown;
            }
        }
        --active_enum_count;
        return parent_state;
    };
    return eval_condition_tri_impl(condition, schema, input_data, is_conn, eval_parents, depth, graph);
}

struct InputGroupContext {
    std::vector<const InputCondition*> conditions;
    bool in_optional_list = false;
};

void collect_group_contexts(
    const std::vector<GroupLayoutItem>& items,
    std::vector<const InputCondition*>& cond_stack,
    bool in_optional_list,
    std::unordered_map<int, InputGroupContext>& out_ctx
) {
    for (const auto& item : items) {
        if (!item.is_group) {
            auto& ctx = out_ctx[item.id];
            ctx.conditions = cond_stack;
            ctx.in_optional_list = ctx.in_optional_list || in_optional_list;
            continue;
        }
        const bool pushed_cond = (item.kind == "conditional" && item.condition.has_value());
        if (pushed_cond) {
            cond_stack.push_back(&(*item.condition));
        }
        const bool child_opt = in_optional_list || (item.kind == "optional-list");
        collect_group_contexts(item.items, cond_stack, child_opt, out_ctx);
        if (pushed_cond) {
            cond_stack.pop_back();
        }
    }
}

InputConditionState eval_condition_fallback(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const std::unordered_set<int>& connected_inputs,
    const std::unordered_map<int, InputGroupContext>& group_ctx,
    std::unordered_set<int>& active_enum_guard,
    int depth,
    const GraphConditionInputs* graph = nullptr
) {
    auto is_conn = [&](int input_id) noexcept {
        return connected_inputs.contains(input_id);
    };
    auto eval_parents = [&](int enum_input_id, int next_depth) -> InputConditionState {
        const auto ctx_it = group_ctx.find(enum_input_id);
        if (ctx_it == group_ctx.end() || ctx_it->second.conditions.empty()) {
            return InputConditionState::Active;
        }
        if (!active_enum_guard.insert(enum_input_id).second) {
            return InputConditionState::Inactive;
        }
        InputConditionState parent_state = InputConditionState::Active;
        for (const InputCondition* parent_cond : ctx_it->second.conditions) {
            const InputConditionState r = eval_condition_fallback(
                *parent_cond, schema, input_data, connected_inputs, group_ctx, active_enum_guard, next_depth, graph
            );
            if (r == InputConditionState::Inactive) {
                parent_state = InputConditionState::Inactive;
                break;
            }
            if (r == InputConditionState::RuntimeUnknown) {
                parent_state = InputConditionState::RuntimeUnknown;
            }
        }
        active_enum_guard.erase(enum_input_id);
        return parent_state;
    };
    return eval_condition_tri_impl(condition, schema, input_data, is_conn, eval_parents, depth, graph);
}

std::string basename_utf8(std::string_view path) {
    const std::string_view base = file_input_display_basename(path);
    return base.empty() ? std::string(path) : std::string(base);
}

} // namespace

int ColorValue::channel_count() const noexcept {
    switch (kind) {
        case ColorKind::Grayscale: return 1;
        case ColorKind::Rgb: return 3;
        case ColorKind::Rgba: return 4;
    }
    return 3;
}

std::string ColorValue::to_color_json_string() const {
    JsonValue obj = JsonValue::make_object();
    switch (kind) {
        case ColorKind::Grayscale: obj.set("kind", "grayscale"); break;
        case ColorKind::Rgb: obj.set("kind", "rgb"); break;
        case ColorKind::Rgba: obj.set("kind", "rgba"); break;
    }
    JsonValue arr = JsonValue::make_array();
    const int n = channel_count();
    arr.as_array().reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        arr.as_array().emplace_back(normalize_zero(std::clamp(values[i], 0.0, 1.0)));
    }
    obj.set("values", std::move(arr));
    return obj.stringify_js();
}

std::string ColorValue::to_hex_string() const {
    char buf[16]{};
    if (kind == ColorKind::Grayscale) {
        const unsigned int l = static_cast<unsigned int>(norm_to_u8(values[0]));
        std::snprintf(buf, sizeof(buf), "#%02X%02X%02X", l, l, l);
        return std::string(buf, 7);
    }
    const unsigned int r = static_cast<unsigned int>(norm_to_u8(values[0]));
    const unsigned int g = static_cast<unsigned int>(norm_to_u8(values[1]));
    const unsigned int b = static_cast<unsigned int>(norm_to_u8(values[2]));
    if (kind == ColorKind::Rgba) {
        const unsigned int a = static_cast<unsigned int>(norm_to_u8(values[3]));
        std::snprintf(buf, sizeof(buf), "#%02X%02X%02X%02X", r, g, b, a);
        return std::string(buf, 9);
    }
    std::snprintf(buf, sizeof(buf), "#%02X%02X%02X", r, g, b);
    return std::string(buf, 7);
}

ColorValue ColorValue::converted_to(ColorKind target_kind) const noexcept {
    if (kind == target_kind) return *this;
    ColorValue out{};
    out.kind = target_kind;
    if (target_kind == ColorKind::Grayscale) {
        const double luma = std::clamp(0.3 * values[0] + 0.5 * values[1] + 0.2 * values[2], 0.0, 1.0);
        out.values[0] = normalize_zero(luma);
        out.values[1] = out.values[0];
        out.values[2] = out.values[0];
        out.values[3] = 1.0;
        return out;
    }
    if (kind == ColorKind::Grayscale) {
        const double l = std::clamp(values[0], 0.0, 1.0);
        out.values[0] = l;
        out.values[1] = l;
        out.values[2] = l;
        out.values[3] = 1.0;
        return out;
    }
    out.values[0] = std::clamp(values[0], 0.0, 1.0);
    out.values[1] = std::clamp(values[1], 0.0, 1.0);
    out.values[2] = std::clamp(values[2], 0.0, 1.0);
    out.values[3] = (kind == ColorKind::Rgba && target_kind == ColorKind::Rgba)
        ? std::clamp(values[3], 0.0, 1.0)
        : 1.0;
    return out;
}

std::optional<ColorValue> ColorValue::from_color_json_string(std::string_view json_str) {
    const JsonParseResult parsed = parse_json(json_str);
    if (!parsed.ok || !parsed.value.is_object()) {
        return std::nullopt;
    }
    const JsonValue* kind_v = parsed.value.find("kind");
    const JsonValue* vals_v = parsed.value.find("values");
    if (!kind_v || !kind_v->is_string() || !vals_v || !vals_v->is_array()) {
        return std::nullopt;
    }

    ColorValue out{};
    size_t expected_len = 0;
    const std::string& k = kind_v->as_string();
    if (k == "grayscale") {
        out.kind = ColorKind::Grayscale;
        expected_len = 1;
    } else if (k == "rgb") {
        out.kind = ColorKind::Rgb;
        expected_len = 3;
    } else if (k == "rgba") {
        out.kind = ColorKind::Rgba;
        expected_len = 4;
    } else {
        return std::nullopt;
    }

    const auto& arr = vals_v->as_array();
    if (arr.size() != expected_len) {
        return std::nullopt;
    }
    for (size_t i = 0; i < expected_len; ++i) {
        if (!arr[i].is_number()) return std::nullopt;
        const double v = arr[i].as_number();
        if (!std::isfinite(v) || v < 0.0 || v > 1.0) {
            return std::nullopt;
        }
        out.values[i] = normalize_zero(v);
    }
    if (expected_len == 1) {
        out.values[1] = out.values[0];
        out.values[2] = out.values[0];
        out.values[3] = 1.0;
    } else if (expected_len == 3) {
        out.values[3] = 1.0;
    }
    return out;
}

std::optional<ColorValue> ColorValue::from_hex_string(std::string_view hex, ColorKind target_kind) {
    hex = trim_ascii(hex);
    if (!hex.empty() && hex.front() == '#') {
        hex.remove_prefix(1);
    }
    if (hex.size() != 6 && hex.size() != 8) {
        return std::nullopt;
    }
    const int r = parse_hex_byte(hex[0], hex[1]);
    const int g = parse_hex_byte(hex[2], hex[3]);
    const int b = parse_hex_byte(hex[4], hex[5]);
    if (r < 0 || g < 0 || b < 0) return std::nullopt;

    ColorValue rgba{};
    rgba.kind = (hex.size() == 8) ? ColorKind::Rgba : ColorKind::Rgb;
    rgba.values[0] = static_cast<double>(r) / 255.0;
    rgba.values[1] = static_cast<double>(g) / 255.0;
    rgba.values[2] = static_cast<double>(b) / 255.0;
    if (hex.size() == 8) {
        const int a = parse_hex_byte(hex[6], hex[7]);
        if (a < 0) return std::nullopt;
        rgba.values[3] = static_cast<double>(a) / 255.0;
    } else {
        rgba.values[3] = 1.0;
    }
    return rgba.converted_to(target_kind);
}

bool ColorValue::operator==(const ColorValue& rhs) const noexcept {
    if (kind != rhs.kind) return false;
    const int n = channel_count();
    for (int i = 0; i < n; ++i) {
        if (values[i] != rhs.values[i]) return false;
    }
    return true;
}

InputEditorKind classify_input_kind(std::string_view schema_kind) noexcept {
    if (schema_kind == "number") return InputEditorKind::Number;
    if (schema_kind == "slider") return InputEditorKind::Slider;
    if (schema_kind == "video-seek") return InputEditorKind::VideoSeek;
    if (schema_kind == "text") return InputEditorKind::Text;
    if (schema_kind == "dropdown") return InputEditorKind::Dropdown;
    if (schema_kind == "file") return InputEditorKind::File;
    if (schema_kind == "directory") return InputEditorKind::Directory;
    if (schema_kind == "color") return InputEditorKind::Color;
    if (schema_kind == "static") return InputEditorKind::StaticValue;
    return InputEditorKind::Generic;
}

bool is_value_editable_kind(InputEditorKind kind) noexcept {
    switch (kind) {
        case InputEditorKind::Number:
        case InputEditorKind::Slider:
        case InputEditorKind::VideoSeek:
        case InputEditorKind::Text:
        case InputEditorKind::Dropdown:
        case InputEditorKind::File:
        case InputEditorKind::Directory:
        case InputEditorKind::Color:
            return true;
        case InputEditorKind::Generic:
        case InputEditorKind::StaticValue:
            return false;
    }
    return false;
}

bool is_valid_utf8(std::string_view text) noexcept {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(text[i]);
        if (b0 <= 0x7Fu) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;
            if (b0 == 0xEDu && b1 >= 0xA0u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            const uint8_t b1 = static_cast<uint8_t>(text[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(text[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(text[i + 3]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xF0u && b1 < 0x90u) return false;
            if (b0 == 0xF4u && b1 > 0x8Fu) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

size_t utf8_codepoint_count(std::string_view text) noexcept {
    size_t count = 0;
    for (unsigned char b : text) {
        if ((b & 0xC0u) != 0x80u) {
            ++count;
        }
    }
    return count;
}

double round_half_up_to_precision(double value, int precision) noexcept {
    if (!std::isfinite(value)) return value;
    if (precision <= 0) {
        // Avoid losing precision past 2^52 where every IEEE-754 double is already an integer.
        if (std::abs(value) >= 4503599627370496.0) {
            return normalize_zero(value);
        }
        return normalize_zero(std::floor(value + 0.5));
    }
    if (precision >= 16) {
        // Backend encodes "unlimited" precision as 100.
        return normalize_zero(value);
    }
    const double scale = kPow10[static_cast<size_t>(precision)];
    const double scaled = value * scale;
    if (!std::isfinite(scaled) || std::abs(scaled) >= 4503599627370496.0) {
        return normalize_zero(value);
    }
    return normalize_zero(std::floor(scaled + 0.5) / scale);
}

double clamp_number_for_input(const InputSchema& input, double value) noexcept {
    if (!std::isfinite(value)) {
        if (input.has_default && input.default_value.is_number() && std::isfinite(input.default_value.as_number())) {
            value = input.default_value.as_number();
        } else if (input.min_value.has_value() && std::isfinite(*input.min_value)) {
            value = *input.min_value;
        } else {
            value = 0.0;
        }
    }
    double out = round_half_up_to_precision(value, input.precision);
    if (input.max_value.has_value() && std::isfinite(*input.max_value) && out > *input.max_value) {
        out = *input.max_value;
    }
    if (input.min_value.has_value() && std::isfinite(*input.min_value) && out < *input.min_value) {
        out = *input.min_value;
    }
    return normalize_zero(out);
}

std::optional<double> parse_number_input_text(
    const InputSchema& input,
    std::string_view text,
    bool clamp_to_range
) {
    text = trim_ascii(text);
    if (text.empty()) return std::nullopt;
    if (text.front() == '+') {
        text.remove_prefix(1);
        if (text.empty() || text.front() == '-' || text.front() == '+') {
            return std::nullopt;
        }
    }

    double parsed = 0.0;
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto res = std::from_chars(first, last, parsed);
    if (res.ec != std::errc{} || res.ptr != last || !std::isfinite(parsed)) {
        return std::nullopt;
    }

    if (clamp_to_range) {
        return clamp_number_for_input(input, parsed);
    }
    if (input.min_value.has_value() && std::isfinite(*input.min_value) && parsed < *input.min_value) {
        return std::nullopt;
    }
    if (input.max_value.has_value() && std::isfinite(*input.max_value) && parsed > *input.max_value) {
        return std::nullopt;
    }
    return clamp_number_for_input(input, parsed);
}

std::string format_number_for_input(const InputSchema& input, double value) {
    return format_number_draft(number_draft_rules(input), value);
}

namespace {

double scaled_slider_value(const InputSchema& input, double value) noexcept {
    const double from_minimum = value - *input.min_value;
    if (input.slider_scale == "log") return std::log1p(from_minimum);
    if (input.slider_scale == "log-offset") return std::log1p(from_minimum - 0.66);
    if (input.slider_scale == "sqrt") return std::sqrt(from_minimum);
    return value;
}

bool slider_has_range(const InputSchema& input) noexcept {
    return input.min_value && input.max_value && std::isfinite(*input.min_value)
        && std::isfinite(*input.max_value) && *input.min_value < *input.max_value;
}

double slider_round_significant(double value, int exponential_precision) noexcept {
    // LogScale.fromScale rounds through toExponential before applying the schema's precision.
    char buffer[64];
    const auto written = std::to_chars(
        buffer, buffer + sizeof(buffer), value, std::chars_format::scientific, exponential_precision
    );
    if (written.ec != std::errc{}) return value;
    double rounded = value;
    const auto read = std::from_chars(buffer, written.ptr, rounded, std::chars_format::scientific);
    return read.ec == std::errc{} ? rounded : value;
}

} // namespace

std::optional<double> slider_fraction_for_value(const InputSchema& input, double value) noexcept {
    if (!slider_has_range(input) || std::isnan(value)) return std::nullopt;
    const double lo = scaled_slider_value(input, *input.min_value);
    const double hi = scaled_slider_value(input, *input.max_value);
    if (!std::isfinite(hi - lo) || hi <= lo) return std::nullopt;
    // StyledSlider scales first; Chakra then clamps the position in that range.
    const double pos = scaled_slider_value(input, value);
    if (std::isnan(pos)) return std::nullopt;
    return (std::clamp(pos, lo, hi) - lo) / (hi - lo);
}

std::optional<double> slider_value_for_fraction(const InputSchema& input, double fraction) noexcept {
    if (!slider_has_range(input) || !std::isfinite(fraction)) return std::nullopt;
    const double minimum = *input.min_value;
    const double maximum = *input.max_value;
    const double lo = scaled_slider_value(input, minimum);
    const double hi = scaled_slider_value(input, maximum);
    if (!std::isfinite(hi - lo) || hi <= lo) return std::nullopt;
    const double t = std::clamp(fraction, 0.0, 1.0);
    const double scaled = std::lerp(lo, hi, t);
    double raw = scaled;
    if (input.slider_scale == "log" || input.slider_scale == "log-offset") {
        raw = std::expm1(scaled) + minimum + (input.slider_scale == "log-offset" ? 0.66 : 0.0);
        if (t > 0.0 && t < 1.0) {
            raw = slider_round_significant(raw, 2);
            if (raw > 0.0 && raw >= 2.0 * std::pow(10.0, std::floor(std::log10(raw)))) {
                raw = slider_round_significant(raw, 1);
            }
        }
    } else if (input.slider_scale == "sqrt") {
        raw = scaled * scaled + minimum;
    } else if (std::isfinite(input.slider_step) && input.slider_step > 0.0) {
        const double steps = (raw - minimum) / input.slider_step;
        if (std::isfinite(steps)) raw = minimum + std::floor(steps + 0.5) * input.slider_step;
    }
    return clamp_number_for_input(input, raw);
}

std::optional<double> slider_step_value(const InputSchema& input, double value, int steps) noexcept {
    const auto fraction = slider_fraction_for_value(input, value);
    if (!fraction) return std::nullopt;
    const double width = scaled_slider_value(input, *input.max_value) - scaled_slider_value(input, *input.min_value);
    const double step = input.slider_scale != "linear" ? 1e-10
        : input.slider_step > 0.0 ? input.slider_step : width / 100.0;
    if (!std::isfinite(step) || step <= 0.0) return std::nullopt;
    return slider_value_for_fraction(input, *fraction + static_cast<double>(steps) * step / width);
}

bool inline_dropdown_searchable(const InputSchema& input) noexcept {
    return input.options.size() > 12u;
}

bool inline_dropdown_use_list(const InputSchema& input) noexcept {
    return inline_dropdown_searchable(input) || std::ranges::any_of(input.options,
        [](const auto& option) { return !option.description.empty(); });
}

const DropdownOption* find_dropdown_option(
    const InputSchema& input,
    const JsonValue& value
) noexcept {
    for (const auto& opt : input.options) {
        if (opt.value == value) {
            return &opt;
        }
    }
    return nullptr;
}

const DropdownOption* inline_dropdown_display_option(const InputSchema& input, const JsonValue* effective) noexcept {
    if (input.options.empty()) return nullptr;
    // Stock's input wrapper substitutes the declared default, then DropDown falls back to index zero.
    const auto* option = effective ? find_dropdown_option(input, *effective) : nullptr;
    if (!option && is_unavailable_registry_method(input, effective)) return nullptr;
    if (!option && input.has_default) option = find_dropdown_option(input, input.default_value);
    return option ? option : &input.options.front();
}

std::string_view inline_dropdown_display_label(const InputSchema& input, const JsonValue* effective) noexcept {
    if (const auto* option = inline_dropdown_display_option(input, effective)) return option->label;
    if (is_unavailable_registry_method(input, effective)) return effective->as_string();
    return {};
}

std::optional<JsonValue> dropdown_option_value_at(
    const InputSchema& input,
    size_t option_index
) {
    if (option_index >= input.options.size()) {
        return std::nullopt;
    }
    return input.options[option_index].value;
}

bool is_unavailable_registry_method(const InputSchema& input, const JsonValue* value) noexcept {
    return input.registry_method && value && value->is_string() && !value->as_string().empty()
        && !find_dropdown_option(input, *value);
}

bool file_matches_input_extensions(
    const InputSchema& input,
    std::string_view utf8_path
) {
    if (utf8_path.empty()) return false;
    if (input.filetypes.empty()) return true;

    const std::string lower_path = to_lower_ascii(utf8_path);
    const size_t slash = lower_path.find_last_of("/\\");
    const size_t dot = lower_path.rfind('.');
    const size_t name_start = slash == std::string::npos ? 0u : slash + 1u;
    if (dot == std::string::npos || dot <= name_start) {
        for (const auto& ext : input.filetypes) {
            if (ext == "*" || ext == ".*") return true;
        }
        return false;
    }
    const std::string_view actual_ext = std::string_view(lower_path).substr(dot);
    for (const auto& ext : input.filetypes) {
        if (ext == "*" || ext == ".*") return true;
        std::string norm = to_lower_ascii(ext);
        if (!norm.empty() && norm.front() != '.') {
            norm.insert(norm.begin(), '.');
        }
        if (actual_ext == norm) {
            return true;
        }
    }
    return false;
}

bool is_color_channel_count_allowed(const InputSchema& input, int channels) noexcept {
    if (channels != 1 && channels != 3 && channels != 4) {
        return false;
    }
    if (input.color_channels.empty()) {
        return true;
    }
    return std::find(input.color_channels.begin(), input.color_channels.end(), channels) != input.color_channels.end();
}

JsonValue build_default_input_data(const NodeSchema& schema) {
    JsonValue data = JsonValue::make_object();
    for (const auto& inp : schema.inputs) {
        if (inp.has_default && !inp.default_value.is_null()) {
            data.set(std::to_string(inp.id), inp.default_value);
        }
    }
    return data;
}

InputValueValidation validate_and_canonicalize_input_value(
    const InputSchema& input,
    const std::optional<JsonValue>& value
) {
    const InputEditorKind kind = classify_input_kind(input.kind);
    const std::string input_name = input.label.empty() ? ("Input " + std::to_string(input.id)) : input.label;

    if (!is_value_editable_kind(kind)) {
        return {false, false, {}, "Input '" + input_name + "' cannot be edited directly."};
    }

    // Clearing / unsetting the input value (null / empty optional).
    if (!value.has_value() || value->is_null()) {
        const bool can_clear = input.optional
            || kind == InputEditorKind::File
            || kind == InputEditorKind::Directory
            || (kind == InputEditorKind::Text && !input.has_default && !input.allow_empty_string);
        if (!can_clear) {
            return {false, false, {}, "Input '" + input_name + "' requires a value and cannot be cleared."};
        }
        return {true, true, JsonValue(nullptr), {}};
    }

    const JsonValue& v = *value;
    switch (kind) {
        case InputEditorKind::Number:
        case InputEditorKind::Slider:
        case InputEditorKind::VideoSeek: {
            if (!v.is_number()) {
                return {false, false, {}, "Input '" + input_name + "' requires a numeric value."};
            }
            const double raw = v.as_number();
            if (!std::isfinite(raw)) {
                return {false, false, {}, "Input '" + input_name + "' requires a finite number."};
            }
            if (input.min_value.has_value() && std::isfinite(*input.min_value) && raw < *input.min_value) {
                return {
                    false,
                    false,
                    {},
                    "Value " + format_js_number(raw) + " is below minimum "
                        + format_js_number(*input.min_value) + " for '" + input_name + "'."
                };
            }
            if (input.max_value.has_value() && std::isfinite(*input.max_value) && raw > *input.max_value) {
                return {
                    false,
                    false,
                    {},
                    "Value " + format_js_number(raw) + " is above maximum "
                        + format_js_number(*input.max_value) + " for '" + input_name + "'."
                };
            }
            if (kind == InputEditorKind::VideoSeek && !input.min_value.has_value() && raw < 0.0) {
                return {false, false, {}, "Frame number cannot be negative for '" + input_name + "'."};
            }
            const double canonical = clamp_number_for_input(input, raw);
            return {true, false, JsonValue(canonical), {}};
        }
        case InputEditorKind::Dropdown: {
            if (!v.is_string() && !(v.is_number() && std::isfinite(v.as_number()))) {
                return {false, false, {}, "Dropdown '" + input_name + "' requires a string or finite number option value."};
            }
            JsonValue normalized = v.is_number() ? JsonValue(normalize_zero(v.as_number())) : v;
            if (!input.options.empty()) {
                if (!find_dropdown_option(input, normalized)) {
                    return {
                        false,
                        false,
                        {},
                        "Value " + normalized.stringify_js() + " is not a valid option for '" + input_name + "'."
                    };
                }
            } else if (input.has_default && !input.default_value.is_null()
                && normalized.kind() != input.default_value.kind()) {
                return {
                    false,
                    false,
                    {},
                    "Dropdown '" + input_name + "' option value type does not match its schema value type."
                };
            }
            return {true, false, std::move(normalized), {}};
        }
        case InputEditorKind::Text: {
            if (!v.is_string()) {
                return {false, false, {}, "Input '" + input_name + "' requires a string value."};
            }
            const std::string& s = v.as_string();
            if (!is_valid_utf8(s)) {
                return {false, false, {}, "Input '" + input_name + "' contains invalid UTF-8 bytes."};
            }
            if (s.find('\0') != std::string::npos) {
                return {false, false, {}, "Input '" + input_name + "' cannot contain NUL characters."};
            }
            if (s.empty() && !input.allow_empty_string) {
                return {false, false, {}, "Input '" + input_name + "' does not allow an empty string."};
            }
            const size_t cp_len = utf8_codepoint_count(s);
            if (input.min_length.has_value() && cp_len < *input.min_length) {
                return {
                    false,
                    false,
                    {},
                    "Input '" + input_name + "' must be at least " + std::to_string(*input.min_length) + " characters."
                };
            }
            if (input.max_length.has_value() && cp_len > *input.max_length) {
                return {
                    false,
                    false,
                    {},
                    "Input '" + input_name + "' must be at most " + std::to_string(*input.max_length) + " characters."
                };
            }
            if (!input.invalid_pattern.empty()) {
                std::string bad;
                if (matches_invalid_pattern(s, input.invalid_pattern, bad)) {
                    return {
                        false,
                        false,
                        {},
                        "Input '" + input_name + "' contains a disallowed character."
                    };
                }
            }
            return {true, false, v, {}};
        }
        case InputEditorKind::File:
        case InputEditorKind::Directory: {
            if (!v.is_string()) {
                return {false, false, {}, "Input '" + input_name + "' requires a UTF-8 path string."};
            }
            const std::string& path = v.as_string();
            if (path.empty()) {
                return {false, false, {}, "Path for '" + input_name + "' cannot be empty (clear the input instead)."};
            }
            if (!is_valid_utf8(path)) {
                return {false, false, {}, "Path for '" + input_name + "' contains invalid UTF-8 bytes."};
            }
            for (unsigned char c : path) {
                if (c < 0x20u) {
                    return {false, false, {}, "Path for '" + input_name + "' cannot contain control characters."};
                }
            }
            return {true, false, v, {}};
        }
        case InputEditorKind::Color: {
            if (!v.is_string()) {
                return {false, false, {}, "Color input '" + input_name + "' requires a ColorJson string."};
            }
            const auto parsed = ColorValue::from_color_json_string(v.as_string());
            if (!parsed.has_value()) {
                return {false, false, {}, "Color input '" + input_name + "' received invalid ColorJson."};
            }
            if (!is_color_channel_count_allowed(input, parsed->channel_count())) {
                return {
                    false,
                    false,
                    {},
                    "Color input '" + input_name + "' does not support "
                        + std::to_string(parsed->channel_count()) + "-channel colors."
                };
            }
            return {true, false, JsonValue(parsed->to_color_json_string()), {}};
        }
        case InputEditorKind::Generic:
        case InputEditorKind::StaticValue:
            break;
    }
    return {false, false, {}, "Input '" + input_name + "' cannot be edited directly."};
}

std::string format_input_value_display(const InputSchema& input, const JsonValue& value) {
    if (value.is_null()) return {};
    const InputEditorKind kind = classify_input_kind(input.kind);
    switch (kind) {
        case InputEditorKind::Number:
        case InputEditorKind::Slider:
        case InputEditorKind::VideoSeek: {
            if (!value.is_number()) return {};
            std::string s = format_number_for_input(input, value.as_number());
            if (!input.unit.empty()) {
                s += input.unit;
            }
            return s;
        }
        case InputEditorKind::Dropdown: {
            if (const DropdownOption* opt = find_dropdown_option(input, value)) {
                if (!opt->label.empty()) return opt->label;
            }
            if (value.is_string()) return value.as_string();
            if (value.is_number()) return format_js_number(value.as_number());
            return {};
        }
        case InputEditorKind::Text:
            return value.is_string() ? value.as_string() : std::string{};
        case InputEditorKind::File:
        case InputEditorKind::Directory:
            return value.is_string() ? basename_utf8(value.as_string()) : std::string{};
        case InputEditorKind::Color: {
            if (!value.is_string()) return {};
            if (const auto c = ColorValue::from_color_json_string(value.as_string()); c.has_value()) {
                if (c->kind == ColorKind::Grayscale) {
                    return "Gray " + c->to_hex_string();
                }
                return c->to_hex_string();
            }
            return value.as_string();
        }
        case InputEditorKind::Generic:
        case InputEditorKind::StaticValue:
            return {};
    }
    return {};
}

const JsonValue* resolve_effective_input_value(
    const NodeSchema& schema,
    const JsonValue& input_data,
    int input_id
) noexcept {
    return resolve_effective_input_json(schema, input_data, input_id);
}

InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const int* connected_input_ids,
    size_t connected_input_count
) {
    if (schema.precomputed_ready) {
        int guard[64]{};
        size_t guard_count = 0;
        return eval_condition_precomputed(
            condition, schema, input_data, connected_input_ids, connected_input_count, guard, guard_count, 0
        );
    }
    std::unordered_set<int> connected_set;
    connected_set.reserve(connected_input_count);
    for (size_t i = 0; i < connected_input_count; ++i) {
        connected_set.insert(connected_input_ids[i]);
    }
    std::unordered_map<int, InputGroupContext> group_ctx;
    std::vector<const InputCondition*> cond_stack;
    collect_group_contexts(schema.group_layout, cond_stack, false, group_ctx);
    std::unordered_set<int> enum_guard;
    return eval_condition_fallback(condition, schema, input_data, connected_set, group_ctx, enum_guard, 0);
}

InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    ConnectionTypes& types,
    size_t node_index
) {
    const GraphConditionInputs graph{types, node_index};
    if (schema.precomputed_ready) {
        int guard[64]{};
        size_t guard_count = 0;
        return eval_condition_precomputed(condition, schema, input_data, nullptr, 0u, guard, guard_count, 0, &graph);
    }
    std::unordered_set<int> connected_set;
    std::unordered_map<int, InputGroupContext> group_ctx;
    std::vector<const InputCondition*> cond_stack;
    collect_group_contexts(schema.group_layout, cond_stack, false, group_ctx);
    std::unordered_set<int> enum_guard;
    return eval_condition_fallback(condition, schema, input_data, connected_set, group_ctx, enum_guard, 0, &graph);
}

InputConditionState evaluate_input_condition_state(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const std::unordered_set<int>& connected_inputs
) {
    if (schema.precomputed_ready) {
        if (connected_inputs.size() <= 64u) {
            int buf[64]{};
            size_t n = 0;
            for (int id : connected_inputs) {
                buf[n++] = id;
            }
            return evaluate_input_condition_state(condition, schema, input_data, buf, n);
        }
        std::vector<int> ids(connected_inputs.begin(), connected_inputs.end());
        return evaluate_input_condition_state(condition, schema, input_data, ids.data(), ids.size());
    }
    std::unordered_map<int, InputGroupContext> group_ctx;
    std::vector<const InputCondition*> cond_stack;
    collect_group_contexts(schema.group_layout, cond_stack, false, group_ctx);
    std::unordered_set<int> enum_guard;
    return eval_condition_fallback(condition, schema, input_data, connected_inputs, group_ctx, enum_guard, 0);
}

bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const int* connected_input_ids,
    size_t connected_input_count
) {
    return evaluate_input_condition_state(
        condition, schema, input_data, connected_input_ids, connected_input_count
    ) != InputConditionState::Inactive;
}

bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    const std::unordered_set<int>& connected_inputs
) {
    return evaluate_input_condition_state(
        condition, schema, input_data, connected_inputs
    ) != InputConditionState::Inactive;
}

bool evaluate_input_condition(
    const InputCondition& condition,
    const NodeSchema& schema,
    const JsonValue& input_data,
    ConnectionTypes& types,
    size_t node_index
) {
    return evaluate_input_condition_state(
        condition, schema, input_data, types, node_index
    ) != InputConditionState::Inactive;
}

namespace {

// Small-buffer incoming-edge collector to keep compact inspector queries allocation-free
// for ordinary nodes (<= 16 incoming edges).
struct NodeIncomingEdges {
    static constexpr size_t kInlineCap = 16;
    std::pair<int, const EdgeRecord*> inline_ports[kInlineCap]{};
    int inline_ids[kInlineCap]{};
    size_t inline_count = 0;
    std::vector<std::pair<int, const EdgeRecord*>> heap_ports;
    std::vector<int> heap_ids;

    void add_unique(int input_id, const EdgeRecord* edge) {
        if (find(input_id) != nullptr) return;
        if (heap_ids.empty() && inline_count < kInlineCap) {
            inline_ports[inline_count] = {input_id, edge};
            inline_ids[inline_count] = input_id;
            ++inline_count;
            return;
        }
        if (heap_ids.empty()) {
            heap_ports.reserve(inline_count * 2u);
            heap_ids.reserve(inline_count * 2u);
            for (size_t i = 0; i < inline_count; ++i) {
                heap_ports.push_back(inline_ports[i]);
                heap_ids.push_back(inline_ids[i]);
            }
        }
        heap_ports.emplace_back(input_id, edge);
        heap_ids.push_back(input_id);
    }

    const EdgeRecord* find(int input_id) const noexcept {
        if (heap_ids.empty()) {
            for (size_t i = 0; i < inline_count; ++i) {
                if (inline_ports[i].first == input_id) return inline_ports[i].second;
            }
            return nullptr;
        }
        for (const auto& [pid, edge] : heap_ports) {
            if (pid == input_id) return edge;
        }
        return nullptr;
    }

    const int* id_data() const noexcept {
        return heap_ids.empty() ? inline_ids : heap_ids.data();
    }

    size_t id_count() const noexcept {
        return heap_ids.empty() ? inline_count : heap_ids.size();
    }
};

void collect_incoming_from_edges(
    const std::vector<EdgeRecord>& edges,
    std::string_view node_id,
    NodeIncomingEdges& out
) {
    for (const auto& e : edges) {
        if (e.target == node_id) {
            out.add_unique(e.target_input_id, &e);
        }
    }
}

void collect_incoming_from_store(
    const GraphStore& store,
    size_t node_index,
    NodeIncomingEdges& out
) {
    const GraphTopologyIndex& topo = store.topology_index();
    const uint32_t begin = topo.in_offset[node_index];
    const uint32_t end = topo.in_offset[node_index + 1u];
    const auto& edges = store.edges();
    for (uint32_t k = begin; k < end; ++k) {
        const EdgeRecord& e = edges[topo.in_edges[k]];
        out.add_unique(e.target_input_id, &e);
    }
}

const JsonValue* find_saved_input_json(
    const NodeSchema* schema,
    const JsonValue& input_data,
    size_t schema_index,
    int input_id
) noexcept {
    if (schema && schema->precomputed_ready && schema_index < schema->input_id_keys.size()) {
        if (const JsonValue* saved = input_data.find(schema->input_id_keys[schema_index]);
            saved && !saved->is_null()) {
            return saved;
        }
        return nullptr;
    }
    char buf[24]{};
    const auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), input_id);
    if (ec != std::errc{}) return nullptr;
    if (const JsonValue* saved = input_data.find(std::string_view(buf, static_cast<size_t>(ptr - buf)));
        saved && !saved->is_null()) {
        return saved;
    }
    return nullptr;
}

InputConditionState evaluate_layout_entry_condition_precomputed(
    const NodeSchema& schema,
    const PrecomputedInputLayout& entry,
    const JsonValue& input_data,
    const int* connected_ids,
    size_t connected_count,
    int* enum_guard,
    const GraphConditionInputs* graph = nullptr
) {
    InputConditionState state = InputConditionState::Active;
    if (entry.cond_count > 0u) {
        const uint32_t end = entry.cond_begin + entry.cond_count;
        for (uint32_t ci = entry.cond_begin; ci < end; ++ci) {
            const auto& fc = schema.flattened_conditions[ci];
            if (!fc.from_conditional_group) continue;
            size_t guard_count = 0;
            const InputConditionState r = eval_condition_precomputed(
                fc.condition, schema, input_data, connected_ids, connected_count, enum_guard, guard_count, 0, graph
            );
            if (r == InputConditionState::Inactive) {
                return InputConditionState::Inactive;
            }
            if (r == InputConditionState::RuntimeUnknown) {
                state = InputConditionState::RuntimeUnknown;
            }
        }
    }
    return state;
}

bool schema_may_evaluate_conditions(const NodeSchema* schema) noexcept {
    if (!schema) return false;
    if (schema->has_any_conditions || (!schema->precomputed_ready && !schema->group_layout.empty())) {
        return true;
    }
    for (const auto& inp : schema->inputs) {
        for (const auto& opt : inp.options) {
            if (opt.condition.has_value()) return true;
        }
    }
    return false;
}

void populate_slot_common_fields(
    NodeInputSlotInfo& slot,
    const NodeRecord& node,
    const NodeSchema& schema,
    const InputSchema& inp,
    size_t schema_idx,
    size_t layout_idx,
    const NodeIncomingEdges& incoming
) {
    slot.input_id = inp.id;
    slot.schema_index = schema_idx;
    slot.layout_order = layout_idx;
    slot.label = inp.label;
    slot.description = inp.description;
    slot.kind = classify_input_kind(inp.kind);
    slot.raw_kind = inp.kind;
    slot.label_style = inp.label_style;
    slot.optional = inp.optional;
    slot.has_handle = inp.has_handle;
    slot.value_editable_kind = is_value_editable_kind(slot.kind);
    slot.is_locked = node.is_locked;
    slot.fused_output_id = inp.fused_output_id;

    if (const EdgeRecord* e = incoming.find(inp.id)) {
        slot.is_connected = true;
        slot.connected_edge_id = e->id;
        slot.connected_source_node_id = e->source;
        slot.connected_source_output_id = e->source_output_id;
    }
    slot.editable = slot.value_editable_kind && !slot.is_locked && !slot.is_connected;

    if (const JsonValue* saved = find_saved_input_json(&schema, node.input_data, schema_idx, inp.id)) {
        slot.has_explicit_value = true;
        slot.explicit_value = *saved;
    }
    if (inp.has_default && !inp.default_value.is_null()) {
        slot.has_default = true;
        slot.default_value = inp.default_value;
    }
    if (slot.has_explicit_value) {
        slot.has_effective_value = true;
        slot.effective_value = slot.explicit_value;
    } else if (slot.has_default) {
        slot.has_effective_value = true;
        slot.effective_value = slot.default_value;
    }
    if (slot.has_effective_value) {
        slot.display_value = format_input_value_display(inp, slot.effective_value);
    }

    slot.min_value = inp.min_value;
    slot.max_value = inp.max_value;
    slot.precision = inp.precision;
    slot.controls_step = inp.controls_step;
    slot.slider_step = inp.slider_step;
    slot.unit = inp.unit;
    slot.hide_trailing_zeros = inp.hide_trailing_zeros;
    slot.slider_scale = inp.slider_scale;
    slot.end_min_label = inp.end_min_label;
    slot.end_max_label = inp.end_max_label;

    slot.multiline = inp.multiline;
    slot.min_length = inp.min_length;
    slot.max_length = inp.max_length;
    slot.placeholder = inp.placeholder;
    slot.allow_empty_string = inp.allow_empty_string;
    slot.invalid_pattern = inp.invalid_pattern;

    slot.preferred_style = inp.preferred_style;
    slot.options = inp.options;
    slot.dropdown_groups = inp.dropdown_groups;

    slot.file_kind = inp.file_kind;
    slot.filetypes = inp.filetypes;
    slot.primary_input = inp.primary_input;

    slot.allowed_color_channels = inp.color_channels;
}

NodeSelectedInputState build_selected_input_from_schema(
    const NodeRecord& node,
    const NodeSchema& schema,
    size_t schema_idx,
    const NodeIncomingEdges& incoming,
    InputConditionState cond_state,
    const std::unordered_set<int>* fallback_connected,
    const std::unordered_map<int, InputGroupContext>* fallback_ctx,
    const GraphConditionInputs* graph = nullptr
) {
    const InputSchema& inp = schema.inputs[schema_idx];
    NodeSelectedInputState st;
    st.input_id = inp.id;
    st.schema_index = schema_idx;
    st.label = inp.label;
    st.raw_kind = inp.kind;
    st.kind = classify_input_kind(inp.kind);
    st.has_schema = true;
    st.optional = inp.optional;
    st.has_handle = inp.has_handle;
    st.value_editable_kind = is_value_editable_kind(st.kind);
    st.is_locked = node.is_locked;
    st.condition_state = cond_state;
    st.conditionally_active = (cond_state != InputConditionState::Inactive);

    if (const EdgeRecord* e = incoming.find(inp.id)) {
        st.is_connected = true;
        st.connected_edge_id = e->id;
        st.connected_source_node_id = e->source;
        st.connected_source_output_id = e->source_output_id;
    }
    st.editable = st.value_editable_kind && !st.is_locked && !st.is_connected;

    const JsonValue* saved = find_saved_input_json(&schema, node.input_data, schema_idx, inp.id);
    st.has_explicit_value = (saved != nullptr);
    st.has_default = inp.has_default && !inp.default_value.is_null();
    const JsonValue* eff = saved ? saved : (st.has_default ? &inp.default_value : nullptr);
    if (eff) {
        st.has_effective_value = true;
        st.effective_value = *eff;
        st.display_value = format_input_value_display(inp, *eff);
    }

    if (st.kind == InputEditorKind::Dropdown && !inp.options.empty()) {
        st.option_active.reserve(inp.options.size());
        if (schema.precomputed_ready) {
            int enum_guard[64]{};
            for (const auto& opt : inp.options) {
                if (opt.condition.has_value()) {
                    size_t guard_count = 0;
                    const InputConditionState r = eval_condition_precomputed(
                        *opt.condition, schema, node.input_data,
                        incoming.id_data(), incoming.id_count(),
                        enum_guard, guard_count, 0, graph
                    );
                    st.option_active.push_back(r != InputConditionState::Inactive);
                } else {
                    st.option_active.push_back(true);
                }
            }
        } else if (fallback_connected && fallback_ctx) {
            for (const auto& opt : inp.options) {
                if (opt.condition.has_value()) {
                    std::unordered_set<int> enum_guard;
                    const InputConditionState r = eval_condition_fallback(
                        *opt.condition, schema, node.input_data,
                        *fallback_connected, *fallback_ctx, enum_guard, 0, graph
                    );
                    st.option_active.push_back(r != InputConditionState::Inactive);
                } else {
                    st.option_active.push_back(true);
                }
            }
        } else {
            std::unordered_set<int> conn_set(incoming.id_data(), incoming.id_data() + incoming.id_count());
            std::unordered_map<int, InputGroupContext> group_ctx;
            std::vector<const InputCondition*> cond_stack;
            collect_group_contexts(schema.group_layout, cond_stack, false, group_ctx);
            for (const auto& opt : inp.options) {
                if (opt.condition.has_value()) {
                    std::unordered_set<int> enum_guard;
                    const InputConditionState r = eval_condition_fallback(
                        *opt.condition, schema, node.input_data,
                        conn_set, group_ctx, enum_guard, 0, graph
                    );
                    st.option_active.push_back(r != InputConditionState::Inactive);
                } else {
                    st.option_active.push_back(true);
                }
            }
        }
    }
    return st;
}

NodeSelectedInputState build_selected_input_unknown_schema(
    const NodeRecord& node,
    int input_id,
    size_t fallback_index,
    const NodeIncomingEdges& incoming
) {
    NodeSelectedInputState st;
    st.input_id = input_id;
    st.schema_index = fallback_index;
    st.label = "Input " + std::to_string(input_id);
    st.raw_kind = "generic";
    st.kind = InputEditorKind::Generic;
    st.has_schema = false;
    st.is_locked = node.is_locked;
    if (const EdgeRecord* e = incoming.find(input_id)) {
        st.is_connected = true;
        st.connected_edge_id = e->id;
        st.connected_source_node_id = e->source;
        st.connected_source_output_id = e->source_output_id;
    }
    if (const JsonValue* saved = find_saved_input_json(nullptr, node.input_data, 0, input_id)) {
        st.has_explicit_value = true;
        st.has_effective_value = true;
        st.effective_value = *saved;
        st.display_value = saved->is_string() ? saved->as_string() : saved->stringify_js();
    }
    return st;
}

std::vector<int> collect_unknown_schema_input_ids(
    const NodeRecord& node,
    const NodeIncomingEdges& incoming
) {
    std::vector<int> ids(incoming.id_data(), incoming.id_data() + incoming.id_count());
    if (node.input_data.is_object()) {
        for (const auto& [k, v] : node.input_data.as_object()) {
            (void)v;
            int pid = 0;
            const auto res = std::from_chars(k.data(), k.data() + k.size(), pid);
            if (res.ec == std::errc{} && res.ptr == k.data() + k.size()
                && std::find(ids.begin(), ids.end(), pid) == ids.end()) {
                ids.push_back(pid);
            }
        }
    }
    std::sort(ids.begin(), ids.end());
    return ids;
}

NodeInspectorProjection project_node_inspector_impl(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const NodeIncomingEdges& incoming,
    const NodeInspectorProjectionOptions& opts,
    const GraphConditionInputs* graph = nullptr
) {
    NodeInspectorProjection proj;
    proj.showing_inactive = opts.include_inactive;

    const NodeSchema* schema = catalog.find(node.schema_id);
    if (schema) {
        auto push_visible_row = [&](const InputSchema& inp, size_t schema_idx, size_t layout_idx, bool is_conn, InputConditionState cond_state) {
            NodeInputRowSummary row;
            row.input_id = inp.id;
            row.schema_index = schema_idx;
            row.layout_order = layout_idx;
            row.label = inp.label;
            row.kind = classify_input_kind(inp.kind);
            row.optional = inp.optional;
            row.has_handle = inp.has_handle;
            row.is_connected = is_conn;
            row.is_locked = node.is_locked;
            row.editable = is_value_editable_kind(row.kind) && !row.is_locked && !is_conn;
            row.condition_state = cond_state;
            row.conditionally_active = (cond_state != InputConditionState::Inactive);
            if (!is_conn) {
                const JsonValue* saved = find_saved_input_json(schema, node.input_data, schema_idx, inp.id);
                const JsonValue* eff = saved ? saved : ((inp.has_default && !inp.default_value.is_null()) ? &inp.default_value : nullptr);
                if (eff) {
                    row.has_effective_value = true;
                    row.display_value = format_input_value_display(inp, *eff);
                }
            }
            proj.rows.push_back(std::move(row));
        };

        if (schema->precomputed_ready) {
            const size_t total = schema->cached_input_layout.size();
            proj.total_input_count = total;
            proj.rows.reserve(opts.include_inactive ? total : std::min<size_t>(total, 16u));

            int enum_guard[64]{};
            for (size_t layout_idx = 0; layout_idx < total; ++layout_idx) {
                const auto& entry = schema->cached_input_layout[layout_idx];
                const InputSchema& inp = schema->inputs[entry.input_index];
                const bool is_conn = (incoming.find(inp.id) != nullptr);
                const InputConditionState cond_state = evaluate_layout_entry_condition_precomputed(
                    *schema, entry, node.input_data, incoming.id_data(), incoming.id_count(), enum_guard, graph
                );
                if (cond_state == InputConditionState::Inactive) {
                    if (is_conn) {
                        ++proj.connected_inactive_count;
                    } else {
                        ++proj.inactive_unconnected_count;
                        if (!opts.include_inactive) {
                            ++proj.hidden_input_count;
                            continue;
                        }
                    }
                } else {
                    ++proj.active_input_count;
                }
                push_visible_row(inp, entry.input_index, layout_idx, is_conn, cond_state);
            }

            const NodeInputRowSummary* selected_row = nullptr;
            if (opts.preferred_selected_input_id >= 0) {
                for (const auto& r : proj.rows) {
                    if (r.input_id == opts.preferred_selected_input_id) {
                        selected_row = &r;
                        break;
                    }
                }
            }
            if (!selected_row && !proj.rows.empty()) {
                selected_row = &proj.rows[0];
            }
            if (selected_row) {
                proj.resolved_selected_input_id = selected_row->input_id;
                proj.selected_input = build_selected_input_from_schema(
                    node, *schema, selected_row->schema_index, incoming,
                    selected_row->condition_state, nullptr, nullptr, graph
                );
            }
            return proj;
        }

        // Fallback for unfinalized hand-constructed NodeSchema instances.
        std::unordered_set<int> conn_set(incoming.id_data(), incoming.id_data() + incoming.id_count());
        std::unordered_map<int, InputGroupContext> group_ctx;
        std::vector<const InputCondition*> cond_stack;
        collect_group_contexts(schema->group_layout, cond_stack, false, group_ctx);

        const std::vector<int> ordered_ids = schema->ordered_input_ids();
        proj.total_input_count = ordered_ids.size();
        proj.rows.reserve(opts.include_inactive ? ordered_ids.size() : std::min<size_t>(ordered_ids.size(), 16u));

        for (size_t layout_idx = 0; layout_idx < ordered_ids.size(); ++layout_idx) {
            const auto schema_idx = schema->find_input_index(ordered_ids[layout_idx]);
            if (!schema_idx.has_value()) continue;
            const InputSchema& inp = schema->inputs[*schema_idx];
            const bool is_conn = conn_set.contains(inp.id);

            InputConditionState cond_state = InputConditionState::Active;
            if (const auto ctx_it = group_ctx.find(inp.id); ctx_it != group_ctx.end()) {
                std::unordered_set<int> enum_guard;
                for (const InputCondition* cond : ctx_it->second.conditions) {
                    const InputConditionState r = eval_condition_fallback(
                        *cond, *schema, node.input_data, conn_set, group_ctx, enum_guard, 0, graph
                    );
                    if (r == InputConditionState::Inactive) {
                        cond_state = InputConditionState::Inactive;
                        break;
                    }
                    if (r == InputConditionState::RuntimeUnknown) {
                        cond_state = InputConditionState::RuntimeUnknown;
                    }
                }
            }
            if (cond_state == InputConditionState::Inactive) {
                if (is_conn) {
                    ++proj.connected_inactive_count;
                } else {
                    ++proj.inactive_unconnected_count;
                    if (!opts.include_inactive) {
                        ++proj.hidden_input_count;
                        continue;
                    }
                }
            } else {
                ++proj.active_input_count;
            }
            push_visible_row(inp, *schema_idx, layout_idx, is_conn, cond_state);
        }

        const NodeInputRowSummary* selected_row = nullptr;
        if (opts.preferred_selected_input_id >= 0) {
            for (const auto& r : proj.rows) {
                if (r.input_id == opts.preferred_selected_input_id) {
                    selected_row = &r;
                    break;
                }
            }
        }
        if (!selected_row && !proj.rows.empty()) {
            selected_row = &proj.rows[0];
        }
        if (selected_row) {
            proj.resolved_selected_input_id = selected_row->input_id;
            proj.selected_input = build_selected_input_from_schema(
                node, *schema, selected_row->schema_index, incoming,
                selected_row->condition_state, &conn_set, &group_ctx, graph
            );
        }
        return proj;
    }

    // Fallback when catalog schema is absent: preserve all discovered edge/data IDs.
    const std::vector<int> ids = collect_unknown_schema_input_ids(node, incoming);
    proj.total_input_count = ids.size();
    proj.active_input_count = ids.size();
    proj.rows.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int pid = ids[i];
        NodeInputRowSummary row;
        row.input_id = pid;
        row.schema_index = i;
        row.layout_order = i;
        row.label = "Input " + std::to_string(pid);
        row.is_locked = node.is_locked;
        row.is_connected = (incoming.find(pid) != nullptr);
        if (!row.is_connected) {
            if (const JsonValue* saved = find_saved_input_json(nullptr, node.input_data, 0, pid)) {
                row.has_effective_value = true;
                row.display_value = saved->is_string() ? saved->as_string() : saved->stringify_js();
            }
        }
        proj.rows.push_back(std::move(row));
    }

    const NodeInputRowSummary* selected_row = nullptr;
    if (opts.preferred_selected_input_id >= 0) {
        for (const auto& r : proj.rows) {
            if (r.input_id == opts.preferred_selected_input_id) {
                selected_row = &r;
                break;
            }
        }
    }
    if (!selected_row && !proj.rows.empty()) {
        selected_row = &proj.rows[0];
    }
    if (selected_row) {
        proj.resolved_selected_input_id = selected_row->input_id;
        proj.selected_input = build_selected_input_unknown_schema(
            node, selected_row->input_id, selected_row->schema_index, incoming
        );
    }
    return proj;
}

std::optional<NodeSelectedInputState> inspect_selected_node_input_impl(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const NodeIncomingEdges& incoming,
    int input_id,
    const GraphConditionInputs* graph = nullptr
) {
    if (const NodeSchema* schema = catalog.find(node.schema_id)) {
        const auto schema_idx = schema->find_input_index(input_id);
        if (!schema_idx.has_value()) return std::nullopt;

        if (schema->precomputed_ready) {
            InputConditionState cond_state = InputConditionState::Active;
            if (*schema_idx < schema->input_to_layout_index.size()) {
                const int32_t layout_idx = schema->input_to_layout_index[*schema_idx];
                if (layout_idx >= 0 && static_cast<size_t>(layout_idx) < schema->cached_input_layout.size()) {
                    int enum_guard[64]{};
                    cond_state = evaluate_layout_entry_condition_precomputed(
                        *schema, schema->cached_input_layout[static_cast<size_t>(layout_idx)],
                        node.input_data, incoming.id_data(), incoming.id_count(), enum_guard, graph
                    );
                }
            }
            return build_selected_input_from_schema(
                node, *schema, *schema_idx, incoming, cond_state, nullptr, nullptr, graph
            );
        }

        std::unordered_set<int> conn_set(incoming.id_data(), incoming.id_data() + incoming.id_count());
        std::unordered_map<int, InputGroupContext> group_ctx;
        std::vector<const InputCondition*> cond_stack;
        collect_group_contexts(schema->group_layout, cond_stack, false, group_ctx);
        InputConditionState cond_state = InputConditionState::Active;
        if (const auto ctx_it = group_ctx.find(input_id); ctx_it != group_ctx.end()) {
            std::unordered_set<int> enum_guard;
            for (const InputCondition* cond : ctx_it->second.conditions) {
                const InputConditionState r = eval_condition_fallback(
                    *cond, *schema, node.input_data, conn_set, group_ctx, enum_guard, 0, graph
                );
                if (r == InputConditionState::Inactive) {
                    cond_state = InputConditionState::Inactive;
                    break;
                }
                if (r == InputConditionState::RuntimeUnknown) {
                    cond_state = InputConditionState::RuntimeUnknown;
                }
            }
        }
        return build_selected_input_from_schema(
            node, *schema, *schema_idx, incoming, cond_state, &conn_set, &group_ctx, graph
        );
    }

    const std::vector<int> ids = collect_unknown_schema_input_ids(node, incoming);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == input_id) {
            return build_selected_input_unknown_schema(node, input_id, i, incoming);
        }
    }
    return std::nullopt;
}

std::optional<NodeInputSlotInfo> inspect_node_input_single_impl(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const NodeIncomingEdges& incoming,
    int input_id,
    const GraphConditionInputs* graph = nullptr
) {
    if (const NodeSchema* schema = catalog.find(node.schema_id)) {
        const auto schema_idx = schema->find_input_index(input_id);
        if (!schema_idx.has_value()) return std::nullopt;
        const InputSchema& inp = schema->inputs[*schema_idx];

        NodeInputSlotInfo slot;
        size_t layout_idx = *schema_idx;
        if (schema->precomputed_ready) {
            bool has_layout_entry = false;
            if (*schema_idx < schema->input_to_layout_index.size() && schema->input_to_layout_index[*schema_idx] >= 0) {
                const size_t mapped = static_cast<size_t>(schema->input_to_layout_index[*schema_idx]);
                if (mapped < schema->cached_input_layout.size()) {
                    layout_idx = mapped;
                    has_layout_entry = true;
                }
            }
            populate_slot_common_fields(slot, node, *schema, inp, *schema_idx, layout_idx, incoming);
            int enum_guard[64]{};
            if (has_layout_entry) {
                const auto& entry = schema->cached_input_layout[layout_idx];
                slot.is_in_optional_list = entry.in_optional_list;
                slot.conditionally_active = evaluate_layout_entry_condition_precomputed(
                    *schema, entry, node.input_data, incoming.id_data(), incoming.id_count(), enum_guard, graph
                ) != InputConditionState::Inactive;
            }
            slot.option_active.reserve(inp.options.size());
            for (const auto& opt : inp.options) {
                if (opt.condition.has_value()) {
                    size_t guard_count = 0;
                    slot.option_active.push_back(eval_condition_precomputed(
                        *opt.condition, *schema, node.input_data,
                        incoming.id_data(), incoming.id_count(), enum_guard, guard_count, 0, graph
                    ) != InputConditionState::Inactive);
                } else {
                    slot.option_active.push_back(true);
                }
            }
            return slot;
        }

        const std::vector<int> ordered_ids = schema->ordered_input_ids();
        for (size_t i = 0; i < ordered_ids.size(); ++i) {
            if (ordered_ids[i] == input_id) {
                layout_idx = i;
                break;
            }
        }
        populate_slot_common_fields(slot, node, *schema, inp, *schema_idx, layout_idx, incoming);

        std::unordered_set<int> conn_set(incoming.id_data(), incoming.id_data() + incoming.id_count());
        std::unordered_map<int, InputGroupContext> group_ctx;
        std::vector<const InputCondition*> cond_stack;
        collect_group_contexts(schema->group_layout, cond_stack, false, group_ctx);
        if (const auto ctx_it = group_ctx.find(inp.id); ctx_it != group_ctx.end()) {
            slot.is_in_optional_list = ctx_it->second.in_optional_list;
            std::unordered_set<int> enum_guard;
            for (const InputCondition* cond : ctx_it->second.conditions) {
                if (eval_condition_fallback(
                        *cond, *schema, node.input_data, conn_set, group_ctx, enum_guard, 0, graph
                    ) == InputConditionState::Inactive) {
                    slot.conditionally_active = false;
                    break;
                }
            }
        }
        slot.option_active.reserve(inp.options.size());
        for (const auto& opt : inp.options) {
            if (opt.condition.has_value()) {
                std::unordered_set<int> enum_guard;
                slot.option_active.push_back(eval_condition_fallback(
                    *opt.condition, *schema, node.input_data, conn_set, group_ctx, enum_guard, 0, graph
                ) != InputConditionState::Inactive);
            } else {
                slot.option_active.push_back(true);
            }
        }
        return slot;
    }

    const std::vector<int> ids = collect_unknown_schema_input_ids(node, incoming);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] != input_id) continue;
        NodeInputSlotInfo slot;
        slot.input_id = input_id;
        slot.schema_index = i;
        slot.layout_order = i;
        slot.label = "Input " + std::to_string(input_id);
        slot.is_locked = node.is_locked;
        if (const EdgeRecord* e = incoming.find(input_id)) {
            slot.is_connected = true;
            slot.connected_edge_id = e->id;
            slot.connected_source_node_id = e->source;
            slot.connected_source_output_id = e->source_output_id;
        }
        if (const JsonValue* saved = find_saved_input_json(nullptr, node.input_data, 0, input_id)) {
            slot.has_explicit_value = true;
            slot.explicit_value = *saved;
            slot.has_effective_value = true;
            slot.effective_value = *saved;
            slot.display_value = saved->is_string() ? saved->as_string() : saved->stringify_js();
        }
        return slot;
    }
    return std::nullopt;
}

std::vector<NodeInputSlotInfo> inspect_node_inputs_impl(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const NodeIncomingEdges& incoming,
    const GraphConditionInputs* graph = nullptr
) {
    std::vector<NodeInputSlotInfo> result;
    const NodeSchema* schema = catalog.find(node.schema_id);
    if (schema) {
        if (schema->precomputed_ready) {
            result.reserve(schema->cached_input_layout.size());
            int enum_guard[64]{};
            for (size_t layout_idx = 0; layout_idx < schema->cached_input_layout.size(); ++layout_idx) {
                const auto& entry = schema->cached_input_layout[layout_idx];
                const InputSchema& inp = schema->inputs[entry.input_index];

                NodeInputSlotInfo slot;
                populate_slot_common_fields(slot, node, *schema, inp, entry.input_index, layout_idx, incoming);
                slot.is_in_optional_list = entry.in_optional_list;
                slot.conditionally_active = evaluate_layout_entry_condition_precomputed(
                    *schema, entry, node.input_data, incoming.id_data(), incoming.id_count(), enum_guard, graph
                ) != InputConditionState::Inactive;

                slot.option_active.reserve(inp.options.size());
                for (const auto& opt : inp.options) {
                    if (opt.condition.has_value()) {
                        size_t guard_count = 0;
                        slot.option_active.push_back(eval_condition_precomputed(
                            *opt.condition, *schema, node.input_data,
                            incoming.id_data(), incoming.id_count(),
                            enum_guard, guard_count, 0, graph
                        ) != InputConditionState::Inactive);
                    } else {
                        slot.option_active.push_back(true);
                    }
                }
                result.push_back(std::move(slot));
            }
            return result;
        }

        // Fallback for hand-constructed NodeSchema instances not finalized by SchemaCatalog.
        std::unordered_set<int> connected_inputs(incoming.id_data(), incoming.id_data() + incoming.id_count());
        std::unordered_map<int, InputGroupContext> group_ctx;
        std::vector<const InputCondition*> cond_stack;
        collect_group_contexts(schema->group_layout, cond_stack, false, group_ctx);

        const std::vector<int> ordered_ids = schema->ordered_input_ids();
        result.reserve(ordered_ids.size());

        for (size_t layout_idx = 0; layout_idx < ordered_ids.size(); ++layout_idx) {
            const int input_id = ordered_ids[layout_idx];
            const auto schema_idx = schema->find_input_index(input_id);
            if (!schema_idx.has_value()) continue;
            const InputSchema& inp = schema->inputs[*schema_idx];

            NodeInputSlotInfo slot;
            populate_slot_common_fields(slot, node, *schema, inp, *schema_idx, layout_idx, incoming);

            if (const auto ctx_it = group_ctx.find(inp.id); ctx_it != group_ctx.end()) {
                slot.is_in_optional_list = ctx_it->second.in_optional_list;
                std::unordered_set<int> enum_guard;
                for (const InputCondition* cond : ctx_it->second.conditions) {
                    if (eval_condition_fallback(
                            *cond, *schema, node.input_data, connected_inputs, group_ctx, enum_guard, 0, graph
                        ) == InputConditionState::Inactive) {
                        slot.conditionally_active = false;
                        break;
                    }
                }
            }

            slot.option_active.reserve(inp.options.size());
            for (const auto& opt : inp.options) {
                if (opt.condition.has_value()) {
                    std::unordered_set<int> enum_guard;
                    slot.option_active.push_back(eval_condition_fallback(
                        *opt.condition, *schema, node.input_data, connected_inputs, group_ctx, enum_guard, 0, graph
                    ) != InputConditionState::Inactive);
                } else {
                    slot.option_active.push_back(true);
                }
            }
            result.push_back(std::move(slot));
        }
        return result;
    }

    // Fallback when catalog schema is absent: report all known input IDs from edges + input_data.
    const std::vector<int> ids = collect_unknown_schema_input_ids(node, incoming);
    result.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int pid = ids[i];
        NodeInputSlotInfo slot;
        slot.input_id = pid;
        slot.schema_index = i;
        slot.layout_order = i;
        slot.label = "Input " + std::to_string(pid);
        slot.is_locked = node.is_locked;
        if (const EdgeRecord* e = incoming.find(pid)) {
            slot.is_connected = true;
            slot.connected_edge_id = e->id;
            slot.connected_source_node_id = e->source;
            slot.connected_source_output_id = e->source_output_id;
        }
        if (const JsonValue* saved = find_saved_input_json(nullptr, node.input_data, 0, pid)) {
            slot.has_explicit_value = true;
            slot.explicit_value = *saved;
            slot.has_effective_value = true;
            slot.effective_value = *saved;
            slot.display_value = saved->is_string() ? saved->as_string() : saved->stringify_js();
        }
        result.push_back(std::move(slot));
    }
    return result;
}

std::vector<NodeOutputSlotInfo> inspect_node_outputs_impl(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const std::vector<const EdgeRecord*>& outgoing_edges
) {
    std::vector<NodeOutputSlotInfo> result;
    if (const NodeSchema* schema = catalog.find(node.schema_id)) {
        result.reserve(schema->outputs.size());
        for (size_t i = 0; i < schema->outputs.size(); ++i) {
            const OutputSchema& out = schema->outputs[i];
            NodeOutputSlotInfo slot;
            slot.output_id = out.id;
            slot.schema_index = i;
            slot.label = out.label;
            slot.description = out.description;
            slot.kind = out.kind;
            slot.has_handle = out.has_handle;
            slot.passthrough_of = out.passthrough_of;
            for (const EdgeRecord* e : outgoing_edges) {
                if (e->source_output_id == out.id) {
                    slot.connected_edge_ids.push_back(e->id);
                }
            }
            result.push_back(std::move(slot));
        }
        return result;
    }

    std::vector<int> ids;
    for (const EdgeRecord* e : outgoing_edges) {
        if (std::find(ids.begin(), ids.end(), e->source_output_id) == ids.end()) {
            ids.push_back(e->source_output_id);
        }
    }
    std::sort(ids.begin(), ids.end());
    result.reserve(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        NodeOutputSlotInfo slot;
        slot.output_id = ids[i];
        slot.schema_index = i;
        slot.label = "Output " + std::to_string(ids[i]);
        for (const EdgeRecord* e : outgoing_edges) {
            if (e->source_output_id == ids[i]) {
                slot.connected_edge_ids.push_back(e->id);
            }
        }
        result.push_back(std::move(slot));
    }
    return result;
}

} // namespace

NodeInspectorConditionUpdate inspect_runtime_condition_changes(
    const GraphStore& store, const SchemaCatalog& catalog, std::string_view node_id,
    std::span<const NodeInputRowSummary> current_rows, const NodeSelectedInputState* selected_input) {
    const auto index = store.find_node_index(node_id);
    if (!index) return {};
    const auto& node = store.nodes()[*index];
    const auto* schema = catalog.find(node.schema_id);
    if (!schema || !schema->precomputed_ready) return {};

    const auto* input = selected_input ? schema->find_input(selected_input->input_id) : nullptr;
    // An enum option can inherit a type condition from the enum input's enclosing group.
    const bool check_options = input && input->has_option_conditions
        && (input->has_type_option_conditions || schema->has_type_input_conditions);
    if (!schema->has_type_input_conditions && !check_options) return {};
    const auto& topology = store.topology_index();
    if (topology.in_offset[*index] == topology.in_offset[*index + 1u]) return {};

    NodeIncomingEdges incoming;
    collect_incoming_from_store(store, *index, incoming);
    ConnectionTypes types(store, catalog);
    const GraphConditionInputs graph{types, *index};
    bool selected_condition_changed = false;

    if (schema->has_type_input_conditions) {
        int enum_guard[64]{};
        for (size_t layout = 0; layout < schema->cached_input_layout.size(); ++layout) {
            const auto& entry = schema->cached_input_layout[layout];
            if (entry.cond_count == 0u) continue;
            const auto state = evaluate_layout_entry_condition_precomputed(
                *schema, entry, node.input_data, incoming.id_data(), incoming.id_count(), enum_guard, &graph);
            const auto previous = std::ranges::lower_bound(current_rows, layout, {}, &NodeInputRowSummary::layout_order);
            const bool was_active = previous != current_rows.end() && previous->layout_order == layout
                && previous->conditionally_active;
            if (was_active != (state != InputConditionState::Inactive)) return {true, std::nullopt};
            if (selected_input && entry.input_id == selected_input->input_id) {
                selected_condition_changed = selected_input->condition_state != state;
            }
        }
    }
    if (selected_input && (check_options || selected_condition_changed)) {
        auto updated = inspect_selected_node_input_impl(node, catalog, incoming, selected_input->input_id, &graph);
        if (updated && (selected_condition_changed || updated->option_active != selected_input->option_active)) {
            return {false, std::move(updated)};
        }
    }
    return {};
}

NodeInspectorProjection project_node_inspector(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    const NodeInspectorProjectionOptions& options
) {
    const auto nidx = store.find_node_index(node_id);
    if (!nidx.has_value()) {
        NodeInspectorProjection empty;
        empty.showing_inactive = options.include_inactive;
        return empty;
    }
    const NodeRecord& node = store.nodes()[*nidx];
    NodeIncomingEdges incoming;
    collect_incoming_from_store(store, *nidx, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node.schema_id))) {
        ConnectionTypes types(store, catalog);
        const GraphConditionInputs graph{types, *nidx};
        return project_node_inspector_impl(node, catalog, incoming, options, &graph);
    }
    return project_node_inspector_impl(node, catalog, incoming, options);
}

NodeInspectorProjection project_node_inspector(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    const NodeInspectorProjectionOptions& options
) {
    const NodeRecord* node = find_node_by_id(nodes, node_id);
    if (!node) {
        NodeInspectorProjection empty;
        empty.showing_inactive = options.include_inactive;
        return empty;
    }
    NodeIncomingEdges incoming;
    collect_incoming_from_edges(edges, node->id, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node->schema_id))) {
        ConnectionTypes types(nodes, edges, catalog);
        const GraphConditionInputs graph{types, static_cast<size_t>(node - nodes.data())};
        return project_node_inspector_impl(*node, catalog, incoming, options, &graph);
    }
    return project_node_inspector_impl(*node, catalog, incoming, options);
}

std::optional<NodeSelectedInputState> inspect_selected_node_input(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
) {
    const auto nidx = store.find_node_index(node_id);
    if (!nidx.has_value()) return std::nullopt;
    const NodeRecord& node = store.nodes()[*nidx];
    NodeIncomingEdges incoming;
    collect_incoming_from_store(store, *nidx, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node.schema_id))) {
        ConnectionTypes types(store, catalog);
        const GraphConditionInputs graph{types, *nidx};
        return inspect_selected_node_input_impl(node, catalog, incoming, input_id, &graph);
    }
    return inspect_selected_node_input_impl(node, catalog, incoming, input_id);
}

std::optional<NodeSelectedInputState> inspect_selected_node_input(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
) {
    const NodeRecord* node = find_node_by_id(nodes, node_id);
    if (!node) return std::nullopt;
    NodeIncomingEdges incoming;
    collect_incoming_from_edges(edges, node->id, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node->schema_id))) {
        ConnectionTypes types(nodes, edges, catalog);
        const GraphConditionInputs graph{types, static_cast<size_t>(node - nodes.data())};
        return inspect_selected_node_input_impl(*node, catalog, incoming, input_id, &graph);
    }
    return inspect_selected_node_input_impl(*node, catalog, incoming, input_id);
}

std::vector<NodeInputSlotInfo> inspect_node_inputs(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id
) {
    const NodeRecord* node = find_node_by_id(nodes, node_id);
    if (!node) return {};

    NodeIncomingEdges incoming;
    collect_incoming_from_edges(edges, node->id, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node->schema_id))) {
        ConnectionTypes types(nodes, edges, catalog);
        const GraphConditionInputs graph{types, static_cast<size_t>(node - nodes.data())};
        return inspect_node_inputs_impl(*node, catalog, incoming, &graph);
    }
    return inspect_node_inputs_impl(*node, catalog, incoming);
}

std::vector<NodeInputSlotInfo> inspect_node_inputs(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id
) {
    const auto nidx = store.find_node_index(node_id);
    if (!nidx.has_value()) return {};

    const NodeRecord& node = store.nodes()[*nidx];
    NodeIncomingEdges incoming;
    collect_incoming_from_store(store, *nidx, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node.schema_id))) {
        ConnectionTypes types(store, catalog);
        const GraphConditionInputs graph{types, *nidx};
        return inspect_node_inputs_impl(node, catalog, incoming, &graph);
    }
    return inspect_node_inputs_impl(node, catalog, incoming);
}

std::optional<NodeInputSlotInfo> inspect_node_input(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
) {
    const NodeRecord* node = find_node_by_id(nodes, node_id);
    if (!node) return std::nullopt;
    NodeIncomingEdges incoming;
    collect_incoming_from_edges(edges, node->id, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node->schema_id))) {
        ConnectionTypes types(nodes, edges, catalog);
        const GraphConditionInputs graph{types, static_cast<size_t>(node - nodes.data())};
        return inspect_node_input_single_impl(*node, catalog, incoming, input_id, &graph);
    }
    return inspect_node_input_single_impl(*node, catalog, incoming, input_id);
}

std::optional<NodeInputSlotInfo> inspect_node_input(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id,
    int input_id
) {
    const auto nidx = store.find_node_index(node_id);
    if (!nidx.has_value()) return std::nullopt;
    const NodeRecord& node = store.nodes()[*nidx];
    NodeIncomingEdges incoming;
    collect_incoming_from_store(store, *nidx, incoming);
    if (schema_may_evaluate_conditions(catalog.find(node.schema_id))) {
        ConnectionTypes types(store, catalog);
        const GraphConditionInputs graph{types, *nidx};
        return inspect_node_input_single_impl(node, catalog, incoming, input_id, &graph);
    }
    return inspect_node_input_single_impl(node, catalog, incoming, input_id);
}

std::vector<NodeOutputSlotInfo> inspect_node_outputs(
    const std::vector<NodeRecord>& nodes,
    const std::vector<EdgeRecord>& edges,
    const SchemaCatalog& catalog,
    std::string_view node_id
) {
    const NodeRecord* node = find_node_by_id(nodes, node_id);
    if (!node) return {};

    std::vector<const EdgeRecord*> outgoing;
    for (const auto& e : edges) {
        if (e.source == node->id) {
            outgoing.push_back(&e);
        }
    }
    return inspect_node_outputs_impl(*node, catalog, outgoing);
}

std::vector<NodeOutputSlotInfo> inspect_node_outputs(
    const GraphStore& store,
    const SchemaCatalog& catalog,
    std::string_view node_id
) {
    const auto nidx = store.find_node_index(node_id);
    if (!nidx.has_value()) return {};

    const NodeRecord& node = store.nodes()[*nidx];
    const GraphTopologyIndex& topo = store.topology_index();
    const uint32_t begin = topo.out_offset[*nidx];
    const uint32_t end = topo.out_offset[*nidx + 1u];

    std::vector<const EdgeRecord*> outgoing;
    outgoing.reserve(end - begin);
    const auto& edges = store.edges();
    for (uint32_t k = begin; k < end; ++k) {
        outgoing.push_back(&edges[topo.out_edges[k]]);
    }
    return inspect_node_outputs_impl(node, catalog, outgoing);
}

} // namespace cn::app
