#include "core/schema_catalog.hpp"
#include "core/app_log.hpp"
#include "core/navi/catalog_functions.hpp"

#include <mutex>

#include "core/hash_base64.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <unordered_map>
#include <unordered_set>

namespace cn::app {
namespace {

constexpr int kMaxSchemaNestingDepth = 64;
constexpr int kMaxTypeExprDepth = 16;

constexpr int kVapourSynthMethodInput = 1;

bool has_vapoursynth_method_registry(const NodeSchema& schema) noexcept {
    // The backend registers generated families in Filters, with these three exceptions.
    return schema.node_group == "vapoursynth/filters"
        || schema.schema_id == "chainner:vapoursynth:load_clip"
        || schema.schema_id == "chainner:vapoursynth:user_functions"
        || schema.schema_id == "chainner:vapoursynth:any_function";
}

std::atomic<uint64_t> g_next_catalog_generation{1};

uint64_t next_catalog_generation() noexcept {
    return g_next_catalog_generation.fetch_add(1, std::memory_order_relaxed);
}

std::string_view trim_ws(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) {
        s.remove_prefix(1);
    }
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) {
        s.remove_suffix(1);
    }
    return s;
}

std::optional<SliderNoteOperand> read_slider_note_operand(std::string_view& text) noexcept {
    using Kind = SliderNoteOperand::Kind;
    text = trim_ws(text);
    for (const auto& [name, kind] : {std::pair{"min", Kind::Min}, std::pair{"max", Kind::Max},
                                     std::pair{"value", Kind::Value}}) {
        if (text.starts_with(name)) {
            text.remove_prefix(std::string_view(name).size());
            return SliderNoteOperand{kind, 0.0};
        }
    }
    if (text.empty()) return std::nullopt;
    const auto magnitude = text.starts_with('-') ? text.substr(1) : text;
    if (magnitude.size() > 1 && magnitude[0] == '0' && magnitude[1] >= '0' && magnitude[1] <= '9') {
        return std::nullopt; // A legacy octal literal is outside this decimal subset.
    }
    double number = 0.0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), number);
    if (parsed.ec != std::errc{} || !std::isfinite(number)) return std::nullopt;
    text.remove_prefix(static_cast<size_t>(parsed.ptr - text.data()));
    return SliderNoteOperand{Kind::Literal, number};
}

std::vector<SliderNotePart> parse_slider_note(std::string_view text) {
    // Support one line of backtick text, interpolating a number or one difference of numbers.
    if (text.size() > 512u) return {};
    text = trim_ws(text);
    if (text.size() < 2u || text.front() != '`' || text.back() != '`') return {};
    text = text.substr(1, text.size() - 2);
    if (text.find_first_of("`\\\r\n") != std::string_view::npos) return {};

    std::vector<SliderNotePart> parts;
    while (!text.empty()) {
        SliderNotePart part;
        const auto start = text.find("${");
        part.text = text.substr(0, start);
        if (start == std::string_view::npos) {
            parts.push_back(std::move(part));
            break;
        }
        text.remove_prefix(start + 2);
        const auto end = text.find('}');
        if (end == std::string_view::npos) return {};
        auto expression = text.substr(0, end);
        part.number = read_slider_note_operand(expression);
        if (!part.number) return {};
        expression = trim_ws(expression);
        if (!expression.empty()) {
            if (!expression.starts_with('-') || expression.starts_with("--")) return {};
            expression.remove_prefix(1);
            part.subtract = read_slider_note_operand(expression);
            if (!part.subtract || !trim_ws(expression).empty()) return {};
        }
        parts.push_back(std::move(part));
        text.remove_prefix(end + 1);
    }
    return parts;
}

bool wraps_outer_pair(std::string_view s, char open, char close) noexcept {
    if (s.size() < 2u || s.front() != open || s.back() != close) return false;
    int depth = 0;
    bool in_str = false;
    bool escapes = false;
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (escapes) {
                escapes = false;
            } else if (c == '\\') {
                escapes = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == open) {
            ++depth;
        } else if (c == close) {
            --depth;
            if (depth < 0) return false;
            if (depth == 0 && i + 1u < s.size()) return false;
        }
    }
    return !in_str && depth == 0;
}

} // namespace

namespace detail {

std::string_view strip_outer_parens(std::string_view s) noexcept {
    s = trim_ws(s);
    while (wraps_outer_pair(s, '(', ')')) {
        s = trim_ws(s.substr(1u, s.size() - 2u));
    }
    return s;
}

std::optional<std::string_view> unwrap_outer_braces(std::string_view s) noexcept {
    s = trim_ws(s);
    if (!wraps_outer_pair(s, '{', '}')) return std::nullopt;
    return trim_ws(s.substr(1u, s.size() - 2u));
}

std::vector<std::string_view> split_top_level(std::string_view s, char delim) {
    std::vector<std::string_view> parts;
    int paren = 0;
    int brace = 0;
    int bracket = 0;
    bool in_str = false;
    bool escapes = false;
    size_t start = 0;

    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (in_str) {
            if (escapes) {
                escapes = false;
            } else if (c == '\\') {
                escapes = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '(') {
            ++paren;
        } else if (c == ')') {
            --paren;
        } else if (c == '{') {
            ++brace;
        } else if (c == '}') {
            --brace;
        } else if (c == '[') {
            ++bracket;
        } else if (c == ']') {
            --bracket;
        } else if (c == delim && paren == 0 && brace == 0 && bracket == 0) {
            parts.push_back(trim_ws(s.substr(start, i - start)));
            start = i + 1;
        }
    }
    if (!parts.empty()) {
        parts.push_back(trim_ws(s.substr(start)));
    }
    return parts;
}

} // namespace detail

namespace {

using detail::split_top_level;
using detail::strip_outer_parens;

uint32_t classify_manifest_domain(std::string_view name) noexcept {
    if (name == "any") return kTypeAny;
    if (name == "number") return kTypeNumber;
    if (name == "string") return kTypeString;
    if (name == "bool") return kTypeBool;
    if (name == "Image") return kTypeImage;
    if (name == "Color") return kTypeColor;
    if (name == "Directory") return kTypeDirectory;
    if (name == "File") return kTypeFile;
    if (name == "Seed") return kTypeSeed;
    if (name == "Audio") return kTypeAudio;
    if (name == "AudioStream") return kTypeAudioStream;
    if (name == "Video") return kTypeVideo;
    if (name == "VideoClip") return kTypeVideoClip;
    if (name == "VSFilter") return kTypeVsFilter;
    if (name == "PyTorchModel") return kTypePyTorchModel;
    if (name == "PyTorchScript") return kTypePyTorchScript;
    if (name == "NcnnNetwork") return kTypeNcnnNetwork;
    if (name == "OnnxModel") return kTypeOnnxModel;
    if (name == "TensorRTEngine") return kTypeTensorRtEngine;
    if (name == "MIGraphXProgram") return kTypeMiGraphX;
    if (name == "ImageMetadata") return kTypeImageMetadata;
    if (name == "ColourInfo") return kTypeColourInfo;
    if (name == "Sequence") return kTypeSequence;
    return kTypeUnknown;
}

uint8_t union_channel_masks(uint8_t a, uint8_t b) noexcept {
    if (a == kChannelsNone) return b;
    if (b == kChannelsNone) return a;
    if (a == kChannelsAny || b == kChannelsAny) return kChannelsAny;
    return static_cast<uint8_t>(a | b);
}

uint8_t intersect_channel_masks(uint8_t a, uint8_t b) noexcept {
    if (a == kChannelsAny) return b;
    if (b == kChannelsAny) return a;
    return static_cast<uint8_t>(a & b);
}

uint8_t parse_dsl_channel_mask(std::string_view raw, int depth) {
    if (depth > kMaxTypeExprDepth) return kChannelsAny;
    const std::string_view s = strip_outer_parens(raw);
    if (s.empty()) return kChannelsAny;

    const auto union_parts = split_top_level(s, '|');
    if (union_parts.size() > 1u) {
        uint8_t acc = kChannelsNone;
        for (std::string_view p : union_parts) {
            const uint8_t m = parse_dsl_channel_mask(p, depth + 1);
            if (m == kChannelsAny) return kChannelsAny;
            acc = static_cast<uint8_t>(acc | m);
        }
        return acc;
    }

    const auto inter_parts = split_top_level(s, '&');
    if (inter_parts.size() > 1u) {
        uint8_t acc = kChannelsAny;
        for (std::string_view p : inter_parts) {
            acc = intersect_channel_masks(acc, parse_dsl_channel_mask(p, depth + 1));
        }
        return acc;
    }

    if (s.size() > 4u && s.starts_with("int(") && wraps_outer_pair(s.substr(3u), '(', ')')) {
        return parse_dsl_channel_mask(s.substr(4u, s.size() - 5u), depth + 1);
    }

    if (const size_t dots = s.find(".."); dots != std::string_view::npos) {
        const std::string_view left = trim_ws(s.substr(0, dots));
        const std::string_view right = trim_ws(s.substr(dots + 2u));
        if (!left.empty() && !right.empty()) {
            int lo = 0;
            int hi = 0;
            const auto p_lo = std::from_chars(left.data(), left.data() + left.size(), lo);
            const auto p_hi = std::from_chars(right.data(), right.data() + right.size(), hi);
            if (p_lo.ec == std::errc{} && p_lo.ptr == left.data() + left.size()
                && p_hi.ec == std::errc{} && p_hi.ptr == right.data() + right.size()
                && lo >= 1 && hi >= lo && hi <= 16) {
                uint8_t acc = kChannelsNone;
                for (int c = lo; c <= hi; ++c) {
                    acc = static_cast<uint8_t>(acc | channel_count_to_mask(c));
                }
                return acc;
            }
        }
        return kChannelsAny;
    }

    int val = 0;
    const auto parsed = std::from_chars(s.data(), s.data() + s.size(), val);
    if (parsed.ec == std::errc{} && parsed.ptr == s.data() + s.size() && val >= 1) {
        return channel_count_to_mask(val);
    }
    return kChannelsAny;
}

uint8_t parse_json_channel_mask(const JsonValue& expr, int depth) {
    if (depth > kMaxTypeExprDepth) return kChannelsAny;
    if (expr.is_number()) {
        const double d = expr.as_number();
        if (std::isfinite(d) && std::trunc(d) == d && d >= 1.0 && d <= 64.0) {
            return channel_count_to_mask(static_cast<int>(d));
        }
        return kChannelsAny;
    }
    if (expr.is_string()) {
        return parse_dsl_channel_mask(expr.as_string(), depth + 1);
    }
    if (expr.is_array()) {
        if (expr.as_array().empty()) return kChannelsAny;
        uint8_t acc = kChannelsNone;
        for (const auto& item : expr.as_array()) {
            const uint8_t m = parse_json_channel_mask(item, depth + 1);
            if (m == kChannelsAny) return kChannelsAny;
            acc = static_cast<uint8_t>(acc | m);
        }
        return acc;
    }
    if (expr.is_object()) {
        const JsonValue* tv = expr.find("type");
        if (!tv || !tv->is_string()) return kChannelsAny;
        const std::string& t = tv->as_string();
        if (t == "numeric-literal") {
            const JsonValue* vv = expr.find("value");
            if (vv && vv->is_number()) {
                return parse_json_channel_mask(*vv, depth + 1);
            }
            return kChannelsAny;
        }
        if (t == "int-interval") {
            const JsonValue* min_v = expr.find("min");
            const JsonValue* max_v = expr.find("max");
            if (min_v && min_v->is_number() && max_v && max_v->is_number()) {
                const double lo = min_v->as_number();
                const double hi = max_v->as_number();
                if (std::isfinite(lo) && std::isfinite(hi)
                    && std::trunc(lo) == lo && std::trunc(hi) == hi
                    && lo >= 1.0 && hi >= lo && hi <= 16.0) {
                    uint8_t acc = kChannelsNone;
                    for (int c = static_cast<int>(lo); c <= static_cast<int>(hi); ++c) {
                        acc = static_cast<uint8_t>(acc | channel_count_to_mask(c));
                    }
                    return acc == kChannelsNone ? kChannelsAny : acc;
                }
            }
            return kChannelsAny;
        }
        if (t == "union") {
            const JsonValue* items = expr.find("items");
            if (!items || !items->is_array() || items->as_array().empty()) return kChannelsAny;
            uint8_t acc = kChannelsNone;
            for (const auto& item : items->as_array()) {
                const uint8_t m = parse_json_channel_mask(item, depth + 1);
                if (m == kChannelsAny) return kChannelsAny;
                acc = static_cast<uint8_t>(acc | m);
            }
            return acc;
        }
        if (t == "intersection") {
            const JsonValue* items = expr.find("items");
            if (!items || !items->is_array() || items->as_array().empty()) return kChannelsAny;
            uint8_t acc = kChannelsAny;
            for (const auto& item : items->as_array()) {
                acc = intersect_channel_masks(acc, parse_json_channel_mask(item, depth + 1));
            }
            return acc;
        }
    }
    return kChannelsAny;
}

void merge_static_channel_union(TypeExprChannelMasks& acc, const TypeExprChannelMasks& item) noexcept {
    if (item.has_image) {
        acc.image_channels = acc.has_image
            ? union_channel_masks(acc.image_channels, item.image_channels)
            : item.image_channels;
        acc.has_image = true;
    }
    if (item.has_color) {
        acc.color_channels = acc.has_color
            ? union_channel_masks(acc.color_channels, item.color_channels)
            : item.color_channels;
        acc.has_color = true;
    }
}

void merge_static_channel_intersection(TypeExprChannelMasks& acc, const TypeExprChannelMasks& item) noexcept {
    if (item.has_image) {
        acc.image_channels = acc.has_image
            ? intersect_channel_masks(acc.image_channels, item.image_channels)
            : item.image_channels;
        acc.has_image = true;
    }
    if (item.has_color) {
        acc.color_channels = acc.has_color
            ? intersect_channel_masks(acc.color_channels, item.color_channels)
            : item.color_channels;
        acc.has_color = true;
    }
}

uint8_t extract_struct_literal_channels(std::string_view brace_body, int depth) {
    // Expects text inside `{ ... }` (without outer braces).
    const auto fields = split_top_level(brace_body, ',');
    std::vector<std::string_view> entries = fields;
    if (entries.empty()) {
        const std::string_view trimmed = trim_ws(brace_body);
        if (!trimmed.empty()) entries.push_back(trimmed);
    }
    for (std::string_view entry : entries) {
        const size_t colon = entry.find(':');
        if (colon == std::string_view::npos) continue;
        const std::string_view fname = trim_ws(entry.substr(0, colon));
        if (fname == "channels") {
            return parse_dsl_channel_mask(entry.substr(colon + 1u), depth + 1);
        }
    }
    return kChannelsAny;
}

uint32_t classify_function_return_type(std::string_view fn) noexcept;
bool is_error_type_expr(const JsonValue& expr) noexcept;
TypeExprChannelMasks infer_json_channels(const JsonValue& expr, const NodeSchema* owner_schema, int depth);

TypeExprChannelMasks infer_dsl_channels(std::string_view raw, const NodeSchema* owner_schema, int depth) {
    TypeExprChannelMasks info;
    if (depth > kMaxTypeExprDepth) return info;
    const std::string_view s = strip_outer_parens(raw);
    if (s.empty()) return info;

    const auto union_parts = split_top_level(s, '|');
    if (union_parts.size() > 1u) {
        for (std::string_view p : union_parts) {
            merge_static_channel_union(info, infer_dsl_channels(p, owner_schema, depth + 1));
        }
        return info;
    }

    const auto inter_parts = split_top_level(s, '&');
    if (inter_parts.size() > 1u) {
        for (std::string_view p : inter_parts) {
            const std::string_view pt = strip_outer_parens(p);
            if (pt == "Error"
                || (pt.size() > 5u && pt.substr(0, 5) == "Error"
                    && (std::isspace(static_cast<unsigned char>(pt[5])) || pt[5] == '{'))) {
                return TypeExprChannelMasks{};
            }
            merge_static_channel_intersection(info, infer_dsl_channels(pt, owner_schema, depth + 1));
        }
        return info;
    }

    size_t ident_end = 0;
    while (ident_end < s.size()) {
        const unsigned char ch = static_cast<unsigned char>(s[ident_end]);
        if (std::isalnum(ch) || ch == '_' || ch == ':') {
            ++ident_end;
        } else {
            break;
        }
    }
    if (ident_end == 0) return info;

    const std::string_view head = s.substr(0, ident_end);
    const std::string_view tail = trim_ws(s.substr(ident_end));
    if (!tail.empty() && tail.front() == '(' && tail.back() == ')') {
        const uint32_t ret = classify_function_return_type(head);
        if (ret == kTypeImage) {
            info.has_image = true;
            info.image_channels = kChannelsAny;
        } else if (ret == kTypeColor) {
            info.has_color = true;
            info.color_channels = kChannelsAny;
        }
        return info;
    }
    if (tail.empty() && owner_schema != nullptr && depth < 4
        && head.size() > 5u && head.substr(0, 5u) == "Input") {
        int ref_id = -1;
        const char* first = head.data() + 5;
        const char* last = head.data() + head.size();
        const auto res = std::from_chars(first, last, ref_id);
        if (res.ec == std::errc{} && res.ptr == last) {
            if (const InputSchema* ref_in = owner_schema->find_input(ref_id)) {
                return infer_json_channels(ref_in->type_expr, nullptr, depth + 1);
            }
        }
    }
    if (head == "Image" && (tail.empty() || (tail.size() >= 2u && tail.front() == '{' && tail.back() == '}'))) {
        info.has_image = true;
        info.image_channels = tail.empty()
            ? kChannelsAny
            : extract_struct_literal_channels(tail.substr(1u, tail.size() - 2u), depth + 1);
    } else if (head == "Color" && (tail.empty() || (tail.size() >= 2u && tail.front() == '{' && tail.back() == '}'))) {
        info.has_color = true;
        info.color_channels = tail.empty()
            ? kChannelsAny
            : extract_struct_literal_channels(tail.substr(1u, tail.size() - 2u), depth + 1);
    }
    return info;
}

TypeExprChannelMasks infer_json_channels(const JsonValue& expr, const NodeSchema* owner_schema, int depth) {
    TypeExprChannelMasks info;
    if (depth > kMaxTypeExprDepth) return info;
    if (expr.is_string()) {
        return infer_dsl_channels(expr.as_string(), owner_schema, depth + 1);
    }
    if (expr.is_array()) {
        for (const auto& item : expr.as_array()) {
            merge_static_channel_union(info, infer_json_channels(item, owner_schema, depth + 1));
        }
        return info;
    }
    if (expr.is_object()) {
        const JsonValue* tv = expr.find("type");
        if (!tv || !tv->is_string()) return info;
        const std::string& t = tv->as_string();
        if (t == "named") {
            const JsonValue* nv = expr.find("name");
            if (!nv || !nv->is_string()) return info;
            const std::string& name = nv->as_string();
            uint8_t ch = kChannelsAny;
            if (const JsonValue* fields = expr.find("fields"); fields && fields->is_object()) {
                if (const JsonValue* ch_v = fields->find("channels")) {
                    ch = parse_json_channel_mask(*ch_v, depth + 1);
                }
            }
            if (name == "Image") {
                info.has_image = true;
                info.image_channels = ch;
            } else if (name == "Color") {
                info.has_color = true;
                info.color_channels = ch;
            }
            return info;
        }
        if (t == "union") {
            const JsonValue* items = expr.find("items");
            if (!items || !items->is_array()) return info;
            for (const auto& item : items->as_array()) {
                merge_static_channel_union(info, infer_json_channels(item, owner_schema, depth + 1));
            }
            return info;
        }
        if (t == "intersection") {
            const JsonValue* items = expr.find("items");
            if (!items || !items->is_array()) return info;
            for (const auto& item : items->as_array()) {
                if (is_error_type_expr(item)) return TypeExprChannelMasks{};
                merge_static_channel_intersection(info, infer_json_channels(item, owner_schema, depth + 1));
            }
            return info;
        }
        if (t == "match") {
            const JsonValue* arms = expr.find("arms");
            if (!arms || !arms->is_array()) return info;
            for (const auto& arm : arms->as_array()) {
                if (!arm.is_object()) continue;
                if (const JsonValue* to = arm.find("to")) {
                    merge_static_channel_union(info, infer_json_channels(*to, owner_schema, depth + 1));
                }
            }
            return info;
        }
        if (t == "function-call") {
            const JsonValue* nv = expr.find("name");
            if (nv && nv->is_string()) {
                const uint32_t ret = classify_function_return_type(nv->as_string());
                if (ret == kTypeImage) {
                    info.has_image = true;
                    info.image_channels = kChannelsAny;
                } else if (ret == kTypeColor) {
                    info.has_color = true;
                    info.color_channels = kChannelsAny;
                }
            }
            return info;
        }
    }
    return info;
}

uint32_t classify_function_return_type(std::string_view fn) noexcept {
    if (fn == "int" || fn == "uint" || fn == "number"
        || fn == "parseInt" || fn == "round" || fn == "floor" || fn == "ceil"
        || fn == "abs" || fn == "min" || fn == "max") {
        return kTypeNumber;
    }
    if (fn == "invStrSet" || fn == "formatPattern" || fn == "regexReplace" || fn == "regexFind"
        || fn == "padStart" || fn == "padEnd" || fn == "padCenter"
        || fn == "getParentDirectory" || fn == "goIntoDirectory" || fn == "toString") {
        return kTypeString;
    }
    if (fn == "parseColorJson") return kTypeColor;
    if (fn == "convenientUpscale" || fn == "convenientUpscaleOnnx" || fn == "convenientUpscaleTrt") {
        return kTypeImage;
    }
    if (fn == "pytorchToOnnx") return kTypeOnnxModel;
    if (fn == "onnxToNcnn") return kTypeNcnnNetwork;
    return kTypeAny;
}

uint32_t classify_field_type(std::string_view field) noexcept {
    if (field == "width" || field == "height" || field == "channels"
        || field == "scale" || field == "scaleWidth" || field == "scaleHeight"
        || field == "inputChannels" || field == "outputChannels"
        || field == "length" || field == "fps" || field == "nf") {
        return kTypeNumber;
    }
    if (field == "path" || field == "basename" || field == "ext"
        || field == "arch" || field == "size" || field == "subType"
        || field == "fp" || field == "precision" || field == "fieldOrder"
        || field == "kind" || field == "message") {
        return kTypeString;
    }
    if (field == "dir") return kTypeDirectory;
    if (field == "supportsAlpha") return kTypeBool;
    return kTypeAny;
}

bool is_error_type_expr(const JsonValue& expr) noexcept {
    if (expr.is_string()) {
        const std::string_view s = strip_outer_parens(expr.as_string());
        if (s == "Error") return true;
        if (s.size() > 5 && s.substr(0, 5) == "Error"
            && (std::isspace(static_cast<unsigned char>(s[5])) || s[5] == '{')) {
            return true;
        }
        return false;
    }
    if (expr.is_object()) {
        const JsonValue* t = expr.find("type");
        const JsonValue* n = expr.find("name");
        return t && t->is_string() && t->as_string() == "named"
            && n && n->is_string() && n->as_string() == "Error";
    }
    return false;
}

uint32_t infer_json_type_mask(const JsonValue& expr, const NodeSchema* owner_schema, int depth);

uint32_t infer_dsl_string_mask(std::string_view raw, const NodeSchema* owner_schema, int depth) {
    if (depth > kMaxTypeExprDepth) return kTypeAny;
    const std::string_view s = strip_outer_parens(raw);
    if (s.empty()) return kTypeAny;

    // 1. Top-level union (`A | B`)
    const auto union_parts = split_top_level(s, '|');
    if (union_parts.size() > 1) {
        uint32_t acc = kTypeUnknown;
        for (std::string_view p : union_parts) {
            acc |= infer_dsl_string_mask(p, owner_schema, depth + 1);
        }
        return acc;
    }

    // 2. Top-level intersection (`A & B`)
    const auto inter_parts = split_top_level(s, '&');
    if (inter_parts.size() > 1) {
        uint32_t acc = kTypeUnknown;
        bool have_concrete = false;
        for (std::string_view p : inter_parts) {
            const std::string_view pt = strip_outer_parens(p);
            if (pt == "Error"
                || (pt.size() > 5 && pt.substr(0, 5) == "Error"
                    && (std::isspace(static_cast<unsigned char>(pt[5])) || pt[5] == '{'))) {
                return kTypeUnknown;
            }
            const uint32_t m = infer_dsl_string_mask(pt, owner_schema, depth + 1);
            if (m == kTypeUnknown || (m & kTypeAny) != 0u) continue;
            if (!have_concrete) {
                acc = m;
                have_concrete = true;
            } else {
                acc &= m;
            }
        }
        return have_concrete ? acc : kTypeAny;
    }

    // 3. String literal (`"..."`)
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        return kTypeString;
    }

    // 4. Numeric literal or numeric interval (`0`, `-1.5`, `inf`, `-inf`, `NaN`, `1..10`)
    if (s == "inf" || s == "-inf" || s == "NaN") {
        return kTypeNumber;
    }
    if (std::isdigit(static_cast<unsigned char>(s.front()))
        || (s.size() >= 2 && s.front() == '-' && std::isdigit(static_cast<unsigned char>(s[1])))) {
        return kTypeNumber;
    }

    // 5. Top-level trailing field access (`expr.field`)
    {
        int paren = 0;
        int brace = 0;
        int bracket = 0;
        bool in_str = false;
        bool escapes = false;
        size_t last_dot = std::string_view::npos;
        for (size_t i = 0; i < s.size(); ++i) {
            const char c = s[i];
            if (in_str) {
                if (escapes) escapes = false;
                else if (c == '\\') escapes = true;
                else if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') in_str = true;
            else if (c == '(') ++paren;
            else if (c == ')') --paren;
            else if (c == '{') ++brace;
            else if (c == '}') --brace;
            else if (c == '[') ++bracket;
            else if (c == ']') --bracket;
            else if (c == '.' && paren == 0 && brace == 0 && bracket == 0) {
                last_dot = i;
            }
        }
        if (last_dot != std::string_view::npos && last_dot + 1 < s.size()) {
            const std::string_view field = s.substr(last_dot + 1);
            bool valid_ident = std::isalpha(static_cast<unsigned char>(field.front())) || field.front() == '_';
            for (char ch : field) {
                if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '_') {
                    valid_ident = false;
                    break;
                }
            }
            if (valid_ident) {
                return classify_field_type(field);
            }
        }
    }

    // 6. Leading identifier (named type, struct literal `Name { ... }`, call `fn(...)`, or `InputN`)
    size_t ident_end = 0;
    while (ident_end < s.size()) {
        const unsigned char ch = static_cast<unsigned char>(s[ident_end]);
        if (std::isalnum(ch) || ch == '_' || ch == ':') {
            ++ident_end;
        } else {
            break;
        }
    }
    if (ident_end == 0) return kTypeAny;

    const std::string_view head = s.substr(0, ident_end);
    const std::string_view tail = trim_ws(s.substr(ident_end));

    if (!tail.empty() && tail.front() == '(' && tail.back() == ')') {
        return classify_function_return_type(head);
    }

    if (tail.empty() || (tail.front() == '{' && tail.back() == '}')) {
        if (tail.empty() && owner_schema != nullptr && depth < 4
            && head.size() > 5 && head.substr(0, 5) == "Input") {
            int ref_id = -1;
            const char* first = head.data() + 5;
            const char* last = head.data() + head.size();
            const auto res = std::from_chars(first, last, ref_id);
            if (res.ec == std::errc{} && res.ptr == last) {
                if (const InputSchema* ref_in = owner_schema->find_input(ref_id)) {
                    const uint32_t m = infer_json_type_mask(ref_in->type_expr, nullptr, depth + 1);
                    return m != kTypeUnknown ? m : kTypeAny;
                }
            }
        }
        return detail::port_type_mask_for_name(head);
    }

    return kTypeAny;
}

uint32_t infer_json_type_mask(const JsonValue& expr, const NodeSchema* owner_schema, int depth) {
    if (depth > kMaxTypeExprDepth) return kTypeAny;
    switch (expr.kind()) {
        case JsonValue::Kind::Null:
            return kTypeUnknown;
        case JsonValue::Kind::Bool:
            return kTypeBool;
        case JsonValue::Kind::Number:
            return kTypeNumber;
        case JsonValue::Kind::String:
            return infer_dsl_string_mask(expr.as_string(), owner_schema, depth + 1);
        case JsonValue::Kind::Array: {
            uint32_t acc = kTypeUnknown;
            for (const auto& item : expr.as_array()) {
                acc |= infer_json_type_mask(item, owner_schema, depth + 1);
            }
            return acc;
        }
        case JsonValue::Kind::Object: {
            const JsonValue* tv = expr.find("type");
            if (!tv || !tv->is_string()) return kTypeAny;
            const std::string& t = tv->as_string();
            if (t == "numeric-literal" || t == "interval" || t == "int-interval") {
                return kTypeNumber;
            }
            if (t == "string-literal") {
                return kTypeString;
            }
            if (t == "named") {
                const JsonValue* nv = expr.find("name");
                return (nv && nv->is_string()) ? detail::port_type_mask_for_name(nv->as_string()) : kTypeAny;
            }
            if (t == "union") {
                const JsonValue* items = expr.find("items");
                if (!items || !items->is_array()) return kTypeAny;
                uint32_t acc = kTypeUnknown;
                for (const auto& item : items->as_array()) {
                    acc |= infer_json_type_mask(item, owner_schema, depth + 1);
                }
                return acc;
            }
            if (t == "intersection") {
                const JsonValue* items = expr.find("items");
                if (!items || !items->is_array()) return kTypeAny;
                uint32_t acc = kTypeUnknown;
                bool have_concrete = false;
                for (const auto& item : items->as_array()) {
                    if (is_error_type_expr(item)) return kTypeUnknown;
                    const uint32_t m = infer_json_type_mask(item, owner_schema, depth + 1);
                    if (m == kTypeUnknown || (m & kTypeAny) != 0u) continue;
                    if (!have_concrete) {
                        acc = m;
                        have_concrete = true;
                    } else {
                        acc &= m;
                    }
                }
                return have_concrete ? acc : kTypeAny;
            }
            if (t == "match") {
                const JsonValue* arms = expr.find("arms");
                if (!arms || !arms->is_array()) return kTypeAny;
                uint32_t acc = kTypeUnknown;
                for (const auto& arm : arms->as_array()) {
                    if (!arm.is_object()) continue;
                    if (const JsonValue* to = arm.find("to")) {
                        acc |= infer_json_type_mask(*to, owner_schema, depth + 1);
                    }
                }
                return acc;
            }
            if (t == "function-call") {
                const JsonValue* nv = expr.find("name");
                return (nv && nv->is_string()) ? classify_function_return_type(nv->as_string()) : kTypeAny;
            }
            if (t == "field-access") {
                const JsonValue* fv = expr.find("field");
                return (fv && fv->is_string()) ? classify_field_type(fv->as_string()) : kTypeAny;
            }
            return kTypeAny;
        }
    }
    return kTypeAny;
}

struct TempLayoutCondMeta {
    std::vector<FlattenedInputCondition> conditions;
    bool in_optional_list = false;
};

void collect_temp_layout_conds(
    const std::vector<GroupLayoutItem>& items,
    std::vector<FlattenedInputCondition>& cond_stack,
    bool in_optional_list,
    std::unordered_map<int, TempLayoutCondMeta>& out_meta,
    bool& has_grouped_conditional_items
) {
    for (const auto& item : items) {
        if (!item.is_group) {
            auto& meta = out_meta[item.id];
            meta.conditions = cond_stack;
            meta.in_optional_list = meta.in_optional_list || in_optional_list;
            continue;
        }
        const bool pushed = item.condition.has_value();
        if (pushed) {
            cond_stack.push_back(FlattenedInputCondition{*item.condition, item.kind == "conditional"});
            if (!has_grouped_conditional_items && item.kind == "conditional") {
                has_grouped_conditional_items = std::ranges::any_of(item.items, [](const auto& child) {
                    return child.is_group;
                });
            }
        }
        const bool child_opt = in_optional_list || (item.kind == "optional-list");
        collect_temp_layout_conds(item.items, cond_stack, child_opt, out_meta, has_grouped_conditional_items);
        if (pushed) {
            cond_stack.pop_back();
        }
    }
}

bool condition_uses_input_type(const InputCondition& condition) {
    return condition.kind == "type" || std::ranges::any_of(condition.items, condition_uses_input_type);
}

void finalize_node_schema(NodeSchema& schema) {
    // 1. Precompute stringified input ID keys (eliminates std::to_string in hot loops).
    schema.input_id_keys.clear();
    schema.input_id_keys.reserve(schema.inputs.size());
    for (const auto& inp : schema.inputs) {
        schema.input_id_keys.push_back(std::to_string(inp.id));
    }

    // 2. Cache input option conditions, type masks, conversion rules and proven channel constraints.
    const bool has_method_registry = has_vapoursynth_method_registry(schema);
    for (auto& inp : schema.inputs) {
        inp.registry_method = has_method_registry
            && inp.id == kVapourSynthMethodInput && inp.kind == "dropdown";
        inp.has_option_conditions = std::ranges::any_of(inp.options, [](const auto& option) {
            return option.condition.has_value();
        });
        inp.has_type_option_conditions = inp.has_option_conditions && std::ranges::any_of(inp.options, [](const auto& option) {
            return option.condition && condition_uses_input_type(*option.condition);
        });
        inp.declared_type_mask = infer_json_type_mask(inp.type_expr, &schema, 0);
        for (auto& conv : inp.conversions) {
            conv.source_mask = infer_json_type_mask(conv.type_expr, &schema, 0);
            conv.target_mask = infer_json_type_mask(conv.convert_expr, &schema, 0);
        }
        inp.resolved_type_mask = infer_input_port_type_mask(inp, &schema);
        const TypeExprChannelMasks ch = infer_json_channels(inp.type_expr, nullptr, 0);
        inp.resolved_image_channels = ch.has_image && ch.image_channels != kChannelsNone
            ? ch.image_channels
            : kChannelsAny;
        uint8_t col_ch = ch.has_color && ch.color_channels != kChannelsNone
            ? ch.color_channels
            : kChannelsAny;
        if (!inp.color_channels.empty()) {
            uint8_t allowed = kChannelsNone;
            for (int c : inp.color_channels) {
                allowed = static_cast<uint8_t>(allowed | channel_count_to_mask(c));
            }
            if (allowed != kChannelsNone) {
                col_ch = intersect_channel_masks(col_ch, allowed);
                if (col_ch == kChannelsNone) col_ch = allowed;
            }
        }
        inp.resolved_color_channels = col_ch;
    }
    for (auto& out : schema.outputs) {
        out.resolved_type_mask = infer_output_port_type_mask(out, &schema);
        const TypeExprChannelMasks ch = infer_json_channels(out.type_expr, nullptr, 0);
        out.resolved_image_channels = ch.has_image && ch.image_channels != kChannelsNone
            ? ch.image_channels
            : kChannelsAny;
        out.resolved_color_channels = ch.has_color && ch.color_channels != kChannelsNone
            ? ch.color_channels
            : kChannelsAny;
    }

    // 3. Precompute outputs that expose connection handles.
    schema.cached_handle_outputs.clear();
    schema.cached_handle_outputs.reserve(schema.outputs.size());
    for (size_t i = 0; i < schema.outputs.size(); ++i) {
        if (schema.outputs[i].has_handle) {
            schema.cached_handle_outputs.push_back(i);
        }
    }

    // 4. Precompute flattened value-safe groupLayout order and enclosing conditions.
    schema.precomputed_ready = false;
    const std::vector<int> ordered_ids = schema.ordered_input_ids();

    std::unordered_map<int, TempLayoutCondMeta> cond_meta;
    schema.has_grouped_conditional_items = false;
    if (!schema.group_layout.empty()) {
        std::vector<FlattenedInputCondition> stack;
        collect_temp_layout_conds(schema.group_layout, stack, false, cond_meta, schema.has_grouped_conditional_items);
    }

    schema.cached_input_layout.clear();
    schema.cached_input_layout.reserve(ordered_ids.size());
    schema.flattened_conditions.clear();
    schema.dependent_dropdown_layouts.clear();
    schema.input_to_layout_index.assign(schema.inputs.size(), -1);
    schema.has_any_conditions = false;
    schema.has_type_input_conditions = false;
    schema.has_any_optional_list = false;

    for (int input_id : ordered_ids) {
        const auto idx = schema.find_input_index(input_id);
        if (!idx.has_value()) continue;
        const InputSchema& inp = schema.inputs[*idx];

        PrecomputedInputLayout entry{};
        entry.input_index = *idx;
        entry.input_id = inp.id;
        entry.has_handle = inp.has_handle;
        entry.cond_begin = static_cast<uint32_t>(schema.flattened_conditions.size());

        if (const auto mit = cond_meta.find(inp.id); mit != cond_meta.end()) {
            entry.in_optional_list = mit->second.in_optional_list;
            if (entry.in_optional_list) {
                schema.has_any_optional_list = true;
            }
            for (const auto& fc : mit->second.conditions) {
                schema.flattened_conditions.push_back(fc);
                if (!schema.has_type_input_conditions && fc.from_conditional_group && condition_uses_input_type(fc.condition)) {
                    schema.has_type_input_conditions = true;
                }
            }
            entry.cond_count = static_cast<uint32_t>(schema.flattened_conditions.size()) - entry.cond_begin;
            if (entry.cond_count > 0u) {
                schema.has_any_conditions = true;
            }
        }

        const int32_t layout_idx = static_cast<int32_t>(schema.cached_input_layout.size());
        schema.input_to_layout_index[*idx] = layout_idx;
        if (!entry.in_optional_list && !entry.has_handle && inp.kind == "dropdown"
            && inp.preferred_style == "dropdown" && inp.has_option_conditions) {
            schema.dependent_dropdown_layouts.push_back(schema.cached_input_layout.size());
        }
        schema.cached_input_layout.push_back(entry);
    }

    auto& local_dependencies = schema.dependent_dropdown_local_inputs;
    auto& graph_dependencies = schema.dependent_dropdown_graph_inputs;
    local_dependencies.clear();
    graph_dependencies.clear();
    std::unordered_set<int> visited_enums;
    const auto collect_dependencies = [&](auto&& self, const InputCondition& condition) -> void {
        if (condition.kind == "enum" && visited_enums.insert(condition.enum_input_id).second) {
            local_dependencies.push_back(condition.enum_input_id);
            if (const auto meta = cond_meta.find(condition.enum_input_id); meta != cond_meta.end()) {
                for (const auto& parent : meta->second.conditions) {
                    if (parent.from_conditional_group) self(self, parent.condition);
                }
            }
        } else if (condition.kind == "type" || condition.kind == "iterated") {
            local_dependencies.push_back(condition.target_input_id);
            graph_dependencies.push_back(condition.target_input_id);
        }
        for (const auto& item : condition.items) self(self, item);
    };
    for (const size_t row : schema.dependent_dropdown_layouts) {
        const auto& layout = schema.cached_input_layout[row];
        local_dependencies.push_back(layout.input_id);
        for (const auto& option : schema.inputs[layout.input_index].options) {
            if (option.condition) collect_dependencies(collect_dependencies, *option.condition);
        }
        for (uint32_t i = layout.cond_begin; i != layout.cond_begin + layout.cond_count; ++i) {
            const auto& parent = schema.flattened_conditions[i];
            if (parent.from_conditional_group) collect_dependencies(collect_dependencies, parent.condition);
        }
    }
    for (auto* dependencies : {&local_dependencies, &graph_dependencies}) {
        std::ranges::sort(*dependencies);
        const auto duplicates = std::ranges::unique(*dependencies);
        dependencies->erase(duplicates.begin(), duplicates.end());
    }

    schema.input_group_controls.clear();
    schema.input_to_group_control.clear();
    schema.ncnn_file_inputs.reset();
    const auto collect_controls = [&](auto&& self, const GroupLayoutItem& item) -> void {
        if (!item.is_group) return;
        if (item.kind == "ncnn-file-inputs" && item.items.size() == 2u) {
            const auto& param = item.items[0];
            const auto& bin = item.items[1];
            const auto* a = param.is_group ? nullptr : schema.find_input(param.id);
            const auto* b = bin.is_group ? nullptr : schema.find_input(bin.id);
            if (a && b && a != b && a->kind == "file" && b->kind == "file")
                schema.ncnn_file_inputs = std::pair{param.id, bin.id};
        }
        const bool seed = item.kind == "seed" && item.items.size() == 1u;
        const bool linked = item.kind == "linked-inputs" && item.items.size() >= 2u;
        if (seed || linked) {
            InputGroupControlSchema control;
            control.group_id = item.id;
            control.kind = seed ? InputGroupControlKind::Seed : InputGroupControlKind::Linked;
            for (const auto& child : item.items) {
                if (child.is_group) break;
                const auto index = schema.find_input_index(child.id);
                if (!index) break;
                control.input_indices.push_back(*index);
            }
            if (control.input_indices.size() == item.items.size()) {
                if (schema.input_to_group_control.empty()) schema.input_to_group_control.assign(schema.inputs.size(), -1);
                const auto group = static_cast<int32_t>(schema.input_group_controls.size());
                for (const auto index : control.input_indices) schema.input_to_group_control[index] = group;
                schema.input_group_controls.push_back(std::move(control));
            }
        }
        for (const auto& child : item.items) self(self, child);
    };
    for (const auto& item : schema.group_layout) collect_controls(collect_controls, item);

    schema.grouped_input_rows.clear();
    schema.grouped_input_row_starts.clear();
    const auto dropdown_index = [&](const GroupLayoutItem& leaf) -> std::optional<size_t> {
        const auto index = leaf.is_group ? std::nullopt : schema.find_input_index(leaf.id);
        if (!index || schema.inputs[*index].kind != "dropdown" || schema.inputs[*index].has_handle) return std::nullopt;
        return index;
    };
    const auto append_icon_set = [&](GroupedInputRowSchema& row, const GroupLayoutItem& set) {
        if (set.items.empty()) return false;
        bool first = true;
        for (const auto& leaf : set.items) {
            const auto index = dropdown_index(leaf);
            if (!index || schema.inputs[*index].preferred_style != "checkbox"
                || schema.inputs[*index].options.size() != 2u) return false;
            row.members.push_back({*index, first});
            first = false;
        }
        return true;
    };
    const auto collect_rows = [&](auto&& self, const GroupLayoutItem& item) -> void {
        if (!item.is_group) return;
        GroupedInputRowSchema row;
        bool valid = false;
        if (item.kind == "icon-set") {
            row.label = item.label;
            valid = append_icon_set(row, item);
        } else if (item.kind == "menu-icon-row") {
            row.kind = GroupedInputRowKind::MenuIcons;
            valid = !item.items.empty();
            for (const auto& member : item.items) {
                if (member.is_group && member.kind == "icon-set") {
                    valid = append_icon_set(row, member);
                } else {
                    const auto index = dropdown_index(member);
                    valid = index && schema.inputs[*index].preferred_style == "icons"
                        && !schema.inputs[*index].options.empty();
                    if (valid) row.members.push_back({*index, true});
                }
                if (!valid) break;
            }
        } else if (item.kind == "from-to-dropdowns" && item.items.size() == 2u) {
            const auto from = dropdown_index(item.items[0]);
            const auto to = dropdown_index(item.items[1]);
            if (from && to && from != to && schema.inputs[*from].preferred_style == "dropdown"
                && schema.inputs[*to].preferred_style == "dropdown") {
                row.kind = GroupedInputRowKind::FromTo;
                row.members = {{*from, true}, {*to, true}};
                valid = true;
            }
        }
        if (valid) {
            if (schema.grouped_input_row_starts.empty()) schema.grouped_input_row_starts.assign(schema.inputs.size(), -1);
            schema.grouped_input_row_starts[row.members.front().input_index]
                = static_cast<int32_t>(schema.grouped_input_rows.size());
            schema.grouped_input_rows.push_back(std::move(row));
        } else {
            for (const auto& child : item.items) self(self, child);
        }
    };
    for (const auto& item : schema.group_layout) collect_rows(collect_rows, item);

    const auto slider_input_width = [](const InputSchema& inp) {
        const auto whole_digits = [](const std::optional<double>& bound) {
            const double value = (bound && std::isfinite(*bound)) ? *bound : 0.0;
            return static_cast<double>(format_js_number(std::floor(std::abs(value))).size());
        };
        const double digits = std::max(whole_digits(inp.min_value), whole_digits(inp.max_value))
            + static_cast<double>(std::max(0, inp.precision));
        const double sign = (inp.min_value && std::isfinite(*inp.min_value) && *inp.min_value < 0.0) ? 1.0 : 0.0;
        const double width_rem = 1.85 + (digits + sign) * 0.4;
        return static_cast<float>(width_rem * 16.0);
    };
    float max_slider_width = 0.0f;
    for (const auto& inp : schema.inputs) {
        if (inp.kind == "slider") {
            max_slider_width = std::max(max_slider_width, slider_input_width(inp));
        }
    }
    schema.slider_input_width = max_slider_width;

    schema.precomputed_ready = true;
    schema.passthrough_shape_hash = compute_passthrough_shape_hash(schema);
}

bool is_valid_md5_hex(std::string_view s) noexcept {
    if (s.size() != 32u) return false;
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool is_finite_json_number(const JsonValue* v) noexcept {
    return v && v->is_number() && std::isfinite(v->as_number());
}

bool is_exact_int_json(const JsonValue* v, int& out_value) noexcept {
    if (!v || !v->is_number()) return false;
    const double n = v->as_number();
    if (!std::isfinite(n) || std::trunc(n) != n || n < -2147483648.0 || n > 2147483647.0) {
        return false;
    }
    out_value = static_cast<int>(n);
    return true;
}

JsonValue canonicalize_json_value(const JsonValue& v) {
    switch (v.kind()) {
        case JsonValue::Kind::Null:
            return JsonValue(nullptr);
        case JsonValue::Kind::Bool:
            return JsonValue(v.as_bool());
        case JsonValue::Kind::Number: {
            const double n = v.as_number();
            return JsonValue(n == 0.0 ? 0.0 : n);
        }
        case JsonValue::Kind::String:
            return JsonValue(v.as_string());
        case JsonValue::Kind::Array: {
            JsonValue arr = JsonValue::make_array();
            arr.as_array().reserve(v.as_array().size());
            for (const auto& item : v.as_array()) {
                arr.as_array().push_back(canonicalize_json_value(item));
            }
            return arr;
        }
        case JsonValue::Kind::Object: {
            JsonValue::Object sorted;
            sorted.reserve(v.as_object().size());
            for (const auto& [k, val] : v.as_object()) {
                sorted.emplace_back(k, canonicalize_json_value(val));
            }
            std::sort(
                sorted.begin(),
                sorted.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; }
            );
            return JsonValue(std::move(sorted));
        }
    }
    return JsonValue(nullptr);
}

int hex_nibble(char c) noexcept {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

std::optional<InputCondition> parse_condition(const JsonValue& json, int depth = 0) {
    if (depth > kMaxSchemaNestingDepth || !json.is_object()) {
        return std::nullopt;
    }
    const JsonValue* kind_v = json.find("kind");
    if (!kind_v || !kind_v->is_string()) {
        return std::nullopt;
    }

    InputCondition cond;
    cond.kind = kind_v->as_string();
    if (cond.kind == "and" || cond.kind == "or") {
        if (const JsonValue* items_v = json.find("items"); items_v && items_v->is_array()) {
            cond.items.reserve(items_v->as_array().size());
            for (const auto& item_j : items_v->as_array()) {
                if (auto parsed = parse_condition(item_j, depth + 1); parsed.has_value()) {
                    cond.items.push_back(std::move(*parsed));
                }
            }
        }
        return cond;
    }
    if (cond.kind == "not") {
        const JsonValue* inner_v = json.find("condition");
        if (!inner_v) return std::nullopt;
        auto inner = parse_condition(*inner_v, depth + 1);
        if (!inner.has_value()) return std::nullopt;
        cond.items.push_back(std::move(*inner));
        return cond;
    }
    if (cond.kind == "enum") {
        const JsonValue* enum_v = json.find("enum");
        const JsonValue* vals_v = json.find("values");
        if (!is_finite_json_number(enum_v) || !vals_v || !vals_v->is_array()) {
            return std::nullopt;
        }
        cond.enum_input_id = static_cast<int>(enum_v->as_number());
        cond.enum_values.reserve(vals_v->as_array().size());
        for (const auto& val_j : vals_v->as_array()) {
            if (val_j.is_string() || is_finite_json_number(&val_j)) {
                cond.enum_values.push_back(val_j);
            }
        }
        return cond;
    }
    if (cond.kind == "type") {
        const JsonValue* inp_v = json.find("input");
        if (!is_finite_json_number(inp_v)) {
            return std::nullopt;
        }
        cond.target_input_id = static_cast<int>(inp_v->as_number());
        if (const JsonValue* c_v = json.find("condition")) {
            cond.type_condition = *c_v;
        }
        if (const JsonValue* inc_v = json.find("ifNotConnected"); inc_v && inc_v->is_bool()) {
            cond.if_not_connected = inc_v->as_bool();
        }
        return cond;
    }
    if (cond.kind == "iterated") {
        const JsonValue* inp_v = json.find("input");
        const JsonValue* src_v = json.find("source");
        if (!is_finite_json_number(inp_v) || !src_v || !src_v->is_string()) {
            return std::nullopt;
        }
        cond.target_input_id = static_cast<int>(inp_v->as_number());
        cond.iterated_source = src_v->as_string();
        return cond;
    }
    return std::nullopt;
}

std::optional<GroupLayoutItem> parse_group_layout_item(const JsonValue& json, int depth = 0) {
    if (depth > kMaxSchemaNestingDepth) {
        return std::nullopt;
    }
    if (is_finite_json_number(&json)) {
        GroupLayoutItem item;
        item.is_group = false;
        item.id = static_cast<int>(json.as_number());
        return item;
    }
    if (!json.is_object()) {
        return std::nullopt;
    }
    const JsonValue* kind_v = json.find("kind");
    if (!kind_v || !kind_v->is_string()) {
        return std::nullopt;
    }

    GroupLayoutItem group;
    group.is_group = true;
    group.kind = kind_v->as_string();
    if (const JsonValue* id_v = json.find("id"); is_finite_json_number(id_v)) {
        group.id = static_cast<int>(id_v->as_number());
    }
    if (const JsonValue* opts_v = json.find("options"); opts_v && opts_v->is_object()) {
        group.options = *opts_v;
        if (const JsonValue* lbl = opts_v->find("label"); lbl && lbl->is_string()) {
            group.label = lbl->as_string();
        }
        if (const JsonValue* cond = opts_v->find("condition"); cond && cond->is_object()) {
            group.condition = parse_condition(*cond, depth + 1);
        }
    }
    if (const JsonValue* items_v = json.find("items"); items_v && items_v->is_array()) {
        group.items.reserve(items_v->as_array().size());
        for (const auto& child : items_v->as_array()) {
            if (auto parsed = parse_group_layout_item(child, depth + 1); parsed.has_value()) {
                group.items.push_back(std::move(*parsed));
            }
        }
    }
    return group;
}

void collect_layout_input_ids(
    const std::vector<GroupLayoutItem>& items,
    std::vector<int>& out_ids,
    std::unordered_set<int>& seen
) {
    for (const auto& item : items) {
        if (item.is_group) {
            collect_layout_input_ids(item.items, out_ids, seen);
        } else if (seen.insert(item.id).second) {
            out_ids.push_back(item.id);
        }
    }
}

} // namespace

std::string format_slider_note(const InputSchema& input, double value) {
    const auto resolve = [&](SliderNoteOperand operand) {
        switch (operand.kind) {
            case SliderNoteOperand::Kind::Min: return input.min_value.value_or(0.0);
            case SliderNoteOperand::Kind::Max: return input.max_value.value_or(0.0);
            case SliderNoteOperand::Kind::Value: return value;
            case SliderNoteOperand::Kind::Literal: return operand.literal;
        }
        return 0.0;
    };
    std::string note;
    for (const auto& part : input.slider_note) {
        note += part.text;
        if (part.number) {
            double number = resolve(*part.number);
            if (part.subtract) number -= resolve(*part.subtract);
            if (std::isnan(number)) note += "NaN";
            else if (std::isinf(number)) note += number < 0.0 ? "-Infinity" : "Infinity";
            else note += format_js_number(number);
        }
    }
    return note;
}

std::optional<size_t> NodeSchema::find_output_index(int output_id) const noexcept {
    for (size_t i = 0; i < outputs.size(); ++i) {
        if (outputs[i].id == output_id) return i;
    }
    return std::nullopt;
}

const OutputSchema* NodeSchema::find_output(int output_id) const noexcept {
    for (const auto& out : outputs) {
        if (out.id == output_id) return &out;
    }
    return nullptr;
}

std::optional<size_t> NodeSchema::find_input_index(int input_id) const noexcept {
    for (size_t i = 0; i < inputs.size(); ++i) {
        if (inputs[i].id == input_id) return i;
    }
    return std::nullopt;
}

const InputSchema* NodeSchema::find_input(int input_id) const noexcept {
    for (const auto& inp : inputs) {
        if (inp.id == input_id) return &inp;
    }
    return nullptr;
}

const InputSchema* NodeSchema::registry_method_input() const noexcept {
    if (!has_vapoursynth_method_registry(*this)) return nullptr;
    const auto* method = find_input(kVapourSynthMethodInput);
    return method && method->registry_method ? method : nullptr;
}

std::vector<int> NodeSchema::ordered_input_ids() const {
    if (precomputed_ready) {
        std::vector<int> result;
        result.reserve(cached_input_layout.size());
        for (const auto& entry : cached_input_layout) {
            result.push_back(entry.input_id);
        }
        return result;
    }

    std::vector<int> result;
    result.reserve(inputs.size());
    std::unordered_set<int> valid_ids;
    valid_ids.reserve(inputs.size());
    for (const auto& inp : inputs) {
        valid_ids.insert(inp.id);
    }

    std::unordered_set<int> seen;
    seen.reserve(inputs.size());
    if (!group_layout.empty()) {
        std::vector<int> layout_ids;
        layout_ids.reserve(inputs.size());
        collect_layout_input_ids(group_layout, layout_ids, seen);
        seen.clear();
        for (int id : layout_ids) {
            if (valid_ids.contains(id) && seen.insert(id).second) {
                result.push_back(id);
            }
        }
    }

    for (const auto& inp : inputs) {
        if (seen.insert(inp.id).second) {
            result.push_back(inp.id);
        }
    }
    return result;
}

uint32_t infer_input_port_type_mask(const InputSchema& input, const NodeSchema* owner_schema) {
    uint32_t dst_mask = infer_json_type_mask(input.type_expr, owner_schema, 0);
    for (const auto& conv_expr : input.conversion_types) {
        dst_mask |= infer_json_type_mask(conv_expr, nullptr, 0);
    }
    for (const auto& conv : input.conversions) {
        if (conv.source_mask != 0u) {
            dst_mask |= conv.source_mask;
        } else if (!conv.type_expr.is_null()) {
            dst_mask |= infer_json_type_mask(conv.type_expr, nullptr, 0);
        }
    }
    return dst_mask;
}

uint32_t infer_output_port_type_mask(const OutputSchema& output, const NodeSchema* owner_schema) {
    // Only fall back to passthrough_of if output.type_expr is completely absent (synthetic schemas);
    // in real schemas passthroughOf is strictly for bypass mode (node.is_passthrough == true).
    if (output.type_expr.is_null() && output.passthrough_of.has_value() && owner_schema != nullptr) {
        if (const InputSchema* pt_in = owner_schema->find_input(*output.passthrough_of)) {
            const uint32_t pt_mask = infer_json_type_mask(pt_in->type_expr, nullptr, 1);
            if (pt_mask != kTypeUnknown && (pt_mask & kTypeAny) == 0u) {
                return pt_mask;
            }
        }
    }
    return infer_json_type_mask(output.type_expr, owner_schema, 0);
}

uint32_t detail::port_type_mask_for_name(std::string_view name) noexcept {
    if (name == "null" || name == "never" || name == "Error") return kTypeUnknown;
    if (name == "int" || name == "uint") return kTypeNumber;
    if (name == "true" || name == "false") return kTypeBool;
    if (name == "OnnxRemBgModel" || name == "OnnxGenericModel") return kTypeOnnxModel;
    const auto mask = classify_manifest_domain(name);
    return mask == kTypeUnknown ? kTypeAny : mask;
}

uint32_t infer_type_expr_port_mask(const JsonValue& expr, const NodeSchema* owner_schema) {
    return infer_json_type_mask(expr, owner_schema, 0);
}

TypeExprChannelMasks infer_type_expr_channels(const JsonValue& expr, const NodeSchema* owner_schema) {
    return infer_json_channels(expr, owner_schema, 0);
}

std::string compute_passthrough_shape_hash(const NodeSchema& schema) {
    // Keys in every object are inserted in strict ascending ASCII order so stringify_js()
    // matches native/app/tools/extract_run_semantics.cjs byte-for-byte.
    JsonValue inputs_arr = JsonValue::make_array();
    inputs_arr.as_array().reserve(schema.inputs.size());
    for (const auto& inp : schema.inputs) {
        JsonValue inp_obj = JsonValue::make_object();
        if (inp.fused_output_id.has_value()) {
            inp_obj.set("fusedOutputId", *inp.fused_output_id);
        } else {
            inp_obj.set("fusedOutputId", JsonValue(nullptr));
        }
        inp_obj.set("hasHandle", inp.has_handle);
        inp_obj.set("id", inp.id);
        inp_obj.set("optional", inp.optional);
        inp_obj.set("type", inp.type_expr.is_null() ? JsonValue(nullptr) : canonicalize_json_value(inp.type_expr));
        if (!inp.type_definitions.empty()) {
            inp_obj.set("typeDefinitions", inp.type_definitions);
        } else {
            inp_obj.set("typeDefinitions", JsonValue(nullptr));
        }
        inputs_arr.as_array().push_back(std::move(inp_obj));
    }

    JsonValue iter_inputs_arr = JsonValue::make_array();
    iter_inputs_arr.as_array().reserve(schema.iterator_inputs.size());
    for (const auto& ii : schema.iterator_inputs) {
        JsonValue ii_obj = JsonValue::make_object();
        ii_obj.set("id", ii.id);
        JsonValue ids_arr = JsonValue::make_array();
        ids_arr.as_array().reserve(ii.inputs.size());
        for (int id : ii.inputs) {
            ids_arr.as_array().emplace_back(id);
        }
        ii_obj.set("inputs", std::move(ids_arr));
        ii_obj.set(
            "sequenceType",
            ii.sequence_type.is_null() ? JsonValue(nullptr) : canonicalize_json_value(ii.sequence_type)
        );
        iter_inputs_arr.as_array().push_back(std::move(ii_obj));
    }

    JsonValue iter_outputs_arr = JsonValue::make_array();
    iter_outputs_arr.as_array().reserve(schema.iterator_outputs.size());
    for (const auto& io : schema.iterator_outputs) {
        JsonValue io_obj = JsonValue::make_object();
        io_obj.set("id", io.id);
        JsonValue ids_arr = JsonValue::make_array();
        ids_arr.as_array().reserve(io.outputs.size());
        for (int id : io.outputs) {
            ids_arr.as_array().emplace_back(id);
        }
        io_obj.set("outputs", std::move(ids_arr));
        io_obj.set(
            "sequenceType",
            io.sequence_type.is_null() ? JsonValue(nullptr) : canonicalize_json_value(io.sequence_type)
        );
        iter_outputs_arr.as_array().push_back(std::move(io_obj));
    }

    JsonValue outputs_arr = JsonValue::make_array();
    outputs_arr.as_array().reserve(schema.outputs.size());
    for (const auto& out : schema.outputs) {
        JsonValue out_obj = JsonValue::make_object();
        out_obj.set("hasHandle", out.has_handle);
        out_obj.set("id", out.id);
        if (out.passthrough_of.has_value()) {
            out_obj.set("passthroughOf", *out.passthrough_of);
        } else {
            out_obj.set("passthroughOf", JsonValue(nullptr));
        }
        out_obj.set("type", out.type_expr.is_null() ? JsonValue(nullptr) : canonicalize_json_value(out.type_expr));
        outputs_arr.as_array().push_back(std::move(out_obj));
    }

    JsonValue shape = JsonValue::make_object();
    shape.set("hasSideEffects", schema.has_side_effects);
    shape.set("inputs", std::move(inputs_arr));
    shape.set("iteratorInputs", std::move(iter_inputs_arr));
    shape.set("iteratorOutputs", std::move(iter_outputs_arr));
    shape.set("kind", schema.kind.empty() ? std::string("regularNode") : schema.kind);
    shape.set("outputs", std::move(outputs_arr));
    shape.set("schemaId", schema.schema_id);
    return md5_hex(shape.stringify_js());
}

bool RunSemanticsManifest::load_from_json(const JsonValue& json, std::string* error) {
    auto fail = [&](std::string msg) -> bool {
        if (error) *error = std::move(msg);
        return false;
    };

    if (!json.is_object()) {
        return fail("Run semantics manifest must be a JSON object.");
    }

    const JsonValue* root = &json;
    if (!json.contains("schemas")) {
        const JsonValue* embedded = json.find("runSemantics");
        if (embedded && embedded->is_object()) {
            root = embedded;
        }
    }

    int version = 0;
    if (!is_exact_int_json(root->find("formatVersion"), version) || version != kFormatVersion) {
        return fail(
            "Unsupported run semantics manifest formatVersion (expected "
            + std::to_string(kFormatVersion) + ")."
        );
    }

    const JsonValue* schemas_v = root->find("schemas");
    if (!schemas_v || !schemas_v->is_object()) {
        return fail("Run semantics manifest is missing a valid 'schemas' object.");
    }

    EntryMap next_entries;
    next_entries.reserve(schemas_v->as_object().size());

    for (const auto& [schema_id, entry_j] : schemas_v->as_object()) {
        if (schema_id.empty() || !entry_j.is_object()) {
            return fail("Run semantics manifest contains a malformed schema entry.");
        }
        const JsonValue* shape_v = entry_j.find("shape");
        if (!shape_v || !shape_v->is_string() || !is_valid_md5_hex(shape_v->as_string())) {
            return fail("Run semantics manifest entry '" + schema_id + "' has an invalid shape hash.");
        }

        const JsonValue* pt_v = entry_j.find("passthrough");
        if (!pt_v) {
            return fail("Run semantics manifest entry '" + schema_id + "' is missing 'passthrough'.");
        }

        SchemaPassthroughSemantics sem;
        sem.shape_hash = shape_v->as_string();
        if (pt_v->is_null()) {
            sem.can_passthrough = false;
        } else if (pt_v->is_array()) {
            const auto& pairs = pt_v->as_array();
            if (pairs.empty()) {
                return fail(
                    "Run semantics manifest entry '" + schema_id + "' has an empty passthrough mapping."
                );
            }
            sem.can_passthrough = true;
            sem.output_to_input.reserve(pairs.size());
            std::unordered_set<int> seen_outputs;
            seen_outputs.reserve(pairs.size());
            for (const auto& pair_j : pairs) {
                if (!pair_j.is_array() || pair_j.as_array().size() != 2u) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id
                        + "' has a malformed passthrough pair."
                    );
                }
                int out_id = 0;
                int in_id = 0;
                if (!is_exact_int_json(&pair_j.as_array()[0], out_id)
                    || !is_exact_int_json(&pair_j.as_array()[1], in_id)) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id
                        + "' has non-integer passthrough port IDs."
                    );
                }
                if (!seen_outputs.insert(out_id).second) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id
                        + "' has duplicate passthrough output ID " + std::to_string(out_id) + "."
                    );
                }
                sem.output_to_input.emplace_back(out_id, in_id);
            }
        } else {
            return fail(
                "Run semantics manifest entry '" + schema_id
                + "' has invalid 'passthrough' (expected null or array of [outputId, inputId])."
            );
        }

        auto parse_port_facts = [&](const char* field_name, std::vector<ManifestPortTypeFact>& out_facts) -> bool {
            const JsonValue* arr_v = entry_j.find(field_name);
            if (!arr_v || arr_v->is_null()) {
                return true;
            }
            if (!arr_v->is_array()) {
                return fail(
                    "Run semantics manifest entry '" + schema_id + "' has invalid '"
                    + std::string(field_name) + "' (expected array)."
                );
            }
            const auto& arr = arr_v->as_array();
            out_facts.reserve(arr.size());
            std::unordered_set<int> seen_ports;
            seen_ports.reserve(arr.size());
            for (const auto& item : arr) {
                if (!item.is_object()) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id + "' has malformed port fact in '"
                        + std::string(field_name) + "'."
                    );
                }
                int pid = 0;
                if (!is_exact_int_json(item.find("id"), pid) || !seen_ports.insert(pid).second) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id + "' has invalid or duplicate port id in '"
                        + std::string(field_name) + "'."
                    );
                }
                const JsonValue* doms_v = item.find("domains");
                if (!doms_v || !doms_v->is_array()) {
                    return fail(
                        "Run semantics manifest entry '" + schema_id + "' port " + std::to_string(pid)
                        + " is missing 'domains' array."
                    );
                }
                ManifestPortTypeFact fact;
                fact.port_id = pid;
                fact.domain_mask = kTypeUnknown;
                for (const auto& dv : doms_v->as_array()) {
                    if (!dv.is_string()) {
                        return fail(
                            "Run semantics manifest entry '" + schema_id + "' port " + std::to_string(pid)
                            + " contains non-string domain."
                        );
                    }
                    const uint32_t m = classify_manifest_domain(dv.as_string());
                    fact.domain_mask |= m == kTypeUnknown ? kTypeAny : m;
                }
                auto parse_channels = [&](const char* ch_field, uint8_t& out_mask) -> bool {
                    const JsonValue* ch_v = item.find(ch_field);
                    if (!ch_v || ch_v->is_null()) {
                        out_mask = kChannelsAny;
                        return true;
                    }
                    if (!ch_v->is_array()) {
                        return fail(
                            "Run semantics manifest entry '" + schema_id + "' port " + std::to_string(pid)
                            + " has invalid '" + std::string(ch_field) + "'."
                        );
                    }
                    uint8_t acc = kChannelsNone;
                    for (const auto& cv : ch_v->as_array()) {
                        int c = 0;
                        if (!is_exact_int_json(&cv, c) || c < 1) {
                            return fail(
                                "Run semantics manifest entry '" + schema_id + "' port " + std::to_string(pid)
                                + " has invalid channel count."
                            );
                        }
                        acc = static_cast<uint8_t>(acc | channel_count_to_mask(c));
                    }
                    out_mask = acc == kChannelsNone ? kChannelsAny : acc;
                    return true;
                };
                if (!parse_channels("imageChannels", fact.image_channels)) return false;
                if (!parse_channels("colorChannels", fact.color_channels)) return false;
                out_facts.push_back(std::move(fact));
            }
            return true;
        };

        if (!parse_port_facts("inputDefaults", sem.input_defaults)) return false;
        if (!parse_port_facts("outputDefaults", sem.output_defaults)) return false;

        next_entries[schema_id] = std::move(sem);
    }

    entries_ = std::move(next_entries);
    if (error) error->clear();
    return true;
}

const ManifestPortTypeFact* SchemaPassthroughSemantics::find_input_default(int input_id) const noexcept {
    for (const auto& f : input_defaults) {
        if (f.port_id == input_id) return &f;
    }
    return nullptr;
}

const ManifestPortTypeFact* SchemaPassthroughSemantics::find_output_default(int output_id) const noexcept {
    for (const auto& f : output_defaults) {
        if (f.port_id == output_id) return &f;
    }
    return nullptr;
}

void RunSemanticsManifest::merge_from(const RunSemanticsManifest& fallback) {
    if (fallback.entries_.empty()) return;
    for (const auto& [sid, entry] : fallback.entries_) {
        entries_.try_emplace(sid, entry);
    }
}

const SchemaPassthroughSemantics* RunSemanticsManifest::find(std::string_view schema_id) const noexcept {
    const auto it = entries_.find(schema_id);
    return it == entries_.end() ? nullptr : &it->second;
}

const SchemaPassthroughSemantics* RunSemanticsManifest::find_matching(const NodeSchema& schema) const {
    const SchemaPassthroughSemantics* entry = find(schema.schema_id);
    if (!entry) return nullptr;
    if (schema.precomputed_ready && !schema.passthrough_shape_hash.empty()) {
        return entry->shape_hash == schema.passthrough_shape_hash ? entry : nullptr;
    }
    return entry->shape_hash == compute_passthrough_shape_hash(schema) ? entry : nullptr;
}

std::string describe_port_type_mask(uint32_t mask) {
    struct NamedBit {
        uint32_t bit;
        const char* label;
    };
    static constexpr NamedBit kNames[] = {
        {kTypeImage, "Image"},
        {kTypeNumber, "number"},
        {kTypeString, "string"},
        {kTypeBool, "bool"},
        {kTypeColor, "Color"},
        {kTypeDirectory, "Directory"},
        {kTypeFile, "File"},
        {kTypeSeed, "Seed"},
        {kTypeAudio, "Audio"},
        {kTypeAudioStream, "AudioStream"},
        {kTypeVideo, "Video"},
        {kTypeVideoClip, "VideoClip"},
        {kTypeVsFilter, "VSFilter"},
        {kTypePyTorchModel, "PyTorchModel"},
        {kTypePyTorchScript, "PyTorchScript"},
        {kTypeNcnnNetwork, "NcnnNetwork"},
        {kTypeOnnxModel, "OnnxModel"},
        {kTypeTensorRtEngine, "TensorRTEngine"},
        {kTypeMiGraphX, "MIGraphXProgram"},
        {kTypeImageMetadata, "ImageMetadata"},
        {kTypeColourInfo, "ColourInfo"},
        {kTypeSequence, "Sequence"},
    };
    std::string out;
    for (const auto& entry : kNames) {
        if ((mask & entry.bit) != 0u) {
            if (!out.empty()) out += " | ";
            out += entry.label;
        }
    }
    return out.empty() ? std::string("unknown") : out;
}

struct SchemaCatalog::CompiledTypes {
    std::once_flag once;
    std::optional<navi::CatalogFunctions> functions;
};

SchemaCatalog::SchemaCatalog()
    : compiled_types_(std::make_shared<CompiledTypes>()), generation_(next_catalog_generation()) {}

const navi::CatalogFunctions& SchemaCatalog::type_functions() const {
    std::call_once(compiled_types_->once, [this] { compiled_types_->functions.emplace(*this); });
    return *compiled_types_->functions;
}

bool SchemaCatalog::parse_hex_color(std::string_view hex, float& r, float& g, float& b) noexcept {
    if (hex.size() == 7 && hex[0] == '#') {
        hex.remove_prefix(1);
    } else if (hex.size() != 6) {
        return false;
    }
    const int r1 = hex_nibble(hex[0]), r2 = hex_nibble(hex[1]);
    const int g1 = hex_nibble(hex[2]), g2 = hex_nibble(hex[3]);
    const int b1 = hex_nibble(hex[4]), b2 = hex_nibble(hex[5]);
    if (r1 < 0 || r2 < 0 || g1 < 0 || g2 < 0 || b1 < 0 || b2 < 0) return false;
    r = static_cast<float>((r1 << 4) | r2) / 255.0f;
    g = static_cast<float>((g1 << 4) | g2) / 255.0f;
    b = static_cast<float>((b1 << 4) | b2) / 255.0f;
    return true;
}

void SchemaCatalog::clear() {
    compiled_types_ = std::make_shared<CompiledTypes>();
    schemas_.clear();
    categories_.clear();
    node_groups_.clear();
    schema_order_.clear();
    category_order_.clear();
    has_live_backend_ = false;
    live_schema_ids_.clear();
    staged_edit_only_ids_.clear();
    run_semantics_.clear();
    generation_ = next_catalog_generation();
}

void SchemaCatalog::register_schema(NodeSchema schema) {
    compiled_types_ = std::make_shared<CompiledTypes>();
    finalize_node_schema(schema);
    const std::string key = schema.schema_id;
    const bool is_new = !schemas_.contains(key);
    schemas_[key] = std::make_shared<const NodeSchema>(std::move(schema));
    if (is_new) {
        schema_order_.push_back(key);
    }
    if (has_live_backend_) {
        live_schema_ids_.insert(key);
    }
    generation_ = next_catalog_generation();
}

void SchemaCatalog::register_category(CategoryInfo category) {
    const std::string key = category.id;
    const bool is_new = !categories_.contains(key);
    for (const auto& grp : category.groups) {
        if (!grp.id.empty()) {
            node_groups_[grp.id] = std::make_shared<const NodeGroupInfo>(grp);
        }
    }
    categories_[key] = std::make_shared<const CategoryInfo>(std::move(category));
    if (is_new) {
        category_order_.push_back(key);
    }
    generation_ = next_catalog_generation();
}

bool SchemaCatalog::load_from_nodes_response(const JsonValue& json) {
    if (!json.is_object()) return false;
    const JsonValue* nodes_v = json.find("nodes");
    if (!nodes_v || !nodes_v->is_array()) return false;

    SchemaMap next_schemas;
    CategoryMap next_cats;
    NodeGroupMap next_groups;
    std::vector<std::string> next_schema_order;
    std::vector<std::string> next_cat_order;

    if (const JsonValue* cats_v = json.find("categories"); cats_v && cats_v->is_array()) {
        next_cat_order.reserve(cats_v->as_array().size());
        for (const auto& cj : cats_v->as_array()) {
            if (!cj.is_object()) continue;
            const JsonValue* id = cj.find("id");
            if (!id || !id->is_string()) continue;
            CategoryInfo cat;
            cat.id = id->as_string();
            const JsonValue* name = cj.find("name");
            cat.has_name = name && name->is_string();
            if (cat.has_name) cat.name = name->as_string();
            if (const JsonValue* desc = cj.find("description"); desc && desc->is_string()) {
                cat.description = desc->as_string();
            }
            if (const JsonValue* icon = cj.find("icon"); icon && icon->is_string()) {
                cat.icon = icon->as_string();
            }
            if (const JsonValue* color = cj.find("color"); color && color->is_string()) {
                cat.color_hex = color->as_string();
                parse_hex_color(cat.color_hex, cat.r, cat.g, cat.b);
            }
            if (const JsonValue* grps = cj.find("groups"); grps && grps->is_array()) {
                cat.groups.reserve(grps->as_array().size());
                for (const auto& gj : grps->as_array()) {
                    if (!gj.is_object()) continue;
                    const JsonValue* gid = gj.find("id");
                    if (!gid || !gid->is_string()) continue;
                    NodeGroupInfo grp;
                    grp.id = gid->as_string();
                    if (const JsonValue* gc = gj.find("category"); gc && gc->is_string()) {
                        grp.category = gc->as_string();
                    } else {
                        grp.category = cat.id;
                    }
                    const JsonValue* group_name = gj.find("name");
                    grp.has_name = group_name && group_name->is_string();
                    if (grp.has_name) grp.name = group_name->as_string();
                    if (const JsonValue* ord = gj.find("order"); ord && ord->is_array()) {
                        grp.order.reserve(ord->as_array().size());
                        for (const auto& item : ord->as_array()) {
                            if (item.is_string()) {
                                grp.order.push_back(item.as_string());
                            }
                        }
                    }
                    const std::string grp_id = grp.id;
                    next_groups[grp_id] = std::make_shared<const NodeGroupInfo>(grp);
                    cat.groups.push_back(std::move(grp));
                }
            }
            const std::string cat_id = cat.id;
            if (!next_cats.contains(cat_id)) {
                next_cat_order.push_back(cat_id);
            }
            next_cats[cat_id] = std::make_shared<const CategoryInfo>(std::move(cat));
        }
    }

    next_schema_order.reserve(nodes_v->as_array().size());
    for (const auto& nj : nodes_v->as_array()) {
        if (!nj.is_object()) continue;
        const JsonValue* sid = nj.find("schemaId");
        if (!sid || !sid->is_string()) continue;
        NodeSchema s;
        s.schema_id = sid->as_string();
        if (const JsonValue* v = nj.find("name"); v && v->is_string()) s.name = v->as_string();
        if (const JsonValue* v = nj.find("category"); v && v->is_string()) s.category = v->as_string();
        if (const JsonValue* v = nj.find("nodeGroup"); v && v->is_string()) s.node_group = v->as_string();
        if (const JsonValue* v = nj.find("description"); v && v->is_string()) s.description = v->as_string();
        if (const JsonValue* v = nj.find("icon"); v && v->is_string()) s.icon = v->as_string();
        if (const JsonValue* v = nj.find("kind"); v && v->is_string()) s.kind = v->as_string();
        if (const JsonValue* v = nj.find("hasSideEffects"); v && v->is_bool()) s.has_side_effects = v->as_bool();
        if (const JsonValue* v = nj.find("deprecated"); v && v->is_bool()) s.deprecated = v->as_bool();
        if (const auto* info = nj.find("keyInfo"); info && info->is_object()) {
            const auto* kind = info->find("kind");
            const auto* expression = info->find("expression");
            const auto name = kind ? std::string_view(kind->as_string()) : std::string_view{};
            int input = -1;
            if (name == "type" && expression) {
                s.key_info = NodeKeyInfo{NodeKeyInfo::Kind::Type, -1, *expression};
            } else if ((name == "enum" || name == "number") && is_exact_int_json(info->find("inputId"), input)) {
                s.key_info = NodeKeyInfo{name == "enum" ? NodeKeyInfo::Kind::Enum : NodeKeyInfo::Kind::Number, input, {}};
            }
        }

        if (const JsonValue* kws = nj.find("keywords"); kws && kws->is_array()) {
            s.keywords.reserve(kws->as_array().size());
            for (const auto& kw : kws->as_array()) {
                if (kw.is_string()) s.keywords.push_back(kw.as_string());
            }
        }
        if (const JsonValue* sa = nj.find("seeAlso"); sa && sa->is_array()) {
            s.see_also.reserve(sa->as_array().size());
            for (const auto& item : sa->as_array()) {
                if (item.is_string() && !item.as_string().empty()) {
                    s.see_also.push_back(item.as_string());
                }
            }
        }
        if (const JsonValue* feats = nj.find("features"); feats && feats->is_array()) {
            s.features.reserve(feats->as_array().size());
            for (const auto& ft : feats->as_array()) {
                if (ft.is_string()) s.features.push_back(ft.as_string());
            }
        }
        if (const JsonValue* suggestions = nj.find("suggestions"); suggestions && suggestions->is_array()) {
            for (const auto& item : suggestions->as_array()) {
                const auto* query = item.find("query");
                const auto* values = item.find("inputs");
                if (!query || !query->is_string() || !values || !values->is_object()) continue;
                NodeSpecialSuggestion suggestion;
                suggestion.query = query->as_string();
                if (const auto* name = item.find("name"); name && name->is_string()) suggestion.name = name->as_string();
                int parsed_id = -1;
                if (is_exact_int_json(item.find("parseInput"), parsed_id) && parsed_id >= 0) {
                    suggestion.parse_input = parsed_id;
                }
                for (const auto& [key, value] : values->as_object()) {
                    int id = -1;
                    const auto parsed = std::from_chars(key.data(), key.data() + key.size(), id);
                    if (parsed.ec != std::errc{} || parsed.ptr != key.data() + key.size() || id < 0) break;
                    suggestion.inputs.emplace_back(id, value);
                }
                if (suggestion.inputs.size() == values->as_object().size()) s.suggestions.push_back(std::move(suggestion));
            }
        }
        if (const JsonValue* layout = nj.find("groupLayout"); layout && layout->is_array()) {
            s.group_layout.reserve(layout->as_array().size());
            for (const auto& item : layout->as_array()) {
                if (auto parsed = parse_group_layout_item(item); parsed.has_value()) {
                    s.group_layout.push_back(std::move(*parsed));
                }
            }
        }

        if (const JsonValue* ins = nj.find("inputs"); ins && ins->is_array()) {
            s.inputs.reserve(ins->as_array().size());
            for (const auto& ij : ins->as_array()) {
                if (!ij.is_object()) continue;
                InputSchema inp;
                if (const JsonValue* v = ij.find("id"); is_finite_json_number(v)) inp.id = static_cast<int>(v->as_number());
                if (const JsonValue* v = ij.find("label"); v && v->is_string()) inp.label = v->as_string();
                if (const JsonValue* v = ij.find("kind"); v && v->is_string()) inp.kind = v->as_string();
                if (const JsonValue* v = ij.find("optional"); v && v->is_bool()) inp.optional = v->as_bool();
                if (const JsonValue* v = ij.find("hasHandle"); v && v->is_bool()) inp.has_handle = v->as_bool();
                if (const JsonValue* def = ij.find("def"); def && !def->is_null()) {
                    if (!def->is_number() || std::isfinite(def->as_number())) {
                        inp.has_default = true;
                        inp.default_value = *def;
                    }
                }
                if (const JsonValue* v = ij.find("description"); v && v->is_string()) inp.description = v->as_string();
                if (const JsonValue* v = ij.find("hint"); v && v->is_bool()) inp.hint = v->as_bool();
                if (const JsonValue* v = ij.find("suggest"); v && v->is_bool()) inp.suggest = v->as_bool();
                if (const JsonValue* v = ij.find("labelStyle"); v && v->is_string()) inp.label_style = v->as_string();
                if (const JsonValue* fused = ij.find("fused"); fused && fused->is_object()) {
                    if (const JsonValue* oid = fused->find("outputId"); is_finite_json_number(oid)) {
                        inp.fused_output_id = static_cast<int>(oid->as_number());
                    }
                }
                if (const JsonValue* v = ij.find("type")) inp.type_expr = *v;
                if (const JsonValue* v = ij.find("typeDefinitions"); v && v->is_string()) {
                    inp.type_definitions = v->as_string();
                }
                if (const JsonValue* v = ij.find("adapt"); v && !v->is_null()) inp.adapt_expr = *v;
                if (const JsonValue* v = ij.find("followsInputs"); v && v->is_bool()) {
                    inp.follows_inputs = v->as_bool();
                }
                if (const JsonValue* convs = ij.find("conversions"); convs && convs->is_array()) {
                    inp.conversion_types.reserve(convs->as_array().size());
                    inp.conversions.reserve(convs->as_array().size());
                    for (const auto& cj : convs->as_array()) {
                        if (cj.is_object()) {
                            InputConversionRule rule;
                            if (const JsonValue* ct = cj.find("type")) {
                                inp.conversion_types.push_back(*ct);
                                rule.type_expr = *ct;
                            }
                            if (const JsonValue* cc = cj.find("convert")) {
                                rule.convert_expr = *cc;
                            }
                            if (!rule.type_expr.is_null() || !rule.convert_expr.is_null()) {
                                inp.conversions.push_back(std::move(rule));
                            }
                        }
                    }
                }

                // Number / Slider / VideoSeek fields
                if (const JsonValue* v = ij.find("min"); is_finite_json_number(v)) inp.min_value = v->as_number();
                if (const JsonValue* v = ij.find("max"); is_finite_json_number(v)) inp.max_value = v->as_number();
                if (const JsonValue* v = ij.find("precision"); is_finite_json_number(v)) {
                    inp.precision = std::max(0, static_cast<int>(v->as_number()));
                }
                if (const JsonValue* v = ij.find("controlsStep"); is_finite_json_number(v) && v->as_number() > 0.0) {
                    inp.controls_step = v->as_number();
                }
                if (const JsonValue* v = ij.find("sliderStep"); is_finite_json_number(v) && v->as_number() > 0.0) {
                    inp.slider_step = v->as_number();
                } else {
                    inp.slider_step = inp.controls_step;
                }
                if (const JsonValue* v = ij.find("unit"); v && v->is_string()) inp.unit = v->as_string();
                if (const JsonValue* v = ij.find("hideTrailingZeros"); v && v->is_bool()) {
                    inp.hide_trailing_zeros = v->as_bool();
                }
                if (const JsonValue* v = ij.find("scale"); v && v->is_string()) inp.slider_scale = v->as_string();
                if (const JsonValue* ends = ij.find("ends"); ends && ends->is_array()) {
                    if (ends->as_array().size() >= 1 && ends->as_array()[0].is_string()) {
                        inp.end_min_label = ends->as_array()[0].as_string();
                    }
                    if (ends->as_array().size() >= 2 && ends->as_array()[1].is_string()) {
                        inp.end_max_label = ends->as_array()[1].as_string();
                    }
                }
                if (const JsonValue* grad = ij.find("gradient"); grad && grad->is_array()) {
                    inp.has_gradient = true;
                    for (const auto& stop : grad->as_array()) {
                        std::array<float, 3> color{};
                        if (!stop.is_string() || !parse_hex_color(stop.as_string(), color[0], color[1], color[2])) {
                            inp.slider_gradient.clear();
                            break;
                        }
                        inp.slider_gradient.push_back(color);
                    }
                }
                if (inp.kind == "slider" && inp.min_value && inp.max_value) {
                    if (const JsonValue* note = ij.find("noteExpression"); note && note->is_string()) {
                        inp.slider_note = parse_slider_note(note->as_string());
                    }
                }

                if (inp.kind == "video-seek") {
                    const auto port_id = [&](std::string_view key) -> std::optional<int> {
                        int id = -1;
                        return is_exact_int_json(ij.find(key), id) && id >= 0 ? std::optional<int>{id} : std::nullopt;
                    };
                    inp.seek_frames_input_id = port_id("framesInput");
                    inp.seek_in_input_id = port_id("inInput");
                    inp.seek_out_input_id = port_id("outInput");
                    inp.seek_frame_count_output_id = port_id("frameCountOutput");
                    inp.seek_fps_output_id = port_id("fpsOutput");
                }

                // Text fields
                if (const JsonValue* v = ij.find("multiline"); v && v->is_bool()) inp.multiline = v->as_bool();
                if (const JsonValue* v = ij.find("minLength"); is_finite_json_number(v) && v->as_number() >= 0.0) {
                    inp.min_length = static_cast<size_t>(v->as_number());
                }
                if (const JsonValue* v = ij.find("maxLength"); is_finite_json_number(v) && v->as_number() >= 0.0) {
                    inp.max_length = static_cast<size_t>(v->as_number());
                }
                if (const JsonValue* v = ij.find("placeholder"); v && v->is_string()) {
                    inp.placeholder = v->as_string();
                    inp.has_placeholder = true;
                }
                if (const JsonValue* v = ij.find("allowEmptyString"); v && v->is_bool()) {
                    inp.allow_empty_string = v->as_bool();
                }
                if (const JsonValue* v = ij.find("invalidPattern"); v && v->is_string()) {
                    inp.invalid_pattern = v->as_string();
                }

                // Dropdown fields
                if (const JsonValue* v = ij.find("preferredStyle"); v && v->is_string()) {
                    inp.preferred_style = v->as_string();
                }
                if (const JsonValue* opts = ij.find("options"); opts && opts->is_array()) {
                    inp.options.reserve(opts->as_array().size());
                    for (const auto& oj : opts->as_array()) {
                        if (!oj.is_object()) continue;
                        const JsonValue* opt_val = oj.find("value");
                        if (!opt_val || (!opt_val->is_string() && !is_finite_json_number(opt_val))) continue;
                        DropdownOption opt;
                        if (const JsonValue* lbl = oj.find("option"); lbl && lbl->is_string()) {
                            opt.label = lbl->as_string();
                        }
                        opt.value = *opt_val;
                        if (const JsonValue* ic = oj.find("icon"); ic && ic->is_string()) {
                            opt.icon = ic->as_string();
                        }
                        if (const JsonValue* desc = oj.find("description"); desc && desc->is_string()) {
                            opt.description = desc->as_string();
                        }
                        if (const JsonValue* cond = oj.find("condition"); cond && cond->is_object()) {
                            opt.condition = parse_condition(*cond);
                        }
                        if (const JsonValue* opt_type = oj.find("type")) {
                            opt.type_expr = *opt_type;
                        }
                        inp.options.push_back(std::move(opt));
                    }
                }
                if (const JsonValue* dgrps = ij.find("groups"); dgrps && dgrps->is_array()) {
                    inp.dropdown_groups.reserve(dgrps->as_array().size());
                    for (const auto& dgj : dgrps->as_array()) {
                        if (!dgj.is_object()) continue;
                        const JsonValue* sa = dgj.find("startAt");
                        if (!sa || (!sa->is_string() && !is_finite_json_number(sa))) continue;
                        DropdownGroup dg;
                        if (const JsonValue* lbl = dgj.find("label"); lbl && lbl->is_string()) {
                            dg.label = lbl->as_string();
                        }
                        dg.start_at = *sa;
                        inp.dropdown_groups.push_back(std::move(dg));
                    }
                }

                // File fields
                if (const JsonValue* v = ij.find("fileKind"); v && v->is_string()) inp.file_kind = v->as_string();
                if (const JsonValue* fts = ij.find("filetypes"); fts && fts->is_array()) {
                    inp.filetypes.reserve(fts->as_array().size());
                    for (const auto& ft : fts->as_array()) {
                        if (ft.is_string() && !ft.as_string().empty()) {
                            inp.filetypes.push_back(ft.as_string());
                        }
                    }
                }
                if (const JsonValue* v = ij.find("primaryInput"); v && v->is_bool()) inp.primary_input = v->as_bool();

                // Color fields
                if (const JsonValue* chs = ij.find("channels"); chs && chs->is_array()) {
                    inp.color_channels.reserve(chs->as_array().size());
                    for (const auto& ch : chs->as_array()) {
                        if (is_finite_json_number(&ch)) {
                            const int c = static_cast<int>(ch.as_number());
                            if (c > 0 && std::find(inp.color_channels.begin(), inp.color_channels.end(), c) == inp.color_channels.end()) {
                                inp.color_channels.push_back(c);
                            }
                        }
                    }
                }

                // Static value fields
                if (inp.kind == "static") {
                    if (const JsonValue* v = ij.find("value"); v && v->is_string()) {
                        inp.static_value = v->as_string();
                    }
                }

                s.inputs.push_back(std::move(inp));
            }
        }

        if (const JsonValue* outs = nj.find("outputs"); outs && outs->is_array()) {
            s.outputs.reserve(outs->as_array().size());
            for (const auto& oj : outs->as_array()) {
                if (!oj.is_object()) continue;
                OutputSchema out;
                if (const JsonValue* v = oj.find("id"); is_finite_json_number(v)) out.id = static_cast<int>(v->as_number());
                if (const JsonValue* v = oj.find("label"); v && v->is_string()) out.label = v->as_string();
                if (const JsonValue* v = oj.find("kind"); v && v->is_string()) out.kind = v->as_string();
                if (const JsonValue* v = oj.find("hasHandle"); v && v->is_bool()) out.has_handle = v->as_bool();
                if (const JsonValue* pt = oj.find("passthroughOf"); is_finite_json_number(pt)) {
                    out.passthrough_of = static_cast<int>(pt->as_number());
                }
                if (const JsonValue* v = oj.find("description"); v && v->is_string()) out.description = v->as_string();
                if (const JsonValue* v = oj.find("suggest"); v && v->is_bool()) out.suggest = v->as_bool();
                if (const JsonValue* v = oj.find("type")) out.type_expr = *v;
                if (const JsonValue* v = oj.find("neverReason"); v && v->is_string()) {
                    out.never_reason = v->as_string();
                }
                s.outputs.push_back(std::move(out));
            }
        }

        if (const JsonValue* iis = nj.find("iteratorInputs"); iis && iis->is_array()) {
            s.iterator_inputs.reserve(iis->as_array().size());
            for (const auto& iij : iis->as_array()) {
                if (!iij.is_object()) continue;
                IteratorInputSchema ii;
                if (const JsonValue* v = iij.find("id"); is_finite_json_number(v)) {
                    ii.id = static_cast<int>(v->as_number());
                }
                if (const JsonValue* arr = iij.find("inputs"); arr && arr->is_array()) {
                    ii.inputs.reserve(arr->as_array().size());
                    for (const auto& item : arr->as_array()) {
                        if (is_finite_json_number(&item)) {
                            ii.inputs.push_back(static_cast<int>(item.as_number()));
                        }
                    }
                }
                if (const JsonValue* st = iij.find("sequenceType")) {
                    ii.sequence_type = *st;
                }
                s.iterator_inputs.push_back(std::move(ii));
            }
        }

        if (const JsonValue* ios = nj.find("iteratorOutputs"); ios && ios->is_array()) {
            s.iterator_outputs.reserve(ios->as_array().size());
            for (const auto& ioj : ios->as_array()) {
                if (!ioj.is_object()) continue;
                IteratorOutputSchema io;
                if (const JsonValue* v = ioj.find("id"); is_finite_json_number(v)) {
                    io.id = static_cast<int>(v->as_number());
                }
                if (const JsonValue* arr = ioj.find("outputs"); arr && arr->is_array()) {
                    io.outputs.reserve(arr->as_array().size());
                    for (const auto& item : arr->as_array()) {
                        if (is_finite_json_number(&item)) {
                            io.outputs.push_back(static_cast<int>(item.as_number()));
                        }
                    }
                }
                if (const JsonValue* st = ioj.find("sequenceType")) {
                    io.sequence_type = *st;
                }
                s.iterator_outputs.push_back(std::move(io));
            }
        }

        finalize_node_schema(s);
        const std::string schema_id = s.schema_id;
        if (!next_schemas.contains(schema_id)) {
            next_schema_order.push_back(schema_id);
        }
        next_schemas[schema_id] = std::make_shared<const NodeSchema>(std::move(s));
    }

    SchemaIdSet next_staged_edit_only;
    if (const JsonValue* ec = json.find("editorCatalog"); ec && ec->is_object()) {
        if (const JsonValue* staged = ec->find("stagedEditOnlySchemaIds"); staged && staged->is_array()) {
            next_staged_edit_only.reserve(staged->as_array().size());
            for (const auto& item : staged->as_array()) {
                if (item.is_string() && next_schemas.contains(item.as_string())) {
                    next_staged_edit_only.insert(item.as_string());
                }
            }
        }
    }

    RunSemanticsManifest next_run_semantics;
    if (const JsonValue* rs = json.find("runSemantics"); rs && rs->is_object()) {
        (void)next_run_semantics.load_from_json(*rs);
    }

    // Compile before publishing the replacement. A bad plugin declaration leaves
    // the previous catalog usable and reports the error at the catalog boundary.
    SchemaCatalog candidate;
    candidate.schemas_ = std::move(next_schemas);
    candidate.schema_order_ = std::move(next_schema_order);
    try {
        candidate.type_functions();
    } catch (const std::runtime_error& error) {
        write_app_log("Invalid node type declarations: " + std::string(error.what()));
        return false;
    }
    compiled_types_ = std::move(candidate.compiled_types_);
    schemas_ = std::move(candidate.schemas_);
    categories_ = std::move(next_cats);
    node_groups_ = std::move(next_groups);
    schema_order_ = std::move(candidate.schema_order_);
    category_order_ = std::move(next_cat_order);
    has_live_backend_ = false;
    live_schema_ids_.clear();
    staged_edit_only_ids_ = std::move(next_staged_edit_only);
    run_semantics_ = std::move(next_run_semantics);
    generation_ = next_catalog_generation();
    return true;
}

NodeAvailability SchemaCatalog::availability(std::string_view schema_id) const noexcept {
    if (!schemas_.contains(schema_id)) {
        return NodeAvailability::Unknown;
    }
    if (has_live_backend_) {
        return live_schema_ids_.contains(schema_id)
            ? NodeAvailability::LiveAvailable
            : NodeAvailability::EditOnlyUnavailableInLive;
    }
    return staged_edit_only_ids_.contains(schema_id)
        ? NodeAvailability::StagedEditOnlyPreStart
        : NodeAvailability::OfflineBase;
}

bool SchemaCatalog::is_live_available(std::string_view schema_id) const noexcept {
    return availability(schema_id) == NodeAvailability::LiveAvailable;
}

bool SchemaCatalog::is_staged_edit_only(std::string_view schema_id) const noexcept {
    return staged_edit_only_ids_.contains(schema_id);
}

size_t SchemaCatalog::edit_only_node_count() const noexcept {
    if (has_live_backend_) {
        return schemas_.size() >= live_schema_ids_.size()
            ? (schemas_.size() - live_schema_ids_.size())
            : 0u;
    }
    return staged_edit_only_ids_.size();
}

void SchemaCatalog::mark_live_backend() {
    has_live_backend_ = true;
    live_schema_ids_.clear();
    live_schema_ids_.reserve(schemas_.size());
    for (const std::string& sid : schema_order_) {
        if (schemas_.contains(sid)) {
            live_schema_ids_.insert(sid);
        }
    }
    staged_edit_only_ids_.clear();
    generation_ = next_catalog_generation();
}

void SchemaCatalog::set_staged_edit_only_ids(std::vector<std::string> schema_ids) {
    staged_edit_only_ids_.clear();
    staged_edit_only_ids_.reserve(schema_ids.size());
    for (auto& sid : schema_ids) {
        if (schemas_.contains(sid)) {
            staged_edit_only_ids_.insert(std::move(sid));
        }
    }
    generation_ = next_catalog_generation();
}

std::shared_ptr<const SchemaCatalog> SchemaCatalog::compose_editor_catalog(
    const std::shared_ptr<const SchemaCatalog>& live_catalog,
    const std::shared_ptr<const SchemaCatalog>& offline_catalog
) {
    const bool has_live = (live_catalog != nullptr && !live_catalog->empty());
    const bool has_offline = (offline_catalog != nullptr && !offline_catalog->empty());

    if (!has_live && !has_offline) {
        return std::make_shared<const SchemaCatalog>();
    }
    if (!has_live) {
        return offline_catalog;
    }
    if (!has_offline) {
        if (live_catalog->has_live_backend()) {
            return live_catalog;
        }
        auto promoted = std::make_shared<SchemaCatalog>(*live_catalog);
        promoted->mark_live_backend();
        return promoted;
    }

    auto merged = std::make_shared<SchemaCatalog>();
    merged->has_live_backend_ = true;

    // 1. Merge categories & node groups (live authoritative on shared IDs; preserve offline-only additions).
    merged->category_order_.reserve(live_catalog->category_order_.size() + offline_catalog->category_order_.size());
    for (const std::string& cid : live_catalog->category_order_) {
        const auto lit = live_catalog->categories_.find(cid);
        if (lit == live_catalog->categories_.end() || !lit->second) continue;

        CategoryPtr chosen_cat = lit->second;
        if (const auto oit = offline_catalog->categories_.find(cid);
            oit != offline_catalog->categories_.end() && oit->second) {
            std::unordered_set<std::string_view> live_grp_ids;
            live_grp_ids.reserve(lit->second->groups.size());
            for (const auto& g : lit->second->groups) {
                live_grp_ids.insert(g.id);
            }
            bool has_extra_group = false;
            for (const auto& g : oit->second->groups) {
                if (!live_grp_ids.contains(g.id)) {
                    has_extra_group = true;
                    break;
                }
            }
            if (has_extra_group) {
                auto extended = std::make_shared<CategoryInfo>(*lit->second);
                for (const auto& g : oit->second->groups) {
                    if (!live_grp_ids.contains(g.id)) {
                        extended->groups.push_back(g);
                    }
                }
                chosen_cat = std::move(extended);
            }
        }
        merged->categories_[cid] = std::move(chosen_cat);
        merged->category_order_.push_back(cid);
    }
    for (const std::string& cid : offline_catalog->category_order_) {
        if (merged->categories_.contains(cid)) continue;
        const auto oit = offline_catalog->categories_.find(cid);
        if (oit == offline_catalog->categories_.end() || !oit->second) continue;
        merged->categories_[cid] = oit->second;
        merged->category_order_.push_back(cid);
    }

    merged->node_groups_.reserve(live_catalog->node_groups_.size() + offline_catalog->node_groups_.size());
    for (const auto& [gid, gptr] : live_catalog->node_groups_) {
        merged->node_groups_[gid] = gptr;
    }
    for (const auto& [gid, gptr] : offline_catalog->node_groups_) {
        if (!merged->node_groups_.contains(gid)) {
            merged->node_groups_[gid] = gptr;
        }
    }

    // 2. Merge schemas by immutable shared_ptr (live authoritative over shared IDs; zero NodeSchema copies).
    merged->schemas_.reserve(live_catalog->schemas_.size() + offline_catalog->schemas_.size());
    merged->live_schema_ids_.reserve(live_catalog->schemas_.size());
    for (const auto& [sid, sptr] : live_catalog->schemas_) {
        merged->schemas_[sid] = sptr;
        merged->live_schema_ids_.insert(sid);
    }
    for (const auto& [sid, sptr] : offline_catalog->schemas_) {
        if (!merged->schemas_.contains(sid)) {
            merged->schemas_[sid] = sptr;
        }
    }

    // Preserve staged-edit-only marker set from offline manifest for schemas present in merged.
    merged->staged_edit_only_ids_.reserve(offline_catalog->staged_edit_only_ids_.size());
    for (const std::string& sid : offline_catalog->staged_edit_only_ids_) {
        if (merged->schemas_.contains(sid)) {
            merged->staged_edit_only_ids_.insert(sid);
        }
    }

    // 3. Canonical schema order: preserve offline's full package order, then append any live-only schemas.
    merged->schema_order_.reserve(merged->schemas_.size());
    std::unordered_set<std::string_view> emitted;
    emitted.reserve(merged->schemas_.size());
    for (const std::string& sid : offline_catalog->schema_order_) {
        if (merged->schemas_.contains(sid) && emitted.insert(sid).second) {
            merged->schema_order_.push_back(sid);
        }
    }
    for (const std::string& sid : live_catalog->schema_order_) {
        if (merged->schemas_.contains(sid) && emitted.insert(sid).second) {
            merged->schema_order_.push_back(sid);
        }
    }

    // 4. Preserve shape-hash-verified run semantics from live and offline catalogs (live preferred).
    merged->run_semantics_ = live_catalog->run_semantics_;
    merged->run_semantics_.merge_from(offline_catalog->run_semantics_);

    merged->generation_ = next_catalog_generation();
    return merged;
}

const NodeSchema* SchemaCatalog::find(std::string_view schema_id) const noexcept {
    const auto it = schemas_.find(schema_id);
    return it == schemas_.end() ? nullptr : it->second.get();
}

const CategoryInfo* SchemaCatalog::find_category(std::string_view category_id) const noexcept {
    const auto it = categories_.find(category_id);
    return it == categories_.end() ? nullptr : it->second.get();
}

const NodeGroupInfo* SchemaCatalog::find_node_group(std::string_view group_id) const noexcept {
    const auto it = node_groups_.find(group_id);
    return it == node_groups_.end() ? nullptr : it->second.get();
}

std::string SchemaCatalog::fallback_display_name(std::string_view schema_id) {
    const size_t last_colon = schema_id.rfind(':');
    const std::string_view tail = (last_colon == std::string_view::npos)
        ? schema_id
        : schema_id.substr(last_colon + 1);
    std::string out;
    out.reserve(tail.size());
    bool upper_next = true;
    for (char ch : tail) {
        if (ch == '_' || ch == '-') {
            out.push_back(' ');
            upper_next = true;
        } else {
            const unsigned char uch = static_cast<unsigned char>(ch);
            out.push_back(static_cast<char>(upper_next ? std::toupper(uch) : ch));
            upper_next = false;
        }
    }
    return out.empty() ? std::string(schema_id) : out;
}

void SchemaCatalog::resolve_accent_color(std::string_view schema_id, float& r, float& g, float& b) const noexcept {
    if (const NodeSchema* s = find(schema_id)) {
        if (const CategoryInfo* cat = find_category(s->category)) {
            r = cat->r;
            g = cat->g;
            b = cat->b;
            return;
        }
    }
    // Deterministic fallback matching chaiNNer's standard package accents.
    std::string_view domain = schema_id;
    const size_t first_colon = schema_id.find(':');
    if (first_colon != std::string_view::npos) {
        const size_t second_colon = schema_id.find(':', first_colon + 1);
        if (second_colon != std::string_view::npos) {
            domain = schema_id.substr(first_colon + 1, second_colon - first_colon - 1);
        }
    }
    if (domain == "image") {
        parse_hex_color("#C53030", r, g, b);
    } else if (domain == "utility") {
        parse_hex_color("#00A3C4", r, g, b);
    } else if (domain == "pytorch") {
        parse_hex_color("#DD6B20", r, g, b);
    } else if (domain == "ncnn") {
        parse_hex_color("#D53F8C", r, g, b);
    } else if (domain == "onnx") {
        parse_hex_color("#2F855A", r, g, b);
    } else if (domain == "tensorrt") {
        parse_hex_color("#68A61C", r, g, b);
    } else if (domain == "vapoursynth") {
        parse_hex_color("#805AD5", r, g, b);
    } else {
        parse_hex_color("#4A5568", r, g, b);
    }
}

} // namespace cn::app
