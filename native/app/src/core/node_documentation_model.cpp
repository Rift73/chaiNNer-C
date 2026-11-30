#include "core/node_documentation_model.hpp"

#include "authoring/catalog_query.hpp"
#include "authoring/input_values.hpp"
#include "core/navi/catalog_functions.hpp"
#include "core/navi/chainner_scope.hpp"
#include "core/navi/explain.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <utility>

namespace cn::app {
namespace {

bool is_ascii_word_char(unsigned char c) noexcept {
    return std::isalnum(c) != 0 || c >= 0x80u;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
    return s;
}

std::string capitalize_first(std::string s) {
    if (!s.empty()) {
        const unsigned char c = static_cast<unsigned char>(s[0]);
        if (c >= 'a' && c <= 'z') {
            s[0] = static_cast<char>(c - 'a' + 'A');
        }
    }
    return s;
}

std::vector<uint32_t> resolve_handle_colors_from_mask(uint32_t mask, bool light_theme) {
    constexpr uint32_t kDefaultColor = 0x718096u;
    if (mask == kTypeUnknown || (mask & kTypeAny) != 0u) {
        return {kDefaultColor};
    }

    const std::array<std::pair<uint32_t, uint32_t>, 12> table = {{
        {kTypeDirectory, 0x805ad5u},
        {kTypeImage, 0xd69e2eu},
        {kTypeNumber, 0x3182ceu},
        {kTypeString, 0x10b52cu},
        {kTypeBool, 0x319795u},
        {kTypeColor, light_theme ? 0x000000u : 0xffffffu},
        {kTypePyTorchModel, 0xdd6b20u},
        {kTypeOnnxModel, 0x63b3edu},
        {kTypeNcnnNetwork, 0xed64a6u},
        {kTypeTensorRtEngine, 0x76b900u},
        {kTypeMiGraphX, 0xed1c24u},
        {kTypeVideoClip, 0xd946efu},
    }};

    std::vector<uint32_t> colors;
    for (const auto& [bit, hex] : table) {
        if ((mask & bit) != 0u) {
            colors.push_back(hex);
        }
    }
    if (colors.empty() || colors.size() >= table.size()) {
        return {kDefaultColor};
    }
    return colors;
}

enum class DocPort { Input, Output };

DocTypePresentation present_port_type(const SchemaCatalog& catalog, const NodeSchema& schema,
                                      DocPort port, int id, bool optional, uint32_t mask, bool light_theme) {
    const auto& functions = catalog.type_functions();
    navi::Type type;
    if (const auto* function = functions.find(schema.schema_id)) {
        const auto& defaults = port == DocPort::Input ? function->defaults().inputs : function->defaults().outputs;
        if (const auto found = defaults.find(id); found != defaults.end()) type = found->second;
    }
    if (optional) type = navi::without(type, navi::resolve_type("null", functions.scope()));
    type = navi::without(type, navi::resolve_type("Error", functions.scope()));

    if (const auto* semantics = catalog.run_semantics().find_matching(schema)) {
        const auto* fact = port == DocPort::Input ? semantics->find_input_default(id) : semantics->find_output_default(id);
        if (fact && fact->domain_mask != kTypeUnknown) mask = fact->domain_mask;
    }
    const auto explanation = navi::explain_type(type, {.detailed = true});
    return {navi::pretty_print_type(type, true), capitalize_first(explanation.value_or("")),
            resolve_handle_colors_from_mask(mask, light_theme)};
}

// ---------------------------------------------------------------------------
// Condition Simplification (mirrors src/common/nodes/condition.ts)
// ---------------------------------------------------------------------------

bool eval_const_condition(const InputCondition& c, bool atom_val) noexcept {
    if (c.kind == "and") {
        for (const auto& item : c.items) {
            if (!eval_const_condition(item, atom_val)) return false;
        }
        return true;
    }
    if (c.kind == "or") {
        for (const auto& item : c.items) {
            if (eval_const_condition(item, atom_val)) return true;
        }
        return false;
    }
    if (c.kind == "not") {
        return c.items.empty() ? !atom_val : !eval_const_condition(c.items[0], atom_val);
    }
    return atom_val;
}

bool is_condition_tautology(const InputCondition& c) noexcept {
    return eval_const_condition(c, false) && eval_const_condition(c, true);
}

InputCondition merge_compound_primitives(const InputCondition& cond) {
    if (cond.items.size() < 2u || (cond.kind != "and" && cond.kind != "or")) {
        return cond;
    }
    const bool is_and = (cond.kind == "and");
    std::vector<InputCondition> out;
    std::unordered_map<int, size_t> enum_slot;
    std::unordered_map<int, size_t> type_slot;

    for (const auto& item : cond.items) {
        if (item.kind == "enum") {
            const auto it = enum_slot.find(item.enum_input_id);
            if (it != enum_slot.end()) {
                auto& dst = out[it->second];
                if (is_and) {
                    std::vector<JsonValue> inter;
                    for (const auto& v : dst.enum_values) {
                        if (std::find(item.enum_values.begin(), item.enum_values.end(), v) != item.enum_values.end()) {
                            inter.push_back(v);
                        }
                    }
                    dst.enum_values = std::move(inter);
                } else {
                    for (const auto& v : item.enum_values) {
                        if (std::find(dst.enum_values.begin(), dst.enum_values.end(), v) == dst.enum_values.end()) {
                            dst.enum_values.push_back(v);
                        }
                    }
                }
            } else {
                enum_slot[item.enum_input_id] = out.size();
                out.push_back(item);
            }
        } else if (item.kind == "type") {
            const auto it = type_slot.find(item.target_input_id);
            if (it != type_slot.end()) {
                auto& dst = out[it->second];
                JsonValue combined = JsonValue::make_object();
                combined.set("type", is_and ? "intersection" : "union");
                JsonValue arr = JsonValue::make_array();
                arr.as_array().push_back(dst.type_condition);
                arr.as_array().push_back(item.type_condition);
                combined.set("items", std::move(arr));
                dst.type_condition = std::move(combined);
                dst.if_not_connected = is_and
                    ? (dst.if_not_connected && item.if_not_connected)
                    : (dst.if_not_connected || item.if_not_connected);
            } else {
                type_slot[item.target_input_id] = out.size();
                out.push_back(item);
            }
        } else {
            out.push_back(item);
        }
    }

    if (out.size() == 1u) return out[0];
    InputCondition res;
    res.kind = cond.kind;
    res.items = std::move(out);
    return res;
}

InputCondition simplify_doc_condition(const InputCondition& c, int depth = 0) {
    if (depth > 32) return c;
    if (c.kind == "not" && !c.items.empty()) {
        InputCondition inner = simplify_doc_condition(c.items[0], depth + 1);
        if (inner.kind == "not" && !inner.items.empty()) {
            return inner.items[0];
        }
        if ((inner.kind == "and" || inner.kind == "or") && inner.items.empty()) {
            InputCondition swapped;
            swapped.kind = (inner.kind == "and") ? "or" : "and";
            return swapped;
        }
        InputCondition res;
        res.kind = "not";
        res.items.push_back(std::move(inner));
        return res;
    }
    if (c.kind == "and" || c.kind == "or") {
        const std::string other = (c.kind == "and") ? "or" : "and";
        std::vector<InputCondition> items;
        for (const auto& raw : c.items) {
            InputCondition simp = simplify_doc_condition(raw, depth + 1);
            if (simp.kind == c.kind) {
                for (auto& sub : simp.items) items.push_back(std::move(sub));
            } else if (simp.kind == other && simp.items.empty()) {
                return simp;
            } else {
                items.push_back(std::move(simp));
            }
        }
        if (items.size() == 1u) return items[0];
        InputCondition compound;
        compound.kind = c.kind;
        compound.items = std::move(items);
        return merge_compound_primitives(compound);
    }
    return c;
}

std::string condition_input_label(const NodeSchema& schema, int input_id) {
    if (const InputSchema* inp = schema.find_input(input_id)) {
        if (!inp->label.empty()) return inp->label;
    }
    return "ID:" + std::to_string(input_id);
}

DocConditionNode build_condition_node(
    const InputCondition& cond,
    const NodeSchema& schema,
    const SchemaCatalog& catalog,
    int depth
) {
    DocConditionNode node;
    if (depth > 16) return node;

    if (cond.kind == "and" || cond.kind == "or") {
        node.is_compound = true;
        node.is_all = (cond.kind == "and");
        node.runs.push_back({
            DocConditionRun::Kind::Text,
            node.is_all
                ? "All of the following conditions must be met:"
                : "At least one of the following conditions must be met:",
            {}
        });
        for (const auto& item : cond.items) {
            node.children.push_back(build_condition_node(item, schema, catalog, depth + 1));
        }
        return node;
    }

    bool negated = false;
    const InputCondition* prim = &cond;
    if (cond.kind == "not" && !cond.items.empty()) {
        negated = true;
        prim = &cond.items[0];
    }

    if (prim->kind == "enum") {
        const InputSchema* inp = schema.find_input(prim->enum_input_id);
        const std::string name = condition_input_label(schema, prim->enum_input_id);
        std::vector<const DropdownOption*> matched;
        if (inp) {
            for (const auto& opt : inp->options) {
                if (std::find(prim->enum_values.begin(), prim->enum_values.end(), opt.value)
                    != prim->enum_values.end()) {
                    matched.push_back(&opt);
                }
            }
        }
        const bool single = matched.size() == 1u;
        node.runs.push_back({DocConditionRun::Kind::InputName, name, {}});
        if (negated) {
            node.runs.push_back({DocConditionRun::Kind::Text, single ? " is not " : " is not one of ", {}});
        } else {
            node.runs.push_back({DocConditionRun::Kind::Text, single ? " is " : " is one of ", {}});
        }
        for (const DropdownOption* opt : matched) {
            node.runs.push_back({DocConditionRun::Kind::OptionPill, opt->label, opt->description});
        }
        node.runs.push_back({DocConditionRun::Kind::Text, ".", {}});
        return node;
    }

    if (prim->kind == "type") {
        const std::string name = condition_input_label(schema, prim->target_input_id);
        static const auto scope = navi::chainner_scope();
        const auto type = navi::evaluate(navi::parse_json_expression(prim->type_condition), *scope);
        const auto simple = navi::explain_type(type, {.strict_union = true});
        node.runs.push_back({DocConditionRun::Kind::InputName, name, {}});
        if (simple) {
            node.runs.push_back({
                DocConditionRun::Kind::Text,
                (negated ? " is not " : " is ") + *simple + ".",
                {}
            });
        } else {
            node.runs.push_back({
                DocConditionRun::Kind::Text,
                negated ? " is not of type " : " is of type ",
                {}
            });
            node.runs.push_back({DocConditionRun::Kind::CodeType, navi::pretty_print_type(type, true), {}});
            node.runs.push_back({DocConditionRun::Kind::Text, ".", {}});
        }
        return node;
    }

    if (prim->kind == "iterated") {
        const std::string name = condition_input_label(schema, prim->target_input_id);
        const NodeSchema* src = catalog.find(prim->iterated_source);
        const std::string src_name = (src && !src->name.empty()) ? src->name : prim->iterated_source;
        node.runs.push_back({DocConditionRun::Kind::InputName, name, {}});
        node.runs.push_back({
            DocConditionRun::Kind::Text,
            negated ? " is not iterated by " : " is iterated by ",
            {}
        });
        node.runs.push_back({DocConditionRun::Kind::InputName, src_name, {}});
        node.runs.push_back({DocConditionRun::Kind::Text, ".", {}});
        return node;
    }

    return node;
}

// ---------------------------------------------------------------------------
// Markdown Inline Parser (supports **bold**, *italic*, `code`/SchemaLink, [label](url))
// ---------------------------------------------------------------------------

bool is_safe_external_url(std::string_view url) noexcept {
    return url.starts_with("https://") || url.starts_with("http://");
}

void push_plain_run(std::vector<DocInlineRun>& runs, std::string_view text) {
    if (text.empty()) return;
    if (!runs.empty() && runs.back().kind == DocInlineRun::Kind::Plain) {
        runs.back().text.append(text);
    } else {
        runs.push_back({DocInlineRun::Kind::Plain, std::string(text), {}});
    }
}

void parse_inline_markdown(
    std::string_view text,
    const SchemaCatalog& catalog,
    std::vector<DocInlineRun>& out
) {
    size_t i = 0;
    while (i < text.size()) {
        // Escaped punctuation (\*, \`, \[, etc.)
        if (text[i] == '\\' && i + 1u < text.size()
            && std::ispunct(static_cast<unsigned char>(text[i + 1u]))) {
            push_plain_run(out, text.substr(i + 1u, 1u));
            i += 2u;
            continue;
        }

        // Inline code: `...` -> SchemaLink if catalog has this schema_id!
        if (text[i] == '`') {
            const size_t end = text.find('`', i + 1u);
            if (end != std::string_view::npos && end > i + 1u) {
                const std::string_view inner = text.substr(i + 1u, end - i - 1u);
                if (const NodeSchema* linked = catalog.find(inner)) {
                    const std::string label = linked->name.empty()
                        ? SchemaCatalog::fallback_display_name(linked->schema_id)
                        : linked->name;
                    out.push_back({DocInlineRun::Kind::SchemaLink, label, linked->schema_id});
                } else {
                    out.push_back({DocInlineRun::Kind::Code, std::string(inner), {}});
                }
                i = end + 1u;
                continue;
            }
        }

        // Markdown link: [label](url)
        if (text[i] == '[') {
            const size_t close_br = text.find(']', i + 1u);
            if (close_br != std::string_view::npos && close_br + 1u < text.size() && text[close_br + 1u] == '(') {
                const size_t close_pa = text.find(')', close_br + 2u);
                if (close_pa != std::string_view::npos) {
                    const std::string_view label = text.substr(i + 1u, close_br - i - 1u);
                    const std::string_view url = trim_sv(text.substr(close_br + 2u, close_pa - close_br - 2u));
                    if (!label.empty() && is_safe_external_url(url)) {
                        out.push_back({DocInlineRun::Kind::ExternalLink, std::string(label), std::string(url)});
                        i = close_pa + 1u;
                        continue;
                    }
                }
            }
        }

        // Bold-italic: ***...***
        if (i + 2u < text.size() && text[i] == '*' && text[i + 1u] == '*' && text[i + 2u] == '*') {
            const size_t end = text.find("***", i + 3u);
            if (end != std::string_view::npos && end > i + 3u) {
                out.push_back({DocInlineRun::Kind::BoldItalic, std::string(text.substr(i + 3u, end - i - 3u)), {}});
                i = end + 3u;
                continue;
            }
        }

        // Bold: **...**
        if (i + 1u < text.size() && text[i] == '*' && text[i + 1u] == '*') {
            const size_t end = text.find("**", i + 2u);
            if (end != std::string_view::npos && end > i + 2u) {
                out.push_back({DocInlineRun::Kind::Bold, std::string(text.substr(i + 2u, end - i - 2u)), {}});
                i = end + 2u;
                continue;
            }
        }

        // Italic: *...* (must not have space immediately after opening *)
        if (text[i] == '*' && i + 1u < text.size() && text[i + 1u] != ' ' && text[i + 1u] != '*') {
            const size_t end = text.find('*', i + 1u);
            if (end != std::string_view::npos && end > i + 1u && text[end - 1u] != ' ') {
                out.push_back({DocInlineRun::Kind::Italic, std::string(text.substr(i + 1u, end - i - 1u)), {}});
                i = end + 1u;
                continue;
            }
        }

        // Plain character
        push_plain_run(out, text.substr(i, 1u));
        ++i;
    }
}

void collect_conditional_groups_recursive(
    const std::vector<GroupLayoutItem>& items,
    int target_input_id,
    std::vector<InputCondition>& stack,
    std::vector<InputCondition>& out_conds
) {
    for (const auto& item : items) {
        if (!item.is_group) {
            if (item.id == target_input_id) {
                for (const auto& c : stack) out_conds.push_back(c);
            }
            continue;
        }
        const bool pushed = (item.kind == "conditional" && item.condition.has_value());
        if (pushed) stack.push_back(*item.condition);
        collect_conditional_groups_recursive(item.items, target_input_id, stack, out_conds);
        if (pushed) stack.pop_back();
    }
}

} // namespace

// ---------------------------------------------------------------------------
// Type Presentation & Text Length Helpers
// ---------------------------------------------------------------------------

DocTypePresentation describe_input_doc_type(
    const InputSchema& input, const NodeSchema& schema, const SchemaCatalog& catalog, bool light_theme
) {
    const uint32_t mask = input.declared_type_mask != kTypeUnknown
        ? input.declared_type_mask : infer_input_port_type_mask(input, &schema);
    return present_port_type(catalog, schema, DocPort::Input, input.id, input.optional, mask, light_theme);
}

DocTypePresentation describe_output_doc_type(
    const OutputSchema& output, const NodeSchema& schema, const SchemaCatalog& catalog, bool light_theme
) {
    const uint32_t mask = output.resolved_type_mask != kTypeUnknown
        ? output.resolved_type_mask : infer_output_port_type_mask(output, &schema);
    return present_port_type(catalog, schema, DocPort::Output, output.id, false, mask, light_theme);
}

bool is_auto_doc_input(const InputSchema& input) noexcept {
    return input.kind == "generic" && input.optional && !input.has_handle;
}

std::string format_doc_text_length(const InputSchema& input) {
    const size_t min_len = input.min_length.value_or(0u);
    if (min_len == 0u && !input.max_length.has_value()) {
        return {};
    }
    auto chars = [](size_t count) -> std::string {
        return std::to_string(count) + (count == 1u ? " character" : " characters");
    };

    std::string range;
    if (input.max_length.has_value()) {
        const size_t max_len = *input.max_length;
        if (max_len == min_len) {
            range = "exactly " + chars(max_len);
        } else {
            range = "between " + std::to_string(min_len) + " and " + chars(max_len);
        }
    } else {
        range = "at least " + chars(min_len);
    }

    return std::string("A ") + (input.multiline ? "multi-line " : "") + "string " + range + " long.";
}

// ---------------------------------------------------------------------------
// Condition Explanation
// ---------------------------------------------------------------------------

std::optional<DocConditionNode> build_input_condition_explanation(
    const NodeSchema& schema,
    int input_id,
    const SchemaCatalog& catalog
) {
    std::vector<InputCondition> conds;
    if (schema.precomputed_ready) {
        if (const auto idx = schema.find_input_index(input_id); idx.has_value()) {
            const int32_t lay_idx = (*idx < schema.input_to_layout_index.size())
                ? schema.input_to_layout_index[*idx]
                : -1;
            if (lay_idx >= 0 && static_cast<size_t>(lay_idx) < schema.cached_input_layout.size()) {
                const auto& lay = schema.cached_input_layout[static_cast<size_t>(lay_idx)];
                const uint32_t end = lay.cond_begin + lay.cond_count;
                for (uint32_t ci = lay.cond_begin; ci < end && ci < schema.flattened_conditions.size(); ++ci) {
                    if (schema.flattened_conditions[ci].from_conditional_group) {
                        conds.push_back(schema.flattened_conditions[ci].condition);
                    }
                }
            }
        }
    } else if (!schema.group_layout.empty()) {
        std::vector<InputCondition> stack;
        collect_conditional_groups_recursive(schema.group_layout, input_id, stack, conds);
    }

    if (conds.empty()) return std::nullopt;

    InputCondition combined;
    combined.kind = "and";
    combined.items = std::move(conds);

    if (is_condition_tautology(combined)) return std::nullopt;
    const InputCondition simplified = simplify_doc_condition(combined);
    if (is_condition_tautology(simplified)) return std::nullopt;

    return build_condition_node(simplified, schema, catalog, 0);
}

// ---------------------------------------------------------------------------
// Markdown Block Parser
// ---------------------------------------------------------------------------

std::vector<DocMarkdownBlock> parse_doc_markdown(
    std::string_view markdown,
    const SchemaCatalog& catalog
) {
    std::vector<DocMarkdownBlock> blocks;
    if (markdown.empty()) return blocks;

    // Split into lines (handling CRLF and LF).
    std::vector<std::string_view> lines;
    size_t pos = 0;
    while (pos <= markdown.size()) {
        size_t nl = markdown.find('\n', pos);
        if (nl == std::string_view::npos) {
            std::string_view line = markdown.substr(pos);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
            lines.push_back(line);
            break;
        }
        std::string_view line = markdown.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.remove_suffix(1u);
        lines.push_back(line);
        pos = nl + 1u;
    }

    std::string para_buf;
    auto flush_para = [&]() {
        const std::string_view trimmed = trim_sv(para_buf);
        if (!trimmed.empty()) {
            DocMarkdownBlock blk;
            blk.kind = DocMarkdownBlock::Kind::Paragraph;
            parse_inline_markdown(trimmed, catalog, blk.runs);
            if (!blk.runs.empty()) blocks.push_back(std::move(blk));
        }
        para_buf.clear();
    };

    bool in_fence = false;
    bool has_fence_line = false;
    std::string fence_buf;

    for (std::string_view raw_line : lines) {
        const std::string_view trimmed = trim_sv(raw_line);

        if (in_fence) {
            if (trimmed.starts_with("```")) {
                DocMarkdownBlock blk;
                blk.kind = DocMarkdownBlock::Kind::CodeBlock;
                blk.code_text = std::move(fence_buf);
                fence_buf.clear();
                blocks.push_back(std::move(blk));
                in_fence = false;
            } else {
                if (has_fence_line) fence_buf.push_back('\n');
                fence_buf.append(raw_line);
                has_fence_line = true;
            }
            continue;
        }

        if (trimmed.empty()) {
            flush_para();
            continue;
        }

        if (trimmed.starts_with("```")) {
            flush_para();
            in_fence = true;
            has_fence_line = false;
            fence_buf.clear();
            continue;
        }

        // Heading: #..#### followed by space
        if (trimmed.front() == '#') {
            int hashes = 0;
            while (hashes < 4 && static_cast<size_t>(hashes) < trimmed.size()
                   && trimmed[static_cast<size_t>(hashes)] == '#') {
                ++hashes;
            }
            if (hashes > 0 && static_cast<size_t>(hashes) < trimmed.size()
                && trimmed[static_cast<size_t>(hashes)] == ' ') {
                flush_para();
                DocMarkdownBlock blk;
                blk.kind = DocMarkdownBlock::Kind::Heading;
                blk.heading_level = hashes;
                parse_inline_markdown(trim_sv(trimmed.substr(static_cast<size_t>(hashes) + 1u)), catalog, blk.runs);
                if (!blk.runs.empty()) blocks.push_back(std::move(blk));
                continue;
            }
        }

        // Unordered bullet list: `- item` or `* item` (with optional leading indent)
        {
            size_t lead = 0;
            while (lead < raw_line.size() && raw_line[lead] == ' ') ++lead;
            const std::string_view rest = raw_line.substr(lead);
            if (rest.size() >= 2u && (rest[0] == '-' || rest[0] == '*') && rest[1] == ' ') {
                flush_para();
                DocMarkdownBlock blk;
                blk.kind = DocMarkdownBlock::Kind::BulletItem;
                blk.list_indent = static_cast<int>(lead / 2u);
                parse_inline_markdown(trim_sv(rest.substr(2u)), catalog, blk.runs);
                if (!blk.runs.empty()) blocks.push_back(std::move(blk));
                continue;
            }
            // Ordered list: `1. item`
            size_t digits = 0;
            while (digits < rest.size() && std::isdigit(static_cast<unsigned char>(rest[digits]))) ++digits;
            if (digits > 0u && digits + 1u < rest.size() && rest[digits] == '.' && rest[digits + 1u] == ' ') {
                flush_para();
                DocMarkdownBlock blk;
                blk.kind = DocMarkdownBlock::Kind::BulletItem;
                blk.list_indent = static_cast<int>(lead / 2u);
                parse_inline_markdown(trim_sv(rest.substr(digits + 2u)), catalog, blk.runs);
                if (!blk.runs.empty()) blocks.push_back(std::move(blk));
                continue;
            }
        }

        if (!para_buf.empty()) para_buf.push_back(' ');
        para_buf.append(trimmed);
    }

    if (in_fence && !fence_buf.empty()) {
        DocMarkdownBlock blk;
        blk.kind = DocMarkdownBlock::Kind::CodeBlock;
        blk.code_text = std::move(fence_buf);
        blocks.push_back(std::move(blk));
    }
    flush_para();
    return blocks;
}

// ---------------------------------------------------------------------------
// Highlighting Helper
// ---------------------------------------------------------------------------

std::vector<DocHighlightSpan> split_doc_highlight_spans(
    std::string_view text,
    const std::vector<std::string>& matched_terms
) {
    std::vector<DocHighlightSpan> spans;
    if (text.empty()) return spans;
    if (matched_terms.empty()) {
        spans.push_back({0u, text.size(), false});
        return spans;
    }

    const std::string lower = to_lower_ascii(text);
    size_t pos = 0;
    size_t plain_start = 0;

    while (pos < lower.size()) {
        size_t match_len = 0;
        for (const std::string& term : matched_terms) {
            if (term.empty() || pos + term.size() > lower.size()) continue;
            if (lower.compare(pos, term.size(), term) == 0) {
                const size_t after = pos + term.size();
                // Match stock `(?:terms)(?!\w)` boundary.
                if (after >= lower.size() || !is_ascii_word_char(static_cast<unsigned char>(lower[after]))) {
                    match_len = term.size();
                    break; // matched_terms is sorted longest-first
                }
            }
        }
        if (match_len > 0u) {
            if (pos > plain_start) {
                spans.push_back({plain_start, pos - plain_start, false});
            }
            spans.push_back({pos, match_len, true});
            pos += match_len;
            plain_start = pos;
        } else {
            ++pos;
        }
    }
    if (plain_start < text.size()) {
        spans.push_back({plain_start, text.size() - plain_start, false});
    }
    return spans;
}

} // namespace cn::app
