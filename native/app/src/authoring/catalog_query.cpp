#include "authoring/catalog_query.hpp"

#include "chainner_hir.h"
#include "core/migrations.hpp"
extern "C" {
#include "unicode_tables.h"
}

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <unordered_map>
#include <utility>

namespace cn::app {
namespace {

template <typename CharT>
constexpr bool is_ascii_letter(CharT c) noexcept {
    if constexpr (std::is_same_v<CharT, char>) {
        const auto u = static_cast<unsigned char>(c);
        return (u >= 'a' && u <= 'z') || (u >= 'A' && u <= 'Z');
    } else {
        return (c >= static_cast<CharT>('a') && c <= static_cast<CharT>('z'))
            || (c >= static_cast<CharT>('A') && c <= static_cast<CharT>('Z'));
    }
}

constexpr char lower_ascii_char(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : static_cast<char>(c);
}

constexpr char32_t fold_ascii(uint8_t c) noexcept {
    return (c >= 'a' && c <= 'z') ? static_cast<char32_t>(c - ('a' - 'A')) : static_cast<char32_t>(c);
}

std::wstring_view trim_stock_query(std::wstring_view query) noexcept {
    while (!query.empty() && is_ecmascript_whitespace(query.front())) query.remove_prefix(1u);
    while (!query.empty() && is_ecmascript_whitespace(query.back())) query.remove_suffix(1u);
    return query;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (const unsigned char c : s) {
        out.push_back(lower_ascii_char(c));
    }
    return out;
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

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty() || text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return {};
    const int length = static_cast<int>(text.size());
    const int units = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), length, nullptr, 0);
    if (units <= 0) return {};
    std::wstring wide(static_cast<size_t>(units), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), length, wide.data(), units);
    return wide;
}

static_assert(sizeof(wchar_t) == 2);

char32_t next_utf16_scalar(std::wstring_view text, size_t& pos) noexcept {
    const auto first = static_cast<char32_t>(text[pos++]);
    if (first >= 0xD800u && first <= 0xDBFFu && pos < text.size()) {
        const auto second = static_cast<char32_t>(text[pos]);
        if (second >= 0xDC00u && second <= 0xDFFFu) {
            ++pos;
            return 0x10000u + ((first - 0xD800u) << 10u) + (second - 0xDC00u);
        }
    }
    return first;
}

void append_utf16_scalar(std::wstring& out, char32_t cp) {
    if (cp <= 0xFFFFu) {
        out.push_back(static_cast<wchar_t>(cp));
    } else {
        cp -= 0x10000u;
        out.push_back(static_cast<wchar_t>(0xD800u + (cp >> 10u)));
        out.push_back(static_cast<wchar_t>(0xDC00u + (cp & 0x3FFu)));
    }
}

// Maps each Unicode 15.0.0 simple case-folding equivalence class (chn_ut_case_folding_simple,
// ported from pinned regex-syntax 0.7.2) to its minimum scalar value.
char32_t fold_simple_case(char32_t cp) noexcept {
    if (cp <= 0x7Fu) return fold_ascii(static_cast<uint8_t>(cp));
    size_t lo = 0;
    size_t hi = chn_ut_case_folding_simple_len;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        const uint32_t key = chn_ut_case_folding_simple[mid].c;
        if (key < static_cast<uint32_t>(cp)) lo = mid + 1u;
        else hi = mid;
    }
    if (lo < chn_ut_case_folding_simple_len
        && chn_ut_case_folding_simple[lo].c == static_cast<uint32_t>(cp)) {
        const chn_ut_case_fold entry = chn_ut_case_folding_simple[lo];
        uint32_t canonical = entry.c;
        for (uint32_t k = 0; k < entry.len; ++k) {
            const uint32_t other = chn_ut_case_folding_simple_values[entry.offset + k];
            if (other < canonical) canonical = other;
        }
        return static_cast<char32_t>(canonical);
    }
    return cp;
}

void append_folded_utf16(std::u32string& out, std::wstring_view text) {
    out.reserve(out.size() + text.size());
    for (size_t pos = 0; pos < text.size(); ) {
        out.push_back(fold_simple_case(next_utf16_scalar(text, pos)));
    }
}

void append_folded_utf8(std::u32string& out, std::string_view text) {
    out.reserve(out.size() + text.size());
    for (size_t pos = 0; pos < text.size(); ++pos) {
        const auto byte = static_cast<uint8_t>(text[pos]);
        if (byte > 0x7Fu) {
            append_folded_utf16(out, utf8_to_wide(text.substr(pos)));
            return;
        }
        out.push_back(fold_ascii(byte));
    }
}

struct LowercaseRange {
    char32_t first;
    char32_t last;
    int32_t delta;
    uint8_t step;
};

enum class SigmaContext : uint8_t { Uncased, Cased, Ignorable };

struct SigmaContextRange {
    char32_t first;
    char32_t last;
    SigmaContext context;
};

#include "stock_search_casing.inc"

char32_t lowercase_scalar(char32_t cp) noexcept {
    if (cp <= 0x7Fu) return static_cast<char32_t>(lower_ascii_char(static_cast<unsigned char>(cp)));
    const auto range = std::ranges::lower_bound(kLowercaseRanges, cp, {}, &LowercaseRange::last);
    if (range == std::ranges::end(kLowercaseRanges) || cp < range->first
        || (cp - range->first) % range->step != 0u) return cp;
    return static_cast<char32_t>(static_cast<int32_t>(cp) + range->delta);
}

SigmaContext sigma_context(char32_t cp) noexcept {
    const auto range = std::ranges::lower_bound(kSigmaContextRanges, cp, {}, &SigmaContextRange::last);
    return range != std::ranges::end(kSigmaContextRanges) && cp >= range->first
        ? range->context : SigmaContext::Uncased;
}

bool followed_by_cased_letter(std::wstring_view text, size_t pos) noexcept {
    while (pos < text.size()) {
        const auto context = sigma_context(next_utf16_scalar(text, pos));
        if (context != SigmaContext::Ignorable) return context == SigmaContext::Cased;
    }
    return false;
}

} // namespace

std::wstring stock_lowercase(std::wstring_view text) {
    constexpr char32_t capital_sigma = U'\u03A3';
    const bool has_sigma = text.find(static_cast<wchar_t>(capital_sigma)) != std::wstring_view::npos;
    bool preceded_by_cased_letter = false;
    std::wstring lower;
    lower.reserve(text.size());
    for (size_t pos = 0; pos < text.size(); ) {
        const char32_t cp = next_utf16_scalar(text, pos);
        if (cp == U'\u0130') {
            lower.append(L"i\u0307");
        } else if (cp == capital_sigma && preceded_by_cased_letter && !followed_by_cased_letter(text, pos)) {
            lower.push_back(L'\u03C2');
        } else {
            append_utf16_scalar(lower, lowercase_scalar(cp));
        }
        if (has_sigma) {
            const auto context = sigma_context(cp);
            if (context != SigmaContext::Ignorable) preceded_by_cased_letter = context == SigmaContext::Cased;
        }
    }
    return lower;
}

namespace {

std::vector<std::string> split_lower_tokens(std::string_view text) {
    std::vector<std::string> tokens;
    size_t i = 0;
    while (i < text.size()) {
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) {
            ++i;
        }
        const size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\r' && text[i] != '\n') {
            ++i;
        }
        if (i > start) {
            tokens.push_back(to_lower_ascii(text.substr(start, i - start)));
        }
    }
    return tokens;
}

template <typename CharT>
bool is_word_boundary(std::basic_string_view<CharT> lower_text, size_t idx) noexcept {
    if (idx == 0) return true;
    const CharT before = lower_text[idx - 1u];
    if constexpr (std::is_same_v<CharT, wchar_t>) {
        // Rust (?is)^[a-z]$ includes long s and Kelvin sign. In the simple-folded membership
        // input these are already ASCII, while lowercase text can retain long s.
        if (before == L'\u017F' || before == L'\u212A') return false;
    }
    return !is_ascii_letter(before);
}

// Mirrors src/renderer/helpers/nodeSearchFuncs.ts createSearchPredicate:
// matches query characters in order where each (?is)[a-z] letter matches either consecutively
// or right after a (?is)[^a-z] boundary.
template <typename CharT>
bool matches_boundary_subsequence_impl(std::basic_string_view<CharT> lower_text,
                                       std::basic_string_view<CharT> lower_query) {
    if (lower_query.empty()) return true;
    if (lower_query.size() > lower_text.size()) return false;
    // Preserve every viable prefix, so "blur" can skip the earlier B in "Box Blur".
    std::vector<uint8_t> previous(lower_text.size() + 1u, 0u);
    std::vector<uint8_t> next(previous.size(), 0u);
    previous[0] = 1u;
    for (const CharT qc : lower_query) {
        const bool q_is_letter = is_ascii_letter(qc);
        bool can_skip = false;
        bool any = false;
        next[0] = 0u;
        for (size_t i = 0; i < lower_text.size(); ++i) {
            if (i > 0) can_skip = can_skip || previous[i - 1u] != 0u;
            const bool matches = lower_text[i] == qc && (previous[i] != 0u
                || (can_skip && (!q_is_letter || is_word_boundary(lower_text, i))));
            next[i + 1u] = static_cast<uint8_t>(matches);
            any = any || matches;
        }
        if (!any) return false;
        previous.swap(next);
    }
    return true;
}

bool matches_boundary_subsequence(std::string_view lower_text, std::string_view lower_query) {
    return matches_boundary_subsequence_impl<char>(lower_text, lower_query);
}

template <typename CharT>
double score_ngrams_impl(std::basic_string_view<CharT> lower_text,
                         std::basic_string_view<CharT> lower_query,
                         bool toolbar_weights) noexcept {
    if (lower_text.empty() || lower_query.empty()) return 0.0;

    double points = 0.0;
    if (toolbar_weights) {
        if (lower_text == lower_query) return 100.0;
        if (const size_t pos = lower_text.find(lower_query); pos != std::basic_string_view<CharT>::npos) {
            points += is_word_boundary(lower_text, pos) ? 45.0 : 25.0;
            if (pos == 0) points += 15.0;
        }
    }

    auto add_ngram = [&](size_t n, double base) {
        if (lower_query.size() < n) return;
        for (size_t i = 0; i + n <= lower_query.size(); ++i) {
            const std::basic_string_view<CharT> gram = lower_query.substr(i, n);
            const size_t idx = lower_text.find(gram);
            if (idx != std::basic_string_view<CharT>::npos) {
                points += is_word_boundary(lower_text, idx) ? (base * 3.0) : base;
            }
        }
    };
    add_ngram(2, 1.0);
    add_ngram(3, 3.0);
    add_ngram(4, 10.0);

    return points / static_cast<double>(lower_text.size() + (toolbar_weights ? 4u : 0u));
}

double score_ngrams(std::string_view lower_text, std::string_view lower_query) noexcept {
    return score_ngrams_impl<char>(lower_text, lower_query, true);
}

// Stock getMatchingNodes: categories.get(n.category)?.name ?? n.category (raw ID when metadata is absent).
std::string_view stock_search_category_name(const SchemaCatalog& catalog, std::string_view cat_id) noexcept {
    if (const CategoryInfo* cat = catalog.find_category(cat_id); cat && cat->has_name) return cat->name;
    return cat_id;
}

// Stock getMatchingNodes: categories.getGroup(n.nodeGroup)?.name ?? n.nodeGroup (raw ID when metadata is absent).
std::string_view stock_search_group_name(const SchemaCatalog& catalog, std::string_view group_id) noexcept {
    if (const NodeGroupInfo* grp = catalog.find_node_group(group_id); grp && grp->has_name) return grp->name;
    return group_id;
}

std::string resolve_category_name(const SchemaCatalog& catalog, std::string_view cat_id) {
    if (const CategoryInfo* cat = catalog.find_category(cat_id)) {
        if (!cat->name.empty()) return cat->name;
    }
    return SchemaCatalog::fallback_display_name(cat_id);
}

std::string resolve_group_name(const SchemaCatalog& catalog, std::string_view group_id) {
    if (group_id.empty()) return "General";
    if (const NodeGroupInfo* grp = catalog.find_node_group(group_id)) {
        if (!grp->name.empty()) return grp->name;
    }
    const size_t slash = group_id.rfind('/');
    const std::string_view tail = (slash == std::string_view::npos) ? group_id : group_id.substr(slash + 1);
    return SchemaCatalog::fallback_display_name(tail);
}

bool category_filter_matches(
    const CatalogNodeSummary& summary,
    std::string_view lower_filter
) {
    if (lower_filter.empty()) return true;
    return to_lower_ascii(summary.category_id) == lower_filter
        || to_lower_ascii(summary.category_name) == lower_filter;
}

void append_group_nodes(std::vector<const NodeSchema*>& result, std::vector<const NodeSchema*>& nodes,
                        const NodeGroupInfo* group) {
    if (!group) {
        result.insert(result.end(), nodes.begin(), nodes.end());
        return;
    }

    // Stock sortGroupNodes emits the declared IDs first and sorts the rest by name.
    for (const auto& id : group->order) {
        const auto node = std::ranges::find(nodes, id, &NodeSchema::schema_id);
        if (node == nodes.end()) continue;
        result.push_back(*node);
        nodes.erase(node);
    }
    if (nodes.size() <= 1u) {
        result.insert(result.end(), nodes.begin(), nodes.end());
        return;
    }

    std::vector<std::pair<const NodeSchema*, std::wstring>> names;
    names.reserve(nodes.size());
    for (const auto* node : nodes) names.emplace_back(node, utf8_to_wide(node->name));
    std::stable_sort(names.begin(), names.end(), [](const auto& a, const auto& b) {
        const int order = ::CompareStringEx(LOCALE_NAME_USER_DEFAULT, SORT_STRINGSORT,
            a.second.c_str(), -1, b.second.c_str(), -1, nullptr, nullptr, 0);
        return order == CSTR_LESS_THAN || (order == 0 && a.second < b.second);
    });
    for (const auto& entry : names) result.push_back(entry.first);
}

} // namespace

StockNodeSearchQuery::StockNodeSearchQuery(std::string_view query) {
    const auto text = utf8_to_wide(query);
    append_folded_utf16(folded_, trim_stock_query(text));
}

bool StockNodeSearchQuery::matches(const SchemaCatalog& catalog, const NodeSchema& schema) const {
    if (empty()) return true;
    std::u32string target;
    auto match_pair = [&](std::string_view prefix, std::string_view name) {
        if (folded_.size() > prefix.size() + 1u + name.size()) return false;
        target.clear();
        target.reserve(prefix.size() + 1u + name.size());
        append_folded_utf8(target, prefix);
        target.push_back(U' ');
        append_folded_utf8(target, name);
        return matches_boundary_subsequence_impl<char32_t>(target, folded_);
    };
    if (match_pair(stock_search_category_name(catalog, schema.category), schema.name)) return true;
    if (match_pair(stock_search_group_name(catalog, schema.node_group), schema.name)) return true;
    for (const auto& keyword : schema.keywords) {
        if (folded_.size() > keyword.size()) continue;
        target.clear();
        append_folded_utf8(target, keyword);
        if (matches_boundary_subsequence_impl<char32_t>(target, folded_)) return true;
    }
    return false;
}

StockPaneSearchRanking::StockPaneSearchRanking(std::string_view query) {
    const auto text = utf8_to_wide(query);
    lowercase_query_ = stock_lowercase(trim_stock_query(text));
}

double StockPaneSearchRanking::score(const NodeSchema& schema) const {
    const auto score_field = [&](std::string_view text) {
        const auto lower = stock_lowercase(utf8_to_wide(text));
        return score_ngrams_impl<wchar_t>(lower, lowercase_query_, false);
    };
    double score = score_field(schema.name);
    for (const auto& keyword : schema.keywords) {
        score = std::max(score, 0.9 * score_field(keyword));
    }
    return score;
}

CatalogNodeSummary summarize_schema(const SchemaCatalog& catalog, const NodeSchema& schema) {
    CatalogNodeSummary sum;
    sum.schema_id = schema.schema_id;
    sum.name = schema.name.empty() ? SchemaCatalog::fallback_display_name(schema.schema_id) : schema.name;
    sum.category_id = schema.category;
    sum.category_name = resolve_category_name(catalog, schema.category);
    sum.node_group_id = schema.node_group;
    sum.node_group_name = resolve_group_name(catalog, schema.node_group);
    sum.kind = schema.kind;
    sum.description = schema.description;
    sum.has_side_effects = schema.has_side_effects;
    sum.deprecated = schema.deprecated;
    catalog.resolve_accent_color(schema.schema_id, sum.accent_r, sum.accent_g, sum.accent_b);
    sum.input_count = schema.inputs.size();
    sum.output_count = schema.outputs.size();
    return sum;
}

std::vector<const NodeSchema*> list_catalog_nodes(const SchemaCatalog& catalog, bool include_deprecated) {
    using NodeBuckets = std::unordered_map<std::string_view, std::vector<const NodeSchema*>>;
    NodeBuckets by_category;
    std::vector<std::string_view> category_order;
    for (const auto& id : catalog.category_order()) {
        if (by_category.try_emplace(id).second) category_order.push_back(id);
    }
    // Preserve registrations without category/group metadata in their existing discovery order.
    for (const auto& id : catalog.schema_order()) {
        const auto* node = catalog.find(id);
        if (!node || (!include_deprecated && node->deprecated)) continue;
        const auto [bucket, added] = by_category.try_emplace(node->category);
        if (added) category_order.push_back(node->category);
        bucket->second.push_back(node);
    }

    std::vector<const NodeSchema*> result;
    result.reserve(catalog.node_count());
    for (const auto category_id : category_order) {
        const auto& nodes = by_category.at(category_id);
        if (nodes.empty()) continue;
        NodeBuckets by_group;
        std::vector<std::string_view> group_order;
        if (const auto* category = catalog.find_category(category_id)) {
            for (const auto& group : category->groups) {
                if (by_group.try_emplace(group.id).second) group_order.push_back(group.id);
            }
        }
        for (const auto* node : nodes) {
            const auto [bucket, added] = by_group.try_emplace(node->node_group);
            if (added) group_order.push_back(node->node_group);
            bucket->second.push_back(node);
        }
        for (const auto group_id : group_order) {
            auto& group_nodes = by_group.at(group_id);
            if (!group_nodes.empty()) append_group_nodes(result, group_nodes, catalog.find_node_group(group_id));
        }
    }
    return result;
}

std::vector<CatalogCategorySummary> list_catalog_categories(const SchemaCatalog& catalog, bool include_deprecated) {
    std::vector<CatalogCategorySummary> result;
    result.reserve(catalog.category_order().size());
    for (const auto* node : list_catalog_nodes(catalog, include_deprecated)) {
        if (result.empty() || result.back().category_id != node->category) {
            auto& category = result.emplace_back();
            category.category_id = node->category;
            category.name = resolve_category_name(catalog, node->category);
            if (const auto* info = catalog.find_category(node->category)) {
                category.description = info->description;
                category.accent_r = info->r;
                category.accent_g = info->g;
                category.accent_b = info->b;
            } else {
                catalog.resolve_accent_color(node->schema_id, category.accent_r, category.accent_g, category.accent_b);
            }
        }
        auto& category = result.back();
        if (category.groups.empty() || category.groups.back().group_id != node->node_group) {
            category.groups.push_back({node->node_group, node->category, resolve_group_name(catalog, node->node_group), {}});
        }
        category.groups.back().nodes.push_back(summarize_schema(catalog, *node));
        ++category.total_nodes;
    }
    return result;
}

std::vector<CatalogSearchHit> search_catalog(
    const SchemaCatalog& catalog,
    std::string_view query,
    const CatalogSearchOptions& options
) {
    const std::string_view trimmed = trim_ascii(query);
    const std::string lower_query = to_lower_ascii(trimmed);
    const std::string lower_filter = to_lower_ascii(trim_ascii(options.category_filter));
    const std::vector<std::string> tokens = split_lower_tokens(trimmed);

    std::vector<CatalogSearchHit> hits;
    hits.reserve(catalog.node_count());

    // Empty query returns catalog entries in canonical category/group order.
    if (lower_query.empty()) {
        const auto cats = list_catalog_categories(catalog, options.include_deprecated);
        for (const auto& cat : cats) {
            for (const auto& grp : cat.groups) {
                for (const auto& node : grp.nodes) {
                    if (!category_filter_matches(node, lower_filter)) continue;
                    hits.push_back({node, 1.0});
                    if (options.max_results > 0 && hits.size() >= options.max_results) {
                        return hits;
                    }
                }
            }
        }
        return hits;
    }

    for (const std::string& sid : catalog.schema_order()) {
        const NodeSchema* schema = catalog.find(sid);
        if (!schema) continue;
        if (!options.include_deprecated && schema->deprecated) continue;

        CatalogNodeSummary summary = summarize_schema(catalog, *schema);
        if (!category_filter_matches(summary, lower_filter)) continue;

        const std::string lower_name = to_lower_ascii(summary.name);
        const std::string lower_cat = to_lower_ascii(summary.category_name);
        const std::string lower_cat_id = to_lower_ascii(summary.category_id);
        const std::string lower_grp = to_lower_ascii(summary.node_group_name);
        const std::string lower_sid = to_lower_ascii(summary.schema_id);
        const std::string cat_and_name = lower_cat + " " + lower_name;
        const std::string cat_id_and_name = lower_cat_id + " " + lower_name;
        const std::string grp_and_name = lower_grp + " " + lower_name;

        bool matched = matches_boundary_subsequence(cat_and_name, lower_query)
            || matches_boundary_subsequence(cat_id_and_name, lower_query)
            || matches_boundary_subsequence(grp_and_name, lower_query)
            || (lower_sid.find(lower_query) != std::string::npos);

        if (!matched && !tokens.empty()) {
            // Also allow multi-token queries across category, group, name, schemaId, and keywords.
            bool all_tokens_hit = true;
            for (const std::string& tok : tokens) {
                bool tok_hit = (cat_and_name.find(tok) != std::string::npos)
                    || (cat_id_and_name.find(tok) != std::string::npos)
                    || (grp_and_name.find(tok) != std::string::npos)
                    || (lower_sid.find(tok) != std::string::npos);
                if (!tok_hit) {
                    for (const std::string& kw : schema->keywords) {
                        if (to_lower_ascii(kw).find(tok) != std::string::npos) {
                            tok_hit = true;
                            break;
                        }
                    }
                }
                if (!tok_hit) {
                    all_tokens_hit = false;
                    break;
                }
            }
            matched = all_tokens_hit;
        }

        double best_kw_score = 0.0;
        for (const std::string& kw : schema->keywords) {
            const std::string lower_kw = to_lower_ascii(kw);
            if (matches_boundary_subsequence(lower_kw, lower_query) || lower_kw.find(lower_query) != std::string::npos) {
                matched = true;
                best_kw_score = std::max(best_kw_score, score_ngrams(lower_kw, lower_query) * 0.9);
            }
        }

        if (!matched) continue;

        double score = std::max({
            score_ngrams(lower_name, lower_query) * 1.25,
            score_ngrams(cat_and_name, lower_query),
            score_ngrams(grp_and_name, lower_query) * 0.95,
            score_ngrams(lower_sid, lower_query) * 0.85,
            best_kw_score,
        });
        if (lower_name == lower_query || lower_sid == lower_query) {
            score += 200.0;
        } else if (lower_name.starts_with(lower_query)) {
            score += 40.0;
        }
        if (schema->deprecated) {
            score *= 0.25;
        }

        hits.push_back({std::move(summary), score});
    }

    std::stable_sort(hits.begin(), hits.end(), [](const CatalogSearchHit& a, const CatalogSearchHit& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.node.deprecated != b.node.deprecated) return !a.node.deprecated;
        if (a.node.name.size() != b.node.name.size()) return a.node.name.size() < b.node.name.size();
        return a.node.schema_id < b.node.schema_id;
    });

    if (options.max_results > 0 && hits.size() > options.max_results) {
        hits.resize(options.max_results);
    }
    return hits;
}

} // namespace cn::app
