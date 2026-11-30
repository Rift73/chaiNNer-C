#include "core/node_documentation_model.hpp"

#include "authoring/catalog_query.hpp"
#include "core/migrations.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_set>

namespace cn::app {
namespace {

// MiniSearch 6.1.0 freezes this set in its default tokenizer. Symbols such as '+' remain in a term.
struct Range { wchar_t first, last; };
constexpr Range separators[] = {
    {0xa, 0xa}, {0xd, 0xd}, {0x20, 0x23}, {0x25, 0x2a}, {0x2c, 0x2f},
    {0x3a, 0x3b}, {0x3f, 0x40}, {0x5b, 0x5d}, {0x5f, 0x5f}, {0x7b, 0x7b},
    {0x7d, 0x7d}, {0xa0, 0xa1}, {0xa7, 0xa7}, {0xab, 0xab}, {0xb6, 0xb7},
    {0xbb, 0xbb}, {0xbf, 0xbf}, {0x37e, 0x37e}, {0x387, 0x387}, {0x55a, 0x55f},
    {0x589, 0x58a}, {0x5be, 0x5be}, {0x5c0, 0x5c0}, {0x5c3, 0x5c3}, {0x5c6, 0x5c6},
    {0x5f3, 0x5f4}, {0x609, 0x60a}, {0x60c, 0x60d}, {0x61b, 0x61b}, {0x61e, 0x61f},
    {0x66a, 0x66d}, {0x6d4, 0x6d4}, {0x700, 0x70d}, {0x7f7, 0x7f9}, {0x830, 0x83e},
    {0x85e, 0x85e}, {0x964, 0x965}, {0x970, 0x970}, {0x9fd, 0x9fd}, {0xa76, 0xa76},
    {0xaf0, 0xaf0}, {0xc77, 0xc77}, {0xc84, 0xc84}, {0xdf4, 0xdf4}, {0xe4f, 0xe4f},
    {0xe5a, 0xe5b}, {0xf04, 0xf12}, {0xf14, 0xf14}, {0xf3a, 0xf3d}, {0xf85, 0xf85},
    {0xfd0, 0xfd4}, {0xfd9, 0xfda}, {0x104a, 0x104f}, {0x10fb, 0x10fb}, {0x1360, 0x1368},
    {0x1400, 0x1400}, {0x166e, 0x166e}, {0x1680, 0x1680}, {0x169b, 0x169c}, {0x16eb, 0x16ed},
    {0x1735, 0x1736}, {0x17d4, 0x17d6}, {0x17d8, 0x17da}, {0x1800, 0x180a}, {0x1944, 0x1945},
    {0x1a1e, 0x1a1f}, {0x1aa0, 0x1aa6}, {0x1aa8, 0x1aad}, {0x1b5a, 0x1b60}, {0x1bfc, 0x1bff},
    {0x1c3b, 0x1c3f}, {0x1c7e, 0x1c7f}, {0x1cc0, 0x1cc7}, {0x1cd3, 0x1cd3}, {0x2000, 0x200a},
    {0x2010, 0x2029}, {0x202f, 0x2043}, {0x2045, 0x2051}, {0x2053, 0x205f}, {0x207d, 0x207e},
    {0x208d, 0x208e}, {0x2308, 0x230b}, {0x2329, 0x232a}, {0x2768, 0x2775}, {0x27c5, 0x27c6},
    {0x27e6, 0x27ef}, {0x2983, 0x2998}, {0x29d8, 0x29db}, {0x29fc, 0x29fd}, {0x2cf9, 0x2cfc},
    {0x2cfe, 0x2cff}, {0x2d70, 0x2d70}, {0x2e00, 0x2e2e}, {0x2e30, 0x2e4f}, {0x3000, 0x3003},
    {0x3008, 0x3011}, {0x3014, 0x301f}, {0x3030, 0x3030}, {0x303d, 0x303d}, {0x30a0, 0x30a0},
    {0x30fb, 0x30fb}, {0xa4fe, 0xa4ff}, {0xa60d, 0xa60f}, {0xa673, 0xa673}, {0xa67e, 0xa67e},
    {0xa6f2, 0xa6f7}, {0xa874, 0xa877}, {0xa8ce, 0xa8cf}, {0xa8f8, 0xa8fa}, {0xa8fc, 0xa8fc},
    {0xa92e, 0xa92f}, {0xa95f, 0xa95f}, {0xa9c1, 0xa9cd}, {0xa9de, 0xa9df}, {0xaa5c, 0xaa5f},
    {0xaade, 0xaadf}, {0xaaf0, 0xaaf1}, {0xabeb, 0xabeb}, {0xfd3e, 0xfd3f}, {0xfe10, 0xfe19},
    {0xfe30, 0xfe52}, {0xfe54, 0xfe61}, {0xfe63, 0xfe63}, {0xfe68, 0xfe68}, {0xfe6a, 0xfe6b},
    {0xff01, 0xff03}, {0xff05, 0xff0a}, {0xff0c, 0xff0f}, {0xff1a, 0xff1b}, {0xff1f, 0xff20},
    {0xff3b, 0xff3d}, {0xff3f, 0xff3f}, {0xff5b, 0xff5b}, {0xff5d, 0xff5d}, {0xff5f, 0xff65},
};

bool separates(wchar_t c) {
    const auto it = std::ranges::lower_bound(separators, c, {}, &Range::last);
    return it != std::end(separators) && it->first <= c;
}

std::wstring wide(std::string_view text) {
    return decode_utf8_to_utf16_checked(text, false, text.size()).utf16;
}

// JavaScript split keeps an empty token at either end and treats a run of separators as one.
template<class Visit>
void tokenize(std::wstring_view text, Visit visit) {
    size_t start = 0;
    for (size_t i = 0; i < text.size();) {
        if (!separates(text[i])) { ++i; continue; }
        visit(text.substr(start, i - start));
        do { ++i; } while (i < text.size() && separates(text[i]));
        start = i;
    }
    visit(text.substr(start));
}

// A radix split appends its new branch after the existing siblings. MiniSearch traverses
// these branches in opposite directions for fuzzy and prefix expansions.
class Vocabulary {
    struct Edge { std::wstring key; size_t child; };
    struct Branch { std::vector<Edge> edges; };
    std::vector<Branch> branches_{1};

    size_t child() {
        branches_.emplace_back();
        return branches_.size() - 1;
    }
public:
    void add(std::wstring_view word, size_t term) {
        size_t branch = 0;
        while (!word.empty()) {
            auto& edges = branches_[branch].edges;
            const auto it = std::ranges::find_if(edges, [&](const Edge& e) {
                return !e.key.empty() && e.key.front() == word.front();
            });
            if (it == edges.end()) {
                const auto next = child();
                branches_[branch].edges.push_back({std::wstring(word), next});
                branch = next;
                break;
            }
            const size_t common = static_cast<size_t>(std::ranges::mismatch(word, it->key).in1 - word.begin());
            if (common == it->key.size()) {
                branch = it->child;
            } else {
                Edge old = std::move(*it);
                edges.erase(it);
                const auto next = child();
                branches_[branch].edges.push_back({old.key.substr(0, common), next});
                branches_[next].edges.push_back({old.key.substr(common), old.child});
                branch = next;
            }
            word.remove_prefix(common);
        }
        branches_[branch].edges.push_back({{}, term});
    }

    std::vector<size_t> order() const {
        std::vector<size_t> result;
        std::vector<std::pair<size_t, size_t>> stack{{0, 0}};
        while (!stack.empty()) {
            auto& [branch, index] = stack.back();
            const auto& edges = branches_[branch].edges;
            if (index == edges.size()) { stack.pop_back(); continue; }
            const auto& edge = edges[index++];
            if (edge.key.empty()) result.push_back(edge.child);
            else stack.emplace_back(edge.child, 0);
        }
        return result;
    }
};

int edit_distance(std::wstring_view term, std::wstring_view query, int limit, std::vector<int>& row) {
    if (term.size() > query.size() + limit || query.size() > term.size() + limit) return limit + 1;
    row.resize(query.size() + 1);
    std::iota(row.begin(), row.end(), 0);
    for (size_t i = 0; i < term.size(); ++i) {
        int previous = row[0]++;
        int lowest = row[0];
        for (size_t j = 0; j < query.size(); ++j) {
            const int above = row[j + 1];
            row[j + 1] = std::min({above + 1, row[j] + 1, previous + (term[i] != query[j])});
            lowest = std::min(lowest, row[j + 1]);
            previous = above;
        }
        if (lowest > limit) return limit + 1;
    }
    return row.back();
}

template<class Ports>
std::string port_text(const Ports& ports) {
    std::string text;
    for (size_t i = 0; i < ports.size(); ++i) {
        if (i) text += "\n\n";
        text += ports[i].label + " " + ports[i].description;
    }
    return text;
}

} // namespace

void DocSearchIndex::clear() noexcept {
    catalog_generation_ = 0;
    docs_.clear();
    terms_.clear();
    categories_.clear();
    average_lengths_.fill(0);
}

void DocSearchIndex::rebuild(const SchemaCatalog& catalog) {
    clear();
    catalog_generation_ = catalog.generation();
    Vocabulary vocabulary;
    std::unordered_map<std::wstring, size_t> ids;
    for (const auto& category : list_catalog_categories(catalog, true)) {
        const auto category_index = categories_.size();
        const auto* info = catalog.find_category(category.category_id);
        categories_.push_back({category.category_id, category.name, info ? info->icon : "",
            category.accent_r, category.accent_g, category.accent_b, {}});
        for (const auto& group : category.groups) {
            for (const auto& summary : group.nodes) {
                const auto& schema = *catalog.find(summary.schema_id);
                const auto document = docs_.size();
                auto& doc = docs_.emplace_back(IndexedDoc{{schema.schema_id, summary.name, schema.icon},
                    schema.deprecated, category_index, {}});
                std::string keywords;
                for (size_t i = 0; i < schema.keywords.size(); ++i) {
                    if (i) keywords.push_back('\n');
                    keywords += schema.keywords[i];
                }
                const std::array<std::string, 7> fields{category.name, group.name, schema.description,
                    schema.name, port_text(schema.inputs), port_text(schema.outputs), std::move(keywords)};
                for (size_t f = 0; f < fields.size(); ++f) {
                    const auto value = wide(fields[f]);
                    std::unordered_set<std::wstring_view> unique;
                    tokenize(value, [&](std::wstring_view token) {
                        unique.insert(token); // Length counts unique tokens before case conversion, including empty.
                        if (token.empty()) return;
                        auto [it, added] = ids.try_emplace(stock_lowercase(token), terms_.size());
                        if (added) {
                            vocabulary.add(it->first, it->second);
                            terms_.push_back({it->first, {}});
                        }
                        auto& postings = terms_[it->second].fields[f];
                        if (postings.empty() || postings.back().document != document) postings.push_back({document, 0});
                        ++postings.back().frequency;
                    });
                    doc.field_lengths[f] = unique.size();
                    average_lengths_[f] = (average_lengths_[f] * document + unique.size()) / (document + 1);
                }
            }
        }
    }
    auto indexed = std::move(terms_);
    terms_.clear();
    terms_.reserve(indexed.size());
    for (const auto id : vocabulary.order()) terms_.push_back(std::move(indexed[id]));
}

DocSearchResult DocSearchIndex::search(const SchemaCatalog&, std::string_view query) const {
    const auto text = wide(query);
    const bool unfiltered = std::ranges::all_of(text, [](wchar_t c) { return is_ecmascript_whitespace(c); });
    std::vector<std::wstring> words;
    std::unordered_set<std::wstring> distinct;
    tokenize(text, [&](std::wstring_view token) {
        if (!token.empty()) {
            words.push_back(stock_lowercase(token));
            distinct.insert(words.back());
        }
    });

    struct Match {
        double score = 0;
        size_t word_count = 0;
        std::vector<size_t> terms;
    };
    std::vector<Match> matches(docs_.size());
    std::vector<int> distance_row;
    std::vector<size_t> last_order;
    for (size_t w = 0; !unfiltered && w < words.size(); ++w) {
        const auto& word = words[w];
        const int limit = static_cast<int>(std::min(6.0, std::round(word.size() * 0.2)));
        std::vector<double> scores(docs_.size());
        last_order.clear();
        const auto add = [&](size_t term, double weight) {
            const auto& fields = terms_[term].fields;
            for (size_t f = 0; f < fields.size(); ++f) {
                const auto& postings = fields[f];
                if (postings.empty()) continue;
                const double df = static_cast<double>(postings.size());
                const double idf = std::log(1 + (docs_.size() - df + 0.5) / (df + 0.5));
                for (const auto& [doc, tf] : postings) {
                    if (matches[doc].word_count != w) continue;
                    if (scores[doc] == 0) last_order.push_back(doc);
                    const double length = static_cast<double>(docs_[doc].field_lengths[f]);
                    const double bm25 = idf * (0.5 + tf * (1.2 + 1) /
                        (tf + 1.2 * (1 - 0.7 + 0.7 * length / average_lengths_[f])));
                    scores[doc] += weight * (f == 3 ? 2 : 1) * bm25;
                    if (matches[doc].terms.empty() || matches[doc].terms.back() != term) {
                        matches[doc].terms.push_back(term);
                    }
                }
            }
        };
        for (size_t i = 0; i < terms_.size(); ++i) {
            if (terms_[i].text == word) { add(i, 1); break; }
        }
        for (size_t i = terms_.size(); i-- > 0;) {
            const auto& term = terms_[i].text;
            if (term.size() > word.size() && term.starts_with(word)) {
                add(i, 0.375 * term.size() / (term.size() + 0.3 * (term.size() - word.size())));
            }
        }
        if (limit > 0) {
            for (size_t i = 0; i < terms_.size(); ++i) {
                const auto& term = terms_[i].text;
                if (term.starts_with(word)) continue;
                const int distance = edit_distance(term, word, limit, distance_row);
                if (distance <= limit) add(i, 0.45 * term.size() / (term.size() + distance));
            }
        }
        for (const auto doc : last_order) {
            ++matches[doc].word_count;
            matches[doc].score += scores[doc];
        }
        if (last_order.empty()) break;
    }

    DocSearchResult result;
    auto groups = categories_;
    std::vector<bool> hits(terms_.size());
    for (size_t doc = 0; doc < docs_.size(); ++doc) {
        const auto& item = docs_[doc];
        const auto& match = matches[doc];
        if (!unfiltered && (words.empty() || match.word_count != words.size())) continue;
        for (auto id : match.terms) hits[id] = true;
        if (item.deprecated) continue;
        auto entry = item.entry;
        entry.score = unfiltered ? 1.0 : match.score * distinct.size();
        groups[item.category].nodes.push_back(std::move(entry));
        ++result.total_nodes;
    }
    for (auto& group : groups) {
        if (group.nodes.empty()) continue;
        std::stable_sort(group.nodes.begin(), group.nodes.end(), [](const auto& a, const auto& b) {
            return a.score > b.score;
        });
        result.categories.push_back(std::move(group));
    }
    std::stable_sort(result.categories.begin(), result.categories.end(), [](const auto& a, const auto& b) {
        return a.nodes.front().score > b.nodes.front().score;
    });
    if (unfiltered && !result.categories.empty()) {
        result.highest_score_schema_id = result.categories.front().nodes.front().schema_id;
    } else if (!last_order.empty()) {
        const auto best = std::ranges::max_element(last_order, {}, [&](size_t doc) { return matches[doc].score; });
        result.highest_score_schema_id = docs_[*best].entry.schema_id;
    }
    for (size_t i = 0; i < hits.size(); ++i) {
        if (hits[i]) result.matched_terms.push_back(encode_utf16_to_utf8(terms_[i].text));
    }
    std::ranges::sort(result.matched_terms, [](const auto& a, const auto& b) {
        return a.size() == b.size() ? a < b : a.size() > b.size();
    });
    return result;
}

} // namespace cn::app
