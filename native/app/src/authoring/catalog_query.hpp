#pragma once

#include "core/schema_catalog.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

struct CatalogNodeSummary {
    std::string schema_id;
    std::string name;
    std::string category_id;
    std::string category_name;
    std::string node_group_id;
    std::string node_group_name;
    std::string kind; // regularNode | generator | collector
    std::string description;
    bool has_side_effects = false;
    bool deprecated = false;
    float accent_r = 0.35f;
    float accent_g = 0.42f;
    float accent_b = 0.55f;
    size_t input_count = 0;
    size_t output_count = 0;
};

struct CatalogGroupSummary {
    std::string group_id;
    std::string category_id;
    std::string name;
    std::vector<CatalogNodeSummary> nodes;
};

struct CatalogCategorySummary {
    std::string category_id;
    std::string name;
    std::string description;
    float accent_r = 0.35f;
    float accent_g = 0.42f;
    float accent_b = 0.55f;
    std::vector<CatalogGroupSummary> groups;
    size_t total_nodes = 0;
};

struct CatalogSearchOptions {
    std::string category_filter; // optional: matches category id or name (case-insensitive)
    bool include_deprecated = false;
    size_t max_results = 0; // 0 = return all matches
};

struct CatalogSearchHit {
    CatalogNodeSummary node;
    double score = 0.0;
};

// Summarizes a single node schema with resolved category, nodeGroup, and accent RGB.
CatalogNodeSummary summarize_schema(const SchemaCatalog& catalog, const NodeSchema& schema);

// Matches String.prototype.toLowerCase for search terms.
std::wstring stock_lowercase(std::wstring_view text);

// Stock getMatchingNodes uses Unicode simple case folding over scalar values.
class StockNodeSearchQuery {
public:
    explicit StockNodeSearchQuery(std::string_view query);

    bool empty() const noexcept { return folded_.empty(); }
    bool matches(const SchemaCatalog& catalog, const NodeSchema& schema) const;

private:
    std::u32string folded_;
};

// Stock getBestMatch ranks the filtered pane rows using lowercase UTF-16 n-grams.
class StockPaneSearchRanking {
public:
    explicit StockPaneSearchRanking(std::string_view query);

    bool rankable() const noexcept { return lowercase_query_.size() > 1u; }
    double score(const NodeSchema& schema) const;

private:
    std::wstring lowercase_query_;
};

// Borrows the available editor schemas in stock discovery order, including staged schemas.
std::vector<const NodeSchema*> list_catalog_nodes(const SchemaCatalog& catalog, bool include_deprecated = false);

// Groups the same discovery sequence for the sidebar and documentation.
std::vector<CatalogCategorySummary> list_catalog_categories(
    const SchemaCatalog& catalog,
    bool include_deprecated = false
);

// Searches live /nodes schemas by category, node group, node name, schema ID, and keywords.
// Returns ranked results deterministically (empty query returns all matching schemas in catalog order).
std::vector<CatalogSearchHit> search_catalog(
    const SchemaCatalog& catalog,
    std::string_view query,
    const CatalogSearchOptions& options = {}
);

} // namespace cn::app
