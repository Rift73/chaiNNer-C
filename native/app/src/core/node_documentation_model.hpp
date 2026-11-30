#pragma once

#include "core/schema_catalog.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace cn::app {

// ---------------------------------------------------------------------------
// Documentation Search Index (stock NodeDocumentationModal.tsx MiniSearch parity)
// ---------------------------------------------------------------------------

struct DocNodeEntry {
    std::string schema_id;
    std::string name;
    std::string icon;
    double score = 0.0;
};

struct DocCategoryGroup {
    std::string category_id;
    std::string name;
    std::string icon;
    float accent_r = 0.35f;
    float accent_g = 0.42f;
    float accent_b = 0.55f;
    std::vector<DocNodeEntry> nodes;
};

struct DocSearchResult {
    std::vector<DocCategoryGroup> categories;
    std::vector<std::string> matched_terms; // lowercased matched terms (longest first)
    std::string highest_score_schema_id;
    size_t total_nodes = 0;
};

class DocSearchIndex {
public:
    void rebuild(const SchemaCatalog& catalog);
    void clear() noexcept;

    bool empty() const noexcept { return docs_.empty(); }
    uint64_t catalog_generation() const noexcept { return catalog_generation_; }

    DocSearchResult search(const SchemaCatalog& catalog, std::string_view query) const;

private:
    struct Posting {
        size_t document;
        unsigned frequency;
    };
    struct Term {
        std::wstring text;
        std::array<std::vector<Posting>, 7> fields;
    };
    struct IndexedDoc {
        DocNodeEntry entry;
        bool deprecated;
        size_t category;
        std::array<size_t, 7> field_lengths{};
    };

    uint64_t catalog_generation_ = 0;
    std::vector<IndexedDoc> docs_;
    std::vector<DocCategoryGroup> categories_;
    std::vector<Term> terms_; // Forward radix traversal for fuzzy matches, reverse for prefixes.
    std::array<double, 7> average_lengths_{};
};

// ---------------------------------------------------------------------------
// Stock Type Pretty-Printer, Plain-English Explainer & Handle Accent Colors
// ---------------------------------------------------------------------------

struct DocTypePresentation {
    std::string pretty_text;
    std::string explanation;
    // RGB hex values (0xRRGGBB) matching src/renderer/colors.scss & accentColors.ts.
    std::vector<uint32_t> handle_colors;
};

DocTypePresentation describe_input_doc_type(
    const InputSchema& input,
    const NodeSchema& owner_schema,
    const SchemaCatalog& catalog,
    bool light_theme = false
);

DocTypePresentation describe_output_doc_type(
    const OutputSchema& output,
    const NodeSchema& owner_schema,
    const SchemaCatalog& catalog,
    bool light_theme = false
);

// Matches src/common/util.ts isAutoInput.
bool is_auto_doc_input(const InputSchema& input) noexcept;

// Matches src/renderer/components/NodeDocumentation/NodeDocs.tsx getTextLength.
// Returns empty string if neither min_length > 0 nor max_length is set.
std::string format_doc_text_length(const InputSchema& input);

// ---------------------------------------------------------------------------
// Stock Condition Simplifier & Structured Explainer (ConditionExplanation.tsx)
// ---------------------------------------------------------------------------

struct DocConditionRun {
    enum class Kind : uint8_t {
        Text,
        InputName,
        OptionPill,
        CodeType,
    };
    Kind kind = Kind::Text;
    std::string text;
    std::string tooltip;
};

struct DocConditionNode {
    bool is_compound = false;
    bool is_all = true; // true: All of the following..., false: At least one of the following...
    std::vector<DocConditionRun> runs;
    std::vector<DocConditionNode> children;
};

// Collects enclosing conditional-group conditions for `input_id`, simplifies them,
// omits tautologies, and formats structured stock English explanation.
std::optional<DocConditionNode> build_input_condition_explanation(
    const NodeSchema& schema,
    int input_id,
    const SchemaCatalog& catalog
);

// ---------------------------------------------------------------------------
// Stock Markdown Parser with Internal SchemaLink Resolution (Markdown.tsx)
// ---------------------------------------------------------------------------

struct DocInlineRun {
    enum class Kind : uint8_t {
        Plain,
        Bold,
        Italic,
        BoldItalic,
        Code,
        SchemaLink,
        ExternalLink,
    };
    Kind kind = Kind::Plain;
    std::string text;
    std::string target; // schema_id for SchemaLink, validated http(s) URL for ExternalLink
};

struct DocMarkdownBlock {
    enum class Kind : uint8_t {
        Paragraph,
        Heading,
        BulletItem,
        CodeBlock,
    };
    Kind kind = Kind::Paragraph;
    int heading_level = 0; // 1..4 when Heading
    int list_indent = 0;   // 0..N when BulletItem
    std::vector<DocInlineRun> runs;
    std::string code_text; // raw text when CodeBlock
};

std::vector<DocMarkdownBlock> parse_doc_markdown(
    std::string_view markdown,
    const SchemaCatalog& catalog
);

// ---------------------------------------------------------------------------
// Highlighting Helper (HighlightContainer.tsx)
// ---------------------------------------------------------------------------

struct DocHighlightSpan {
    size_t offset = 0;
    size_t length = 0;
    bool highlighted = false;
};

// Splits `text` into contiguous highlight/plain segments matching `matched_terms`
// case-insensitively at word ends (matching `(?:term1|term2)(?!\w)`).
std::vector<DocHighlightSpan> split_doc_highlight_spans(
    std::string_view text,
    const std::vector<std::string>& matched_terms
);

} // namespace cn::app
