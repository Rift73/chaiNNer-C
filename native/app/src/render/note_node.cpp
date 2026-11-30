#include "render/note_node.hpp"

#include "core/i18n.hpp"
#include "render/stock_icons.hpp"
#include "render/text_shaper.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

using Rgb = std::array<float, 3>;

constexpr Rgb rgb(uint32_t hex) noexcept {
    return {
        static_cast<float>((hex >> 16u) & 255u) / 255.0f,
        static_cast<float>((hex >> 8u) & 255u) / 255.0f,
        static_cast<float>(hex & 255u) / 255.0f,
    };
}

// Stock <LightMode> Chakra UI v2 sticky-note tokens (src/renderer/components/node/special/NoteNode.tsx).
constexpr Rgb kNoteBodyBg = rgb(0xffffaa);         // bg="#ffa"
constexpr Rgb kNoteHeaderBg = rgb(0xf6e05e);       // yellow.300
constexpr Rgb kNoteModeHoverBg = rgb(0xfffff0);    // yellow.50
constexpr Rgb kNoteModeActiveBg = rgb(0xfefcbf);   // yellow.100
constexpr Rgb kNoteBorder = rgb(0xb7791f);         // yellow.600
constexpr Rgb kNoteBorderSelected = rgb(0xecc94b); // yellow.400
constexpr Rgb kNoteAccent = rgb(0xb7791f);         // yellow.600
constexpr Rgb kNoteText = rgb(0x1a202c);           // gray.800
constexpr Rgb kNoteBlockquoteText = rgb(0x4a5568); // gray.600
constexpr Rgb kNotePlaceholder = rgb(0xd69e2e);    // warm yellow placeholder on #ffffaa
constexpr Rgb kNoteRuledLine = rgb(0x9ae6b4);      // green.200
constexpr Rgb kNoteScrollbar = rgb(0xd69e2e);      // yellow.500
constexpr Rgb kNoteLink = rgb(0x3182ce);           // blue.500 (--link-color in light mode)
constexpr Rgb kNoteLinkHover = rgb(0x2b6cb0);      // blue.600
constexpr Rgb kNoteSchemaPillBg = rgb(0xedf2f7);   // gray.100 (SchemaLink.tsx light mode)
constexpr Rgb kNoteSchemaPillHover = rgb(0xe2e8f0);// gray.200
constexpr Rgb kNoteSchemaPillFocus = rgb(0xebf8ff);// blue.50
constexpr Rgb kNoteSchemaPillBorder = rgb(0xcbd5e0);// gray.300

constexpr float kNoteCornerRadius = 8.0f;
constexpr float kNoteBodyPadX = 8.0f;
constexpr float kNoteBodyPadY = 4.0f;
constexpr float kNoteResizeHandleCss = 16.0f;

// Stock measured typography scales:
// - Text mode: fontSize="sm" (14 DIP) with lineHeight="3ch" (24 DIP).
// - Markdown mode: H1=48 DIP, body/list=16 DIP with 24 DIP line height (1.5x).
constexpr float kNoteTextFontCss = 14.0f;
constexpr float kNoteTextLineStepCss = 24.0f;
constexpr float kNoteMarkdownBodyFontCss = 16.0f;
constexpr float kNoteMarkdownBodyLineHeightCss = 24.0f;
// Chakra lists have a 1em leading margin and 16px of padding.
constexpr float kNoteMarkdownListIndentCss = kNoteMarkdownBodyFontCss + 16.0f;
constexpr float kNoteMarkdownListSpacingCss = 8.0f;
constexpr float kNoteMarkdownCodeBlockFontCss = 14.0f;
constexpr float kNoteMarkdownCodeBlockLineHeightCss = 21.0f;
constexpr float kNoteMarkdownScrollbarWidthCss = 6.0f;
constexpr float kNoteScrollbarTrackReserveCss = 9.0f;

constexpr size_t kMaxNoteDisplayBytes = 65536u;
constexpr size_t kMaxNoteVisualLines = 2048u;
constexpr size_t kMaxMarkdownBlocks = 512u;
constexpr size_t kMaxApprovedUrlBytes = 2048u;
constexpr size_t kMaxCachedNoteLayouts = 8u;

void push_rect(
    std::vector<RectInstance>& out,
    float x0, float y0, float x1, float y1,
    float fr, float fg, float fb, float fa,
    float br = 0.0f, float bg = 0.0f, float bb = 0.0f, float ba = 0.0f,
    float radius = 0.0f,
    float border_w = 0.0f,
    float softness = 1.0f
) {
    if (x1 <= x0 || y1 <= y0) return;
    RectInstance r{};
    r.bounds[0] = x0; r.bounds[1] = y0; r.bounds[2] = x1; r.bounds[3] = y1;
    r.fill[0] = fr; r.fill[1] = fg; r.fill[2] = fb; r.fill[3] = fa;
    r.border[0] = br; r.border[1] = bg; r.border[2] = bb; r.border[3] = ba;
    r.params[0] = radius;
    r.params[1] = border_w;
    r.params[2] = softness;
    r.params[3] = 0.0f;
    out.push_back(r);
}

void push_box(
    std::vector<RectInstance>& out,
    const preview::PaneRect& rect,
    Rgb fill,
    float alpha = 1.0f,
    float radius = 0.0f,
    Rgb border = {},
    float border_w = 0.0f,
    float border_alpha = 1.0f
) {
    if (!rect.valid()) return;
    push_rect(
        out, rect.x0, rect.y0, rect.x1, rect.y1,
        fill[0], fill[1], fill[2], alpha,
        border[0], border[1], border[2], border_w > 0.0f ? border_alpha : 0.0f,
        radius, border_w, 1.0f
    );
}

void push_clipped_rect(
    std::vector<RectInstance>& out,
    const preview::PaneRect& rect,
    const preview::PaneRect& clip,
    Rgb fill,
    float alpha,
    float radius = 0.0f,
    Rgb border = {},
    float border_w = 0.0f,
    float border_alpha = 1.0f
) {
    const preview::PaneRect clipped{
        std::max(rect.x0, clip.x0),
        std::max(rect.y0, clip.y0),
        std::min(rect.x1, clip.x1),
        std::min(rect.y1, clip.y1),
    };
    if (!clipped.valid()) return;
    push_box(out, clipped, fill, alpha, radius, border, border_w, border_alpha);
}

bool is_ascii_alpha(char ch) noexcept {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z');
}

bool is_ascii_digit(char ch) noexcept {
    return ch >= '0' && ch <= '9';
}

bool is_ascii_alnum(char ch) noexcept {
    return is_ascii_alpha(ch) || is_ascii_digit(ch);
}

bool is_ascii_hex(char ch) noexcept {
    return is_ascii_digit(ch) || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F');
}

char to_ascii_lower(char ch) noexcept {
    return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

bool starts_with_ascii_icase(std::string_view s, std::string_view prefix) noexcept {
    if (s.size() < prefix.size()) return false;
    for (size_t i = 0u; i < prefix.size(); ++i) {
        if (to_ascii_lower(s[i]) != to_ascii_lower(prefix[i])) return false;
    }
    return true;
}

std::string_view trim_ascii_spaces(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1u);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1u);
    return s;
}

bool is_markdown_escapable(char ch) noexcept {
    switch (ch) {
        case '\\': case '`': case '*': case '_': case '{': case '}':
        case '[':  case ']': case '(': case ')': case '#': case '+':
        case '-':  case '.': case '!': case '~': case '>': case '<':
        case '|':
            return true;
        default:
            return false;
    }
}

std::string unescape_markdown_destination(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0u; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1u < raw.size() && is_markdown_escapable(raw[i + 1u])) {
            out.push_back(raw[i + 1u]);
            ++i;
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

// Extracts CommonMark link destination from inside (...) (ignoring optional link title).
std::string extract_markdown_link_destination(std::string_view inside_parens) {
    std::string_view s = trim_ascii_spaces(inside_parens);
    if (s.empty()) return {};
    if (s.front() == '<') {
        const size_t close = s.find('>', 1u);
        if (close == std::string_view::npos) return {};
        const std::string_view dest = s.substr(1u, close - 1u);
        if (dest.find('\n') != std::string_view::npos || dest.find('<') != std::string_view::npos) {
            return {};
        }
        return unescape_markdown_destination(dest);
    }
    size_t end = 0u;
    while (end < s.size() && s[end] != ' ' && s[end] != '\t' && s[end] != '\n' && s[end] != '\r') {
        ++end;
    }
    return unescape_markdown_destination(s.substr(0u, end));
}

bool is_valid_url_port(std::string_view port) noexcept {
    if (port.empty() || port.size() > 5u) return false;
    uint32_t value = 0u;
    for (char c : port) {
        if (!is_ascii_digit(c)) return false;
        value = value * 10u + static_cast<uint32_t>(c - '0');
    }
    return value >= 1u && value <= 65535u;
}

bool is_valid_url_authority(std::string_view auth) noexcept {
    if (auth.empty() || auth.find('@') != std::string_view::npos) return false;
    if (auth.front() == '[') {
        const size_t close = auth.find(']');
        if (close == std::string_view::npos || close <= 1u) return false;
        const std::string_view v6 = auth.substr(1u, close - 1u);
        bool has_colon = false;
        for (char c : v6) {
            if (c == ':') has_colon = true;
            else if (!is_ascii_hex(c) && c != '.') return false;
        }
        if (!has_colon) return false;
        if (close + 1u == auth.size()) return true;
        if (auth[close + 1u] != ':') return false;
        return is_valid_url_port(auth.substr(close + 2u));
    }

    std::string_view host = auth;
    const size_t colon = auth.find(':');
    if (colon != std::string_view::npos) {
        if (auth.find(':', colon + 1u) != std::string_view::npos) return false;
        host = auth.substr(0u, colon);
        if (!is_valid_url_port(auth.substr(colon + 1u))) return false;
    }
    if (host.empty() || host.front() == '.' || host.back() == '.'
        || host.front() == '-' || host.back() == '-') {
        return false;
    }
    bool has_alnum = false;
    char prev = '\0';
    for (char c : host) {
        if (is_ascii_alnum(c)) {
            has_alnum = true;
        } else if (c == '.') {
            if (prev == '.' || prev == '-') return false;
        } else if (c == '-') {
            if (prev == '.') return false;
        } else {
            return false;
        }
        prev = c;
    }
    return has_alnum;
}

// Validates that a UTF-8 byte sequence contains no overlong encodings, surrogates, or truncated tails.
bool is_valid_utf8_sequence(std::string_view s) noexcept {
    size_t i = 0u;
    while (i < s.size()) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80u) {
            ++i;
            continue;
        }
        if ((b0 & 0xE0u) == 0xC0u) {
            if (i + 1u >= s.size()) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((b0 & 0x1Fu) << 6u) | (b1 & 0x3Fu);
            if (cp < 0x80u) return false;
            i += 2u;
        } else if ((b0 & 0xF0u) == 0xE0u) {
            if (i + 2u >= s.size()) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((b0 & 0x0Fu) << 12u) | ((b1 & 0x3Fu) << 6u) | (b2 & 0x3Fu);
            if (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu)) return false;
            i += 3u;
        } else if ((b0 & 0xF8u) == 0xF0u) {
            if (i + 3u >= s.size()) return false;
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1u]);
            const uint8_t b2 = static_cast<uint8_t>(s[i + 2u]);
            const uint8_t b3 = static_cast<uint8_t>(s[i + 3u]);
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            const uint32_t cp = ((b0 & 0x07u) << 18u) | ((b1 & 0x3Fu) << 12u)
                | ((b2 & 0x3Fu) << 6u) | (b3 & 0x3Fu);
            if (cp < 0x10000u || cp > 0x10FFFFu) return false;
            i += 4u;
        } else {
            return false;
        }
    }
    return true;
}

// Bounded thread-local DirectWrite measurer matching frame_builder.cpp's header measurer.
struct MeasuredSpan {
    float width = 0.0f;
    float height = 0.0f;
};

struct NoteTextMeasurer {
    struct CacheKey {
        std::string text;
        uint8_t role = 0;
        uint16_t weight = 400;
        uint8_t style = 0;
        int32_t px_half = 0;
        bool operator==(const CacheKey& o) const noexcept {
            return px_half == o.px_half && weight == o.weight && role == o.role
                && style == o.style && text == o.text;
        }
    };
    struct CacheKeyHash {
        size_t operator()(const CacheKey& k) const noexcept {
            size_t h = std::hash<std::string>{}(k.text);
            const size_t mix = (static_cast<size_t>(k.px_half) << 16u)
                ^ (static_cast<size_t>(k.weight) << 4u)
                ^ (static_cast<size_t>(k.role) << 2u)
                ^ static_cast<size_t>(k.style);
            h ^= mix + 0x9e3779b9u + (h << 6u) + (h >> 2u);
            return h;
        }
    };
    static constexpr size_t kMaxCacheEntries = 2048u;

    TextShaper shaper;
    bool attempted_init = false;
    bool available = false;
    std::unordered_map<CacheKey, MeasuredSpan, CacheKeyHash> cache;

    MeasuredSpan measure(
        std::string_view text,
        TextFontRole role,
        TextWeight weight,
        TextStyle style,
        float font_px,
        const FontAtlas& fallback_font
    ) {
        // Support large stock Markdown H1 headings (48 DIP) up to >4x zoom cleanly.
        const float clamped_px = std::clamp(font_px, 4.0f, 256.0f);
        const float fallback_h = std::max(clamped_px * 1.25f, 4.0f);
        if (text.empty()) {
            return {0.0f, fallback_h};
        }
        const int32_t px_half = std::max<int32_t>(
            8, static_cast<int32_t>(std::lround(clamped_px * 2.0f)));
        const float quant_px = static_cast<float>(px_half) * 0.5f;

        if (!attempted_init) {
            attempted_init = true;
            std::string init_err;
            available = shaper.initialize(resolve_default_fonts_dir(), init_err);
        }
        if (!available) {
            return {fallback_font.measure_width(text, clamped_px), fallback_h};
        }

        const bool can_cache = text.size() <= 192u;
        CacheKey key;
        if (can_cache) {
            key = {
                std::string(text),
                static_cast<uint8_t>(role),
                static_cast<uint16_t>(weight),
                static_cast<uint8_t>(style),
                px_half,
            };
            if (const auto it = cache.find(key); it != cache.end()) {
                return it->second;
            }
        }

        TextStyleSpec spec{};
        spec.role = role;
        spec.weight = weight;
        spec.style = style;
        spec.ellipsis = TextEllipsisMode::None;

        TextMeasureResult res{};
        std::string err;
        MeasuredSpan out{0.0f, fallback_h};
        if (shaper.measure_and_clip(text, spec, quant_px, -1.0f, res, err, &fallback_font)) {
            out.width = std::max(0.0f, res.width);
            out.height = res.height > 1.0f ? res.height : fallback_h;
        } else {
            out.width = fallback_font.measure_width(text, clamped_px);
            out.height = fallback_h;
        }

        if (can_cache) {
            if (cache.size() >= kMaxCacheEntries) {
                cache.clear();
            }
            cache.emplace(std::move(key), out);
        }
        return out;
    }
};

MeasuredSpan measure_note_text(
    std::string_view text,
    TextFontRole role,
    TextWeight weight,
    TextStyle style,
    float font_px,
    const FontAtlas& fallback_font
) {
    thread_local NoteTextMeasurer measurer;
    return measurer.measure(text, role, weight, style, font_px, fallback_font);
}

// Finds the longest valid UTF-8 grapheme-cluster prefix of `text` fitting within `max_width`
// using a local doubling window (O(line_clusters * log(line_clusters)), never scanning or
// measuring the entire remaining 64 KiB tail on each wrapped line).
size_t fit_cluster_prefix(
    std::string_view text,
    TextFontRole role,
    TextWeight weight,
    TextStyle style,
    float font_px,
    float max_width,
    const FontAtlas& font
) {
    if (text.empty()) return 0u;
    const size_t first = utf8_next_cluster_boundary(text, 0u);
    if (first >= text.size()) return text.size();
    if (max_width <= 0.0f) return first;

    size_t window_cap = std::clamp<size_t>(
        static_cast<size_t>(std::ceil(max_width / std::max(2.0f, font_px * 0.25f))) + 8u,
        16u,
        256u
    );

    std::vector<size_t> bounds;
    bounds.reserve(window_cap);
    size_t pos = 0u;
    size_t lo = 0u;
    size_t hi = 0u;

    for (;;) {
        const size_t prev_count = bounds.size();
        while (pos < text.size() && bounds.size() < window_cap) {
            const size_t next = utf8_next_cluster_boundary(text, pos);
            if (next <= pos) break;
            bounds.push_back(next);
            pos = next;
        }
        if (bounds.empty()) return text.size();

        const float w_end = measure_note_text(
            text.substr(0u, bounds.back()), role, weight, style, font_px, font
        ).width;
        if (w_end <= max_width) {
            if (pos >= text.size()) {
                return text.size();
            }
            lo = bounds.size() - 1u;
            window_cap = std::min<size_t>(bounds.size() * 2u, text.size());
            if (window_cap <= bounds.size()) {
                return text.size();
            }
            continue;
        }

        // The overflow occurred inside [prev_count, bounds.size() - 1].
        if (prev_count > 0u) {
            lo = prev_count - 1u;
        }
        hi = bounds.size() - 1u;
        break;
    }

    size_t best = lo;
    while (lo <= hi) {
        const size_t mid = lo + (hi - lo) / 2u;
        const float w = measure_note_text(
            text.substr(0u, bounds[mid]), role, weight, style, font_px, font
        ).width;
        if (w <= max_width) {
            best = mid;
            lo = mid + 1u;
        } else {
            if (mid == 0u) break;
            hi = mid - 1u;
        }
    }
    return bounds[best];
}

// Wraps a single hard line of plain UTF-8 text into byte ranges [offset, len] into `base_buf`.
void wrap_plain_line_ranges(
    std::string_view line,
    size_t base_offset,
    TextFontRole role,
    TextWeight weight,
    TextStyle style,
    float font_css,
    float max_width_css,
    const FontAtlas& font,
    std::vector<std::pair<size_t, size_t>>& out_ranges
) {
    if (line.empty()) {
        out_ranges.emplace_back(base_offset, 0u);
        return;
    }
    if (max_width_css <= 4.0f) {
        out_ranges.emplace_back(base_offset, line.size());
        return;
    }

    // Only measure the full remainder up front when it is short enough that it might fit on one line.
    const size_t quick_fit_bytes = static_cast<size_t>(
        std::ceil(max_width_css / std::max(2.0f, font_css * 0.18f)) * 4.0f
    ) + 64u;

    size_t start = 0u;
    while (start < line.size() && out_ranges.size() < kMaxNoteVisualLines) {
        const std::string_view rem = line.substr(start);
        if (rem.size() <= quick_fit_bytes
            && measure_note_text(rem, role, weight, style, font_css, font).width <= max_width_css) {
            out_ranges.emplace_back(base_offset + start, rem.size());
            break;
        }

        const size_t fit = fit_cluster_prefix(rem, role, weight, style, font_css, max_width_css, font);
        if (fit >= rem.size()) {
            out_ranges.emplace_back(base_offset + start, rem.size());
            break;
        }
        const size_t break_len = std::max<size_t>(1u, fit);

        // Prefer breaking on whitespace when a word boundary exists inside the fitting prefix.
        size_t ws = break_len;
        while (ws > 0u && rem[ws - 1u] != ' ' && rem[ws - 1u] != '\t') {
            --ws;
        }
        if (ws > 0u) {
            size_t visible = ws;
            while (visible > 0u && (rem[visible - 1u] == ' ' || rem[visible - 1u] == '\t')) {
                --visible;
            }
            out_ranges.emplace_back(base_offset + start, visible);
            start += ws;
            continue;
        }

        out_ranges.emplace_back(base_offset + start, break_len);
        start += break_len;
    }
}

std::string_view bounded_display_slice(std::string_view text) noexcept {
    if (text.size() <= kMaxNoteDisplayBytes) return text;
    return text.substr(0u, utf8_snap_to_boundary(text, kMaxNoteDisplayBytes));
}

// ===========================================================================
// Linear-Time O(N) Markdown Parser (matching src/renderer/components/Markdown.tsx:
// ReactMarkdown with skipHtml + chakra-ui-markdown-renderer + interactive SchemaLink)
// ===========================================================================

struct MdInlineSpan {
    std::string text;
    TextFontRole role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    bool is_code = false;
    bool is_schema_link = false;
    bool is_strike = false;
    bool is_hard_break = false;
    int32_t link_index = -1; // Index into CachedNoteLayout::links, or -1 if non-interactive
};

struct MdBlock {
    enum class Kind : uint8_t {
        Paragraph,
        Heading,
        CodeBlock,
        Blockquote,
        BulletItem,
        OrderedItem,
        HorizontalRule,
    };

    Kind kind = Kind::Paragraph;
    int heading_level = 1;
    int indent_level = 0;
    std::string marker;
    std::vector<MdInlineSpan> spans;
    std::vector<std::string> code_lines;
};

struct InlineInherit {
    TextFontRole role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    bool is_strike = false;
    int32_t link_index = -1;
};

// Precomputed O(N) lookup tables for a single inline Markdown string so unmatched backticks,
// brackets, parens, HTML tags, and emphasis delimiters can NEVER trigger O(N^2) rescanning.
struct InlineScanIndex {
    std::string_view src;
    bool has_backticks = false;
    std::unordered_map<size_t, std::vector<size_t>> tick_runs_by_len;
    std::vector<size_t> match_bracket; // size == src.size() iff '[' present; npos when unmatched
    std::vector<size_t> match_paren;   // size == src.size() iff '(' present; npos when unmatched
    size_t no_html_gt_from = std::string_view::npos;

    explicit InlineScanIndex(std::string_view s) : src(s) {
        bool has_br = false;
        bool has_pa = false;
        for (size_t i = 0u; i < s.size(); ++i) {
            const char c = s[i];
            if (c == '`') has_backticks = true;
            else if (c == '[') has_br = true;
            else if (c == '(') has_pa = true;
        }

        if (has_backticks) {
            for (size_t i = 0u; i < s.size();) {
                if (s[i] == '`') {
                    size_t run = 0u;
                    while (i + run < s.size() && s[i + run] == '`') ++run;
                    tick_runs_by_len[run].push_back(i);
                    i += run;
                } else {
                    ++i;
                }
            }
        }

        if (has_br || has_pa) {
            if (has_br) match_bracket.assign(s.size(), std::string_view::npos);
            if (has_pa) match_paren.assign(s.size(), std::string_view::npos);
            std::vector<size_t> br_stack;
            std::vector<size_t> pa_stack;
            for (size_t i = 0u; i < s.size(); ++i) {
                const char c = s[i];
                if (c == '\\' && i + 1u < s.size()) {
                    ++i;
                    continue;
                }
                if (c == '`') {
                    size_t ticks = 0u;
                    while (i + ticks < s.size() && s[i + ticks] == '`') ++ticks;
                    const size_t close = find_tick_close(i + ticks, ticks);
                    if (close != std::string_view::npos) {
                        i = close + ticks - 1u;
                    } else {
                        i += ticks - 1u;
                    }
                    continue;
                }
                if (has_br) {
                    if (c == '[') {
                        br_stack.push_back(i);
                    } else if (c == ']' && !br_stack.empty()) {
                        match_bracket[br_stack.back()] = i;
                        br_stack.pop_back();
                    }
                }
                if (has_pa) {
                    if (c == '(') {
                        pa_stack.push_back(i);
                    } else if (c == ')' && !pa_stack.empty()) {
                        match_paren[pa_stack.back()] = i;
                        pa_stack.pop_back();
                    }
                }
            }
        }
    }

    size_t find_tick_close(size_t search_from, size_t ticks) const noexcept {
        const auto it = tick_runs_by_len.find(ticks);
        if (it == tick_runs_by_len.end()) return std::string_view::npos;
        const auto& positions = it->second;
        const auto pos_it = std::lower_bound(positions.begin(), positions.end(), search_from);
        if (pos_it == positions.end()) return std::string_view::npos;
        return *pos_it;
    }

    size_t match_raw_html_tag(size_t pos, size_t end) noexcept {
        if (pos >= end || src[pos] != '<') return 0u;
        if (pos >= no_html_gt_from) return 0u;
        const std::string_view tail = src.substr(pos, end - pos);
        // HTML comment <!-- ... -->
        if (tail.starts_with("<!--")) {
            const size_t close = src.find("-->", pos + 4u);
            if (close != std::string_view::npos && close + 3u <= end) {
                return (close + 3u) - pos;
            }
            no_html_gt_from = std::min(no_html_gt_from, pos);
            return end - pos;
        }
        // Preserve HTTP(S) autolinks for the autolink branch.
        if (starts_with_ascii_icase(tail, "<http://") || starts_with_ascii_icase(tail, "<https://")) {
            return 0u;
        }
        size_t i = pos + 1u;
        if (i < end && src[i] == '/') ++i;
        if (i >= end || !is_ascii_alpha(src[i])) return 0u;
        while (i < end && (is_ascii_alnum(src[i]) || src[i] == '-')) ++i;
        if (i < end && src[i] != '>' && src[i] != '/' && src[i] != ' ' && src[i] != '\t' && src[i] != '\n') {
            return 0u;
        }
        // Cap individual HTML tag scan at 512 bytes so malformed unclosed tags stay O(1).
        const size_t scan_end = std::min(end, pos + 512u);
        char quote = '\0';
        bool saw_any_gt = false;
        while (i < scan_end) {
            const char c = src[i];
            if (c == '>') saw_any_gt = true;
            if (quote != '\0') {
                if (c == quote) quote = '\0';
            } else if (c == '"' || c == '\'') {
                quote = c;
            } else if (c == '>') {
                return (i + 1u) - pos;
            }
            ++i;
        }
        if (!saw_any_gt && scan_end == end) {
            no_html_gt_from = std::min(no_html_gt_from, pos);
        }
        return 0u;
    }
};

void append_plain_span(
    std::vector<MdInlineSpan>& out,
    std::string_view text,
    const InlineInherit& inh
) {
    if (text.empty()) return;
    if (!out.empty()) {
        auto& prev = out.back();
        if (!prev.is_code && !prev.is_schema_link && !prev.is_hard_break
            && prev.role == inh.role && prev.weight == inh.weight && prev.style == inh.style
            && prev.link_index == inh.link_index && prev.is_strike == inh.is_strike) {
            prev.text.append(text);
            return;
        }
    }
    MdInlineSpan sp{};
    sp.text.assign(text);
    sp.role = inh.role;
    sp.weight = inh.weight;
    sp.style = inh.style;
    sp.is_strike = inh.is_strike;
    sp.link_index = inh.link_index;
    out.push_back(std::move(sp));
}

size_t find_closing_delim_bounded(
    const InlineScanIndex& idx,
    size_t start,
    size_t end,
    std::string_view delim,
    bool check_word_boundary,
    size_t& no_close_from
) noexcept {
    if (start >= no_close_from) return std::string_view::npos;
    const std::string_view s = idx.src;
    const size_t dlen = delim.size();
    for (size_t i = start; i + dlen <= end; ++i) {
        if (s[i] == '\\' && i + 1u < end) {
            ++i;
            continue;
        }
        if (s[i] == '`') {
            size_t ticks = 0u;
            while (i + ticks < end && s[i + ticks] == '`') ++ticks;
            const size_t close = idx.find_tick_close(i + ticks, ticks);
            if (close != std::string_view::npos && close + ticks <= end) {
                i = close + ticks - 1u;
            } else {
                i += ticks - 1u;
            }
            continue;
        }
        if (s.substr(i, dlen) == delim) {
            if (i > start && s[i - 1u] != ' ' && s[i - 1u] != '\t') {
                if (check_word_boundary && i + dlen < end && is_ascii_alnum(s[i + dlen])) {
                    continue;
                }
                return i;
            }
        }
    }
    no_close_from = std::min(no_close_from, start);
    return std::string_view::npos;
}

void parse_inline_markdown_range(
    InlineScanIndex& idx,
    size_t begin,
    size_t end,
    const SchemaCatalog& catalog,
    const InlineInherit& inh,
    int depth,
    std::vector<NoteLinkTarget>& out_links,
    std::vector<MdInlineSpan>& out
) {
    if (begin >= end) return;
    const std::string_view src = idx.src;
    if (depth >= 6) {
        append_plain_span(out, src.substr(begin, end - begin), inh);
        return;
    }

    // Per-range failure watermarks for the 7 emphasis/strike delimiter classes:
    // 0:*, 1:**, 2:***, 3:_, 4:__, 5:___, 6:~~. Guarantees O(N) even on unmatched delimiter floods.
    std::array<size_t, 7> no_close_from{};
    no_close_from.fill(end);

    size_t i = begin;
    size_t plain_start = begin;
    auto flush_plain = [&](size_t stop) {
        if (stop > plain_start) {
            append_plain_span(out, src.substr(plain_start, stop - plain_start), inh);
        }
    };

    while (i < end) {
        const char ch = src[i];

        // Explicit hard break sentinel injected by paragraph builder.
        if (ch == '\n') {
            flush_plain(i);
            MdInlineSpan br{};
            br.is_hard_break = true;
            out.push_back(std::move(br));
            ++i;
            plain_start = i;
            continue;
        }

        // Backslash escape
        if (ch == '\\' && i + 1u < end && is_markdown_escapable(src[i + 1u])) {
            flush_plain(i);
            append_plain_span(out, src.substr(i + 1u, 1u), inh);
            i += 2u;
            plain_start = i;
            continue;
        }

        // Inline code span (`code` or ``code with ` inside``) — O(log N) closer lookup.
        if (ch == '`') {
            size_t ticks = 0u;
            while (i + ticks < end && src[i + ticks] == '`') ++ticks;
            const size_t close_pos = idx.find_tick_close(i + ticks, ticks);
            if (close_pos != std::string_view::npos && close_pos + ticks <= end) {
                flush_plain(i);
                std::string_view code = src.substr(i + ticks, close_pos - (i + ticks));
                if (code.size() >= 2u && code.front() == ' ' && code.back() == ' ') {
                    const bool all_space = std::all_of(code.begin(), code.end(), [](char c) { return c == ' '; });
                    if (!all_space) {
                        code.remove_prefix(1u);
                        code.remove_suffix(1u);
                    }
                }
                // Match src/renderer/components/Markdown.tsx:45-51 & SchemaLink.tsx:
                // inline code matching a known schemaId renders as an interactive SchemaLink pill.
                if (const NodeSchema* schema = catalog.find(code); schema && !schema->name.empty()) {
                    const int32_t link_idx = static_cast<int32_t>(out_links.size());
                    out_links.push_back(NoteLinkTarget{
                        NoteLinkKind::NodeSchemaDocs,
                        schema->schema_id,
                        schema->name,
                    });
                    MdInlineSpan sp{};
                    sp.text = schema->name;
                    sp.role = inh.role;
                    sp.weight = TextWeight::Bold;
                    sp.style = TextStyle::Italic;
                    sp.is_schema_link = true;
                    sp.is_strike = inh.is_strike;
                    sp.link_index = link_idx;
                    out.push_back(std::move(sp));
                } else if (!code.empty()) {
                    MdInlineSpan sp{};
                    sp.text.assign(code);
                    sp.role = TextFontRole::Monospace;
                    sp.weight = TextWeight::Regular;
                    sp.style = TextStyle::Normal;
                    sp.is_code = true;
                    sp.is_strike = inh.is_strike;
                    sp.link_index = inh.link_index;
                    out.push_back(std::move(sp));
                }
                i = close_pos + ticks;
                plain_start = i;
                continue;
            }
            i += ticks;
            continue;
        }

        // Autolink <http://...> / <https://...> or skipped raw HTML tag (skipHtml)
        if (ch == '<') {
            const std::string_view tail = src.substr(i, end - i);
            if (starts_with_ascii_icase(tail, "<http://") || starts_with_ascii_icase(tail, "<https://")) {
                const size_t close = src.find('>', i + 1u);
                if (close != std::string_view::npos && close < end) {
                    const std::string_view raw_url = src.substr(i + 1u, close - (i + 1u));
                    if (const auto safe_url = sanitize_approved_http_url(raw_url)) {
                        flush_plain(i);
                        const int32_t link_idx = static_cast<int32_t>(out_links.size());
                        out_links.push_back(NoteLinkTarget{
                            NoteLinkKind::ExternalHttpUrl,
                            *safe_url,
                            std::string(raw_url),
                        });
                        InlineInherit link_inh = inh;
                        link_inh.link_index = link_idx;
                        append_plain_span(out, raw_url, link_inh);
                        i = close + 1u;
                        plain_start = i;
                        continue;
                    }
                }
            } else if (const size_t html_len = idx.match_raw_html_tag(i, end); html_len > 0u) {
                flush_plain(i);
                i += html_len;
                plain_start = i;
                continue;
            }
        }

        // Markdown link [label](url) (and image fallback ![alt](url) -> alt text) — O(1) bracket lookup.
        if (ch == '[' || (ch == '!' && i + 1u < end && src[i + 1u] == '[')) {
            const bool is_img = (ch == '!');
            const size_t open_br = is_img ? (i + 1u) : i;
            const size_t close_br = (open_br < idx.match_bracket.size())
                ? idx.match_bracket[open_br]
                : std::string_view::npos;
            if (close_br != std::string_view::npos && close_br + 1u < end && src[close_br + 1u] == '(') {
                const size_t open_pa = close_br + 1u;
                const size_t close_pa = (open_pa < idx.match_paren.size())
                    ? idx.match_paren[open_pa]
                    : std::string_view::npos;
                if (close_pa != std::string_view::npos && close_pa < end) {
                    flush_plain(i);
                    const std::string_view inside_parens = src.substr(open_pa + 1u, close_pa - (open_pa + 1u));
                    InlineInherit child_inh = inh;
                    std::optional<std::string> safe_url;
                    if (!is_img) {
                        const std::string dest = extract_markdown_link_destination(inside_parens);
                        safe_url = sanitize_approved_http_url(dest);
                        if (safe_url.has_value()) {
                            const int32_t link_idx = static_cast<int32_t>(out_links.size());
                            const std::string_view raw_label = src.substr(open_br + 1u, close_br - (open_br + 1u));
                            out_links.push_back(NoteLinkTarget{
                                NoteLinkKind::ExternalHttpUrl,
                                *safe_url,
                                raw_label.empty() ? *safe_url : std::string(raw_label),
                            });
                            child_inh.link_index = link_idx;
                        }
                    }
                    const size_t before_count = out.size();
                    parse_inline_markdown_range(
                        idx, open_br + 1u, close_br, catalog, child_inh, depth + 1, out_links, out
                    );
                    if (!is_img && safe_url.has_value() && out.size() == before_count) {
                        append_plain_span(out, *safe_url, child_inh);
                    }
                    i = close_pa + 1u;
                    plain_start = i;
                    continue;
                }
            }
        }

        // Strikethrough ~~text~~
        if (ch == '~' && i + 1u < end && src[i + 1u] == '~'
            && i + 2u < end && src[i + 2u] != ' ' && src[i + 2u] != '\t') {
            const size_t close = find_closing_delim_bounded(
                idx, i + 2u, end, "~~", false, no_close_from[6]
            );
            if (close != std::string_view::npos && close > i + 2u) {
                flush_plain(i);
                InlineInherit child_inh = inh;
                child_inh.is_strike = true;
                parse_inline_markdown_range(idx, i + 2u, close, catalog, child_inh, depth + 1, out_links, out);
                i = close + 2u;
                plain_start = i;
                continue;
            }
        }

        // Emphasis: *** / ___, ** / __, * / _
        if (ch == '*' || ch == '_') {
            const bool is_underscore = (ch == '_');
            const bool prev_alnum = (i > begin && is_ascii_alnum(src[i - 1u]));
            if (!is_underscore || !prev_alnum) {
                size_t run = 0u;
                while (i + run < end && src[i + run] == ch && run < 3u) ++run;
                if (i + run < end && src[i + run] != ' ' && src[i + run] != '\t') {
                    bool matched = false;
                    for (size_t try_len = run; try_len >= 1u; --try_len) {
                        const size_t slot = (is_underscore ? 3u : 0u) + (try_len - 1u);
                        const std::string_view delim = src.substr(i, try_len);
                        const size_t close = find_closing_delim_bounded(
                            idx, i + try_len, end, delim, is_underscore, no_close_from[slot]
                        );
                        if (close != std::string_view::npos && close > i + try_len) {
                            flush_plain(i);
                            InlineInherit child_inh = inh;
                            if (try_len == 3u) {
                                child_inh.weight = TextWeight::Bold;
                                child_inh.style = TextStyle::Italic;
                            } else if (try_len == 2u) {
                                child_inh.weight = TextWeight::Bold;
                            } else {
                                child_inh.style = TextStyle::Italic;
                            }
                            parse_inline_markdown_range(
                                idx, i + try_len, close, catalog, child_inh, depth + 1, out_links, out
                            );
                            i = close + try_len;
                            plain_start = i;
                            matched = true;
                            break;
                        }
                    }
                    if (matched) continue;
                }
            }
        }

        ++i;
    }

    flush_plain(end);
}

void parse_inline_markdown(
    std::string_view src,
    const SchemaCatalog& catalog,
    const InlineInherit& inh,
    std::vector<NoteLinkTarget>& out_links,
    std::vector<MdInlineSpan>& out
) {
    if (src.empty()) return;
    InlineScanIndex idx(src);
    parse_inline_markdown_range(idx, 0u, src.size(), catalog, inh, 0, out_links, out);
}

bool is_horizontal_rule_line(std::string_view line) noexcept {
    const std::string_view t = trim_ascii_spaces(line);
    if (t.size() < 3u) return false;
    const char marker = t.front();
    if (marker != '-' && marker != '*' && marker != '_') return false;
    size_t count = 0u;
    for (char c : t) {
        if (c == marker) ++count;
        else if (c != ' ' && c != '\t') return false;
    }
    return count >= 3u;
}

bool is_fence_open(std::string_view line, char& out_char, size_t& out_len) noexcept {
    size_t sp = 0u;
    while (sp < line.size() && sp < 3u && line[sp] == ' ') ++sp;
    if (sp >= line.size() || (line[sp] != '`' && line[sp] != '~')) return false;
    const char fc = line[sp];
    size_t len = 0u;
    while (sp + len < line.size() && line[sp + len] == fc) ++len;
    if (len < 3u) return false;
    if (fc == '`' && line.substr(sp + len).find('`') != std::string_view::npos) return false;
    out_char = fc;
    out_len = len;
    return true;
}

bool is_fence_close(std::string_view line, char fence_char, size_t min_len) noexcept {
    size_t sp = 0u;
    while (sp < line.size() && sp < 3u && line[sp] == ' ') ++sp;
    size_t len = 0u;
    while (sp + len < line.size() && line[sp + len] == fence_char) ++len;
    if (len < min_len) return false;
    return trim_ascii_spaces(line.substr(sp + len)).empty();
}

bool parse_atx_heading(std::string_view line, int& out_level, std::string_view& out_content) noexcept {
    size_t sp = 0u;
    while (sp < line.size() && sp < 3u && line[sp] == ' ') ++sp;
    size_t hashes = 0u;
    while (sp + hashes < line.size() && hashes < 7u && line[sp + hashes] == '#') ++hashes;
    if (hashes == 0u || hashes > 6u) return false;
    const size_t after = sp + hashes;
    if (after < line.size() && line[after] != ' ' && line[after] != '\t') return false;
    std::string_view content = trim_ascii_spaces(line.substr(after));
    if (!content.empty() && content.back() == '#') {
        size_t tail = content.size();
        while (tail > 0u && content[tail - 1u] == '#') --tail;
        if (tail == 0u || content[tail - 1u] == ' ' || content[tail - 1u] == '\t') {
            content = trim_ascii_spaces(content.substr(0u, tail));
        }
    }
    out_level = static_cast<int>(hashes);
    out_content = content;
    return true;
}

bool parse_bullet_item(std::string_view line, int& out_indent, std::string_view& out_content) noexcept {
    size_t sp = 0u;
    while (sp < line.size() && (line[sp] == ' ' || line[sp] == '\t')) ++sp;
    if (sp + 1u >= line.size()) return false;
    const char m = line[sp];
    if (m != '-' && m != '*' && m != '+') return false;
    if (line[sp + 1u] != ' ' && line[sp + 1u] != '\t') return false;
    size_t cols = 0u;
    for (size_t k = 0u; k < sp; ++k) cols += (line[k] == '\t') ? 2u : 1u;
    out_indent = std::clamp(static_cast<int>(cols / 2u), 0, 4);
    out_content = trim_ascii_spaces(line.substr(sp + 2u));
    return true;
}

bool parse_ordered_item(
    std::string_view line,
    int& out_indent,
    std::string& out_marker,
    std::string_view& out_content
) {
    size_t sp = 0u;
    size_t cols = 0u;
    while (sp < line.size() && (line[sp] == ' ' || line[sp] == '\t')) {
        cols += (line[sp] == '\t') ? 2u : 1u;
        ++sp;
    }
    size_t d = sp;
    while (d < line.size() && is_ascii_digit(line[d]) && (d - sp) < 9u) ++d;
    if (d == sp || d + 1u >= line.size()) return false;
    if ((line[d] != '.' && line[d] != ')') || (line[d + 1u] != ' ' && line[d + 1u] != '\t')) return false;
    out_indent = std::clamp(static_cast<int>(cols / 2u), 0, 4);
    out_marker.assign(line.substr(sp, (d - sp) + 1u));
    out_content = trim_ascii_spaces(line.substr(d + 2u));
    return true;
}

bool is_blockquote_line(std::string_view line, std::string_view& out_inner) noexcept {
    size_t sp = 0u;
    while (sp < line.size() && sp < 3u && line[sp] == ' ') ++sp;
    if (sp >= line.size() || line[sp] != '>') return false;
    size_t start = sp + 1u;
    if (start < line.size() && line[start] == ' ') ++start;
    out_inner = line.substr(start);
    return true;
}

bool is_indented_code_line(std::string_view line, std::string_view& out_code) noexcept {
    if (line.empty()) return false;
    if (line[0] == '\t') {
        out_code = line.substr(1u);
        return true;
    }
    if (line.size() >= 4u && line.substr(0u, 4u) == "    ") {
        out_code = line.substr(4u);
        return true;
    }
    return false;
}

bool is_setext_underline(std::string_view line, int& out_level) noexcept {
    const std::string_view t = trim_ascii_spaces(line);
    if (t.size() < 2u) return false;
    const char c = t.front();
    if (c != '=' && c != '-') return false;
    for (char x : t) {
        if (x != c) return false;
    }
    out_level = (c == '=') ? 1 : 2;
    return true;
}

std::vector<MdBlock> parse_markdown_blocks(
    std::string_view raw_text,
    const SchemaCatalog& catalog,
    std::vector<NoteLinkTarget>& out_links
) {
    const std::string normalized = normalize_note_newlines(bounded_display_slice(raw_text));
    std::vector<std::string_view> lines;
    {
        size_t pos = 0u;
        while (pos <= normalized.size()) {
            const size_t nl = normalized.find('\n', pos);
            if (nl == std::string::npos) {
                lines.push_back(std::string_view(normalized).substr(pos));
                break;
            }
            lines.push_back(std::string_view(normalized).substr(pos, nl - pos));
            pos = nl + 1u;
        }
    }

    std::vector<MdBlock> blocks;
    size_t i = 0u;
    while (i < lines.size() && blocks.size() < kMaxMarkdownBlocks) {
        const std::string_view line = lines[i];
        if (trim_ascii_spaces(line).empty()) {
            ++i;
            continue;
        }

        // 1. Fenced code block (``` or ~~~)
        char fence_ch = '\0';
        size_t fence_len = 0u;
        if (is_fence_open(line, fence_ch, fence_len)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::CodeBlock;
            ++i;
            while (i < lines.size() && !is_fence_close(lines[i], fence_ch, fence_len)) {
                blk.code_lines.emplace_back(lines[i]);
                ++i;
            }
            if (i < lines.size()) ++i;
            blocks.push_back(std::move(blk));
            continue;
        }

        // 2. ATX Heading (# .. ######)
        int h_level = 1;
        std::string_view h_text;
        if (parse_atx_heading(line, h_level, h_text)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::Heading;
            blk.heading_level = h_level;
            InlineInherit inh{};
            inh.role = TextFontRole::Heading;
            inh.weight = TextWeight::Bold;
            parse_inline_markdown(h_text, catalog, inh, out_links, blk.spans);
            blocks.push_back(std::move(blk));
            ++i;
            continue;
        }

        // 3. Horizontal rule (---, ***, ___)
        if (is_horizontal_rule_line(line)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::HorizontalRule;
            blocks.push_back(std::move(blk));
            ++i;
            continue;
        }

        // 4. Blockquote (> ...)
        std::string_view bq_inner;
        if (is_blockquote_line(line, bq_inner)) {
            std::string joined;
            while (i < lines.size() && is_blockquote_line(lines[i], bq_inner)) {
                const std::string_view trimmed = trim_ascii_spaces(bq_inner);
                if (!joined.empty()) joined.push_back('\n');
                joined.append(trimmed);
                ++i;
            }
            MdBlock blk{};
            blk.kind = MdBlock::Kind::Blockquote;
            InlineInherit inh{};
            parse_inline_markdown(joined, catalog, inh, out_links, blk.spans);
            if (!blk.spans.empty()) {
                blocks.push_back(std::move(blk));
            }
            continue;
        }

        // 5. Unordered list item (- / * / +)
        int indent = 0;
        std::string_view item_text;
        if (parse_bullet_item(line, indent, item_text)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::BulletItem;
            blk.indent_level = indent;
            InlineInherit inh{};
            parse_inline_markdown(item_text, catalog, inh, out_links, blk.spans);
            blocks.push_back(std::move(blk));
            ++i;
            continue;
        }

        // 6. Ordered list item (1. / 1) ...)
        std::string marker;
        if (parse_ordered_item(line, indent, marker, item_text)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::OrderedItem;
            blk.indent_level = indent;
            blk.marker = std::move(marker);
            InlineInherit inh{};
            parse_inline_markdown(item_text, catalog, inh, out_links, blk.spans);
            blocks.push_back(std::move(blk));
            ++i;
            continue;
        }

        // 7. Indented code block (4 spaces or tab)
        std::string_view code_line;
        if (is_indented_code_line(line, code_line)) {
            MdBlock blk{};
            blk.kind = MdBlock::Kind::CodeBlock;
            while (i < lines.size()) {
                if (is_indented_code_line(lines[i], code_line)) {
                    blk.code_lines.emplace_back(code_line);
                    ++i;
                } else if (trim_ascii_spaces(lines[i]).empty()
                           && i + 1u < lines.size()
                           && is_indented_code_line(lines[i + 1u], code_line)) {
                    blk.code_lines.emplace_back();
                    ++i;
                } else {
                    break;
                }
            }
            blocks.push_back(std::move(blk));
            continue;
        }

        // 8. Paragraph (or Setext heading if immediately followed by === or ---)
        std::string para;
        size_t para_lines = 0u;
        int setext_level = 0;
        while (i < lines.size()) {
            const std::string_view cur = lines[i];
            if (trim_ascii_spaces(cur).empty()) break;
            if (para_lines > 0u) {
                char fc = '\0';
                size_t fl = 0u;
                int tmp_h = 0, tmp_in = 0;
                std::string tmp_m;
                std::string_view tmp_s;
                if (para_lines == 1u && is_setext_underline(cur, setext_level)) {
                    ++i;
                    break;
                }
                if (is_fence_open(cur, fc, fl)
                    || parse_atx_heading(cur, tmp_h, tmp_s)
                    || is_horizontal_rule_line(cur)
                    || is_blockquote_line(cur, tmp_s)
                    || parse_bullet_item(cur, tmp_in, tmp_s)
                    || parse_ordered_item(cur, tmp_in, tmp_m, tmp_s)) {
                    break;
                }
            }
            const bool hard_break_spaces = cur.size() >= 2u
                && cur[cur.size() - 1u] == ' ' && cur[cur.size() - 2u] == ' ';
            const bool hard_break_slash = !cur.empty() && cur.back() == '\\';
            std::string_view piece = trim_ascii_spaces(cur);
            if (hard_break_slash && !piece.empty() && piece.back() == '\\') {
                piece.remove_suffix(1u);
            }
            if (!para.empty() && para.back() != '\n') {
                para.push_back(' ');
            }
            para.append(piece);
            if (hard_break_spaces || hard_break_slash) {
                para.push_back('\n');
            }
            ++para_lines;
            ++i;
        }
        while (!para.empty() && para.back() == '\n') para.pop_back();

        MdBlock blk{};
        InlineInherit inh{};
        if (setext_level > 0) {
            blk.kind = MdBlock::Kind::Heading;
            blk.heading_level = setext_level;
            inh.role = TextFontRole::Heading;
            inh.weight = TextWeight::Bold;
        } else {
            blk.kind = MdBlock::Kind::Paragraph;
        }
        parse_inline_markdown(para, catalog, inh, out_links, blk.spans);
        if (!blk.spans.empty()) {
            blocks.push_back(std::move(blk));
        }
    }
    return blocks;
}

// ===========================================================================
// Cached Zoom-Independent CSS Layout Representation (Bounded 8-Entry LRU)
// ===========================================================================

struct CachedMdRun {
    std::string text;
    TextFontRole role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    bool is_code = false;
    bool is_schema_link = false;
    bool is_strike = false;
    int32_t link_index = -1;
    float x_css = 0.0f;
    float width_css = 0.0f;
    float pad_x_css = 0.0f;
    float font_css = kNoteMarkdownBodyFontCss;
    Rgb base_color = kNoteText;
};

struct CachedMdLine {
    float y_css = 0.0f;
    float height_css = kNoteMarkdownBodyLineHeightCss;
    std::vector<CachedMdRun> runs;
};

struct CachedMdRect {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    Rgb fill = kNoteText;
    float alpha = 1.0f;
    float radius = 0.0f;
    Rgb border = {};
    float border_w = 0.0f;
    float border_alpha = 0.0f;
};

struct CachedMdMarker {
    std::string text;
    float x_css = 0.0f;
    float y_css = 0.0f;
    float line_h_css = kNoteMarkdownBodyLineHeightCss;
    float font_css = kNoteMarkdownBodyFontCss;
};

struct CachedMdCodeLine {
    std::string text;
    float x_css = 0.0f;
    float y_css = 0.0f;
    float line_h_css = kNoteMarkdownCodeBlockLineHeightCss;
    float font_css = kNoteMarkdownCodeBlockFontCss;
    float max_w_css = 40.0f;
};

struct CachedLinkHitRect {
    size_t link_index = 0;
    float x0_css = 0.0f;
    float y0_css = 0.0f;
    float x1_css = 0.0f;
    float y1_css = 0.0f;
};

struct CachedNoteLayout {
    NoteEditorMode mode = NoteEditorMode::Text;
    float avail_width_css = 40.0f;
    float content_height_css = 0.0f;

    // Text mode data
    std::string normalized_text;
    std::vector<std::pair<size_t, size_t>> text_lines;

    // Markdown mode data
    std::vector<NoteLinkTarget> links;
    std::vector<preview::PaneRect> link_bounds_css;
    std::vector<CachedLinkHitRect> link_hit_rects;
    std::vector<CachedMdRect> md_rects;
    std::vector<CachedMdMarker> md_markers;
    std::vector<CachedMdCodeLine> md_code_lines;
    std::vector<CachedMdLine> md_lines;
};

// Stock Markdown uses Chakra's desktop heading sizes.
float heading_font_css(int level) noexcept {
    switch (level) {
        case 1: return 48.0f;
        case 2: return 36.0f;
        case 3: return 30.0f;
        case 4: return 20.0f;
        case 5: return 16.0f;
        default: return 14.0f;
    }
}

float heading_line_height_css(int level) noexcept {
    return heading_font_css(level) * (level == 1 ? 1.0f : 1.2f);
}

void wrap_inline_spans_to_lines(
    const std::vector<MdInlineSpan>& spans,
    float x_offset_css,
    float font_css,
    float line_height_css,
    float max_width_css,
    Rgb base_color,
    const FontAtlas& font,
    std::vector<CachedMdLine>& out_lines
) {
    out_lines.clear();
    const float default_line_h = std::max(line_height_css, 12.0f);
    out_lines.push_back(CachedMdLine{0.0f, default_line_h, {}});
    float cur_x = 0.0f;

    auto new_line = [&]() {
        if (out_lines.size() >= kMaxNoteVisualLines) return;
        out_lines.push_back(CachedMdLine{0.0f, default_line_h, {}});
        cur_x = 0.0f;
    };

    auto push_piece = [&](const MdInlineSpan& src, std::string_view piece, float piece_font_css, float pad_x) {
        if (piece.empty() || out_lines.size() >= kMaxNoteVisualLines) return;
        const bool is_pill = src.is_code || src.is_schema_link;
        const size_t quick_fit_bytes = static_cast<size_t>(
            std::ceil(std::max(16.0f, max_width_css) / std::max(2.0f, piece_font_css * 0.18f)) * 4.0f
        ) + 64u;

        // Fast fit check when piece is reasonably sized; otherwise jump straight to windowed split.
        if (piece.size() <= quick_fit_bytes) {
            const MeasuredSpan m = measure_note_text(piece, src.role, src.weight, src.style, piece_font_css, font);
            const float total_w = m.width + pad_x * 2.0f;
            const float line_h = std::max(default_line_h, m.height);

            if (!out_lines.back().runs.empty() && max_width_css > 4.0f && cur_x + total_w > max_width_css) {
                new_line();
                if (!is_pill) {
                    while (!piece.empty() && (piece.front() == ' ' || piece.front() == '\t')) {
                        piece.remove_prefix(1u);
                    }
                    if (piece.empty()) return;
                }
            }

            const float avail = std::max(8.0f, max_width_css - cur_x - pad_x * 2.0f);
            const MeasuredSpan cur_m = (piece.size() == 0u)
                ? MeasuredSpan{}
                : measure_note_text(piece, src.role, src.weight, src.style, piece_font_css, font);
            if (max_width_css <= 4.0f || cur_m.width <= avail) {
                CachedMdRun run{};
                run.text.assign(piece);
                run.role = src.role;
                run.weight = src.weight;
                run.style = src.style;
                run.is_code = src.is_code;
                run.is_schema_link = src.is_schema_link;
                run.is_strike = src.is_strike;
                run.link_index = src.link_index;
                run.x_css = x_offset_css + cur_x;
                run.width_css = cur_m.width + pad_x * 2.0f;
                run.pad_x_css = pad_x;
                run.font_css = piece_font_css;
                run.base_color = base_color;
                out_lines.back().height_css = std::max(out_lines.back().height_css, line_h);
                out_lines.back().runs.push_back(std::move(run));
                cur_x += cur_m.width + pad_x * 2.0f;
                return;
            }
        } else if (!out_lines.back().runs.empty()) {
            new_line();
        }

        // Piece exceeds available width: split cleanly at UTF-8 grapheme clusters using local doubling window.
        std::string_view rem = piece;
        while (!rem.empty() && out_lines.size() < kMaxNoteVisualLines) {
            const float avail = std::max(8.0f, max_width_css - cur_x - pad_x * 2.0f);
            if (rem.size() <= quick_fit_bytes) {
                const MeasuredSpan rm = measure_note_text(rem, src.role, src.weight, src.style, piece_font_css, font);
                if (max_width_css <= 4.0f || rm.width <= avail) {
                    CachedMdRun run{};
                    run.text.assign(rem);
                    run.role = src.role;
                    run.weight = src.weight;
                    run.style = src.style;
                    run.is_code = src.is_code;
                    run.is_schema_link = src.is_schema_link;
                    run.is_strike = src.is_strike;
                    run.link_index = src.link_index;
                    run.x_css = x_offset_css + cur_x;
                    run.width_css = rm.width + pad_x * 2.0f;
                    run.pad_x_css = pad_x;
                    run.font_css = piece_font_css;
                    run.base_color = base_color;
                    out_lines.back().height_css = std::max(out_lines.back().height_css, std::max(default_line_h, rm.height));
                    out_lines.back().runs.push_back(std::move(run));
                    cur_x += run.width_css;
                    break;
                }
            }
            const size_t cut = std::max<size_t>(
                1u, fit_cluster_prefix(rem, src.role, src.weight, src.style, piece_font_css, avail, font)
            );
            const std::string_view chunk = rem.substr(0u, cut);
            const MeasuredSpan cm = measure_note_text(chunk, src.role, src.weight, src.style, piece_font_css, font);
            CachedMdRun run{};
            run.text.assign(chunk);
            run.role = src.role;
            run.weight = src.weight;
            run.style = src.style;
            run.is_code = src.is_code;
            run.is_schema_link = src.is_schema_link;
            run.is_strike = src.is_strike;
            run.link_index = src.link_index;
            run.x_css = x_offset_css + cur_x;
            run.width_css = cm.width + pad_x * 2.0f;
            run.pad_x_css = pad_x;
            run.font_css = piece_font_css;
            run.base_color = base_color;
            out_lines.back().height_css = std::max(out_lines.back().height_css, std::max(default_line_h, cm.height));
            out_lines.back().runs.push_back(std::move(run));
            rem.remove_prefix(cut);
            if (!rem.empty()) {
                new_line();
            } else {
                cur_x += run.width_css;
            }
        }
    };

    for (const auto& sp : spans) {
        if (out_lines.size() >= kMaxNoteVisualLines) break;
        if (sp.is_hard_break) {
            new_line();
            continue;
        }
        if (sp.is_code) {
            const float code_css = std::max(12.0f, font_css * 0.875f);
            push_piece(sp, sp.text, code_css, 3.5f);
            continue;
        }
        if (sp.is_schema_link) {
            push_piece(sp, sp.text, font_css, 5.0f);
            continue;
        }

        size_t pos = 0u;
        const std::string_view sv = sp.text;
        while (pos < sv.size() && out_lines.size() < kMaxNoteVisualLines) {
            if (sv[pos] == ' ' || sv[pos] == '\t') {
                const size_t s0 = pos;
                while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '\t')) ++pos;
                if (!out_lines.back().runs.empty()) {
                    push_piece(sp, sv.substr(s0, pos - s0), font_css, 0.0f);
                }
            } else {
                const size_t w0 = pos;
                while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '\t') ++pos;
                push_piece(sp, sv.substr(w0, pos - w0), font_css, 0.0f);
            }
        }
    }

    // Merge adjacent identical non-pill runs on each visual line to minimize TextRun count.
    for (auto& line : out_lines) {
        if (line.runs.size() <= 1u) continue;
        std::vector<CachedMdRun> merged;
        merged.reserve(line.runs.size());
        for (auto& r : line.runs) {
            const bool r_pill = r.is_code || r.is_schema_link;
            if (!merged.empty() && !r_pill && !merged.back().is_code && !merged.back().is_schema_link
                && merged.back().role == r.role
                && merged.back().weight == r.weight
                && merged.back().style == r.style
                && merged.back().link_index == r.link_index
                && merged.back().is_strike == r.is_strike
                && merged.back().font_css == r.font_css
                && merged.back().base_color == r.base_color) {
                merged.back().text.append(r.text);
                merged.back().width_css = (r.x_css + r.width_css) - merged.back().x_css;
            } else {
                merged.push_back(std::move(r));
            }
        }
        line.runs = std::move(merged);
    }
}

CachedNoteLayout build_cached_text_layout(
    std::string_view bounded_raw,
    double body_width_css,
    const FontAtlas& font
) {
    CachedNoteLayout layout{};
    layout.mode = NoteEditorMode::Text;
    layout.normalized_text = normalize_note_newlines(bounded_raw);
    layout.avail_width_css = std::max(
        40.0f,
        static_cast<float>(body_width_css) - kNoteBodyPadX * 2.0f - kNoteScrollbarTrackReserveCss
    );

    if (!layout.normalized_text.empty()) {
        size_t pos = 0u;
        const std::string_view full(layout.normalized_text);
        while (pos <= full.size() && layout.text_lines.size() < kMaxNoteVisualLines) {
            const size_t nl = full.find('\n', pos);
            const std::string_view hard_line = (nl == std::string_view::npos)
                ? full.substr(pos)
                : full.substr(pos, nl - pos);
            wrap_plain_line_ranges(
                hard_line, pos, TextFontRole::Body, TextWeight::Regular, TextStyle::Normal,
                kNoteTextFontCss, layout.avail_width_css, font, layout.text_lines
            );
            if (nl == std::string_view::npos) break;
            pos = nl + 1u;
        }
    }

    layout.content_height_css =
        static_cast<float>(std::max<size_t>(1u, layout.text_lines.size())) * kNoteTextLineStepCss;
    return layout;
}

CachedNoteLayout build_cached_markdown_layout(
    std::string_view bounded_raw,
    double body_width_css,
    const SchemaCatalog& catalog,
    const FontAtlas& font
) {
    CachedNoteLayout layout{};
    layout.mode = NoteEditorMode::Markdown;
    layout.avail_width_css = std::max(
        40.0f,
        static_cast<float>(body_width_css) - kNoteBodyPadX * 2.0f - kNoteScrollbarTrackReserveCss
    );
    if (bounded_raw.empty()) {
        return layout;
    }

    const auto blocks = parse_markdown_blocks(bounded_raw, catalog, layout.links);
    if (blocks.empty()) {
        return layout;
    }

    layout.link_bounds_css.resize(layout.links.size());

    float y_css = 0.0f;
    std::vector<CachedMdLine> block_lines;

    auto commit_block_lines = [&]() {
        for (auto& line : block_lines) {
            line.y_css = y_css;
            for (const auto& run : line.runs) {
                if (run.link_index >= 0 && static_cast<size_t>(run.link_index) < layout.links.size()) {
                    const size_t lidx = static_cast<size_t>(run.link_index);
                    const float rx0 = run.x_css;
                    const float rx1 = run.x_css + run.width_css;
                    const float ry0 = y_css;
                    const float ry1 = y_css + line.height_css;
                    layout.link_hit_rects.push_back(CachedLinkHitRect{lidx, rx0, ry0, rx1, ry1});
                    auto& bounds = layout.link_bounds_css[lidx];
                    if (!bounds.valid()) {
                        bounds = {rx0, ry0, rx1, ry1};
                    } else {
                        bounds = {std::min(bounds.x0, rx0), std::min(bounds.y0, ry0),
                            std::max(bounds.x1, rx1), std::max(bounds.y1, ry1)};
                    }
                }
            }
            y_css += line.height_css;
            layout.md_lines.push_back(std::move(line));
        }
        block_lines.clear();
    };

    const auto block_margin = [](MdBlock::Kind kind) {
        switch (kind) {
            case MdBlock::Kind::Heading: return 16.0f;
            case MdBlock::Kind::BulletItem:
            case MdBlock::Kind::OrderedItem: return 0.0f;
            default: return 8.0f;
        }
    };
    for (size_t bi = 0u; bi < blocks.size(); ++bi) {
        const MdBlock& blk = blocks[bi];
        // Adjacent block margins collapse, and .no-child-margin removes the outer margins.
        if (bi > 0u) {
            const MdBlock& previous = blocks[bi - 1u];
            const bool list_siblings =
                (blk.kind == MdBlock::Kind::BulletItem || blk.kind == MdBlock::Kind::OrderedItem)
                && previous.kind == blk.kind && previous.indent_level == blk.indent_level;
            y_css += list_siblings ? kNoteMarkdownListSpacingCss
                : std::max(block_margin(previous.kind), block_margin(blk.kind));
        }

        switch (blk.kind) {
            case MdBlock::Kind::Heading: {
                const float h_css = heading_font_css(blk.heading_level);
                const float lh_css = heading_line_height_css(blk.heading_level);
                wrap_inline_spans_to_lines(
                    blk.spans, 0.0f, h_css, lh_css, layout.avail_width_css, kNoteText, font, block_lines
                );
                // Use the CSS line box for layout and center the natural text metrics within it.
                for (auto& line : block_lines) line.height_css = lh_css;
                commit_block_lines();
                break;
            }
            case MdBlock::Kind::HorizontalRule: {
                y_css += 4.0f;
                layout.md_rects.push_back(CachedMdRect{
                    0.0f, y_css, layout.avail_width_css, y_css + 1.0f, kNoteAccent, 0.45f
                });
                y_css += 5.0f;
                break;
            }
            case MdBlock::Kind::CodeBlock: {
                const float code_css = kNoteMarkdownCodeBlockFontCss;
                const float code_line_h = kNoteMarkdownCodeBlockLineHeightCss;
                const float pad_x = 8.0f;
                const float pad_y = 6.0f;
                const float inner_w = std::max(24.0f, layout.avail_width_css - pad_x * 2.0f);

                std::vector<std::string> wrapped_lines;
                for (const auto& cl : blk.code_lines) {
                    std::vector<std::pair<size_t, size_t>> ranges;
                    wrap_plain_line_ranges(
                        cl, 0u, TextFontRole::Monospace, TextWeight::Regular, TextStyle::Normal,
                        code_css, inner_w, font, ranges
                    );
                    for (const auto& [off, len] : ranges) {
                        wrapped_lines.emplace_back(cl.substr(off, len));
                        if (wrapped_lines.size() >= kMaxNoteVisualLines) break;
                    }
                    if (wrapped_lines.size() >= kMaxNoteVisualLines) break;
                }
                if (wrapped_lines.empty()) wrapped_lines.emplace_back();

                const float box_h_css = pad_y * 2.0f + static_cast<float>(wrapped_lines.size()) * code_line_h;
                layout.md_rects.push_back(CachedMdRect{
                    0.0f, y_css, layout.avail_width_css, y_css + box_h_css,
                    kNoteText, 0.08f, 4.0f, kNoteAccent, 0.75f, 0.28f
                });
                for (size_t li = 0u; li < wrapped_lines.size(); ++li) {
                    if (wrapped_lines[li].empty()) continue;
                    layout.md_code_lines.push_back(CachedMdCodeLine{
                        std::move(wrapped_lines[li]),
                        pad_x,
                        y_css + pad_y + static_cast<float>(li) * code_line_h,
                        code_line_h,
                        code_css,
                        inner_w,
                    });
                }
                y_css += box_h_css;
                break;
            }
            case MdBlock::Kind::Blockquote: {
                const float bar_indent = 12.0f;
                const float inner_w = std::max(24.0f, layout.avail_width_css - bar_indent);
                const float start_y = y_css;
                wrap_inline_spans_to_lines(
                    blk.spans, bar_indent, kNoteMarkdownBodyFontCss, kNoteMarkdownBodyLineHeightCss,
                    inner_w, kNoteBlockquoteText, font, block_lines
                );
                commit_block_lines();
                if (y_css > start_y) {
                    layout.md_rects.push_back(CachedMdRect{
                        2.0f, start_y + 2.0f, 5.0f, y_css - 2.0f, kNoteAccent, 0.55f, 1.5f
                    });
                }
                break;
            }
            case MdBlock::Kind::BulletItem: {
                const float text_indent = static_cast<float>(blk.indent_level + 1) * kNoteMarkdownListIndentCss;
                const float inner_w = std::max(24.0f, layout.avail_width_css - text_indent);
                wrap_inline_spans_to_lines(
                    blk.spans, text_indent, kNoteMarkdownBodyFontCss, kNoteMarkdownBodyLineHeightCss,
                    inner_w, kNoteText, font, block_lines
                );
                if (!block_lines.empty()) {
                    const float dot_r = 2.4f;
                    const float dot_cx = text_indent - 13.0f; // Chromium's outside list marker.
                    const float dot_cy = y_css + block_lines.front().height_css * 0.5f;
                    layout.md_rects.push_back(CachedMdRect{
                        dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r,
                        kNoteText, 0.90f, dot_r
                    });
                }
                commit_block_lines();
                break;
            }
            case MdBlock::Kind::OrderedItem: {
                const float text_indent = static_cast<float>(blk.indent_level + 1) * kNoteMarkdownListIndentCss;
                const float inner_w = std::max(24.0f, layout.avail_width_css - text_indent);
                wrap_inline_spans_to_lines(
                    blk.spans, text_indent, kNoteMarkdownBodyFontCss, kNoteMarkdownBodyLineHeightCss,
                    inner_w, kNoteText, font, block_lines
                );
                if (!block_lines.empty()) {
                    const auto marker = measure_note_text(blk.marker, TextFontRole::Body, TextWeight::Regular,
                        TextStyle::Normal, kNoteMarkdownBodyFontCss, font);
                    layout.md_markers.push_back(CachedMdMarker{
                        blk.marker,
                        text_indent - marker.width - 6.0f,
                        y_css,
                        block_lines.front().height_css,
                        kNoteMarkdownBodyFontCss,
                    });
                }
                commit_block_lines();
                break;
            }
            case MdBlock::Kind::Paragraph: {
                wrap_inline_spans_to_lines(
                    blk.spans, 0.0f, kNoteMarkdownBodyFontCss, kNoteMarkdownBodyLineHeightCss,
                    layout.avail_width_css, kNoteText, font, block_lines
                );
                commit_block_lines();
                break;
            }
        }
    }

    layout.content_height_css = y_css;
    return layout;
}

struct NoteLayoutCache {
    struct Entry {
        NoteEditorMode mode = NoteEditorMode::Text;
        int32_t body_width_half_dip = 0;
        uint64_t catalog_gen = 0;
        size_t text_hash = 0;
        std::string raw_text;
        uint64_t last_used = 0;
        CachedNoteLayout layout;
    };

    std::vector<Entry> entries;
    uint64_t tick = 0;

    const CachedNoteLayout& get_or_build(
        NoteEditorMode mode,
        std::string_view raw_text,
        double body_width_css,
        const SchemaCatalog& catalog,
        const FontAtlas& font
    ) {
        const std::string_view bounded = bounded_display_slice(raw_text);
        const int32_t width_half = std::max<int32_t>(
            2, static_cast<int32_t>(std::lround(std::clamp(body_width_css, 1.0, 16384.0) * 2.0))
        );
        const uint64_t cat_gen = (mode == NoteEditorMode::Markdown) ? catalog.generation() : 0u;
        const size_t hash = std::hash<std::string_view>{}(bounded);

        for (auto& e : entries) {
            if (e.mode == mode
                && e.body_width_half_dip == width_half
                && e.catalog_gen == cat_gen
                && e.text_hash == hash
                && e.raw_text == bounded) {
                e.last_used = ++tick;
                return e.layout;
            }
        }

        const double quant_width = static_cast<double>(width_half) * 0.5;
        Entry fresh{};
        fresh.mode = mode;
        fresh.body_width_half_dip = width_half;
        fresh.catalog_gen = cat_gen;
        fresh.text_hash = hash;
        fresh.raw_text.assign(bounded);
        fresh.last_used = ++tick;
        fresh.layout = (mode == NoteEditorMode::Markdown)
            ? build_cached_markdown_layout(bounded, quant_width, catalog, font)
            : build_cached_text_layout(bounded, quant_width, font);

        if (entries.size() < kMaxCachedNoteLayouts) {
            entries.push_back(std::move(fresh));
            return entries.back().layout;
        }
        auto lru = std::min_element(
            entries.begin(), entries.end(),
            [](const Entry& a, const Entry& b) noexcept { return a.last_used < b.last_used; }
        );
        *lru = std::move(fresh);
        return lru->layout;
    }
};

const CachedNoteLayout& resolve_cached_note_layout(
    const NodeRecord& node,
    double body_width_css,
    const SchemaCatalog& catalog,
    const FontAtlas& font
) {
    thread_local NoteLayoutCache cache;
    return cache.get_or_build(resolve_note_mode(node), resolve_note_text(node), body_width_css, catalog, font);
}

// ===========================================================================
// Painting Helpers (Text Mode, Markdown Mode, Header Icons, Resize Handle)
// ===========================================================================

void paint_cached_markdown(
    FrameScene& scene,
    const CachedNoteLayout& cached,
    const FontAtlas& font,
    const preview::PaneRect& content_px,
    const preview::PaneRect& scrollport_px,
    float zoom,
    float scroll_y_css,
    int hovered_link_index,
    int focused_link_index
) {
    if (!content_px.valid() || !scrollport_px.valid()) return;
    const auto clip_text = [&](UiTextStyle& style) {
        style.has_clip_rect = true;
        style.clip_rect[0] = scrollport_px.x0;
        style.clip_rect[1] = scrollport_px.y0;
        style.clip_rect[2] = scrollport_px.x1;
        style.clip_rect[3] = scrollport_px.y1;
    };

    // 1. Background block decorations (code block boxes, rules, blockquote bars, bullet dots).
    for (const auto& r : cached.md_rects) {
        const preview::PaneRect pr{
            content_px.x0 + r.x0 * zoom,
            content_px.y0 + (r.y0 - scroll_y_css) * zoom,
            content_px.x0 + r.x1 * zoom,
            content_px.y0 + (r.y1 - scroll_y_css) * zoom,
        };
        if (pr.y1 < scrollport_px.y0 || pr.y0 > scrollport_px.y1) continue;
        push_clipped_rect(
            scene.canvas_rects, pr, scrollport_px,
            r.fill, r.alpha, r.radius * zoom,
            r.border, r.border_w * zoom, r.border_alpha
        );
    }

    // 2. Ordered list markers.
    for (const auto& mk : cached.md_markers) {
        const float line_top_px = content_px.y0 + (mk.y_css - scroll_y_css) * zoom;
        const float line_bot_px = line_top_px + mk.line_h_css * zoom;
        if (line_bot_px < scrollport_px.y0 || line_top_px > scrollport_px.y1) continue;
        const float font_px = mk.font_css * zoom;
        const MeasuredSpan mm = measure_note_text(
            mk.text, TextFontRole::Body, TextWeight::Regular, TextStyle::Normal, mk.font_css, font
        );
        const float text_y_px = line_top_px + std::max(0.0f, (mk.line_h_css - mm.height) * 0.5f) * zoom;
        UiTextStyle ms{};
        ms.role = TextFontRole::Body;
        ms.weight = TextWeight::Regular;
        ms.align = TextAlign::Left;
        ms.ellipsis = TextEllipsisMode::HardClip;
        clip_text(ms);
        append_canvas_text(
            scene, font, mk.text,
            content_px.x0 + mk.x_css * zoom, text_y_px, font_px,
            kNoteText[0], kNoteText[1], kNoteText[2], 1.0f, ms
        );
    }

    // 3. Code block verbatim lines.
    for (const auto& cl : cached.md_code_lines) {
        const float ly_px = content_px.y0 + (cl.y_css - scroll_y_css) * zoom;
        const float ly_bot = ly_px + cl.line_h_css * zoom;
        if (ly_bot < scrollport_px.y0 || ly_px > scrollport_px.y1) continue;
        UiTextStyle cs{};
        cs.role = TextFontRole::Monospace;
        cs.weight = TextWeight::Regular;
        cs.style = TextStyle::Normal;
        cs.align = TextAlign::Left;
        cs.ellipsis = TextEllipsisMode::HardClip;
        cs.max_width = cl.max_w_css * zoom;
        clip_text(cs);
        append_canvas_text(
            scene, font, cl.text,
            content_px.x0 + cl.x_css * zoom, ly_px + 1.5f * zoom, cl.font_css * zoom,
            kNoteText[0], kNoteText[1], kNoteText[2], 1.0f, cs
        );
    }

    // 4. Rich wrapped inline lines (with interactive external links & SchemaLink pills).
    for (const auto& line : cached.md_lines) {
        const float line_top_px = content_px.y0 + (line.y_css - scroll_y_css) * zoom;
        const float line_bot_px = line_top_px + line.height_css * zoom;
        if (line_bot_px < scrollport_px.y0) continue;
        if (line_top_px > scrollport_px.y1) break;

        // Project the same cached CSS layout used by link picking. The viewport scales
        // the laid-out content, including pills and link extents.
        for (const auto& run : line.runs) {
            const float run_x_px = content_px.x0 + run.x_css * zoom;
            if (run_x_px >= content_px.x1) break;

            const float run_font_px = run.font_css * zoom;
            const float pad_px = run.pad_x_css * zoom;
            const MeasuredSpan m_css = measure_note_text(
                run.text, run.role, run.weight, run.style, run.font_css, font
            );
            const float box_w_px = run.width_css * zoom;
            const float adv_px = box_w_px - pad_px * 2.0f;
            const float text_h_px = m_css.height * zoom;
            const float text_y_px = line_top_px + (line.height_css - m_css.height) * 0.5f * zoom;

            const bool is_link = (run.link_index >= 0);
            const bool is_hovered = is_link && (run.link_index == hovered_link_index);
            const bool is_focused = is_link && (run.link_index == focused_link_index);

            if (run.is_schema_link) {
                const preview::PaneRect pill{
                    run_x_px,
                    line_top_px + 1.0f * zoom,
                    run_x_px + box_w_px,
                    line_bot_px - 1.0f * zoom,
                };
                const Rgb pill_bg = is_focused
                    ? kNoteSchemaPillFocus
                    : (is_hovered ? kNoteSchemaPillHover : kNoteSchemaPillBg);
                const Rgb pill_border = is_focused ? kNoteLink : kNoteSchemaPillBorder;
                const float pill_bw = (is_focused ? 1.5f : 0.75f) * zoom;
                push_clipped_rect(
                    scene.canvas_rects, pill, scrollport_px,
                    pill_bg, 0.96f, 4.0f * zoom,
                    pill_border, pill_bw, is_focused ? 0.95f : 0.75f
                );
            } else if (run.is_code) {
                const preview::PaneRect pill{
                    run_x_px,
                    line_top_px + 1.0f * zoom,
                    run_x_px + box_w_px,
                    line_bot_px - 1.0f * zoom,
                };
                push_clipped_rect(
                    scene.canvas_rects, pill, scrollport_px,
                    kNoteText, 0.09f, 3.0f * zoom,
                    is_focused ? kNoteLink : kNoteAccent,
                    (is_focused ? 1.5f : 0.5f) * zoom,
                    is_focused ? 0.95f : 0.28f
                );
            } else if (is_hovered || is_focused) {
                const preview::PaneRect hi{
                    run_x_px - 1.5f * zoom,
                    line_top_px + 0.5f * zoom,
                    run_x_px + box_w_px + 1.5f * zoom,
                    line_bot_px - 0.5f * zoom,
                };
                push_clipped_rect(
                    scene.canvas_rects, hi, scrollport_px,
                    kNoteLink, is_hovered ? 0.11f : 0.08f, 3.0f * zoom,
                    kNoteLink, is_focused ? 1.5f * zoom : 0.0f,
                    is_focused ? 0.95f : 0.0f
                );
            }

            const Rgb col = is_link ? (is_hovered ? kNoteLinkHover : kNoteLink) : run.base_color;
            UiTextStyle ts{};
            ts.role = run.role;
            ts.weight = run.weight;
            ts.style = run.style;
            ts.align = TextAlign::Left;
            ts.ellipsis = TextEllipsisMode::HardClip;
            ts.max_width = std::max(1.0f, content_px.x1 - (run_x_px + pad_px));
            clip_text(ts);

            append_canvas_text(
                scene, font, run.text,
                run_x_px + pad_px, text_y_px, run_font_px,
                col[0], col[1], col[2], 1.0f, ts
            );

            // External links are always underlined; SchemaLink pills underline on hover/focus (SchemaLink.tsx).
            const bool draw_underline = is_link && (!run.is_schema_link || is_hovered || is_focused);
            if (draw_underline && adv_px > 0.0f) {
                const float uy = text_y_px + text_h_px - zoom;
                push_clipped_rect(
                    scene.canvas_rects,
                    {run_x_px + pad_px, uy, run_x_px + pad_px + adv_px, uy + zoom},
                    scrollport_px, col, is_hovered ? 1.0f : 0.85f
                );
            }
            if (run.is_strike && adv_px > 0.0f) {
                const float sy = text_y_px + text_h_px * 0.52f;
                push_clipped_rect(
                    scene.canvas_rects,
                    {run_x_px + pad_px, sy, run_x_px + pad_px + adv_px, sy + zoom},
                    scrollport_px, col, 0.85f
                );
            }
        }
    }
}

void paint_cached_text_mode(
    FrameScene& scene,
    const CachedNoteLayout& cached,
    const FontAtlas& font,
    const preview::PaneRect& body_px,
    const preview::PaneRect& content_px,
    float zoom,
    float scroll_y_css,
    bool is_editing_text
) {
    if (is_editing_text || !body_px.valid() || !content_px.valid()) {
        return;
    }

    // Paint notebook ruled lines (green.200 #9AE6B4 every 3ch = 24 DIP) across the note body.
    const float line_thick = zoom;
    const float first_line_idx = std::floor(scroll_y_css / kNoteTextLineStepCss);
    for (int k = 0; k < 256; ++k) {
        const float row = first_line_idx + static_cast<float>(k);
        const float y_px = content_px.y0 + ((row + 1.0f) * kNoteTextLineStepCss - scroll_y_css) * zoom - line_thick;
        if (y_px > body_px.y1) break;
        if (y_px + line_thick >= body_px.y0) {
            push_clipped_rect(
                scene.canvas_rects,
                {body_px.x0, y_px, body_px.x1, y_px + line_thick},
                body_px, kNoteRuledLine, 0.90f
            );
        }
    }

    const float text_font_px = kNoteTextFontCss * zoom;
    const float text_top_offset = std::max(0.0f, (kNoteTextLineStepCss - kNoteTextFontCss * 1.25f) * 0.5f) * zoom;

    if (cached.normalized_text.empty()) {
        UiTextStyle ph{};
        ph.role = TextFontRole::Body;
        ph.weight = TextWeight::Regular;
        ph.align = TextAlign::Left;
        ph.ellipsis = TextEllipsisMode::HardClip;
        ph.max_width = std::max(0.0f, content_px.width());
        ph.has_clip_rect = true;
        ph.clip_rect[0] = content_px.x0;
        ph.clip_rect[1] = content_px.y0;
        ph.clip_rect[2] = content_px.x1;
        ph.clip_rect[3] = content_px.y1;
        append_canvas_text(
            scene, font, "Note Text",
            content_px.x0, content_px.y0 + text_top_offset, text_font_px,
            kNotePlaceholder[0], kNotePlaceholder[1], kNotePlaceholder[2], 0.78f, ph
        );
        return;
    }

    const std::string_view full(cached.normalized_text);
    for (size_t row = 0u; row < cached.text_lines.size(); ++row) {
        const float row_top_px = content_px.y0 + (static_cast<float>(row) * kNoteTextLineStepCss - scroll_y_css) * zoom;
        const float row_bot_px = row_top_px + kNoteTextLineStepCss * zoom;
        if (row_bot_px < content_px.y0) continue;
        if (row_top_px > content_px.y1) break;
        const auto [off, len] = cached.text_lines[row];
        if (len == 0u || off + len > full.size()) continue;

        UiTextStyle ts{};
        ts.role = TextFontRole::Body;
        ts.weight = TextWeight::Regular;
        ts.align = TextAlign::Left;
        ts.ellipsis = TextEllipsisMode::HardClip;
        ts.max_width = cached.avail_width_css * zoom;
        ts.has_clip_rect = true;
        ts.clip_rect[0] = content_px.x0;
        ts.clip_rect[1] = content_px.y0;
        ts.clip_rect[2] = content_px.x1;
        ts.clip_rect[3] = content_px.y1;
        append_canvas_text(
            scene, font, full.substr(off, len),
            content_px.x0, row_top_px + text_top_offset, text_font_px,
            kNoteText[0], kNoteText[1], kNoteText[2], 1.0f, ts
        );
    }
}

void append_note_mode_icon(FrameScene& scene, const FontAtlas& font, const preview::PaneRect& btn, float z,
    std::string_view name) {
    // The Icon is 1em inside the stock small button, whose text size is 14 CSS px.
    const float half = 7.0f * z;
    const float cx = btn.center_x();
    const float cy = btn.center_y();
    append_stock_icon(scene.canvas_glyphs, font, name, {cx - half, cy - half, cx + half, cy + half},
        {kNoteAccent[0], kNoteAccent[1], kNoteAccent[2], 1.0f});
}

void append_drag_handle_dots(std::vector<RectInstance>& rects, const preview::PaneRect& handle, float z) {
    // Exact 6-dot triangle from src/renderer/components/CustomIcons.tsx DragHandleSVG (viewBox 0..15).
    constexpr std::array<std::pair<float, float>, 6> kDots = {{
        {2.5f, 13.0f},
        {7.8f, 13.0f},
        {7.8f,  7.8f},
        {13.0f, 2.5f},
        {13.0f, 13.0f},
        {13.0f, 7.8f},
    }};
    const float r = 1.45f * z;
    for (const auto& [dx, dy] : kDots) {
        const float cx = handle.x0 + dx * z;
        const float cy = handle.y0 + dy * z;
        push_box(rects, {cx - r, cy - r, cx + r, cy + r}, kNoteAccent, 0.75f, r);
    }
}

NoteScrollbarLayout compute_scrollbar_from_cached(
    const NoteNodeScreenLayout& layout,
    double body_h_css,
    const CachedNoteLayout& cached,
    float zoom,
    float scroll_y_css,
    bool is_editing_text
) noexcept {
    NoteScrollbarLayout out{};
    out.content_height_css = std::max(0.0f, cached.content_height_css);
    out.visible_height_css = std::max(1.0f, static_cast<float>(body_h_css) - kNoteBodyPadY * 2.0f);
    out.max_scroll_css = std::max(0.0f, out.content_height_css - out.visible_height_css);
    const float safe_scroll = (std::isfinite(scroll_y_css) && scroll_y_css > 0.0f) ? scroll_y_css : 0.0f;
    out.clamped_scroll_css = std::clamp(safe_scroll, 0.0f, out.max_scroll_css);

    const bool markdown = cached.mode == NoteEditorMode::Markdown;
    if (is_editing_text || !layout.body.valid() || out.max_scroll_css <= 0.0f
        || (!markdown && (out.max_scroll_css <= 1.0f || zoom < 0.25f))) {
        return out;
    }

    const float track_top = layout.body.y0 + 4.0f * zoom;
    const float track_bot = std::max(track_top + 8.0f * zoom, layout.resize_handle.y0 - 2.0f * zoom);
    const float track_h = track_bot - track_top;
    if (track_h <= 8.0f * zoom) {
        return out;
    }

    const float ratio = std::clamp(out.visible_height_css / std::max(1.0f, out.content_height_css), 0.12f, 1.0f);
    const float thumb_h = std::clamp(track_h * ratio, 14.0f * zoom, track_h);
    const float frac = out.max_scroll_css > 0.0f ? (out.clamped_scroll_css / out.max_scroll_css) : 0.0f;
    const float thumb_top = track_top + (track_h - thumb_h) * frac;

    // Markdown's scrollbox declares a 6 CSS px scrollbar (NoteNode.tsx).
    const float hit_w = markdown ? kNoteMarkdownScrollbarWidthCss * zoom : std::max(10.0f, 10.0f * zoom);
    const float bar_w = markdown ? hit_w : std::max(3.5f, 5.5f * zoom);
    const float right_margin = markdown ? 0.0f : 2.0f * zoom;

    out.visible = true;
    out.track = {
        std::max(layout.body.x0, layout.body.x1 - hit_w),
        track_top,
        layout.body.x1,
        track_bot,
    };
    out.visual_thumb = {
        layout.body.x1 - bar_w - right_margin,
        thumb_top,
        layout.body.x1 - right_margin,
        thumb_top + thumb_h,
    };
    out.thumb = {
        markdown ? out.track.x0 : std::max(layout.body.x0, out.visual_thumb.x0 - 2.5f * zoom),
        thumb_top,
        layout.body.x1,
        thumb_top + thumb_h,
    };
    return out;
}

} // namespace

NoteSize resolve_note_size(const NodeRecord& node) noexcept {
    NoteSize out{};
    if (node.node_width.has_value() && std::isfinite(*node.node_width) && *node.node_width > 0.0) {
        out.width = std::clamp(*node.node_width, kNoteMinWidth, kNoteMaxWidth);
    }
    if (node.input_height.is_object()) {
        if (const JsonValue* h0 = node.input_height.find("0");
            h0 && h0->is_number() && std::isfinite(h0->as_number()) && h0->as_number() > 0.0) {
            out.body_height = std::clamp(h0->as_number(), kNoteMinBodyHeight, kNoteMaxBodyHeight);
        }
    }
    return out;
}

NoteEditorMode resolve_note_mode(const NodeRecord& node) noexcept {
    if (node.input_data.is_object()) {
        if (const JsonValue* v = node.input_data.find("1")) {
            if (v->is_number() && v->as_number() != 0.0) return NoteEditorMode::Markdown;
            if (v->is_bool() && v->as_bool()) return NoteEditorMode::Markdown;
        }
    }
    return NoteEditorMode::Text;
}

std::string_view resolve_note_text(const NodeRecord& node) noexcept {
    if (node.input_data.is_object()) {
        if (const JsonValue* v = node.input_data.find("0"); v && v->is_string()) {
            return v->as_string();
        }
    }
    return {};
}

std::string normalize_note_newlines(std::string_view utf8) {
    std::string out;
    out.reserve(utf8.size());
    for (size_t i = 0u; i < utf8.size(); ++i) {
        if (utf8[i] == '\r') {
            if (i + 1u < utf8.size() && utf8[i + 1u] == '\n') {
                ++i;
            }
            out.push_back('\n');
        } else {
            out.push_back(utf8[i]);
        }
    }
    return out;
}

std::optional<std::string> sanitize_approved_http_url(std::string_view raw) {
    const std::string_view s = trim_ascii_spaces(raw);
    if (s.empty() || s.size() > kMaxApprovedUrlBytes) return std::nullopt;
    if (!is_valid_utf8_sequence(s)) return std::nullopt;

    std::string scheme;
    size_t rest_start = 0u;
    if (starts_with_ascii_icase(s, "https://")) {
        scheme = "https://";
        rest_start = 8u;
    } else if (starts_with_ascii_icase(s, "http://")) {
        scheme = "http://";
        rest_start = 7u;
    } else {
        return std::nullopt;
    }

    const std::string_view rest = s.substr(rest_start);
    if (rest.empty()) return std::nullopt;

    // Reject control chars, ASCII whitespace, quotes, backslashes, and shell/URI metacharacters.
    for (char ch : rest) {
        const uint8_t u = static_cast<uint8_t>(ch);
        if (u <= 0x20u || u == 0x7Fu) return std::nullopt;
        if (ch == '\\' || ch == '"' || ch == '\'' || ch == '<' || ch == '>'
            || ch == '`' || ch == '|' || ch == '^' || ch == '{' || ch == '}') {
            return std::nullopt;
        }
    }

    size_t auth_end = rest.size();
    for (size_t i = 0u; i < rest.size(); ++i) {
        if (rest[i] == '/' || rest[i] == '?' || rest[i] == '#') {
            auth_end = i;
            break;
        }
    }
    const std::string_view authority = rest.substr(0u, auth_end);
    if (!is_valid_url_authority(authority)) return std::nullopt;

    std::string out;
    out.reserve(scheme.size() + rest.size());
    out.append(scheme);
    out.append(authority);

    constexpr char kHex[] = "0123456789ABCDEF";
    const std::string_view tail = rest.substr(auth_end);
    for (char ch : tail) {
        const uint8_t u = static_cast<uint8_t>(ch);
        if (u < 0x80u) {
            out.push_back(ch);
        } else {
            out.push_back('%');
            out.push_back(kHex[(u >> 4u) & 0x0Fu]);
            out.push_back(kHex[u & 0x0Fu]);
        }
        if (out.size() > kMaxApprovedUrlBytes) return std::nullopt;
    }
    return out;
}

double note_body_width_css(const NodeGeometryEntry& entry) noexcept {
    return std::max(1.0, entry.box.width - 2.0 * kNoteBorderDip);
}

double note_body_height_css(const NodeGeometryEntry& entry) noexcept {
    return std::max(1.0, entry.box.height - entry.box.header_h - 2.0 * kNoteBorderDip);
}

NoteNodeScreenLayout project_note_layout(
    const NodeGeometryEntry& entry,
    const Viewport& viewport
) noexcept {
    const float z = static_cast<float>(viewport.zoom);
    const float sx0 = static_cast<float>(viewport.world_to_screen_x(entry.box.x));
    const float sy0 = static_cast<float>(viewport.world_to_screen_y(entry.box.y));
    const float sx1 = sx0 + static_cast<float>(entry.box.width) * z;
    const float sy1 = sy0 + static_cast<float>(entry.box.height) * z;
    const float bw = static_cast<float>(kNoteBorderDip) * z;
    const float header_h = static_cast<float>(entry.box.header_h) * z;

    NoteNodeScreenLayout out{};
    out.card = {sx0, sy0, sx1, sy1};
    // Exact stock reference: interior header is (x + 0.67, y + 0.67) with size nodeWidth x 40 DIP,
    // and interior body/textarea is (x + 0.67, y + 40.67) with exact size nodeWidth x inputHeight[0].
    out.header = {sx0 + bw, sy0 + bw, sx1 - bw, sy0 + bw + header_h};

    // Stock attached ButtonGroup: two 32 x 24 DIP buttons overlapping their shared border by 1 DIP.
    const float btn_h = 24.0f * z;
    const float btn_w = 32.0f * z;
    const float overlap = 1.0f * z;
    const float btn_top = out.header.center_y() - btn_h * 0.5f;
    const float btn_bot = btn_top + btn_h;
    const float pad_x = 8.0f * z;
    out.markdown_button = {out.header.x1 - pad_x - btn_w, btn_top, out.header.x1 - pad_x, btn_bot};
    out.edit_button = {
        out.markdown_button.x0 - btn_w + overlap,
        btn_top,
        out.markdown_button.x0 + overlap,
        btn_bot,
    };

    const float icon_sz = 16.0f * z;
    out.icon = {
        out.header.x0 + pad_x,
        out.header.center_y() - icon_sz * 0.5f,
        out.header.x0 + pad_x + icon_sz,
        out.header.center_y() + icon_sz * 0.5f,
    };
    out.title = {
        out.icon.x1 + 6.0f * z,
        out.header.y0 + 4.0f * z,
        std::max(out.icon.x1 + 6.0f * z, out.edit_button.x0 - 6.0f * z),
        out.header.y1 - 4.0f * z,
    };

    out.body = {sx0 + bw, out.header.y1, sx1 - bw, sy1 - bw};
    out.content = {
        out.body.x0 + kNoteBodyPadX * z,
        out.body.y0 + kNoteBodyPadY * z,
        out.body.x1 - kNoteBodyPadX * z,
        out.body.y1 - kNoteBodyPadY * z,
    };
    const float handle_px = kNoteResizeHandleCss * z;
    out.resize_handle = {
        std::max(out.body.x0, out.body.x1 - handle_px),
        std::max(out.body.y0, out.body.y1 - handle_px),
        out.body.x1,
        out.body.y1,
    };
    return out;
}

std::optional<NoteEditorMode> hit_test_note_mode_button(
    const NoteNodeScreenLayout& layout, float zoom, float x, float y
) noexcept {
    const bool hit_edit = layout.edit_button.contains(x, y);
    const bool hit_markdown = layout.markdown_button.contains(x, y);
    if (!hit_edit && !hit_markdown) return std::nullopt;
    // Split the shared 1 DIP border at its midpoint.
    if (hit_markdown && (!hit_edit || x >= layout.markdown_button.x0 + 0.5f * zoom))
        return NoteEditorMode::Markdown;
    return NoteEditorMode::Text;
}

std::string note_mode_button_tip(NoteEditorMode mode, const I18nTranslator& translator) {
    return mode == NoteEditorMode::Markdown ? translator.translate("note.markdownMode", "Markdown Mode")
                                            : translator.translate("note.editMode", "Edit Mode");
}

float compute_note_content_height(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    double body_width_css
) {
    return resolve_cached_note_layout(node, body_width_css, catalog, font).content_height_css;
}

NoteScrollbarLayout compute_note_scrollbar_layout(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    float scroll_y_css,
    bool is_editing_text
) {
    const float z = static_cast<float>(viewport.zoom);
    const NoteNodeScreenLayout layout = project_note_layout(entry, viewport);
    const CachedNoteLayout& cached = resolve_cached_note_layout(
        node, note_body_width_css(entry), catalog, font
    );
    return compute_scrollbar_from_cached(
        layout, note_body_height_css(entry), cached, z, scroll_y_css, is_editing_text
    );
}

preview::PaneRect note_markdown_scrollport(
    const NoteNodeScreenLayout& layout, const NoteScrollbarLayout& scrollbar
) noexcept {
    // The overflow box clips Markdown at its padding edge. The same padding
    // still positions the layout at the beginning of the scroll range.
    auto scrollport = layout.body;
    if (scrollbar.visible) scrollport.x1 = scrollbar.track.x0;
    return scrollport;
}

std::optional<NoteLinkHit> hit_test_note_link(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    float scroll_y_css,
    float screen_x,
    float screen_y
) {
    if (resolve_note_mode(node) != NoteEditorMode::Markdown) return std::nullopt;
    const float z = static_cast<float>(viewport.zoom);
    const NoteNodeScreenLayout layout = project_note_layout(entry, viewport);
    if (!layout.body.valid() || !layout.body.contains(screen_x, screen_y)) return std::nullopt;
    if (!node.is_locked && layout.resize_handle.contains(screen_x, screen_y)) return std::nullopt;

    const CachedNoteLayout& cached = resolve_cached_note_layout(
        node, note_body_width_css(entry), catalog, font
    );
    if (cached.link_hit_rects.empty()) return std::nullopt;

    const NoteScrollbarLayout sb = compute_scrollbar_from_cached(
        layout, note_body_height_css(entry), cached, z, scroll_y_css, false
    );
    const auto scrollport = note_markdown_scrollport(layout, sb);
    if (!scrollport.contains(screen_x, screen_y) || (sb.visible && sb.track.contains(screen_x, screen_y)))
        return std::nullopt;

    const float css_x = (screen_x - layout.content.x0) / z;
    const float css_y = (screen_y - layout.content.y0) / z + sb.clamped_scroll_css;
    for (const auto& hr : cached.link_hit_rects) {
        if (css_x >= hr.x0_css && css_x <= hr.x1_css
            && css_y >= hr.y0_css && css_y <= hr.y1_css
            && hr.link_index < cached.links.size()) {
            const preview::PaneRect screen_rect{
                std::max(scrollport.x0, layout.content.x0 + hr.x0_css * z),
                std::max(scrollport.y0, layout.content.y0 + (hr.y0_css - sb.clamped_scroll_css) * z),
                std::min(scrollport.x1, layout.content.x0 + hr.x1_css * z),
                std::min(scrollport.y1, layout.content.y0 + (hr.y1_css - sb.clamped_scroll_css) * z),
            };
            return NoteLinkHit{hr.link_index, cached.links[hr.link_index], screen_rect};
        }
    }
    return std::nullopt;
}

std::span<const preview::PaneRect> note_link_bounds(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font
) {
    if (resolve_note_mode(node) != NoteEditorMode::Markdown) return {};
    return resolve_cached_note_layout(node, note_body_width_css(entry), catalog, font).link_bounds_css;
}

std::optional<NoteLinkInfo> note_link_info(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    size_t link_index
) {
    if (resolve_note_mode(node) != NoteEditorMode::Markdown) return std::nullopt;
    const CachedNoteLayout& cached = resolve_cached_note_layout(
        node, note_body_width_css(entry), catalog, font
    );
    if (link_index >= cached.link_bounds_css.size() || !cached.link_bounds_css[link_index].valid()) {
        return std::nullopt;
    }
    return NoteLinkInfo{cached.links[link_index], cached.link_bounds_css[link_index]};
}

void append_note_node(
    FrameScene& scene,
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    bool is_editing_text,
    float scroll_y_css,
    int hovered_link_index,
    int focused_link_index,
    bool scrollbar_active,
    float selection,
    const std::array<PreviewButtonTint, 2>* mode_button_tints
) {
    const float z = static_cast<float>(viewport.zoom);
    const NoteNodeScreenLayout layout = project_note_layout(entry, viewport);
    const float corner = kNoteCornerRadius * z;
    const float draw_bw = static_cast<float>(kNoteBorderDip) * z;
    const Rgb border{
        std::lerp(kNoteBorder[0], kNoteBorderSelected[0], selection),
        std::lerp(kNoteBorder[1], kNoteBorderSelected[1], selection),
        std::lerp(kNoteBorder[2], kNoteBorderSelected[2], selection),
    };

    // 1. Soft card drop shadow
    push_rect(
        scene.canvas_rects,
        layout.card.x0, layout.card.y0 + 4.0f * z,
        layout.card.x1, layout.card.y1 + 6.0f * z,
        0.0f, 0.0f, 0.0f, 0.18f,
        0.0f, 0.0f, 0.0f, 0.0f,
        corner, 0.0f, 7.0f * z
    );

    // 2. Main sticky-note yellow body + border
    push_box(scene.canvas_rects, layout.card, kNoteBodyBg, 1.0f, corner, border, draw_bw, 1.0f);

    // 3. Header bar (yellow.300 #F6E05E, rounded top corners, crisp square bottom seam)
    const float inner_corner = std::max(0.0f, corner - draw_bw);
    const preview::PaneRect header_fill{
        layout.card.x0 + draw_bw,
        layout.card.y0 + draw_bw,
        layout.card.x1 - draw_bw,
        layout.header.y1,
    };
    push_box(scene.canvas_rects, header_fill, kNoteHeaderBg, 1.0f, inner_corner);
    if (header_fill.height() > inner_corner) {
        push_box(
            scene.canvas_rects,
            {header_fill.x0, header_fill.y1 - inner_corner, header_fill.x1, header_fill.y1},
            kNoteHeaderBg, 1.0f
        );
    }

    // 4. Subtle warm header bottom drop shadow over top of body: 0 2px 4px rgba(100, 80, 0, 0.5)
    if (layout.body.valid() && layout.body.height() > 4.0f * z) {
        const Rgb warm_shadow{100.0f / 255.0f, 80.0f / 255.0f, 0.0f};
        const float strip = std::max(1.0f, 1.25f * z);
        push_box(scene.canvas_rects, {layout.body.x0, layout.body.y0, layout.body.x1, layout.body.y0 + strip},
                 warm_shadow, 0.24f);
        push_box(scene.canvas_rects, {layout.body.x0, layout.body.y0 + strip, layout.body.x1, layout.body.y0 + strip * 2.0f},
                 warm_shadow, 0.12f);
        push_box(scene.canvas_rects, {layout.body.x0, layout.body.y0 + strip * 2.0f, layout.body.x1, layout.body.y0 + strip * 3.0f},
                 warm_shadow, 0.05f);
    }

    // 5. Header content: MdOutlineStickyNote2 icon, bold uppercase "NOTE", and 32x24 attached mode buttons
    const NoteEditorMode mode = resolve_note_mode(node);
    const float title_px = 16.0f * z;
    {
        append_stock_icon(
            scene.canvas_glyphs, font, "MdOutlineStickyNote2", layout.icon,
            {kNoteAccent[0], kNoteAccent[1], kNoteAccent[2], 1.0f}
        );

        const NodeSchema* schema = catalog.find(node.schema_id);
        std::string title = (schema && !schema->name.empty()) ? schema->name : std::string("Note");
        for (char& ch : title) {
            if (ch >= 'a' && ch <= 'z') ch = static_cast<char>(ch - 'a' + 'A');
        }
        const float title_h = measure_note_text(
            title, TextFontRole::Heading, TextWeight::Bold, TextStyle::Normal, 16.0f, font
        ).height * z;
        UiTextStyle hdr_style{};
        hdr_style.role = TextFontRole::Heading;
        hdr_style.weight = TextWeight::Bold;
        hdr_style.align = TextAlign::Left;
        hdr_style.ellipsis = TextEllipsisMode::End;
        hdr_style.max_width = std::max(0.0f, layout.title.width());
        append_canvas_text(
            scene, font, title,
            layout.title.x0, layout.header.center_y() - title_h * 0.5f, title_px,
            kNoteAccent[0], kNoteAccent[1], kNoteAccent[2], 1.0f, hdr_style
        );

        // Attached 32x24 Text / Markdown toggle ButtonGroup overlapping shared 1 DIP center border.
        const preview::PaneRect group{
            layout.edit_button.x0, layout.edit_button.y0,
            layout.markdown_button.x1, layout.markdown_button.y1,
        };
        const float btn_r = 6.0f * z; // Chakra's md button radius.
        const auto paint_mode_fill = [&](NoteEditorMode button, const preview::PaneRect& bounds) {
            const PreviewButtonTint tint = mode_button_tints ? (*mode_button_tints)[static_cast<size_t>(button)]
                : PreviewButtonTint{0.0f, mode == button ? 1.0f : 0.0f};
            if (tint == PreviewButtonTint{}) return;
            // Resolve the translucent button over the opaque note header before painting its joined corners.
            const float rest = std::max(0.0f, 1.0f - tint.hover - tint.active);
            Rgb color{};
            for (size_t i = 0; i < color.size(); ++i) {
                color[i] = kNoteHeaderBg[i] * rest + kNoteModeHoverBg[i] * tint.hover + kNoteModeActiveBg[i] * tint.active;
            }
            push_box(scene.canvas_rects, bounds, color, 1.0f, btn_r);
            const float square_edge = button == NoteEditorMode::Text ? bounds.x1 - btn_r : bounds.x0;
            push_box(scene.canvas_rects, {square_edge, bounds.y0, square_edge + btn_r, bounds.y1}, color);
        };
        paint_mode_fill(NoteEditorMode::Text, layout.edit_button);
        paint_mode_fill(NoteEditorMode::Markdown, layout.markdown_button);
        push_box(scene.canvas_rects, group, kNoteAccent, 0.0f, btn_r, kNoteAccent, z);
        push_box(scene.canvas_rects, {layout.markdown_button.x0, group.y0, layout.edit_button.x1, group.y1}, kNoteAccent);
        append_note_mode_icon(scene, font, layout.edit_button, z, "BsInputCursorText");
        append_note_mode_icon(scene, font, layout.markdown_button, z, "BsFillMarkdownFill");
    }

    // 6. Body content (cached Text ruled paper or Markdown rich layout) with clamped scroll
    const CachedNoteLayout& cached = resolve_cached_note_layout(
        node, note_body_width_css(entry), catalog, font
    );
    const NoteScrollbarLayout sb = compute_scrollbar_from_cached(
        layout, note_body_height_css(entry), cached, z, scroll_y_css, is_editing_text
    );

    if (mode == NoteEditorMode::Markdown) {
        paint_cached_markdown(
            scene, cached, font, layout.content, note_markdown_scrollport(layout, sb), z, sb.clamped_scroll_css,
            hovered_link_index, focused_link_index
        );
    } else {
        paint_cached_text_mode(
            scene, cached, font, layout.body, layout.content, z, sb.clamped_scroll_css, is_editing_text
        );
    }

    // 7. Yellow vertical scrollbar thumb when body content overflows (hidden while native EDIT owns scroll)
    if (sb.visible) {
        preview::PaneRect thumb_rect = sb.visual_thumb;
        const bool active_text_scrollbar = scrollbar_active && mode == NoteEditorMode::Text;
        if (active_text_scrollbar) {
            thumb_rect.x0 = std::max(layout.body.x0, thumb_rect.x0 - 1.0f * z);
        }
        push_box(
            scene.canvas_rects,
            thumb_rect,
            active_text_scrollbar ? kNoteAccent : kNoteScrollbar,
            active_text_scrollbar ? 0.96f : 0.85f,
            thumb_rect.width() * 0.5f
        );
    }

    // 8. Bottom-right 6-dot resize handle (DragHandleSVG) when unlocked
    if (!node.is_locked && layout.resize_handle.valid()) {
        append_drag_handle_dots(scene.canvas_rects, layout.resize_handle, z);
    }
}

} // namespace cn::app
