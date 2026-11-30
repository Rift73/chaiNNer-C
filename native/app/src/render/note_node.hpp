#pragma once

#include "core/graph_store.hpp"
#include "core/schema_catalog.hpp"
#include "core/viewport.hpp"
#include "preview/preview_viewport.hpp"
#include "render/font_atlas.hpp"
#include "render/frame_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace cn::app {

// Exact stock Note node dimensions measured from src/renderer/components/node/special/NoteNode.tsx:
// saved nodeWidth=280, inputHeight["0"]=150 renders an outer 281.33 x 191.33 DIP card with the
// body/textarea at (x + 0.67, y + 40.67) and exact 280 x 150 DIP interior content area.
inline constexpr double kNoteDefaultWidth = 240.0;
inline constexpr double kNoteDefaultBodyHeight = 120.0;
inline constexpr double kNoteMinWidth = 240.0;
inline constexpr double kNoteMaxWidth = 8192.0;
inline constexpr double kNoteMinBodyHeight = 120.0;
inline constexpr double kNoteMaxBodyHeight = 8192.0;
inline constexpr double kNoteHeaderHeight = 40.0;
inline constexpr double kNoteBorderDip = 2.0 / 3.0;

enum class NoteEditorMode : uint8_t {
    Text = 0,
    Markdown = 1,
};

struct NoteSize {
    double width = kNoteDefaultWidth;
    double body_height = kNoteDefaultBodyHeight;
};

struct NoteNodeScreenLayout {
    preview::PaneRect card;
    preview::PaneRect header;
    preview::PaneRect icon;
    preview::PaneRect title;
    preview::PaneRect edit_button;
    preview::PaneRect markdown_button;
    preview::PaneRect body;
    preview::PaneRect content;
    preview::PaneRect resize_handle;
};

enum class NoteLinkKind : uint8_t {
    ExternalHttpUrl = 0,
    NodeSchemaDocs = 1,
};

struct NoteLinkTarget {
    NoteLinkKind kind = NoteLinkKind::ExternalHttpUrl;
    std::string target; // Canonical validated http(s):// URL or known schemaId
    std::string label;  // Human-readable display label
};

struct NoteLinkHit {
    size_t link_index = 0;
    NoteLinkTarget target;
    preview::PaneRect rect;
};

struct NoteLinkInfo {
    NoteLinkTarget target;
    preview::PaneRect bounds_css;
};

struct NoteScrollbarLayout {
    bool visible = false;
    preview::PaneRect track;        // Hit region for track clicks/jumps (client px)
    preview::PaneRect thumb;        // Ergonomic hit region for thumb drag (client px)
    preview::PaneRect visual_thumb; // Painted yellow thumb bar (client px)
    float content_height_css = 0.0f;
    float visible_height_css = 0.0f;
    float max_scroll_css = 0.0f;
    float clamped_scroll_css = 0.0f;
};

preview::PaneRect note_markdown_scrollport(
    const NoteNodeScreenLayout& layout, const NoteScrollbarLayout& scrollbar) noexcept;

NoteSize resolve_note_size(const NodeRecord& node) noexcept;
NoteEditorMode resolve_note_mode(const NodeRecord& node) noexcept;
std::string_view resolve_note_text(const NodeRecord& node) noexcept;
std::string normalize_note_newlines(std::string_view utf8);

// Strict allowlist sanitizer for Note Markdown external links: accepts ONLY well-formed
// http:// and https:// URLs with a valid host and no control chars, quotes, backslashes,
// whitespace, or userinfo. Rejects file:, javascript:, local paths, and all other schemes.
std::optional<std::string> sanitize_approved_http_url(std::string_view raw);

double note_body_width_css(const NodeGeometryEntry& entry) noexcept;
double note_body_height_css(const NodeGeometryEntry& entry) noexcept;

NoteNodeScreenLayout project_note_layout(
    const NodeGeometryEntry& entry,
    const Viewport& viewport
) noexcept;

// Computes total CSS-pixel content height inside a Note node's interior body width (cached).
float compute_note_content_height(
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    double note_body_width_css
);
std::optional<NoteEditorMode> hit_test_note_mode_button(
    const NoteNodeScreenLayout& layout, float zoom, float x, float y
) noexcept;
// NoteNode.tsx's tooltip on the mode button that selects `mode`.
std::string note_mode_button_tip(NoteEditorMode mode, const I18nTranslator& translator);

// Single source of truth for Note vertical scrollbar layout, wheel clamping, and thumb drag.
NoteScrollbarLayout compute_note_scrollbar_layout(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    float scroll_y_css,
    bool is_editing_text
);

// Hit-tests interactive Markdown links (approved http/https links and known schemaId pills)
// at client coordinates `(screen_x, screen_y)` using the cached CSS layout.
std::optional<NoteLinkHit> hit_test_note_link(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    float scroll_y_css,
    float screen_x,
    float screen_y
);

// Bounds indexed by the approved Markdown links in markup order. The view is
// borrowed from the Note layout cache and is empty in Text mode.
std::span<const preview::PaneRect> note_link_bounds(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font
);

// Returns the approved target and bounds relative to the unscrolled Markdown content.
std::optional<NoteLinkInfo> note_link_info(
    const NodeGeometryEntry& entry,
    const NodeRecord& node,
    const SchemaCatalog& catalog,
    const FontAtlas& font,
    size_t link_index
);

// Appends the stock yellow sticky-note card (shadow, header, attached 32x24 mode toggle buttons,
// Text ruled-paper or Markdown formatted body with interactive links, yellow scrollbar, and
// bottom-right resize handle) into `scene` in client pixels.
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
);

} // namespace cn::app
