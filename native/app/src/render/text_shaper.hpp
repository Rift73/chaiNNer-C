#pragma once

#include "render/font_atlas.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

inline constexpr float kMinTextFontPx = 0.125f;
inline constexpr float kMaxTextFontPx = 96.0f;

inline int32_t quantized_text_font_eighths(float font_px) noexcept {
    const float px = std::clamp(std::isfinite(font_px) ? font_px : 12.0f, kMinTextFontPx, kMaxTextFontPx);
    // A half-pixel step is too coarse for labels projected at the smallest graph zooms.
    if (px < 4.0f) return static_cast<int32_t>(std::lround(px * 8.0f));
    return 4 * static_cast<int32_t>(std::lround(px * 2.0f));
}

enum class TextAlign : uint8_t {
    Left,
    Center,
    Right,
};

// Stock chaiNNer-C typography roles matching src/renderer/theme.ts and src/renderer/global.scss:
//   - Body / Heading: bundled Open Sans variable font (normal + italic)
//   - Monospace: bundled Roboto Mono variable font (chaiNNer's monospace token)
//   - SystemMonospace: Chakra's mono token (Consolas on stock Windows)
//   - Fallback chain: bundled Noto Emoji + Windows system font fallback (CJK, BiDi, combining, symbols)
enum class TextFontRole : uint8_t {
    Body,
    Heading,
    Monospace,
    SystemMonospace,
};

// OpenType / CSS numeric weights mapped directly onto the variable font wght axis.
enum class TextWeight : uint16_t {
    Light = 300,
    Regular = 400,
    Medium = 500,
    SemiBold = 600,
    Bold = 700,
    ExtraBold = 800,
};

enum class TextStyle : uint8_t {
    Normal,
    Italic,
};

enum class TextEllipsisMode : uint8_t {
    None,     // Shape full text with no ellipsis insertion
    End,      // Trailing "..." clipped at grapheme/cluster pixel boundary when width > max_width
    Start,    // Leading ellipsis keeping the trailing filename/end segment when width > max_width
    HardClip, // Keep full logical text (no "...") and clip pixels to max_width / clip_rect (for text inputs)
    CssEnd,   // Trailing CSS ellipsis character when width > max_width
};

constexpr bool has_text_ellipsis(TextEllipsisMode mode) noexcept {
    return mode == TextEllipsisMode::End || mode == TextEllipsisMode::Start || mode == TextEllipsisMode::CssEnd;
}

struct TextStyleSpec {
    TextFontRole role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    TextEllipsisMode ellipsis = TextEllipsisMode::End;
};

// Lightweight value-typed text run emitted by FrameBuilder, PreviewDock, inline controls,
// shell/sidebar, cards, and stock dialogs. Shaped and rasterized strictly on the render
// worker thread (off the Win32 UI thread) using the private bundled Open Sans / Roboto Mono /
// Noto Emoji collection + Windows system fallback.
struct TextRun {
    std::string text;
    float anchor_x = 0.0f;   // Left: left edge, Center: center X, Right: right edge (physical px)
    float y = 0.0f;          // Top of line in physical pixels (1 layout unit == 1 physical px)
    float font_px = 12.0f;   // Physical pixel em size (pre-scaled by DPI / canvas zoom)
    float max_width = -1.0f; // <= 0: unconstrained; > 0: ellipsize or hard-clip to max_width px
    TextAlign align = TextAlign::Left;
    TextFontRole font_role = TextFontRole::Body;
    TextWeight weight = TextWeight::Regular;
    TextStyle style = TextStyle::Normal;
    TextEllipsisMode ellipsis = TextEllipsisMode::End;
    float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float scroll_x = 0.0f;   // Horizontal scroll offset in physical px (>= 0, for scrolled text fields)
    bool force_clip_rect = false;
    float clip_rect[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // Optional hard screen-space clip [x0, y0, x1, y1]
};

struct Utf8ToUtf16Result {
    std::wstring utf16;
    bool had_invalid_utf8 = false;
    bool truncated = false;
};

struct TextMeasureResult {
    float width = 0.0f;
    float height = 0.0f;
    float baseline = 0.0f;
    bool clipped = false;
    bool had_invalid_utf8 = false;
    std::string display_utf8;
};

struct TextParagraphLayout {
    float width = 0.0f;
    std::vector<std::string_view> lines; // Borrowed ranges in the caller's UTF-8 text.
};

struct TextHitTestResult {
    size_t utf8_byte_offset = 0; // Valid UTF-8 codepoint/cluster boundary in original string
    float caret_x = 0.0f;        // Visual X position in physical px relative to text origin
    bool is_trailing = false;
    bool is_inside = false;
    bool is_rtl = false;
};

struct TextCaretMetrics {
    size_t snapped_utf8_offset = 0;
    float x = 0.0f;
    float top = 0.0f;
    float height = 0.0f;
    float baseline = 0.0f;
    bool is_rtl = false;
};

struct TextSelectionRect {
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
};

struct ShapedTextBitmap {
    uint32_t width = 0;         // Interior glyph coverage width (physical px)
    uint32_t height = 0;        // Interior glyph coverage height (physical px)
    float offset_x = 0.0f;      // Bitmap left relative to layout left (may be negative for overhangs)
    float offset_y = 0.0f;      // Bitmap top relative to run.y (aligned to reference baseline)
    float advance_width = 0.0f; // Exact measured width of shaped/clipped text (used for Right/Center alignment)
    float line_height = 0.0f;   // Reference line height in physical px
    float baseline = 0.0f;      // Reference baseline from top of line in physical px
    bool clipped = false;
    bool had_invalid_utf8 = false;
    std::vector<uint8_t> coverage; // width * height single-channel R8 alpha coverage (0..255)
    std::vector<uint8_t> subpixel_coverage; // Optional left-to-right triplet per pixel.
};

// Strictly exe-relative bundled fonts directory: <exe_dir>/resources/fonts.
// Never searches cwd, parent directories, environment variables, or system font folders.
std::filesystem::path resolve_default_fonts_dir();

// True iff every byte is printable ASCII (0x20..0x7E).
bool is_fast_ascii(std::string_view text) noexcept;

// Checked RFC 3629 UTF-8 -> UTF-16 conversion:
//   - Rejects overlong sequences, surrogates, > U+10FFFF, and truncated/unexpected bytes,
//     replacing each maximal invalid subpart with U+FFFD (never crashing or splitting neighbors).
//   - Encodes astral codepoints as valid UTF-16 surrogate pairs.
//   - When single_line == true, normalizes CR/LF/TAB and Unicode line/paragraph separators to spaces
//     while preserving all Unicode BiDi/ZWJ format controls.
//   - Caps output cleanly at max_code_units without splitting surrogate pairs or combining marks.
Utf8ToUtf16Result decode_utf8_to_utf16_checked(
    std::string_view utf8_text,
    bool single_line = true,
    size_t max_code_units = 512u
);

// Converts UTF-16 to guaranteed-valid UTF-8 (replacing any lone surrogate with U+FFFD).
std::string encode_utf16_to_utf8(std::wstring_view utf16_text);

// Normalizes a single-line UI string (turning line breaks/tabs into spaces and capping
// pathological huge strings cleanly at a UTF-8 codepoint/combining-mark boundary, never splitting
// multibyte sequences). Exact visual fitting is performed by pixel-width clipping at render time.
// Pass `append_ellipsis = false` for editable buffers so truncation never inserts literal "...".
std::string sanitize_single_line_utf8(
    std::string_view utf8_text,
    size_t max_codepoints = 512u,
    bool append_ellipsis = true
);

// Pure-CPU grapheme/cluster and word boundary navigation on UTF-8 strings (never splits multibyte
// sequences, combining marks, variation selectors, emoji skin-tone modifiers, or ZWJ sequences).
size_t utf8_snap_to_boundary(std::string_view text, size_t byte_offset) noexcept;
size_t utf8_next_cluster_boundary(std::string_view text, size_t byte_offset) noexcept;
size_t utf8_prev_cluster_boundary(std::string_view text, size_t byte_offset) noexcept;
size_t utf8_next_word_boundary(std::string_view text, size_t byte_offset) noexcept;
size_t utf8_prev_word_boundary(std::string_view text, size_t byte_offset) noexcept;

// Single-owner Windows DirectWrite shaper, measurer, hit-tester, and coverage rasterizer.
// Loads the private bundled stock fonts (Open Sans variable upright+italic, Roboto Mono variable,
// Noto Emoji variable) in-process via IDWriteFactory5/IDWriteFontSetBuilder1 without installing
// system fonts, and chains Windows system font fallback for full Unicode (CJK, RTL, combining).
// Zero Vulkan dependencies (lives in chainner_app_core).
class TextShaper {
public:
    static constexpr uint32_t kDefaultMaxRasterWidth = 2044u;
    static constexpr uint32_t kDefaultMaxRasterHeight = 256u;

    TextShaper();
    ~TextShaper() noexcept;
    TextShaper(const TextShaper&) = delete;
    TextShaper& operator=(const TextShaper&) = delete;
    TextShaper(TextShaper&&) noexcept;
    TextShaper& operator=(TextShaper&&) noexcept;

    // Initializes DirectWrite and loads private bundled fonts from `fonts_dir`
    // (or <exe_dir>/resources/fonts when `fonts_dir` is empty).
    // Returns false with concise error only if DirectWrite itself cannot initialize.
    // Missing bundled font files degrade cleanly to Windows system fonts and populate bundled_font_warning().
    bool initialize(const std::filesystem::path& fonts_dir, std::string& out_error);
    bool initialize(std::string& out_error);
    void shutdown() noexcept;
    bool is_initialized() const noexcept;

    // True when the private Open Sans font collection loaded successfully.
    bool has_bundled_fonts() const noexcept;
    // Non-empty one-line diagnostic if bundled font loading partially or fully degraded to system fonts.
    std::string bundled_font_warning() const;

    struct MaskBlendParams {
        float gamma = 0.0f; // zero selects the sRGB transfer
        float contrast = 1.0f;
    };
    MaskBlendParams windows_mask_blend_params() const;

    struct SubpixelParams {
        uint8_t level = 0; // 0 disables ClearType, 255 uses full subpixel coverage
        bool bgr_order = false;
    };
    SubpixelParams windows_subpixel_params(void* native_monitor) const;

    // Common measurement and grapheme/cluster pixel-width clipping API (full stock typography spec).
    bool measure_and_clip(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float max_width,
        TextMeasureResult& out_result,
        std::string& out_error,
        const FontAtlas* fallback_on_error = nullptr
    );

    // Backwards-compatible default Body/Regular/Normal/End measurement overload.
    bool measure_and_clip(
        std::string_view utf8_text,
        float font_px,
        float max_width,
        TextMeasureResult& out_result,
        std::string& out_error,
        const FontAtlas* fallback_on_error = nullptr
    );

    // Whole-word body layout. Width can exceed the available space for an unbreakable word.
    TextParagraphLayout layout_paragraph(std::string_view text, float font_px, float available_width,
                                         size_t max_paragraph_bytes = 2048u,
                                         TextWeight weight = TextWeight::Regular);

    // Caret & pointer hit-testing for inline text fields, search boxes, and stock dialogs.
    // Uses the exact same DirectWrite shaping/fallback layout as display (handles BiDi, CJK, combining).
    bool hit_test_point(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float point_x,
        TextHitTestResult& out_hit,
        std::string& out_error
    );

    bool caret_position_for_byte(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        size_t utf8_byte_offset,
        TextCaretMetrics& out_caret,
        std::string& out_error
    );

    bool selection_rects_for_range(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        size_t start_byte,
        size_t end_byte,
        std::vector<TextSelectionRect>& out_rects,
        std::string& out_error
    );

    // Shapes, clips/ellipsizes at grapheme/cluster pixel boundaries to max_width (when > 0), and
    // rasterizes tight grayscale glyph coverage and optional subpixel samples via DirectWrite.
    // When `has_visible_window == true`, only rasterizes the horizontal window [visible_x0, visible_x1]
    // in layout coordinates (allowing arbitrarily long scrolled text fields inside bounded atlas memory).
    bool shape_and_rasterize(
        std::string_view utf8_text,
        const TextStyleSpec& style,
        float font_px,
        float max_width,
        uint32_t max_raster_width,
        uint32_t max_raster_height,
        ShapedTextBitmap& out_bitmap,
        std::string& out_error,
        bool has_visible_window = false,
        float visible_x0 = 0.0f,
        float visible_x1 = 0.0f,
        bool collect_subpixels = false
    );

    // Backwards-compatible Body/Regular/Normal/End overloads.
    bool shape_and_rasterize(
        std::string_view utf8_text,
        float font_px,
        float max_width,
        uint32_t max_raster_width,
        uint32_t max_raster_height,
        ShapedTextBitmap& out_bitmap,
        std::string& out_error
    );

    bool shape_and_rasterize(
        std::string_view utf8_text,
        float font_px,
        float max_width,
        ShapedTextBitmap& out_bitmap,
        std::string& out_error
    );

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
