#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include "platform/node_documentation_dialog.hpp"
#include "platform/editor_menu_bar.hpp"

#include "authoring/input_values.hpp"
#include "authoring/number_draft.hpp"
#include "core/i18n.hpp"
#include "core/node_documentation_model.hpp"
#include "core/node_documentation_preview.hpp"
#include "core/path_field_display.hpp"
#include "core/schema_catalog.hpp"
#include "platform/clipboard_text.hpp"
#include "platform/doc_preview_painter.hpp"
#include "platform/inline_color_dialog.hpp"
#include "platform/edit_cue.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/inline_dropdown_popup.hpp"
#include "platform/modal_paint_buffer.hpp"
#include "platform/native_edit_text.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/simple_select_type_ahead.hpp"
#include "platform/stock_icon_painter.hpp"
#include "render/frame_builder.hpp"
#include "render/inline_node_fields.hpp"
#include "render/note_node.hpp"
#include "render/stock_icons.hpp"
#include "render/text_shaper.hpp"

#include <commctrl.h>
#include <shellapi.h>
#include <usp10.h>
#include <windowsx.h>

#pragma comment(lib, "usp10.lib")

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

namespace motion = editor_modal_motion;
using AxKey = accessibility::Key;
using AxAction = accessibility::Action;
using AxCommand = accessibility::Command;

constexpr wchar_t kModalClass[] = L"ChaiNNerCNodeDocsModal";
constexpr wchar_t kSearchPrompt[] = L"Search...";
constexpr UINT kDocSearchEditId = 7301;
constexpr UINT kDocCloseButtonId = 7302;
constexpr UINT kDocExampleEditId = 7303;
constexpr UINT_PTR kDocTipTimer = 21;
constexpr UINT_PTR kDocSelectionScrollTimer = 22;
constexpr UINT_PTR kDocListWheelTimer = 23;
constexpr UINT_PTR kDocDetailWheelTimer = 24;
constexpr UINT_PTR kDocModalFadeTimer = 25;
constexpr uint32_t kExampleTabList = 0x100u; // HitKind values fit in a byte.

int scale_px(float dip_value, float scale) noexcept {
    return static_cast<int>(std::lround(dip_value * scale));
}

RECT make_rect(int x, int y, int w, int h) noexcept {
    return {x, y, x + w, y + h};
}

COLORREF rgb_from_hex(uint32_t hex) noexcept {
    return RGB(
        static_cast<BYTE>((hex >> 16u) & 0xFFu),
        static_cast<BYTE>((hex >> 8u) & 0xFFu),
        static_cast<BYTE>(hex & 0xFFu)
    );
}

COLORREF rgb_from_floats(float r, float g, float b) noexcept {
    const auto comp = [](float v) -> BYTE {
        return static_cast<BYTE>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    };
    return RGB(comp(r), comp(g), comp(b));
}

COLORREF blend_rgb(COLORREF base, COLORREF overlay, int num, int den) noexcept {
    if (den <= 0) return base;
    const auto mix = [&](BYTE a, BYTE b) -> BYTE {
        const int v = (static_cast<int>(a) * (den - num) + static_cast<int>(b) * num + den / 2) / den;
        return static_cast<BYTE>(std::clamp(v, 0, 255));
    };
    return RGB(
        mix(GetRValue(base), GetRValue(overlay)),
        mix(GetGValue(base), GetGValue(overlay)),
        mix(GetBValue(base), GetBValue(overlay))
    );
}

void fill_rect_color(HDC dc, const RECT& r, COLORREF color) {
    if (r.right <= r.left || r.bottom <= r.top) return;
    ::SetDCBrushColor(dc, color);
    ::FillRect(dc, &r, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
}

void draw_rounded_rect(HDC dc, const RECT& r, int radius, COLORREF fill, COLORREF border = CLR_INVALID) {
    if (r.right <= r.left || r.bottom <= r.top) return;
    const HGDIOBJ old_brush = ::SelectObject(
        dc, ::GetStockObject(fill == CLR_INVALID ? HOLLOW_BRUSH : DC_BRUSH));
    const HGDIOBJ old_pen = ::SelectObject(
        dc, ::GetStockObject(border == CLR_INVALID ? NULL_PEN : DC_PEN));
    if (fill != CLR_INVALID) ::SetDCBrushColor(dc, fill);
    if (border != CLR_INVALID) ::SetDCPenColor(dc, border);
    if (radius <= 0) {
        ::Rectangle(dc, r.left, r.top, r.right, r.bottom);
    } else {
        ::RoundRect(dc, r.left, r.top, r.right, r.bottom, radius * 2, radius * 2);
    }
    ::SelectObject(dc, old_pen);
    ::SelectObject(dc, old_brush);
}

void draw_circle(HDC dc, const RECT& r, COLORREF fill, COLORREF border = CLR_INVALID) {
    if (r.right <= r.left || r.bottom <= r.top) return;
    const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ old_pen = ::SelectObject(
        dc, ::GetStockObject(border == CLR_INVALID ? NULL_PEN : DC_PEN));
    ::SetDCBrushColor(dc, fill);
    if (border != CLR_INVALID) ::SetDCPenColor(dc, border);
    ::Ellipse(dc, r.left, r.top, r.right, r.bottom);
    ::SelectObject(dc, old_pen);
    ::SelectObject(dc, old_brush);
}

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty()) return {};
    const int count = static_cast<int>(std::min<size_t>(
        text.size(), static_cast<size_t>(std::numeric_limits<int>::max())));
    const int len = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, nullptr, 0);
    if (len <= 0) return {};
    std::wstring out(static_cast<size_t>(len), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, out.data(), len);
    return out;
}

std::string wide_to_utf8(std::wstring_view text) {
    if (text.empty()) return {};
    const int count = static_cast<int>(std::min<size_t>(
        text.size(), static_cast<size_t>(std::numeric_limits<int>::max())));
    const int len = ::WideCharToMultiByte(CP_UTF8, 0, text.data(), count, nullptr, 0, nullptr, nullptr);
    if (len <= 0) return {};
    std::string out(static_cast<size_t>(len), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, text.data(), count, out.data(), len, nullptr, nullptr);
    return out;
}

std::wstring read_edit_wide(HWND edit) {
    const int len = ::GetWindowTextLengthW(edit);
    if (len <= 0) return {};
    std::wstring buf(static_cast<size_t>(len) + 1u, L'\0');
    const int copied = ::GetWindowTextW(edit, buf.data(), len + 1);
    if (copied <= 0) return {};
    buf.resize(static_cast<size_t>(copied));
    return buf;
}

std::string read_edit_utf8(HWND edit) {
    return wide_to_utf8(read_edit_wide(edit));
}

bool is_safe_external_url(std::string_view url) noexcept {
    auto starts_ci = [](std::string_view s, std::string_view prefix) noexcept {
        if (s.size() < prefix.size()) return false;
        for (size_t i = 0; i < prefix.size(); ++i) {
            char a = s[i];
            if (a >= 'A' && a <= 'Z') a = static_cast<char>(a - 'A' + 'a');
            if (a != prefix[i]) return false;
        }
        return true;
    };
    return starts_ci(url, "https://") || starts_ci(url, "http://");
}

HFONT create_doc_font(
    int height, int weight, bool italic, bool mono,
    bool has_open_sans, bool has_roboto_mono, bool underline = false
) {
    const wchar_t* face = mono
        ? (has_roboto_mono ? L"Roboto Mono" : L"Consolas")
        : (has_open_sans ? L"Open Sans" : L"Segoe UI");
    return ::CreateFontW(
        -std::max(1, height), 0, 0, 0, weight,
        italic ? TRUE : FALSE, underline ? TRUE : FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, mono ? FIXED_PITCH : DEFAULT_PITCH, face
    );
}

void register_doc_private_fonts(
    std::vector<std::wstring>& registered_paths,
    bool& out_has_open_sans,
    bool& out_has_roboto_mono
) {
    registered_paths.clear();
    out_has_open_sans = false;
    out_has_roboto_mono = false;
    const std::filesystem::path fonts_dir = resolve_default_fonts_dir();
    if (fonts_dir.empty()) return;
    const std::array<std::filesystem::path, 3> files = {
        fonts_dir / L"Open Sans" / L"OpenSans-VariableFont_wdth,wght.ttf",
        fonts_dir / L"Open Sans" / L"OpenSans-Italic-VariableFont_wdth,wght.ttf",
        fonts_dir / L"Roboto Mono" / L"RobotoMono-VariableFont_wght.ttf",
    };
    for (size_t i = 0; i < files.size(); ++i) {
        std::wstring path = files[i].wstring();
        if (::AddFontResourceExW(path.c_str(), FR_PRIVATE, nullptr) > 0) {
            if (i == 0u) out_has_open_sans = true;
            if (i == 2u) out_has_roboto_mono = true;
            registered_paths.push_back(std::move(path));
        }
    }
}

bool register_doc_class(HINSTANCE instance, const wchar_t* name, WNDPROC proc) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_DBLCLKS;
    wc.lpfnWndProc = proc;
    wc.hInstance = instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = name;
    return ::RegisterClassExW(&wc) != 0 || ::GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

struct DocPalette {
    COLORREF modal_bg = RGB(26, 32, 44);
    COLORREF search_fill = RGB(35, 41, 52);
    COLORREF node_card_bg = RGB(45, 55, 72);
    COLORREF node_input_bg = RGB(33, 38, 50);
    COLORREF code_bg = RGB(22, 27, 37);
    COLORREF code_fg = RGB(226, 232, 240);
    COLORREF link_fg = RGB(99, 179, 237);
    COLORREF highlight_bg = RGB(151, 90, 22);
    COLORREF highlight_fg = RGB(255, 255, 255);
    COLORREF fg_primary = RGB(237, 242, 247);
    COLORREF fg_muted = RGB(160, 174, 192);
    COLORREF body_ink = RGB(236, 237, 238);
    COLORREF tag_bg = RGB(36, 44, 58);
    COLORREF tag_fg = RGB(203, 213, 224);
    COLORREF divider = RGB(55, 65, 80);
    COLORREF scrollbar_thumb = RGB(45, 55, 72);
    bool is_light = false;

    static DocPalette from_theme(const EditorShellTheme& t) noexcept {
        DocPalette p{};
        p.is_light = t.is_light;
        p.modal_bg = t.header_bg;
        // Chakra's filled Input: gray.100 in light themes, whiteAlpha.50 over --bg-800 in dark ones.
        p.search_fill = t.is_light ? t.neutral_100 : blend_rgb(t.header_bg, RGB(255, 255, 255), 4, 100);
        p.node_card_bg = t.is_light ? RGB(237, 242, 247) : RGB(45, 55, 72);
        p.node_input_bg = t.is_light ? RGB(255, 255, 255) : RGB(26, 32, 44);
        // Chakra's Code (subtle gray badge): gray.100 on gray.800 in light themes; in dark ones gray.200 text,
        // and its translucent gray.200 fill resolves to a darkened --bg-800.
        p.code_bg = t.is_light ? t.neutral_100 : blend_rgb(t.header_bg, RGB(0, 0, 0), 16, 100);
        p.code_fg = t.is_light ? t.body_ink : t.neutral_200;
        p.link_fg = t.is_light ? RGB(49, 130, 206) : RGB(99, 179, 237);
        p.highlight_bg = t.is_light ? RGB(250, 240, 137) : RGB(151, 90, 22);
        p.highlight_fg = t.is_light ? RGB(26, 32, 44) : RGB(255, 255, 255);
        p.fg_primary = t.fg_000;
        p.fg_muted = t.fg_300;
        // Chakra's body text: whiteAlpha.900 over --bg-800 in dark themes, gray.800 in light ones.
        p.body_ink = t.is_light ? t.body_ink : blend_rgb(t.header_bg, t.body_ink, 92, 100);
        // --custom-tag-bg and --custom-tag-fg.
        p.tag_bg = t.is_light ? t.neutral_200 : t.neutral_750;
        p.tag_fg = t.is_light ? t.neutral_700 : t.neutral_300;
        p.divider = t.divider;
        // The global ::-webkit-scrollbar-thumb: theme 300 in light themes, theme 700 in dark ones, no hover colour.
        p.scrollbar_thumb = t.is_light ? t.neutral_300 : t.neutral_700;
        return p;
    }
};

enum class FontId : uint8_t {
    Regular = 0,
    BoldItalic,
    SmallBold,
    Title,
    H1,
    H1Wide,
    Heading14,
    Heading20,
    Heading36,
    Heading48,
    Bold16,
    Italic16,
    PortCode,
    Regular16,
    LinkHover16,
    TypeTag,
    TypeTagItalic,
    Semibold16,
    Count,
};

enum class DrawOpKind : uint8_t {
    Rect,
    ExampleCard,
    Divider,
    Circle,
    Icon,
    Text,
};

enum class SelectableText : uint8_t { Omit, Include };
enum class PillStyle : uint8_t { Badge, InlineCode, InlineBlockCode, TypeTag, SchemaLink };

struct DrawOp {
    DrawOpKind kind = DrawOpKind::Rect;
    RECT r{};
    int radius = 0;
    COLORREF color = CLR_INVALID;
    COLORREF border = CLR_INVALID;
    FontId font = FontId::Regular;
    UINT align = DT_LEFT;
    std::string text; // icon name for Icon, UTF-8 text for Text
    bool highlight_terms = false;
    bool underline_on_hover = false;
    int hit_id = -1;
    size_t body_text_start = 0;
    size_t body_text_length = 0;
};

enum class HitKind : uint8_t {
    None = 0,
    SchemaLink,
    ExternalLink,
    TooltipOnly,
    ExampleDropdown,
    ExampleCheckbox,
    ExampleTab,
    ExampleStepMinus,
    ExampleStepPlus,
    ExampleSliderTrack,
    ExampleColorSwatch,
    ExampleNumber,
    ExamplePath,
    ExampleText,
    ExampleLinkedInputs,
    ExampleValidity,
    ExampleOptional,
    ExampleSeed,
};

struct DetailFocusKey {
    HitKind kind;
    int input_id;
    int item;

    bool operator==(const DetailFocusKey&) const = default;
};

struct HitTarget {
    RECT r{};
    HitKind kind = HitKind::None;
    std::string target;
    std::wstring tooltip;
    int input_id = -1;
    int option_index = -1;
    double step_delta = 0.0;
    int markdown_link = -1;
    bool skip_tab = false;
    RECT keyboard_rect{};
    std::string link_label{};
    RECT editor_rect{};

    DetailFocusKey focus_key() const noexcept {
        return {kind, input_id, kind == HitKind::ExternalLink ? markdown_link : option_index};
    }
};

struct ListRow {
    bool is_category = false;
    bool is_empty = false;
    int top = 0;
    int height = 0;
    std::string schema_id;
    std::string text;
    std::string icon;
    COLORREF accent = CLR_INVALID;
};

bool is_input_sequenced(const NodeSchema& schema, int input_id) noexcept {
    for (const auto& iter : schema.iterator_inputs) {
        if (std::find(iter.inputs.begin(), iter.inputs.end(), input_id) != iter.inputs.end()) {
            return true;
        }
    }
    return false;
}

int example_linked_group(const NodeSchema& schema, size_t input_index) noexcept {
    if (input_index >= schema.input_to_group_control.size()) return -1;
    const auto group_index = schema.input_to_group_control[input_index];
    return group_index >= 0 && schema.input_group_controls[static_cast<size_t>(group_index)].kind
        == InputGroupControlKind::Linked ? group_index : -1;
}

std::wstring example_link_label(
    const I18nTranslator& translator, const NodeSchema& schema, const InputGroupControlSchema& group, bool linked
) {
    return utf8_to_wide(input_group_button_tip(schema, group, linked, translator));
}

bool is_output_sequenced(const NodeSchema& schema, int output_id) noexcept {
    for (const auto& iter : schema.iterator_outputs) {
        if (std::find(iter.outputs.begin(), iter.outputs.end(), output_id) != iter.outputs.end()) {
            return true;
        }
    }
    return false;
}

bool is_example_input_visible(
    const NodeSchema& schema,
    size_t input_index,
    const JsonValue& input_data
) {
    if (input_index >= schema.input_to_layout_index.size()) return true;
    const int32_t layout_idx = schema.input_to_layout_index[input_index];
    if (layout_idx < 0 || static_cast<size_t>(layout_idx) >= schema.cached_input_layout.size()) {
        return true;
    }
    const auto& layout = schema.cached_input_layout[static_cast<size_t>(layout_idx)];
    for (uint32_t i = 0; i < layout.cond_count; ++i) {
        const size_t cond_idx = static_cast<size_t>(layout.cond_begin + i);
        if (cond_idx >= schema.flattened_conditions.size()) break;
        const auto& fc = schema.flattened_conditions[cond_idx];
        if (!fc.from_conditional_group) continue;
        if (!evaluate_input_condition(fc.condition, schema, input_data, nullptr, 0)) {
            return false;
        }
    }
    return true;
}

SIZE measure_wide_text(HDC dc, HFONT font, std::wstring_view w) {
    SIZE sz{0, 0};
    if (w.empty()) {
        const HGDIOBJ old = ::SelectObject(dc, font);
        TEXTMETRICW tm{};
        if (::GetTextMetricsW(dc, &tm)) sz.cy = tm.tmHeight;
        ::SelectObject(dc, old);
        return sz;
    }
    const HGDIOBJ old = ::SelectObject(dc, font);
    ::GetTextExtentPoint32W(dc, w.data(), static_cast<int>(w.size()), &sz);
    ::SelectObject(dc, old);
    return sz;
}

SIZE measure_utf8_text(HDC dc, HFONT font, std::string_view text) {
    return measure_wide_text(dc, font, utf8_to_wide(text));
}

struct DocGlyphRun {
    HDC dc;
    HGDIOBJ old_font;
    SCRIPT_STRING_ANALYSIS layout = nullptr;

    DocGlyphRun(HDC hdc, HFONT font, std::wstring_view text)
        : dc(hdc), old_font(::SelectObject(dc, font)) {
        if (text.empty() || text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return;
        if (FAILED(::ScriptStringAnalyse(dc, text.data(), static_cast<int>(text.size()), 0, -1,
            SSA_GLYPHS | SSA_FALLBACK | SSA_LINK | SSA_BREAK, 0, nullptr, nullptr, nullptr, nullptr, nullptr,
            &layout)) && layout) {
            ::ScriptStringFree(&layout);
        }
    }
    ~DocGlyphRun() {
        if (layout) ::ScriptStringFree(&layout);
        if (old_font) ::SelectObject(dc, old_font);
    }
    DocGlyphRun(const DocGlyphRun&) = delete;
    DocGlyphRun& operator=(const DocGlyphRun&) = delete;
};

void draw_text_with_highlights(
    HDC dc,
    const RECT& r,
    std::string_view text,
    HFONT font,
    COLORREF fg,
    UINT align,
    const std::vector<std::string>& matched_terms,
    const DocPalette& pal,
    bool apply_highlights,
    bool ellipsis
) {
    if (text.empty() || r.right <= r.left || r.bottom <= r.top) return;
    const HGDIOBJ old_font = ::SelectObject(dc, font);
    ::SetBkMode(dc, TRANSPARENT);
    // Without the ellipsis the text is laid-out document text: it is drawn whole, never shortened or clipped.
    const UINT base_flags = DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | (ellipsis ? DT_END_ELLIPSIS : DT_NOCLIP);

    if (!apply_highlights || matched_terms.empty()) {
        RECT draw_r = r;
        ::SetTextColor(dc, fg);
        const std::wstring w = utf8_to_wide(text);
        ::DrawTextW(dc, w.data(), static_cast<int>(w.size()), &draw_r, align | base_flags);
        ::SelectObject(dc, old_font);
        return;
    }

    const auto spans = split_doc_highlight_spans(text, matched_terms);
    const bool any_hl = std::any_of(spans.begin(), spans.end(),
        [](const DocHighlightSpan& s) { return s.highlighted; });
    if (!any_hl) {
        RECT draw_r = r;
        ::SetTextColor(dc, fg);
        const std::wstring w = utf8_to_wide(text);
        ::DrawTextW(dc, w.data(), static_cast<int>(w.size()), &draw_r, align | base_flags);
        ::SelectObject(dc, old_font);
        return;
    }

    const int saved = ::SaveDC(dc);
    if (ellipsis) ::IntersectClipRect(dc, r.left, r.top, r.right, r.bottom);
    int cur_x = r.left;
    if ((align & DT_CENTER) != 0 || (align & DT_RIGHT) != 0) {
        const std::wstring full = utf8_to_wide(text);
        SIZE total{};
        ::GetTextExtentPoint32W(dc, full.data(), static_cast<int>(full.size()), &total);
        if ((align & DT_CENTER) != 0) cur_x = std::max<int>(r.left, (r.left + r.right - total.cx) / 2);
        else cur_x = std::max<int>(r.left, r.right - total.cx);
    }

    for (const auto& span : spans) {
        if (span.length == 0 || (ellipsis && cur_x >= r.right)) continue;
        const std::wstring seg = utf8_to_wide(text.substr(span.offset, span.length));
        SIZE sz{};
        ::GetTextExtentPoint32W(dc, seg.data(), static_cast<int>(seg.size()), &sz);
        const int seg_right = ellipsis ? std::min<int>(r.right, cur_x + sz.cx) : cur_x + sz.cx;
        RECT seg_r{cur_x, r.top, seg_right, r.bottom};
        if (span.highlighted) {
            const int pad_y = static_cast<int>(std::max<LONG>(0L, ((r.bottom - r.top) - sz.cy) / 2));
            const RECT hl_r{cur_x, r.top + pad_y, seg_right, r.bottom - pad_y};
            draw_rounded_rect(dc, hl_r, 3, pal.highlight_bg);
            ::SetTextColor(dc, pal.highlight_fg);
        } else {
            ::SetTextColor(dc, fg);
        }
        ::DrawTextW(dc, seg.data(), static_cast<int>(seg.size()), &seg_r,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | (ellipsis ? 0u : DT_NOCLIP));
        cur_x += sz.cx;
    }
    ::RestoreDC(dc, saved);
    ::SelectObject(dc, old_font);
}

// Breaks UTF-8 text into word + trailing-space tokens for clean flow wrapping.
std::vector<std::string> split_flow_tokens(std::string_view text) {
    std::vector<std::string> tokens;
    size_t i = 0;
    while (i < text.size()) {
        if (text[i] == '\r') { ++i; continue; }
        if (text[i] == '\n') {
            tokens.emplace_back("\n");
            ++i;
            continue;
        }
        const size_t start = i;
        while (i < text.size() && text[i] != ' ' && text[i] != '\t' && text[i] != '\n' && text[i] != '\r') {
            ++i;
        }
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) {
            ++i;
        }
        if (i > start) {
            tokens.emplace_back(text.substr(start, i - start));
        }
    }
    return tokens;
}

} // namespace

struct NodeDocumentationDialog::Impl {
    ~Impl() { destroy(); }

    HWND owner = nullptr;
    HINSTANCE hinstance = nullptr;
    EditorModalBackdrop backdrop;
    bool have_backdrop = false;
    bool owner_disabled = false;
    HWND modal = nullptr;
    HWND close_button = nullptr;
    HWND search_edit = nullptr;
    HWND example_edit = nullptr;
    HWND example_dropdown_popup = nullptr;
    std::optional<DetailFocusKey> example_dropdown_trigger;
    int example_edit_input = -1;
    int example_edit_owner_input = -1;
    int pressed_example_path = -1;
    bool example_edit_dirty = false;
    RECT presented_example_bounds{};
    std::optional<RECT> presented_example_clip;
    HWND tooltip = nullptr;
    HMODULE common_controls = nullptr;
    TOOLINFOW tool_info{};
    std::wstring tip_text;
    int tip_target_id = -1;
    bool open = false;
    bool popup_open = false;
    bool suppress_search_change = false;
    float scale = 1.0f;
    float editor_scale = 1.0f;
    HWND last_focus = nullptr;
    bool keyboard_focus_visible = false;
    bool close_hovered = false;
    accessibility::Window automation;
    uint64_t automation_view = 0;

    PaneScrollTick fade_tick;
    std::optional<motion::Fade> fade;
    motion::EnterClock enter_clock;
    RECT resting_bounds{};
    float presented_opacity = 1.0f;

    std::vector<std::wstring> private_font_paths;
    bool has_open_sans = false;
    bool has_roboto_mono = false;
    std::array<HFONT, static_cast<size_t>(FontId::Count)> fonts{};
    HFONT presented_search_font = nullptr;
    int presented_search_font_height = 0;
    HFONT presented_example_font = nullptr;
    int presented_example_font_height = 0;
    HBRUSH example_edit_brush = nullptr;
    StockIconPainter icon_painter;
    std::span<const uint8_t> icon_masks;

    EditorShellTheme theme;
    DocPalette pal = DocPalette::from_theme(EditorShellTheme{});
    NoticeCallback notice_cb;
    PathPickerCallback path_picker_cb;

    std::shared_ptr<const SchemaCatalog> catalog;
    DocSearchIndex search_index;
    DocSearchResult search_result;
    std::string search_query;
    std::string selected_schema_id;

    // Isolated live interactive state for the currently displayed NodeExample card.
    JsonValue example_input_data = JsonValue::make_object();
    std::string example_schema_id;
    DocNodePreview example_preview;
    DocPreviewPainter example_painter;
    const FontAtlas* canvas_font = nullptr;
    const UiChromeState* canvas_chrome = nullptr;
    EditorShell* editor_shell = nullptr;
    POINT example_origin{};
    struct ResizeDrag { NodeWidgetResizeHit hit; POINT start; };
    std::optional<ResizeDrag> example_resize;
    std::optional<std::string> example_invalid_reason;
    std::optional<AxKey> pressed_example_button;
    std::string image_unavailable_caption = "Image not available.";
    I18nTranslator translator;

    // Left pane layout & scroll state.
    std::vector<ListRow> list_rows;
    int list_content_h = 0;
    int list_scroll = 0;
    int list_hover_row = -1;
    int list_thumb_grab = -1;
    PaneWheelScroll list_wheel_scroll;

    // Right detail pane pre-laid-out scene & scroll state.
    std::vector<DrawOp> detail_ops;
    std::vector<HitTarget> detail_hits;
    int markdown_link_count = 0;
    std::optional<DetailFocusKey> detail_focus;
    std::optional<DetailFocusKey> detail_space_press;
    SimpleSelectTypeAhead select_type_ahead;
    std::wstring detail_text;
    int detail_text_breaks = 0;
    std::optional<std::pair<size_t, size_t>> detail_selection;
    struct DetailSelectionDrag {
        POINT origin;
        POINT pointer;
    };
    std::optional<DetailSelectionDrag> detail_selection_drag;
    bool detail_selection_scroll_timer = false;
    int detail_content_h = 0;
    int detail_scroll = 0;
    int detail_hover_hit = -1;
    int detail_press_hit = -1;
    int detail_thumb_grab = -1;
    PaneWheelScroll detail_wheel_scroll;
    int slider_drag_input_id = -1;
    RECT slider_drag_track{};
    std::optional<double> slider_drag_draft;
    bool detail_dirty = true;
    int last_detail_width = 0;
    int last_owner_dip_width = 0;

    // The search clear affordance is owner drawn in the modal.
    int chrome_hover = -1;
    int chrome_press = -1;

    int modal_w = 0;
    int modal_h = 0;

    int dip(float v) const noexcept { return scale_px(v, scale); }
    HFONT get_font(FontId id) const noexcept { return fonts[static_cast<size_t>(id)]; }
    HFONT detail_text_font(const DrawOp& op) const noexcept {
        // Only the body-size link text has an underlined twin with the same metrics; other fonts keep theirs.
        if (op.underline_on_hover && op.font == FontId::Regular16 && op.hit_id >= 0 && op.hit_id == detail_hover_hit) {
            return get_font(FontId::LinkHover16);
        }
        return get_font(op.font);
    }

    // ModalHeader: 16px vertical padding around the 20px title's 30px line.
    int header_h() const noexcept { return dip(16.0f + 30.0f + 16.0f); }
    int left_pane_w() const noexcept {
        return std::min(dip(256.0f), std::max(dip(180.0f), modal_w / 3));
    }
    int search_bar_h() const noexcept { return dip(40.0f); }
    int list_top() const noexcept { return header_h() + search_bar_h(); }
    RECT list_viewport() const noexcept {
        return {0, list_top(), left_pane_w(), modal_h};
    }
    int list_viewport_h() const noexcept { return std::max(0, modal_h - list_top()); }
    int list_max_scroll() const noexcept { return std::max(0, list_content_h - list_viewport_h()); }

    RECT detail_viewport() const noexcept {
        return {left_pane_w() + 1, header_h(), modal_w, modal_h};
    }
    int detail_viewport_h() const noexcept { return std::max(0, modal_h - header_h()); }
    int detail_max_scroll() const noexcept { return std::max(0, detail_content_h - detail_viewport_h()); }

    RECT close_button_rect() const noexcept {
        const int sz = dip(32.0f);
        return make_rect(modal_w - dip(12.0f) - sz, dip(8.0f), sz, sz);
    }

    // The stock search field spans the list up to its scrollbar track.
    RECT search_field_rect() const noexcept {
        return {0, header_h(), left_pane_w() - dip(9.0f), header_h() + search_bar_h()};
    }
    COLORREF search_field_fill() const noexcept {
        return ::GetFocus() == search_edit ? pal.modal_bg : pal.search_fill;
    }

    RECT search_edit_rect() const noexcept {
        // Text starts after the 2px border and the 40px left element; the clear element takes 40px on the right,
        // otherwise the Input's 16px padding.
        const RECT field = search_field_rect();
        const int edit_x = field.left + dip(2.0f + 40.0f);
        const int right = field.right - dip(search_query.empty() ? 2.0f + 16.0f : 2.0f + 40.0f);
        const int height = dip(22.0f);
        const int top = field.top + (search_bar_h() - height) / 2;
        return make_rect(edit_x, top, std::max(1, right - edit_x), height);
    }

    ModalShadow modal_shadow() const noexcept {
        return {pal.is_light, static_cast<unsigned>(std::lround(96.0f * scale))};
    }

    POINT screen_point(POINT point) const noexcept {
        ::ClientToScreen(modal, &point);
        return point;
    }

    bool closing() const noexcept { return fade && fade->exiting; }

    RECT search_clear_rect() const noexcept {
        if (search_query.empty()) return {};
        const RECT field = search_field_rect();
        return {field.right - search_bar_h(), field.top, field.right, field.bottom};
    }

    RECT list_scroll_track() const noexcept {
        const int w = dip(9.0f);
        return {left_pane_w() - w, list_top(), left_pane_w(), modal_h};
    }

    RECT list_scroll_thumb() const noexcept {
        const RECT track = list_scroll_track();
        const int vis = track.bottom - track.top;
        const int max_s = list_max_scroll();
        if (vis <= 0 || max_s <= 0 || list_content_h <= 0) return {};
        const int thumb = std::min(vis, std::max(dip(24.0f),
            static_cast<int>(static_cast<double>(vis) * vis / list_content_h)));
        const int top = track.top + static_cast<int>(static_cast<double>(vis - thumb) * list_scroll / max_s);
        return {track.left, top, track.right, top + thumb};
    }

    RECT detail_scroll_track() const noexcept {
        // The stock scroll area sits inside the modal body's 16px horizontal and 8px vertical padding.
        const int w = dip(9.0f);
        return {modal_w - dip(16.0f) - w, header_h() + dip(8.0f), modal_w - dip(16.0f), modal_h - dip(8.0f)};
    }

    RECT detail_scroll_thumb() const noexcept {
        const RECT track = detail_scroll_track();
        const int vis = track.bottom - track.top;
        const int max_s = detail_max_scroll();
        if (vis <= 0 || max_s <= 0 || detail_content_h <= 0) return {};
        const int thumb = std::min(vis, std::max(dip(28.0f),
            static_cast<int>(static_cast<double>(vis) * vis / detail_content_h)));
        const int top = track.top + static_cast<int>(static_cast<double>(vis - thumb) * detail_scroll / max_s);
        return {track.left, top, track.right, top + thumb};
    }

    void invalidate() const {
        if (modal && open) ::InvalidateRect(modal, nullptr, FALSE);
    }

    void cancel_wheel_scrolls() noexcept {
        list_wheel_scroll.cancel();
        detail_wheel_scroll.cancel();
    }

    void separate_body_text(int breaks = 1) noexcept {
        detail_text_breaks = std::max(detail_text_breaks, breaks);
    }

    void append_body_text(DrawOp& op, std::wstring_view text) {
        if (!detail_text.empty()) detail_text.append(static_cast<size_t>(detail_text_breaks), L'\n');
        detail_text_breaks = 0;
        op.body_text_start = detail_text.size();
        op.body_text_length = text.size();
        detail_text.append(text);
    }

    void space_between_body_labels() {
        if (!detail_text.empty() && detail_text_breaks == 0 && detail_text.back() != L' ') {
            detail_text.push_back(L' ');
        }
    }

    void end_detail_selection_drag(bool release_capture = false) noexcept {
        const bool was_dragging = std::exchange(detail_selection_drag, std::nullopt).has_value();
        if (std::exchange(detail_selection_scroll_timer, false) && modal) {
            ::KillTimer(modal, kDocSelectionScrollTimer);
        }
        if (was_dragging && release_capture && ::GetCapture() == modal) ::ReleaseCapture();
    }

    void clear_detail_selection() noexcept {
        if (std::exchange(detail_selection, std::nullopt)) invalidate();
        end_detail_selection_drag(true);
    }

    bool needs_detail_layout() const noexcept {
        const auto vp = detail_viewport();
        return detail_dirty || last_detail_width != vp.right - vp.left;
    }

    void ensure_detail_layout() {
        if (!needs_detail_layout()) return;
        if (const HDC dc = ::GetDC(modal)) {
            rebuild_detail_layout(dc);
            ::ReleaseDC(modal, dc);
        }
    }

    void copy_detail_selection() {
        ensure_detail_layout();
        if (!detail_selection || detail_selection->first == detail_selection->second) return;
        const auto [start, end] = std::minmax(detail_selection->first, detail_selection->second);
        const auto text = std::wstring_view(detail_text).substr(start, end - start);
        std::wstring windows_text;
        windows_text.reserve(text.size());
        for (const auto ch : text) {
            if (ch == L'\n' && (windows_text.empty() || windows_text.back() != L'\r')) {
                windows_text.push_back(L'\r');
            }
            windows_text.push_back(ch);
        }
        if (!write_clipboard_text(modal, windows_text) && notice_cb) {
            notice_cb("Could not copy the documentation selection.", true);
        }
    }

    void recreate_fonts() {
        const HFONT old_regular = fonts[static_cast<size_t>(FontId::Regular)];
        for (size_t i = 0; i < fonts.size(); ++i) {
            if (i != static_cast<size_t>(FontId::Regular) && fonts[i]) {
                ::DeleteObject(fonts[i]);
                fonts[i] = nullptr;
            }
        }
        const bool os = has_open_sans;
        const bool rm = has_roboto_mono;
        fonts[static_cast<size_t>(FontId::Regular)]    = create_doc_font(dip(14.5f), FW_NORMAL, false, false, os, rm);
        fonts[static_cast<size_t>(FontId::BoldItalic)] = create_doc_font(dip(16.0f), FW_BOLD,   true,  false, os, rm);
        fonts[static_cast<size_t>(FontId::SmallBold)]  = create_doc_font(dip(12.5f), FW_BOLD,   false, false, os, rm);
        // ModalHeader: 20px semibold.
        fonts[static_cast<size_t>(FontId::Title)]      = create_doc_font(dip(20.0f), FW_SEMIBOLD, false, false, os, rm);
        fonts[static_cast<size_t>(FontId::H1)]         = create_doc_font(dip(24.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::H1Wide)]     = create_doc_font(dip(30.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Heading14)]  = create_doc_font(dip(14.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Heading20)]  = create_doc_font(dip(20.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Heading36)]  = create_doc_font(dip(36.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Heading48)]  = create_doc_font(dip(48.0f), FW_BOLD,   false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Bold16)] =
            create_doc_font(dip(kNodeTitleTextSize), FW_BOLD, false, false, os, rm);
        fonts[static_cast<size_t>(FontId::Italic16)] =
            create_doc_font(dip(16.0f), FW_NORMAL, true, false, os, rm);
        // Chakra's Code uses the theme's `mono` stack, which the stock theme leaves at Chakra's default
        // (SFMono-Regular, Menlo, Monaco, Consolas, ...): Consolas on Windows, not the bundled Roboto Mono.
        fonts[static_cast<size_t>(FontId::PortCode)] =
            create_doc_font(dip(14.0f), FW_NORMAL, false, true, os, false);
        fonts[static_cast<size_t>(FontId::Regular16)] =
            create_doc_font(dip(16.0f), FW_NORMAL, false, false, os, rm);
        fonts[static_cast<size_t>(FontId::LinkHover16)] =
            create_doc_font(dip(16.0f), FW_NORMAL, false, false, os, rm, true);
        // Chakra's Tag is medium weight; the documentation's TypeTags use the CSS "small" size (13px).
        fonts[static_cast<size_t>(FontId::TypeTag)] = create_doc_font(dip(13.0f), FW_MEDIUM, false, false, os, rm);
        fonts[static_cast<size_t>(FontId::TypeTagItalic)] = create_doc_font(dip(13.0f), FW_MEDIUM, true, false, os, rm);
        fonts[static_cast<size_t>(FontId::Semibold16)] = create_doc_font(dip(16.0f), FW_SEMIBOLD, false, false, os, rm);
        if (search_edit) {
            ::SendMessageW(search_edit, WM_SETFONT,
                reinterpret_cast<WPARAM>(fonts[static_cast<size_t>(FontId::Regular)]), FALSE);
        }
        if (presented_search_font) ::DeleteObject(std::exchange(presented_search_font, nullptr));
        presented_search_font_height = 0;
        if (old_regular) ::DeleteObject(old_regular);
        detail_dirty = true;
    }

    void recreate_brushes() {
        if (const HBRUSH b = ::CreateSolidBrush(pal.node_input_bg)) {
            if (const HBRUSH old = std::exchange(example_edit_brush, b)) ::DeleteObject(old);
        }
    }

    void create_tooltip() {
        if (tooltip || !modal) return;
        common_controls = ::LoadLibraryExW(L"comctl32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!common_controls) return;
        using InitControls = BOOL (WINAPI*)(const INITCOMMONCONTROLSEX*);
        const auto init = reinterpret_cast<InitControls>(
            ::GetProcAddress(common_controls, "InitCommonControlsEx"));
        INITCOMMONCONTROLSEX icc{sizeof(icc), ICC_WIN95_CLASSES};
        if (!init || !init(&icc)) return;
        tooltip = ::CreateWindowExW(
            WS_EX_TOOLWINDOW, TOOLTIPS_CLASSW, nullptr,
            WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX,
            0, 0, 0, 0, modal, nullptr, nullptr, nullptr
        );
        if (!tooltip) return;
        tool_info = {};
        tool_info.cbSize = sizeof(tool_info);
        tool_info.uFlags = TTF_TRACK | TTF_ABSOLUTE;
        tool_info.hwnd = modal;
        tool_info.uId = 1;
        tool_info.lpszText = const_cast<wchar_t*>(L"");
        ::SendMessageW(tooltip, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&tool_info));
        ::SendMessageW(tooltip, TTM_SETMAXTIPWIDTH, 0, dip(340.0f));
    }

    void hide_tooltip() noexcept {
        if (modal) ::KillTimer(modal, kDocTipTimer);
        if (tooltip) {
            ::SendMessageW(tooltip, TTM_TRACKACTIVATE, FALSE, reinterpret_cast<LPARAM>(&tool_info));
        }
        tip_target_id = -1;
    }

    void schedule_tooltip(int id, UINT delay = 420) {
        if (!tooltip || !modal) return;
        if (id == tip_target_id) return;
        hide_tooltip();
        tip_target_id = id;
        if (id >= 0) {
            ::SetTimer(modal, kDocTipTimer, delay, nullptr);
        }
    }

    void show_tooltip() {
        if (!tooltip || !modal || tip_target_id < 0) return;
        ::KillTimer(modal, kDocTipTimer);
        RECT anchor{};
        tip_text.clear();
        if (tip_target_id == 100001) {
            anchor = search_clear_rect();
            tip_text = L"Clear search";
        } else if (static_cast<size_t>(tip_target_id) < detail_hits.size()) {
            const auto& h = detail_hits[static_cast<size_t>(tip_target_id)];
            if (!h.tooltip.empty()) {
                tip_text = h.tooltip;
                const RECT vp = detail_viewport();
                anchor = {
                    vp.left + h.r.left,
                    vp.top + h.r.top - detail_scroll,
                    vp.left + h.r.right,
                    vp.top + h.r.bottom - detail_scroll
                };
            }
        }
        if (tip_text.empty() || ::IsRectEmpty(&anchor)) return;
        const POINT pt = screen_point({anchor.left, anchor.bottom + dip(6.0f)});
        tool_info.lpszText = tip_text.data();
        ::SendMessageW(tooltip, TTM_UPDATETIPTEXTW, 0, reinterpret_cast<LPARAM>(&tool_info));
        ::SendMessageW(tooltip, TTM_TRACKPOSITION, 0, MAKELPARAM(pt.x, pt.y));
        ::SendMessageW(tooltip, TTM_TRACKACTIVATE, TRUE, reinterpret_cast<LPARAM>(&tool_info));
    }

    bool ensure_windows(HWND host, HINSTANCE inst) {
        if (modal && ::IsWindow(modal)) return true;
        owner = host;
        hinstance = inst;
        if (!register_doc_class(inst, kModalClass, modal_proc)) {
            return false;
        }
        scale = editor_scale;

        modal = ::CreateWindowExW(
            0,
            kModalClass, L"Node Documentation",
            WS_POPUP | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
            0, 0, 0, 0,
            host, nullptr, inst, this
        );
        if (!modal) {
            destroy();
            return false;
        }
        close_button = ::CreateWindowExW(
            0, L"BUTTON", L"Close", WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_OWNERDRAW,
            0, 0, 0, 0, modal,
            reinterpret_cast<HMENU>(static_cast<UINT_PTR>(kDocCloseButtonId)), inst, nullptr
        );
        if (!close_button) {
            destroy();
            return false;
        }
        ::SetWindowSubclass(close_button, close_button_proc, 1u, reinterpret_cast<DWORD_PTR>(this));

        search_edit = ::CreateWindowExW(
            0, L"EDIT", L"",
            WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
            0, 0, 0, 0,
            modal, reinterpret_cast<HMENU>(static_cast<UINT_PTR>(kDocSearchEditId)),
            inst, nullptr
        );
        if (!search_edit) {
            destroy();
            return false;
        }
        accessibility::set_native_name(search_edit, kSearchPrompt);

        icon_masks = load_stock_icon_masks(inst);
        register_doc_private_fonts(private_font_paths, has_open_sans, has_roboto_mono);
        pal = DocPalette::from_theme(theme);
        recreate_brushes();
        recreate_fonts();
        ::SendMessageW(search_edit, EM_SETLIMITTEXT, 256, 0);
        // search_edit_proc paints the placeholder in Chakra's placeholder colour.
        if (!::SetWindowSubclass(search_edit, search_edit_proc, 1u, reinterpret_cast<DWORD_PTR>(this))) {
            destroy();
            return false;
        }
        ::SendMessageW(search_edit, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
        create_tooltip();

        if (!search_query.empty()) {
            suppress_search_change = true;
            const std::wstring wq = utf8_to_wide(search_query);
            ::SetWindowTextW(search_edit, wq.c_str());
            suppress_search_change = false;
        }
        return true;
    }

    void destroy() noexcept {
        finish_close();
        cancel_wheel_scrolls();
        clear_detail_selection();
        open = false;
        popup_open = false;
        hide_tooltip();
        if (tooltip && ::IsWindow(tooltip)) ::DestroyWindow(tooltip);
        tooltip = nullptr;
        if (search_edit) accessibility::set_native_name(search_edit, nullptr);
        discard_example_edit();
        if (modal && ::IsWindow(modal)) ::DestroyWindow(modal);
        modal = nullptr;
        close_button = nullptr;
        search_edit = nullptr;
        pressed_example_path = -1;
        last_focus = nullptr;
        if (common_controls) ::FreeLibrary(std::exchange(common_controls, nullptr));
        for (HFONT& f : fonts) {
            if (f) ::DeleteObject(std::exchange(f, nullptr));
        }
        if (presented_search_font) ::DeleteObject(std::exchange(presented_search_font, nullptr));
        presented_search_font_height = 0;
        if (presented_example_font) ::DeleteObject(std::exchange(presented_example_font, nullptr));
        presented_example_font_height = 0;
        for (const auto& path : private_font_paths) {
            ::RemoveFontResourceExW(path.c_str(), FR_PRIVATE, nullptr);
        }
        private_font_paths.clear();
        has_open_sans = false;
        has_roboto_mono = false;
        if (example_edit_brush) ::DeleteObject(std::exchange(example_edit_brush, nullptr));
        icon_painter.reset();
        icon_masks = {};
    }

    void apply_edit_font(HWND edit, int layout_height, HFONT& owned, int& applied_height) {
        const int height = std::max(1, layout_height);
        if (height == applied_height) return;
        const HFONT font = create_doc_font(height, FW_NORMAL, false, false, has_open_sans, has_roboto_mono);
        if (!font) return;
        ::SendMessageW(edit, WM_SETFONT, reinterpret_cast<WPARAM>(font), FALSE);
        ::SendMessageW(edit, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
        if (const HFONT old = std::exchange(owned, font)) ::DeleteObject(old);
        applied_height = height;
        ::InvalidateRect(edit, nullptr, FALSE);
    }

    void position_controls() {
        const auto position = [](HWND ctrl, RECT rect) {
            ::SetWindowPos(ctrl, nullptr, rect.left, rect.top,
                rect.right - rect.left, rect.bottom - rect.top, SWP_NOZORDER | SWP_NOACTIVATE);
        };
        position(close_button, close_button_rect());
        position(search_edit, search_edit_rect());
        // The stock md Input's 16px text, which its placeholder shares.
        apply_edit_font(search_edit, dip(16.0f), presented_search_font, presented_search_font_height);
        position_example_edit();
        reposition_inline_dropdown_popup(example_dropdown_popup);
    }

    bool place_modal() {
        if (!modal || ::IsRectEmpty(&resting_bounds)) return false;
        const RECT& next = resting_bounds;
        RECT current{};
        if (!::GetWindowRect(modal, &current) || !::EqualRect(&next, &current)) {
            if (!::SetWindowPos(modal, nullptr, next.left, next.top, next.right - next.left,
                next.bottom - next.top, SWP_NOZORDER | SWP_NOACTIVATE)) return false;
            round_editor_modal_window(modal, static_cast<UINT>(scale_px(96.0f, scale)));
            invalidate();
        }
        position_controls();
        return true;
    }

    bool restore_modal_presentation() {
        fade_tick.stop();
        fade.reset();
        presented_opacity = 1.0f;
        return motion::restore_opacity(modal, backdrop);
    }

    bool apply_modal_presentation(float opacity) {
        if (!motion::apply_opacity(modal, backdrop, opacity)) return false;
        presented_opacity = opacity;
        return true;
    }

    bool begin_fade(bool exiting) {
        const float opacity = motion::start_opacity(exiting, presented_opacity);
        if ((exiting && opacity == 0.0f) || !motion::set_layered(modal, true) || !apply_modal_presentation(opacity)) {
            return false;
        }
        if (!exiting) {
            motion::present_first_frame(modal);
            enter_clock.paint_finished();
        }
        if (!fade_tick.start(modal, kDocModalFadeTimer)) return false;
        fade = motion::Fade{motion::Clock::now(), opacity, exiting};
        return true;
    }

    void advance_fade() {
        if (!fade || !fade_tick.consume()) return;
        if (!fade->exiting && enter_clock.start(*fade, "Node documentation")) {
            if (!fade_tick.request() && !restore_modal_presentation()) finish_close();
            return;
        }
        const bool exiting = fade->exiting;
        const auto current = motion::sample(*fade, motion::Clock::now());
        if (!current.finished) {
            if (apply_modal_presentation(current.opacity) && fade_tick.request()) return;
        }
        if (exiting || !restore_modal_presentation()) finish_close();
    }

    bool sync_owner_bounds(bool reveal = true) {
        if (!open || !owner || !modal) return false;
        if (!::IsWindow(owner) || !::IsWindowVisible(owner) || ::IsIconic(owner)) {
            cancel_wheel_scrolls();
            end_detail_selection_drag(true);
            if (closing() || (fade && !restore_modal_presentation())) {
                finish_close();
                return false;
            }
            ::ShowWindow(modal, SW_HIDE);
            backdrop.sync_bounds(owner, modal);
            return false;
        }
        if (editor_scale != scale) {
            cancel_wheel_scrolls();
            const float ratio = editor_scale / scale;
            list_scroll = static_cast<int>(std::lround(static_cast<float>(list_scroll) * ratio));
            detail_scroll = static_cast<int>(std::lround(static_cast<float>(detail_scroll) * ratio));
            scale = editor_scale;
            recreate_fonts();
            if (tooltip) ::SendMessageW(tooltip, TTM_SETMAXTIPWIDTH, 0, dip(340.0f));
            rebuild_list_rows();
            detail_dirty = true;
        }

        const RECT client = editor_content_client_rect(owner);
        const int cw = std::max(0, static_cast<int>(client.right - client.left));
        const int ch = std::max(0, static_cast<int>(client.bottom - client.top));
        if (cw <= 0 || ch <= 0) {
            cancel_wheel_scrolls();
            return false;
        }

        POINT origin{client.left, client.top};
        ::ClientToScreen(owner, &origin);

        // Exact stock calc(100% - 7.5rem) centered (60 DIP per side -> [60, 60, 1480, 880] at 1600x1000 DIP).
        const int margin_x = std::min(dip(60.0f), std::max(dip(16.0f), (cw - dip(640.0f)) / 2));
        const int margin_y = std::min(dip(60.0f), std::max(dip(16.0f), (ch - dip(480.0f)) / 2));
        const int mx = origin.x + std::max(0, margin_x);
        const int my = origin.y + std::max(0, margin_y);
        const int mw = std::max(1, cw - 2 * std::max(0, margin_x));
        const int mh = std::max(1, ch - 2 * std::max(0, margin_y));

        const int owner_dip_w = static_cast<int>(std::lround(static_cast<float>(cw) / scale));
        const bool list_h_changed = (mh != modal_h);
        const bool detail_layout_changed =
            (mw != modal_w || mh != modal_h || (owner_dip_w >= 1200) != (last_owner_dip_width >= 1200));
        const bool size_changed = (mw != modal_w || mh != modal_h || owner_dip_w != last_owner_dip_width);
        modal_w = mw;
        modal_h = mh;
        last_owner_dip_width = owner_dip_w;

        resting_bounds = make_rect(mx, my, mw, mh);
        if (!place_modal()) return false;
        if (size_changed) {
            if (list_h_changed) list_wheel_scroll.cancel();
            if (detail_layout_changed) detail_wheel_scroll.cancel();
            list_scroll = std::clamp(list_scroll, 0, list_max_scroll());
            detail_dirty = true;
        }
        if (reveal) {
            if (have_backdrop) {
                (void)backdrop.set_shadow(modal_shadow());
                backdrop.sync_bounds(owner, modal);
            }
            ::ShowWindow(modal, SW_SHOWNA);
        }
        invalidate();
        return true;
    }

    void set_search_query_text(const std::string& next_query) {
        if (search_query == next_query) return;
        search_query = next_query;
        if (search_edit && ::IsWindow(search_edit)) {
            suppress_search_change = true;
            const std::wstring wq = utf8_to_wide(search_query);
            ::SetWindowTextW(search_edit, wq.c_str());
            suppress_search_change = false;
            position_controls();
        }
        refresh_search_results(false);
    }

    void rebuild_list_rows() {
        list_wheel_scroll.cancel();
        list_rows.clear();
        list_content_h = dip(6.0f);
        list_hover_row = -1;

        if (!catalog || catalog->empty()) {
            list_rows.push_back({false, true, list_content_h, dip(48.0f), {},
                "Waiting for the node catalog...", {}, pal.fg_muted});
            list_content_h += dip(48.0f);
            list_scroll = 0;
            return;
        }

        if (search_result.categories.empty()) {
            list_rows.push_back({false, true, list_content_h, dip(48.0f), {},
                translator.translate("nodeDocumentation.nodesList.noNodesFound", "No nodes found"), {}, pal.fg_muted});
            list_content_h += dip(48.0f);
            list_scroll = 0;
            return;
        }

        // Stock rows: a category header has 16px top and 8px other padding around a 24px line,
        // a node row 8px padding around it; each ends in a 1px divider and the rows touch.
        list_content_h = 0;
        const int category_h = dip(16.0f + 24.0f + 8.0f) + 1;
        const int node_h = dip(8.0f + 24.0f + 8.0f) + 1;
        for (const auto& cat : search_result.categories) {
            const COLORREF cat_accent = rgb_from_floats(cat.accent_r, cat.accent_g, cat.accent_b);
            list_rows.push_back({true, false, list_content_h, category_h, cat.category_id,
                cat.name, cat.icon, cat_accent});
            list_content_h += category_h;
            for (const auto& node : cat.nodes) {
                list_rows.push_back({false, false, list_content_h, node_h, node.schema_id,
                    node.name, node.icon, cat_accent});
                list_content_h += node_h;
            }
        }
        list_scroll = std::clamp(list_scroll, 0, list_max_scroll());
    }

    bool is_schema_in_results(std::string_view schema_id) const noexcept {
        for (const auto& r : list_rows) {
            if (!r.is_category && !r.is_empty && r.schema_id == schema_id) return true;
        }
        return false;
    }

    void scroll_selected_node_into_view(bool center_if_outside) {
        list_wheel_scroll.cancel();
        if (selected_schema_id.empty()) return;
        const int vis = list_viewport_h();
        if (vis <= 0) return;
        for (const auto& r : list_rows) {
            if (r.is_category || r.is_empty || r.schema_id != selected_schema_id) continue;
            if (r.top < list_scroll || r.top + r.height > list_scroll + vis) {
                if (center_if_outside) {
                    list_scroll = std::clamp(r.top - (vis - r.height) / 2, 0, list_max_scroll());
                } else if (r.top < list_scroll) {
                    list_scroll = std::clamp(r.top - dip(4.0f), 0, list_max_scroll());
                } else {
                    list_scroll = std::clamp(r.top + r.height - vis + dip(4.0f), 0, list_max_scroll());
                }
            }
            break;
        }
    }

    void clear_example_slider_drag() noexcept {
        slider_drag_input_id = -1;
        slider_drag_track = {};
        slider_drag_draft.reset();
    }

    void reset_example_data_for_selected() {
        example_schema_id = selected_schema_id;
        example_preview.reset();
        example_resize.reset();
        example_invalid_reason.reset();
        pressed_example_button.reset();
        clear_example_slider_drag();
        if (catalog) {
            if (const NodeSchema* s = catalog->find(selected_schema_id)) {
                example_input_data = build_default_input_data(*s);
                return;
            }
        }
        example_input_data = JsonValue::make_object();
    }

    void select_schema(std::string_view schema_id, bool ensure_visible_in_list) {
        if (schema_id.empty()) return;
        const bool changed = (selected_schema_id != schema_id);
        if (changed) {
            cancel_example_path_press();
            finish_example_edit(true);
            discard_example_edit();
            ++automation_view;
        }
        selected_schema_id = std::string(schema_id);
        if (ensure_visible_in_list && !search_query.empty() && !is_schema_in_results(selected_schema_id)) {
            set_search_query_text("");
        }
        if (changed || example_schema_id != selected_schema_id) {
            detail_wheel_scroll.cancel();
            set_detail_focus(std::nullopt);
            clear_detail_selection();
            reset_example_data_for_selected();
            detail_scroll = 0;
            detail_hover_hit = -1;
            detail_press_hit = -1;
            hide_tooltip();
            detail_dirty = true;
            automation.structure_changed();
        }
        scroll_selected_node_into_view(true);
        invalidate();
    }

    void refresh_search_results(bool auto_select_top_on_query) {
        if (catalog && !catalog->empty()) {
            if (search_index.catalog_generation() != catalog->generation() || search_index.empty()) {
                search_index.rebuild(*catalog);
            }
            search_result = search_index.search(*catalog, search_query);
        } else {
            search_result = {};
        }
        rebuild_list_rows();

        // Stock NodeDocumentationModal.tsx behavior:
        // - When searching and current selection is not among matches (or user typed a query),
        //   select the highest scoring node so searching "Gaussian Blur" immediately shows it.
        // - If selection is empty or absent from catalog, select the first available node.
        if (auto_select_top_on_query && !search_query.empty() && !search_result.highest_score_schema_id.empty()) {
            select_schema(search_result.highest_score_schema_id, false);
            return;
        }
        const bool exists_in_catalog = catalog && catalog->find(selected_schema_id) != nullptr;
        if (!exists_in_catalog || (!search_query.empty() && !is_schema_in_results(selected_schema_id))) {
            if (!search_result.highest_score_schema_id.empty()) {
                select_schema(search_result.highest_score_schema_id, false);
                return;
            }
        }
        detail_dirty = true;
        scroll_selected_node_into_view(true);
        invalidate();
    }

    // -----------------------------------------------------------------------
    // Rich Flow Layout Builder for SingleNodeInfo + NodeExample
    // -----------------------------------------------------------------------
    struct FlowLayout {
        Impl& self;
        HDC dc;
        int x_start = 0;
        int x_max = 0;
        int x = 0;
        int y = 0;
        int line_h = 0;
        int text_line_height = 0; // Explicit CSS line box, independent of GDI font metrics.
        size_t line_ops_begin = 0;
        size_t line_hits_begin = 0;

        void begin(int start_x, int start_y, int max_x, int body_breaks = 1) {
            self.separate_body_text(body_breaks);
            x_start = start_x;
            x_max = std::max(start_x + 40, max_x);
            x = start_x;
            y = start_y;
            line_h = 0;
            text_line_height = 0;
            line_ops_begin = self.detail_ops.size();
            line_hits_begin = self.detail_hits.size();
        }

        void finish_line(int extra_gap = 0) {
            const int h = line_h > 0 ? line_h : 0;
            if (h > 0) {
                for (size_t i = line_ops_begin; i < self.detail_ops.size(); ++i) {
                    auto& op = self.detail_ops[i];
                    const int op_h = op.r.bottom - op.r.top;
                    if (op_h < h) {
                        const int dy = (h - op_h) / 2;
                        op.r.top += dy;
                        op.r.bottom += dy;
                    }
                }
                for (size_t i = line_hits_begin; i < self.detail_hits.size(); ++i) {
                    auto& ht = self.detail_hits[i];
                    const int ht_h = ht.r.bottom - ht.r.top;
                    if (ht_h < h) {
                        const int dy = (h - ht_h) / 2;
                        ht.r.top += dy;
                        ht.r.bottom += dy;
                    }
                }
                y += h + extra_gap;
            } else if (extra_gap > 0) {
                y += extra_gap;
            }
            x = x_start;
            line_h = 0;
            line_ops_begin = self.detail_ops.size();
            line_hits_begin = self.detail_hits.size();
        }

        void ensure_fit(int w) {
            if (x > x_start && x + w > x_max) {
                finish_line(text_line_height > 0 ? 0 : self.dip(3.0f));
            }
        }

        void emit_port_colors(std::span<const uint32_t> colors) {
            const int dot = self.dip(8.0f);
            const int gap = self.dip(8.0f);
            for (const uint32_t color : colors) {
                ensure_fit(dot + gap);
                if (x > x_start) x += gap;
                DrawOp op{};
                op.kind = DrawOpKind::Circle;
                op.r = make_rect(x, y, dot, dot);
                op.color = rgb_from_hex(color);
                self.detail_ops.push_back(std::move(op));
                x += dot;
                line_h = std::max(line_h, text_line_height);
            }
        }

        void emit_text(
            std::string_view text,
            FontId font_id,
            COLORREF color,
            bool highlight_terms = false,
            HitKind hit_kind = HitKind::None,
            std::string_view hit_target = {},
            std::wstring_view tooltip = {},
            bool underline_on_hover = false,
            SelectableText selectable = SelectableText::Include
        ) {
            const HFONT f = self.get_font(font_id);
            const auto tokens = split_flow_tokens(text);
            const int link = hit_kind == HitKind::ExternalLink ? self.markdown_link_count++ : -1;
            bool link_continuation = false;
            for (const auto& tok : tokens) {
                if (tok == "\n") {
                    finish_line(self.dip(4.0f));
                    if (selectable == SelectableText::Include && !self.detail_text.empty()) {
                        self.detail_text.push_back(L'\n');
                    }
                    continue;
                }
                const auto wide = utf8_to_wide(tok);
                const SIZE sz = measure_wide_text(dc, f, wide);
                const int w = std::max(1, static_cast<int>(sz.cx));
                const int h = text_line_height > 0 ? text_line_height
                    : std::max(self.dip(20.0f), static_cast<int>(sz.cy) + self.dip(2.0f));
                // A word's trailing spaces hang past the line's end, as in CSS, so only the word must fit.
                const size_t word_end = wide.find_last_not_of(L" \t");
                ensure_fit(word_end == std::wstring::npos || word_end + 1 == wide.size() ? w
                    : std::max(1, static_cast<int>(measure_wide_text(dc, f, std::wstring_view(wide).substr(0, word_end + 1)).cx)));
                // The token keeps the width it was measured with, so its drawing never ellipsizes or clips it;
                // a hanging trailing space only reaches past the line's end.
                int hit_id = -1;
                if (hit_kind != HitKind::None) {
                    hit_id = static_cast<int>(self.detail_hits.size());
                    HitTarget ht{};
                    ht.r = make_rect(x, y, w, h);
                    ht.kind = hit_kind;
                    ht.target = std::string(hit_target);
                    ht.tooltip = std::wstring(tooltip);
                    ht.markdown_link = link;
                    if (link >= 0) {
                        ht.skip_tab = std::exchange(link_continuation, true);
                        if (!ht.skip_tab) ht.link_label = text;
                    }
                    self.detail_hits.push_back(std::move(ht));
                }
                DrawOp op{};
                op.kind = DrawOpKind::Text;
                op.r = make_rect(x, y, w, h);
                op.color = color;
                op.font = font_id;
                op.text = tok;
                op.highlight_terms = highlight_terms;
                op.underline_on_hover = underline_on_hover;
                op.hit_id = hit_id;
                if (selectable == SelectableText::Include) self.append_body_text(op, wide);
                self.detail_ops.push_back(std::move(op));
                x += w;
                line_h = std::max(line_h, h);
            }
        }

        void emit_pill(
            std::string_view label,
            FontId font_id,
            COLORREF fg,
            COLORREF bg,
            COLORREF border,
            std::string_view icon_name = {},
            COLORREF icon_color = CLR_INVALID,
            HitKind hit_kind = HitKind::None,
            std::string_view hit_target = {},
            std::wstring_view tooltip = {},
            bool highlight_terms = false,
            bool underline_on_hover = false,
            SelectableText selectable = SelectableText::Omit,
            PillStyle style = PillStyle::Badge
        ) {
            const HFONT f = self.get_font(font_id);
            const auto push_hit = [&](const RECT& r) {
                if (hit_kind == HitKind::None && tooltip.empty()) return -1;
                HitTarget ht{};
                ht.r = r;
                ht.kind = (hit_kind != HitKind::None) ? hit_kind : HitKind::TooltipOnly;
                ht.target = std::string(hit_target);
                ht.tooltip = std::wstring(tooltip);
                self.detail_hits.push_back(std::move(ht));
                return static_cast<int>(self.detail_hits.size()) - 1;
            };
            // A GDI fill without a pen leaves out the rectangle's right column and bottom row.
            const auto push_fill = [&](RECT r, int radius, int hit_id) {
                if (border == CLR_INVALID) {
                    ++r.right;
                    ++r.bottom;
                }
                DrawOp fill{};
                fill.kind = DrawOpKind::Rect;
                fill.r = r;
                fill.radius = radius;
                fill.color = bg;
                fill.border = border;
                fill.hit_id = hit_id;
                self.detail_ops.push_back(std::move(fill));
            };
            const auto push_text = [&](const RECT& r, std::string text, std::wstring_view wide, int hit_id) {
                DrawOp txt{};
                txt.kind = DrawOpKind::Text;
                txt.r = r;
                txt.color = fg;
                txt.font = font_id;
                txt.text = std::move(text);
                txt.highlight_terms = highlight_terms;
                txt.underline_on_hover = underline_on_hover;
                txt.hit_id = hit_id;
                if (selectable == SelectableText::Include) self.append_body_text(txt, wide);
                self.detail_ops.push_back(std::move(txt));
            };

            if (style == PillStyle::InlineCode || style == PillStyle::InlineBlockCode) {
                // Chakra's Code wraps like text (the "Type:" and condition code with white-space: pre-line, also at
                // its own line breaks), in a 21px line box (14px text at the inherited 1.5 line height); the 0.2em
                // padding sits only where the code starts and ends. Its fill covers that line box when the Code
                // keeps its inline-block display, and only the font's ascent plus descent when it is display="inline".
                const int pad = self.dip(2.8f);
                const int box_h = self.dip(21.0f);
                TEXTMETRICW metrics{};
                const HGDIOBJ old_font = ::SelectObject(dc, f);
                ::GetTextMetricsW(dc, &metrics);
                ::SelectObject(dc, old_font);
                const int fill_h = style == PillStyle::InlineCode ? static_cast<int>(metrics.tmHeight) : box_h;
                const auto tokens = split_flow_tokens(label);
                // The words of one line share a single fill from the first word's left edge to the last word's end;
                // a space before a break stays outside it.
                std::optional<size_t> fragment;
                int fragment_y = 0, fragment_right = 0, fragment_word_end = 0;
                const int fill_overhang = border == CLR_INVALID ? 1 : 0;
                for (size_t i = 0; i < tokens.size(); ++i) {
                    if (tokens[i] == "\n") {
                        finish_line(text_line_height > 0 ? 0 : self.dip(3.0f));
                        continue;
                    }
                    const auto wide = utf8_to_wide(tokens[i]);
                    const int w = static_cast<int>(measure_wide_text(dc, f, wide).cx);
                    const size_t word_end = wide.find_last_not_of(L" \t");
                    const int word_w = word_end == std::wstring::npos || word_end + 1 == wide.size() ? w
                        : static_cast<int>(measure_wide_text(dc, f, std::wstring_view(wide).substr(0, word_end + 1)).cx);
                    const int lead = i == 0 ? pad : 0;
                    const int tail = i + 1 == tokens.size() ? pad : 0;
                    ensure_fit(lead + word_w + tail);
                    const RECT box = make_rect(x, y, lead + w + tail, box_h);
                    const int hit_id = push_hit(box);
                    if (fragment && fragment_y == y && fragment_right == box.left) {
                        self.detail_ops[*fragment].r.right = box.right + fill_overhang;
                    } else {
                        if (fragment) self.detail_ops[*fragment].r.right = fragment_word_end + fill_overhang;
                        fragment = self.detail_ops.size();
                        fragment_y = y;
                        // finish_line centres the fill and the text's box alike, so the fill sits on the glyphs.
                        push_fill(make_rect(box.left, y, box.right - box.left, fill_h), self.dip(2.0f), -1);
                    }
                    fragment_right = box.right;
                    fragment_word_end = box.left + lead + word_w + tail;
                    push_text({box.left + lead, box.top, box.left + lead + w, box.bottom}, tokens[i], wide, hit_id);
                    x = box.right;
                    line_h = std::max({line_h, box_h, text_line_height});
                }
                return;
            }

            const auto wide = utf8_to_wide(label);
            const SIZE sz = measure_wide_text(dc, f, wide);
            // The stock TypeTag: 4px left margin and padding, no trailing space, and the small Tag's 20px
            // minimum height (sizes.5), which the old interface shows instead of the 17px it passes.
            const bool type_tag = style == PillStyle::TypeTag;
            const bool badge = style == PillStyle::Badge;
            // SchemaLink.tsx: px={2} py={1} around the text and a 4px radius, without changing the line's height.
            const bool schema_link = style == PillStyle::SchemaLink;
            const int pad_x = self.dip(type_tag ? 4.0f : schema_link ? 8.0f : 7.0f);
            const int pad_y = badge ? self.dip(2.0f) : schema_link ? self.dip(4.0f) : 0;
            const bool has_icon = !icon_name.empty();
            const int icon_sz = has_icon ? self.dip(13.0f) : 0;
            const int icon_gap = has_icon ? self.dip(5.0f) : 0;
            const int margin_left = type_tag ? self.dip(4.0f) : 0;
            const int text_w = static_cast<int>(sz.cx);
            const int pill_w = pad_x * 2 + icon_sz + icon_gap + text_w + (badge ? self.dip(2.0f) : 0);
            const int pill_h = type_tag ? self.dip(20.0f)
                : std::max(badge ? self.dip(22.0f) : 0, static_cast<int>(sz.cy) + pad_y * 2);
            ensure_fit(margin_left + pill_w + (badge ? self.dip(4.0f) : 0));
            x += margin_left;

            const RECT pr = make_rect(x, y, pill_w, pill_h);
            const int hit_id = push_hit(pr);
            push_fill(pr, self.dip(type_tag ? 6.0f : schema_link ? 4.0f : 5.0f), badge ? hit_id : -1);

            int tx = pr.left + pad_x;
            if (has_icon) {
                DrawOp ic{};
                ic.kind = DrawOpKind::Icon;
                ic.r = make_rect(tx, pr.top + (pill_h - icon_sz) / 2, icon_sz, icon_sz);
                ic.text = std::string(icon_name);
                ic.color = (icon_color == CLR_INVALID) ? fg : icon_color;
                self.detail_ops.push_back(std::move(ic));
                tx += icon_sz + icon_gap;
            }
            push_text({tx, pr.top, tx + text_w, pr.bottom}, std::string(label), wide, hit_id);

            x += pill_w + (badge ? self.dip(6.0f) : 0);
            // An inline box sits in the line's CSS line box, so a line of pills alone is as tall as a text line;
            // a link's padding reaches outside its line.
            line_h = std::max({line_h, schema_link ? 0 : pill_h, text_line_height});
        }
    };

    void emit_markdown_blocks(
        FlowLayout& flow,
        const std::vector<DocMarkdownBlock>& blocks,
        int base_x,
        int max_x,
        int& cur_y,
        int trailing_gap,
        bool highlight_terms
    ) {
        // The renderer's headings: Chakra Heading sizes 2xl, xl, lg, md, sm and xs for h1 to h6, bold, with
        // 16px vertical margins; the first three grow at the 48rem breakpoint.
        struct HeadingStyle { FontId font; float size; float line_height; };
        const bool wide = last_owner_dip_width >= 768;
        const auto heading_style = [&](int level) -> HeadingStyle {
            switch (std::clamp(level, 1, 6)) {
                case 1: return wide ? HeadingStyle{FontId::Heading48, 48.0f, 1.0f} : HeadingStyle{FontId::Heading36, 36.0f, 1.2f};
                case 2: return wide ? HeadingStyle{FontId::Heading36, 36.0f, 1.2f} : HeadingStyle{FontId::H1Wide, 30.0f, 1.33f};
                case 3: return wide ? HeadingStyle{FontId::H1Wide, 30.0f, 1.2f} : HeadingStyle{FontId::H1, 24.0f, 1.33f};
                case 4: return {FontId::Heading20, 20.0f, 1.2f};
                case 5: return {FontId::Bold16, 16.0f, 1.2f};
                default: return {FontId::Heading14, 14.0f, 1.2f};
            }
        };
        for (const auto& blk : blocks) {
            const int paragraph_breaks = blk.kind == DocMarkdownBlock::Kind::BulletItem ? 1 : 2;
            const bool heading = blk.kind == DocMarkdownBlock::Kind::Heading;
            if (blk.kind == DocMarkdownBlock::Kind::CodeBlock) {
                separate_body_text(paragraph_breaks);
                const int pad = dip(10.0f);
                int inner_y = cur_y + pad;
                const size_t box_idx = detail_ops.size();
                detail_ops.push_back({}); // reserve rounded background box

                // Render each line of the fenced code block verbatim in monospace.
                size_t pos = 0;
                const HFONT mono = get_font(FontId::PortCode);
                const int line_step = std::max(dip(17.0f), static_cast<int>(measure_utf8_text(flow.dc, mono, "Mg").cy) + dip(2.0f));
                while (pos <= blk.code_text.size()) {
                    const size_t nl = blk.code_text.find('\n', pos);
                    std::string_view line = (nl == std::string::npos)
                        ? std::string_view(blk.code_text).substr(pos)
                        : std::string_view(blk.code_text).substr(pos, nl - pos);
                    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
                    DrawOp op{};
                    op.kind = DrawOpKind::Text;
                    op.r = {base_x + pad, inner_y, max_x - pad, inner_y + line_step};
                    op.color = pal.body_ink;
                    op.font = FontId::PortCode;
                    op.text = std::string(line);
                    append_body_text(op, utf8_to_wide(line));
                    detail_ops.push_back(std::move(op));
                    inner_y += line_step;
                    if (nl == std::string::npos) break;
                    detail_text.push_back(L'\n');
                    pos = nl + 1;
                }
                DrawOp& box = detail_ops[box_idx];
                box.kind = DrawOpKind::Rect;
                box.r = {base_x, cur_y, max_x, inner_y + pad};
                box.radius = dip(6.0f);
                box.color = pal.code_bg;
                cur_y = inner_y + pad + dip(8.0f);
                continue;
            }

            int indent = 0;
            if (blk.kind == DocMarkdownBlock::Kind::BulletItem) {
                indent = dip(16.0f) + blk.list_indent * dip(14.0f);
                DrawOp bullet{};
                bullet.kind = DrawOpKind::Text;
                bullet.r = make_rect(base_x + indent - dip(14.0f), cur_y, dip(12.0f), dip(24.0f));
                bullet.color = pal.fg_muted;
                bullet.font = FontId::Regular16;
                bullet.text = "•";
                detail_ops.push_back(std::move(bullet));
            }
            const HeadingStyle heading_font = heading_style(blk.heading_level);
            // The preceding block leaves its 8px margin; a heading's 16px margin collapses with it,
            // and the first block has none.
            if (heading && &blk != &blocks.front()) {
                cur_y += dip(8.0f);
            }

            flow.begin(base_x + indent, cur_y, max_x, paragraph_breaks);
            flow.text_line_height = heading ? dip(heading_font.size * heading_font.line_height) : dip(24.0f);
            for (const auto& run : blk.runs) {
                if (run.kind == DocInlineRun::Kind::SchemaLink) {
                    std::string icon_name;
                    COLORREF accent = pal.link_fg;
                    std::wstring tip;
                    if (catalog) {
                        if (const NodeSchema* target_s = catalog->find(run.target)) {
                            icon_name = target_s->icon;
                            float r = 0.35f, g = 0.55f, b = 0.85f;
                            catalog->resolve_accent_color(target_s->schema_id, r, g, b);
                            accent = rgb_from_floats(r, g, b);
                            if (const CategoryInfo* c = catalog->find_category(target_s->category)) {
                                tip = utf8_to_wide(c->name + " — " + target_s->name);
                            } else {
                                tip = utf8_to_wide(target_s->name);
                            }
                        }
                    }
                    flow.emit_pill(
                        run.text, FontId::SmallBold, pal.link_fg,
                        blend_rgb(pal.modal_bg, pal.link_fg, 1, 9),
                        blend_rgb(pal.divider, pal.link_fg, 1, 3),
                        icon_name, accent,
                        HitKind::SchemaLink, run.target, tip,
                        highlight_terms, true, SelectableText::Include
                    );
                } else if (run.kind == DocInlineRun::Kind::Code) {
                    // The renderer's code element is Chakra's Code (inline-block) with the surrounding text colour.
                    flow.emit_pill(
                        run.text, FontId::PortCode, pal.body_ink, pal.code_bg, CLR_INVALID,
                        {}, CLR_INVALID, HitKind::None, {}, {}, highlight_terms, false, SelectableText::Include,
                        PillStyle::InlineBlockCode
                    );
                } else if (run.kind == DocInlineRun::Kind::ExternalLink) {
                    flow.emit_text(
                        run.text, FontId::Regular16, pal.link_fg, highlight_terms,
                        HitKind::ExternalLink, run.target, utf8_to_wide(run.target), true
                    );
                } else {
                    FontId fid = FontId::Regular16;
                    if (heading) {
                        fid = heading_font.font;
                    } else if (run.kind == DocInlineRun::Kind::Bold) {
                        fid = FontId::Bold16;
                    } else if (run.kind == DocInlineRun::Kind::Italic) {
                        fid = FontId::Italic16;
                    } else if (run.kind == DocInlineRun::Kind::BoldItalic) {
                        fid = FontId::BoldItalic;
                    }
                    flow.emit_text(run.text, fid, pal.body_ink, highlight_terms);
                }
            }
            // The Markdown wrapper drops its last child's bottom margin; the caller's spacing follows instead.
            flow.finish_line(&blk == &blocks.back() ? trailing_gap
                : blk.kind == DocMarkdownBlock::Kind::BulletItem ? dip(4.0f) : dip(heading ? 16.0f : 8.0f));
            cur_y = flow.y;
        }
    }

    void emit_condition_node(
        FlowLayout& flow,
        const DocConditionNode& node,
        int base_x,
        int max_x,
        int& cur_y,
        bool is_root
    ) {
        // The stock ConditionExplanation: lines of 16px body text, "Condition:" in italics with 4px after it,
        // input names semibold, and nested conditions as a disc list indented 32px without gaps.
        flow.begin(base_x, cur_y, max_x);
        flow.text_line_height = dip(24.0f);
        if (is_root) {
            flow.emit_text(
                translator.translate("nodeDocumentation.conditionExplanation.condition", "Condition:"),
                FontId::Italic16, pal.body_ink);
            flow.x += dip(4.0f);
        }
        const int line_gap = is_root ? dip(4.0f) : 0;
        if (node.is_compound) {
            flow.emit_text(
                node.is_all
                    ? translator.translate(
                        "nodeDocumentation.conditionExplanation.allConditions",
                        "All of the following conditions must be met:")
                    : translator.translate(
                        "nodeDocumentation.conditionExplanation.anyCondition",
                        "At least one of the following conditions must be met:"),
                FontId::Regular16, pal.body_ink
            );
            flow.finish_line(line_gap);
            cur_y = flow.y;
            const int child_x = base_x + dip(32.0f);
            const int marker_size = dip(6.0f);
            for (const auto& child : node.children) {
                DrawOp bullet{};
                bullet.kind = DrawOpKind::Circle;
                bullet.r = make_rect(child_x - dip(14.5f) - marker_size / 2, cur_y + (dip(24.0f) - marker_size) / 2,
                    marker_size, marker_size);
                bullet.color = pal.body_ink;
                detail_ops.push_back(std::move(bullet));
                emit_condition_node(flow, child, child_x, max_x, cur_y, false);
            }
            cur_y += line_gap;
            return;
        }

        for (const auto& run : node.runs) {
            if (run.kind == DocConditionRun::Kind::Text) {
                flow.emit_text(run.text, FontId::Regular16, pal.body_ink);
            } else if (run.kind == DocConditionRun::Kind::InputName) {
                flow.emit_text(run.text, FontId::Semibold16, pal.body_ink);
            } else if (run.kind == DocConditionRun::Kind::OptionPill) {
                flow.emit_pill(
                    run.text, FontId::TypeTag, pal.tag_fg, pal.tag_bg, CLR_INVALID,
                    {}, CLR_INVALID, HitKind::None, {}, utf8_to_wide(run.tooltip), false, false, SelectableText::Include,
                    PillStyle::TypeTag
                );
            } else if (run.kind == DocConditionRun::Kind::CodeType) {
                flow.emit_pill(
                    run.text, FontId::PortCode, pal.code_fg, pal.code_bg, CLR_INVALID,
                    {}, CLR_INVALID, HitKind::TooltipOnly, {}, utf8_to_wide(run.tooltip), false, false,
                    SelectableText::Include, PillStyle::InlineCode
                );
            }
        }
        flow.finish_line(line_gap);
        cur_y = flow.y;
    }

    COLORREF example_body_ink() const noexcept {
        return pal.is_light ? theme.body_ink : blend_rgb(pal.node_card_bg, theme.body_ink, 92, 100);
    }

    // The resting field's placeholder ink over the preview card.
    COLORREF example_placeholder_ink() const noexcept {
        const auto ink = inline_text_ink(pal.is_light, true);
        return blend_rgb(pal.node_card_bg, RGB(ink.r8(), ink.g8(), ink.b8()), static_cast<int>(std::lround(ink.a * 100.0f)), 100);
    }

    static RECT field_rect(const preview::PaneRect& bounds) noexcept {
        return {std::lround(bounds.x0), std::lround(bounds.y0), std::lround(bounds.x1), std::lround(bounds.y1)};
    }

    LinkedInputState* example_link_state(int group_index) noexcept {
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        if (!schema || group_index < 0 || static_cast<size_t>(group_index) >= schema->input_group_controls.size()) return nullptr;
        return example_preview.geometry.linked_input_state(schema->schema_id, schema->input_group_controls[group_index].group_id);
    }

    void add_example_input(const NodeSchema& schema, const DocPreviewRow& row) {
        const auto& input = schema.inputs[row.port.schema_port_index];
        const auto& field = row.layout.field;
        const auto kind = classify_input_kind(input.kind);
        const auto hit = [&](const preview::PaneRect& box, HitKind action) -> HitTarget& {
            return detail_hits.emplace_back(HitTarget{field_rect(box), action, {}, utf8_to_wide(input.description), input.id});
        };
        if (row.hint && row.layout.label.valid() && kind != InputEditorKind::Slider)
            hit(row.layout.label, HitKind::TooltipOnly);
        if (!field.valid()) return;
        if (row.port.field_presentation == InputFieldPresentation::GroupedIcons || is_inline_checkbox(input)) {
            auto& checkbox = hit(field, HitKind::ExampleCheckbox);
            checkbox.keyboard_rect = row.port.field_presentation == InputFieldPresentation::GroupedIcons
                ? checkbox.r : field_rect(inline_checkbox_square(field, scale));
        } else if (inline_choice_layout(input) != InlineChoiceLayout::None) {
            const auto* value = resolve_effective_input_value(schema, example_input_data, input.id);
            const auto selected = selected_choice_index(input, value);
            const auto flags = example_preview.geometry.card_state(0).option_flags_for(row.port.schema_port_index, input.options.size());
            for (size_t i = 0; i < input.options.size(); ++i) {
                if (!flags.empty() && !flags[i]) continue;
                auto& choice = hit(inline_choice_bounds(input, field, i), HitKind::ExampleTab);
                choice.option_index = static_cast<int>(i);
                choice.tooltip = utf8_to_wide(input.options[i].label);
                choice.skip_tab = i != selected;
            }
        } else if (kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
            const auto* current = resolve_effective_input_value(schema, example_input_data, input.id);
            const bool dragging = slider_drag_draft && slider_drag_input_id == input.id;
            const double value = dragging ? *slider_drag_draft
                : current && current->is_number() ? current->as_number() : input.min_value.value_or(0);
            if (kind == InputEditorKind::Slider && row.layout.label.valid()) {
                const auto fraction = slider_fraction_for_value(input, value).value_or(0);
                auto& track = hit(row.layout.label, HitKind::ExampleSliderTrack);
                track.keyboard_rect = field_rect(slider_thumb_bounds(row.layout.label, fraction, scale, dragging));
            }
            const auto edit = inline_input_edit_bounds(field, input, scale);
            auto& number = hit(edit, HitKind::ExampleNumber);
            number.keyboard_rect = field_rect(field);
            number.editor_rect = field_rect(
                inline_field_editor_bounds(field, input, scale, row.layout.control_border_px, *canvas_font));
            const double step = number_draft_rules(input).controls_step;
            for (bool up : {true, false}) {
                const auto limit = up ? input.max_value : input.min_value;
                if (limit && (up ? value >= *limit : value <= *limit)) continue;
                auto& arrow = hit({edit.x1, up ? field.y0 : field.center_y(), field.x1, up ? field.center_y() : field.y1},
                    up ? HitKind::ExampleStepPlus : HitKind::ExampleStepMinus);
                arrow.step_delta = up ? step : -step;
                arrow.skip_tab = true;
                arrow.tooltip = up ? L"Increase" : L"Decrease";
            }
        } else if (is_inline_dropdown_trigger(input)) {
            hit(field, HitKind::ExampleDropdown);
        } else if (kind == InputEditorKind::Color) {
            hit(field, HitKind::ExampleColorSwatch);
        } else if (kind == InputEditorKind::Text || kind == InputEditorKind::File || kind == InputEditorKind::Directory) {
            const bool path = kind != InputEditorKind::Text;
            auto& text = hit(field, path ? HitKind::ExamplePath : HitKind::ExampleText);
            text.editor_rect = field_rect(
                inline_field_editor_bounds(field, input, scale, row.layout.control_border_px, *canvas_font));
        }
    }

    std::optional<NodeWidgetResizeHit> example_resize_at(POINT p) {
        ensure_detail_layout();
        const RECT viewport = detail_viewport();
        if (!catalog || example_preview.store().nodes().empty() || !::PtInRect(&viewport, p)) return std::nullopt;
        const Viewport view{double(viewport.left + example_origin.x), double(viewport.top + example_origin.y - detail_scroll), scale};
        if (is_note_schema(selected_schema_id)) {
            const auto layout = project_note_layout(example_preview.card(), view);
            if (!layout.resize_handle.contains(float(p.x), float(p.y))) return std::nullopt;
            const auto size = resolve_note_size(example_preview.store().nodes().front());
            return NodeWidgetResizeHit{0, NodeWidgetKind::MultilineInput, 0, false, WidgetResizeHandle::Corner,
                {size.width, size.body_height}};
        }
        return hit_node_widget_resize(example_preview.geometry, example_preview.store(), *catalog, view, 0, float(p.x), float(p.y));
    }

    // A socket of the preview card, by the canvas's own socket hit test.
    bool example_socket_at(POINT p) {
        ensure_detail_layout();
        const RECT viewport = detail_viewport();
        if (!catalog || example_preview.store().nodes().empty() || !::PtInRect(&viewport, p)) return false;
        // The canvas test ignores its own top and bottom bars: shift both the view and the point below them.
        const Viewport view{double(viewport.left + example_origin.x),
            double(viewport.top + example_origin.y - detail_scroll) + kTopBarHeight, scale};
        return hit_test_port(example_preview.geometry, example_preview.store(), view, float(p.x),
            float(p.y) + kTopBarHeight, std::numeric_limits<float>::max()).has_value();
    }

    // The arrow column of a preview number field whose arrow is not offered because the value is at its limit
    // (add_example_input leaves that arrow's hit out).
    bool example_step_at_limit(POINT pt) const noexcept {
        const RECT vp = detail_viewport();
        if (pt.x < vp.left || pt.x >= vp.right - dip(9.0f) || pt.y < vp.top || pt.y >= vp.bottom) return false;
        const POINT local{pt.x - vp.left, pt.y - vp.top + detail_scroll};
        return std::any_of(detail_hits.begin(), detail_hits.end(), [&](const HitTarget& h) {
            if (h.kind != HitKind::ExampleNumber) return false;
            const RECT arrows{h.r.right, h.keyboard_rect.top, h.keyboard_rect.right, h.keyboard_rect.bottom};
            return ::PtInRect(&arrows, local) != FALSE;
        });
    }

    void update_example_resize(POINT p, bool release) {
        const auto& [hit, start] = *example_resize;
        const double dx = (p.x - start.x) / scale, dy = (p.y - start.y) / scale;
        const bool note = is_note_schema(selected_schema_id);
        const auto size = note ? NodeWidgetSize{
            std::clamp(hit.start_size.width + dx, kNoteMinWidth, kNoteMaxWidth),
            std::clamp(hit.start_size.height + dy, kNoteMinBodyHeight, kNoteMaxBodyHeight)}
            : resize_node_widget(hit.kind, hit.handle, hit.start_size, dx, dy, hit.input_has_handle, 0);
        if (release) {
            example_preview.geometry.set_widget_resize(std::nullopt);
            if (size != hit.start_size || note) example_preview.resize(*catalog, hit.kind, hit.port_id, size);
            example_resize.reset();
            if (::GetCapture() == modal) ::ReleaseCapture();
        } else if (note) {
            example_preview.resize(*catalog, hit.kind, hit.port_id, size);
        } else {
            example_preview.geometry.set_widget_resize(NodeWidgetResizeDraft{
                example_preview.store().document_id(), selected_schema_id, hit.kind, hit.port_id, size});
        }
        detail_dirty = true;
        invalidate();
    }

    int build_example_card(const NodeSchema& schema, int x, int y) {
        const auto& entry = example_preview.card();
        const int w = dip(static_cast<float>(entry.box.width));
        const int h = dip(static_cast<float>(entry.box.height));
        example_origin = {x, y};
        const Viewport view{static_cast<double>(x), static_cast<double>(y), scale};
        // An empty reason means the example is valid.
        if (auto reason = documentation_example_invalid_reason(schema, example_input_data, *catalog); !reason.empty()) {
            example_invalid_reason = std::move(reason);
        } else {
            example_invalid_reason.reset();
        }
        UiChromeState paint;
        paint.documentation_valid = !example_invalid_reason;
        paint.canvas_bounds = preview::PaneRect{0, 0, static_cast<float>(w), static_cast<float>(h)};
        paint.dpi_scale = scale;
        paint.theme = canvas_chrome->theme;
        paint.ui_language = canvas_chrome->ui_language;
        paint.file_input_placeholder = canvas_chrome->file_input_placeholder;
        paint.directory_input_placeholder = canvas_chrome->directory_input_placeholder;
        paint.optional_input_label = canvas_chrome->optional_input_label;
        paint.image_unavailable = image_unavailable_caption;
        paint.model_data_unavailable = canvas_chrome->model_data_unavailable;
        paint.set_seek_labels(canvas_chrome->seek_labels());
        if (slider_drag_draft) paint.inline_slider_draft = UiChromeState::InlineSliderDraft{
            example_preview.store().document_id(), schema.schema_id, slider_drag_input_id, *slider_drag_draft, true};
        example_painter.update(example_preview.paint(*catalog, paint, *canvas_font, scale), *canvas_font, icon_masks);
        detail_ops.push_back({DrawOpKind::ExampleCard, make_rect(x, y, w, h), 0, CLR_INVALID, CLR_INVALID,
            FontId::Regular, DT_LEFT, {}});
        if (is_note_schema(schema.schema_id)) {
            const auto& node = example_preview.store().nodes().front();
            const auto layout = project_note_layout(entry, view);
            if (resolve_note_mode(node) == NoteEditorMode::Text) {
                auto& text = detail_hits.emplace_back(HitTarget{field_rect(layout.body), HitKind::ExampleText, {}, {}, 0});
                text.editor_rect = field_rect(layout.content);
            }
            const auto* mode = schema.find_input(1);
            if (mode) {
                for (size_t i = 0; i < mode->options.size(); ++i) {
                    const auto& option = mode->options[i];
                    const auto button = option.value.as_number() == 0 ? layout.edit_button : layout.markdown_button;
                    auto& tab = detail_hits.emplace_back(HitTarget{field_rect(button), HitKind::ExampleTab,
                        {}, utf8_to_wide(option.label), mode->id, static_cast<int>(i)});
                    tab.skip_tab = option.value.as_number() != static_cast<int>(resolve_note_mode(node));
                }
            }
            return y + h;
        }
        for (const auto& row : example_preview.rows(schema, view)) {
            if (!row.output) add_example_input(schema, row);
            else if (!row.tags.empty()) {
                const auto index = row.port.schema_port_index;
                const auto& socket = example_preview.geometry.card_state(0).output_sockets[index];
                for (const auto& tag : project_documentation_tag_hints(entry, row.port, schema.outputs[index], socket, view, *canvas_font))
                    detail_hits.push_back({field_rect(tag.bounds), HitKind::TooltipOnly, {}, utf8_to_wide(tag.hint)});
            }
        }
        for (const auto& button : example_preview.geometry.optional_input_buttons()) {
            detail_hits.push_back({field_rect(project_optional_input_button(entry, button, view)),
                HitKind::ExampleOptional, {}, L"Add input", button.group_id});
        }
        for (const auto& button : example_preview.geometry.input_group_buttons()) {
            const auto& group = schema.input_group_controls[button.schema_index];
            const RECT rect = field_rect(project_input_group_button(entry, button, view));
            if (group.kind == InputGroupControlKind::Seed) {
                detail_hits.push_back({rect, HitKind::ExampleSeed, {}, L"Random seed", schema.inputs[group.input_indices.front()].id});
            } else if (const auto* state = example_link_state(static_cast<int>(button.schema_index))) {
                detail_hits.push_back({rect, HitKind::ExampleLinkedInputs, {}, example_link_label(translator, schema, group, state->linked),
                    static_cast<int>(button.schema_index)});
            }
        }
        const auto badge = example_invalid_reason ? NodeFooterBadge::Invalid : NodeFooterBadge::Valid;
        const auto footer = project_node_footer(entry, view, example_preview.geometry.card_state(0).mode, badge, 0);
        if (footer.validity.valid()) detail_hits.push_back({field_rect(footer.validity), HitKind::ExampleValidity, {},
            example_invalid_reason ? utf8_to_wide(*example_invalid_reason) : L"Node valid"});
        return y + h;
    }

    void rebuild_detail_layout(HDC dc) {
        std::wstring previous_text;
        if (detail_selection) previous_text.swap(detail_text);
        else detail_text.clear();
        detail_text_breaks = 0;
        detail_ops.clear();
        detail_hits.clear();
        markdown_link_count = 0;
        detail_hover_hit = -1;
        detail_press_hit = -1;

        const RECT vp = detail_viewport();
        const int vp_w = std::max(0, static_cast<int>(vp.right - vp.left));
        last_detail_width = vp_w;
        detail_dirty = false;

        if (vp_w <= dip(40.0f)) {
            clear_detail_selection();
            detail_content_h = 0;
            return;
        }

        const NodeSchema* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        if (!schema) {
            clear_detail_selection();
            const std::string msg = (!catalog || catalog->empty())
                ? "Waiting for the node catalog..."
                : "Select a node from the list to view its documentation.";
            DrawOp op{};
            op.kind = DrawOpKind::Text;
            op.r = make_rect(dip(24.0f), dip(32.0f), vp_w - dip(56.0f), dip(28.0f));
            op.color = pal.fg_muted;
            op.font = FontId::Regular;
            op.text = msg;
            detail_ops.push_back(std::move(op));
            detail_content_h = dip(80.0f);
            detail_scroll = 0;
            return;
        }

        const int pad_x = dip(24.0f);
        const int right_gutter = dip(16.0f) + dip(9.0f); // modal body padding + scrollbar
        const int usable_w = std::max(dip(200.0f), vp_w - pad_x - right_gutter);

        example_preview.sync(*catalog, *schema, example_input_data, scale);
        const int card_w = dip(static_cast<float>(example_preview.card().box.width));
        const int example_margin_right = dip(24.0f);

        // Stock responsive split: >= 1200 DIP viewport places NodeExample to the right of SingleNodeInfo,
        // with a 16px gap; the text takes all the width the card and its right margin leave.
        const bool side_by_side = (last_owner_dip_width >= 1200) && (usable_w >= dip(640.0f));
        const int col_gap = dip(16.0f);
        const int card_left = side_by_side
            ? pad_x + usable_w - example_margin_right - card_w
            : pad_x + std::max(0, usable_w - example_margin_right - card_w) / 2;
        const int info_x = pad_x;
        const int info_max_x = side_by_side ? (card_left - col_gap) : (pad_x + usable_w);
        // The stock modal heading is 20px with 1.5 line height and 16px vertical padding.
        // Its body adds another 8px before the Documentation detail.
        const int info_top = dip(20.0f * 1.5f + 2.0f * 16.0f + 8.0f) - header_h();
        int y = info_top;

        float ar = 0.35f, ag = 0.42f, ab = 0.55f;
        catalog->resolve_accent_color(schema->schema_id, ar, ag, ab);
        const COLORREF cat_accent = rgb_from_floats(ar, ag, ab);
        const COLORREF body_ink = pal.body_ink;
        // Chakra Divider defaults to 60% opacity over the inherited border color.
        const COLORREF section_rule = pal.is_light
            ? blend_rgb(pal.modal_bg, theme.neutral_200, 6, 10)
            : blend_rgb(pal.modal_bg, RGB(255, 255, 255), 96, 1000);
        const COLORREF type_ink = pal.code_fg;
        const COLORREF type_bg = pal.code_bg;

        // Chakra's large heading switches from 24px/1.33 to 30px/1.2 at 48rem.
        {
            const int icon_sz = dip(24.0f);
            const bool wide_heading = last_owner_dip_width >= 768;
            FlowLayout title_flow{*this, dc};
            title_flow.begin(info_x + icon_sz + dip(8.0f), y, info_max_x);
            title_flow.text_line_height = dip(wide_heading ? 30.0f * 1.2f : 24.0f * 1.33f);
            title_flow.emit_text(schema->name, wide_heading ? FontId::H1Wide : FontId::H1, body_ink, true);
            title_flow.finish_line();
            y = std::max(info_top + title_flow.text_line_height, title_flow.y);

            DrawOp icon{};
            icon.kind = DrawOpKind::Icon;
            icon.r = make_rect(info_x, info_top + (y - info_top - icon_sz) / 2, icon_sz, icon_sz);
            icon.text = schema->icon.empty() ? "BsQuestionDiamond" : schema->icon;
            icon.color = cat_accent;
            detail_ops.push_back(std::move(icon));
        }

        // 2. Node Markdown Description
        FlowLayout flow{*this, dc};
        if (!schema->description.empty()) {
            const auto blocks = parse_doc_markdown(schema->description, *catalog);
            // SingleNodeInfo stacks its parts 8px apart.
            emit_markdown_blocks(flow, blocks, info_x, info_max_x, y, dip(8.0f), true);
        } else {
            y += dip(8.0f);
        }

        const auto append_section_heading = [&](const char* label, std::wstring_view text) {
            DrawOp rule{};
            rule.kind = DrawOpKind::Divider;
            rule.r = {info_x, y, info_max_x, y + 1};
            rule.color = section_rule;
            detail_ops.push_back(std::move(rule));
            y += 1 + dip(8.0f);
            const int height = dip(19.2f);
            DrawOp h2{};
            h2.kind = DrawOpKind::Text;
            h2.r = make_rect(info_x, y, info_max_x - info_x, height);
            h2.color = body_ink;
            h2.font = FontId::Bold16;
            h2.text = label;
            separate_body_text(2);
            append_body_text(h2, text);
            detail_ops.push_back(std::move(h2));
            y += height;
        };
        const auto append_empty_section = [&](std::string_view message) {
            flow.begin(info_x, y + dip(4.0f), info_max_x);
            flow.text_line_height = dip(24.0f);
            flow.emit_text(message, FontId::Regular16, body_ink);
            flow.finish_line(dip(8.0f));
            y = flow.y;
        };

        const int detail_x = info_x + dip(32.0f);
        const auto append_port_heading = [&](std::string_view label, std::span<const uint32_t> colors,
                                             bool optional, bool sequenced) {
            const int row_height = dip(24.0f);
            // The browser's disc marker for 16px text, centred 14.5px left of the item's text.
            const int marker_size = dip(6.0f);
            DrawOp marker{};
            marker.kind = DrawOpKind::Circle;
            marker.r = make_rect(
                detail_x - dip(14.5f) - marker_size / 2, y + (row_height - marker_size) / 2, marker_size, marker_size);
            marker.color = body_ink;
            detail_ops.push_back(std::move(marker));
            flow.begin(detail_x, y, info_max_x);
            flow.text_line_height = row_height;
            flow.emit_text(label, FontId::Bold16, body_ink, true);
            if (optional) {
                flow.x += dip(8.0f);
                space_between_body_labels();
                flow.emit_pill(
                    translator.translate("nodeDocumentation.nodeDocs.optional", "optional"), FontId::TypeTagItalic,
                    pal.tag_fg, pal.tag_bg, CLR_INVALID, {}, CLR_INVALID, HitKind::None, {}, {}, false, false,
                    SelectableText::Include, PillStyle::TypeTag);
            }
            flow.emit_port_colors(colors);
            if (sequenced) {
                flow.x += dip(8.0f);
                space_between_body_labels();
                flow.emit_text(
                    translator.translate("nodeDocumentation.nodeDocs.sequenced", "(Sequenced)"),
                    FontId::Regular16, body_ink);
            }
            flow.finish_line(dip(4.0f));
            y = flow.y;
        };
        // The "Type:" line's box: the 16px text's 24px strut and the 14px Code's own 21px line box share a
        // baseline, so the code's deeper descent makes the line taller than 24px.
        const int type_line_h = [&] {
            const auto metrics = [&](FontId id) {
                TEXTMETRICW tm{};
                const HGDIOBJ old = ::SelectObject(dc, get_font(id));
                ::GetTextMetricsW(dc, &tm);
                ::SelectObject(dc, old);
                return tm;
            };
            const auto text = metrics(FontId::Italic16), code = metrics(FontId::PortCode);
            const int text_above = text.tmAscent + (dip(24.0f) - text.tmHeight) / 2;
            const int code_above = code.tmAscent + (dip(21.0f) - code.tmHeight) / 2;
            return std::max(text_above, code_above)
                + std::max(dip(24.0f) - text_above, dip(21.0f) - code_above);
        }();
        const auto append_port_type = [&](const DocTypePresentation& type_info) {
            flow.begin(detail_x, y, info_max_x);
            flow.text_line_height = type_line_h;
            flow.emit_text(
                translator.translate("nodeDocumentation.nodeDocs.type", "Type:"), FontId::Italic16, body_ink);
            flow.x += dip(4.0f);
            space_between_body_labels();
            flow.emit_pill(
                type_info.pretty_text, FontId::PortCode, type_ink, type_bg, CLR_INVALID,
                {}, CLR_INVALID,
                type_info.explanation.empty() ? HitKind::None : HitKind::TooltipOnly,
                {}, utf8_to_wide(type_info.explanation), false, false,
                SelectableText::Include, PillStyle::InlineCode
            );
            flow.finish_line();
            y = flow.y;
        };

        // 3. Inputs section
        {
            const std::string heading = translator.translate("nodeDocumentation.nodeDocs.inputs", "Inputs");
            append_section_heading(heading.c_str(), utf8_to_wide(heading));
            std::vector<const InputSchema*> visible_inputs;
            for (const auto& inp : schema->inputs) {
                if (!is_auto_doc_input(inp)) visible_inputs.push_back(&inp);
            }

            if (visible_inputs.empty()) {
                append_empty_section(translator.translate("nodeDocumentation.nodeDocs.noInputs", "This node has no inputs."));
            } else {
                y += dip(8.0f);
                for (const InputSchema* inp : visible_inputs) {
                    const DocTypePresentation type_info = describe_input_doc_type(
                        *inp, *schema, *catalog, pal.is_light);

                    const std::span<const uint32_t> colors = inp->has_handle
                        ? std::span<const uint32_t>(type_info.handle_colors) : std::span<const uint32_t>{};
                    append_port_heading(inp->label, colors, inp->optional, is_input_sequenced(*schema, inp->id));

                    // Input description markdown
                    if (!inp->description.empty()) {
                        const auto blocks = parse_doc_markdown(inp->description, *catalog);
                        // An entry's lines are stacked 4px apart.
                        emit_markdown_blocks(flow, blocks, detail_x, info_max_x, y, dip(4.0f), true);
                    }

                    // Supported file types
                    if (inp->kind == "file" && !inp->filetypes.empty()) {
                        flow.begin(detail_x, y, info_max_x);
                        flow.text_line_height = dip(24.0f);
                        flow.emit_text(
                            translator.translate(
                                "nodeDocumentation.nodeDocs.supportedFileTypes", "Supported file types:"),
                            FontId::Regular16, body_ink);
                        for (const auto& ext : inp->filetypes) {
                            space_between_body_labels();
                            flow.emit_pill(ext, FontId::TypeTag, pal.tag_fg, pal.tag_bg, CLR_INVALID,
                                {}, CLR_INVALID, HitKind::None, {}, {}, false, false, SelectableText::Include,
                                PillStyle::TypeTag);
                        }
                        flow.finish_line(dip(4.0f));
                        y = flow.y;
                    }

                    // Primary input notice
                    if (inp->kind == "file" && inp->primary_input) {
                        flow.begin(detail_x, y, info_max_x);
                        flow.text_line_height = dip(24.0f);
                        flow.emit_text(
                            translator.translate(
                                "nodeDocumentation.nodeDocs.primaryInputDescription",
                                "This input is the primary input for its supported file types. "
                                "This means that you can drag and drop supported files into chaiNNer, "
                                "and it will create a node with this input filled in automatically."),
                            FontId::Regular16, body_ink
                        );
                        flow.finish_line(dip(4.0f));
                        y = flow.y;
                    }

                    // Condition explanation
                    if (const auto cond = build_input_condition_explanation(*schema, inp->id, *catalog)) {
                        emit_condition_node(flow, *cond, detail_x, info_max_x, y, true);
                    }

                    // Text length constraint
                    if (const std::string len_desc = format_doc_text_length(*inp); !len_desc.empty()) {
                        flow.begin(detail_x, y, info_max_x);
                        flow.text_line_height = dip(24.0f);
                        flow.emit_text(len_desc, FontId::Regular16, body_ink);
                        flow.finish_line(dip(4.0f));
                        y = flow.y;
                    }

                    if (inp->kind == "dropdown") {
                        flow.begin(detail_x, y, info_max_x);
                        flow.text_line_height = dip(24.0f);
                        flow.emit_text(
                            translator.translate("nodeDocumentation.nodeDocs.options", "Options:"),
                            FontId::Italic16, body_ink);
                        flow.x += dip(4.0f);
                        for (const auto& opt : inp->options) {
                            space_between_body_labels();
                            flow.emit_pill(
                                opt.label, FontId::TypeTag, pal.tag_fg, pal.tag_bg, CLR_INVALID,
                                {}, CLR_INVALID,
                                opt.description.empty() ? HitKind::None : HitKind::TooltipOnly,
                                {}, utf8_to_wide(opt.description), true, false, SelectableText::Include,
                                PillStyle::TypeTag
                            );
                        }
                        flow.finish_line();
                        y = flow.y;
                    } else {
                        append_port_type(type_info);
                    }
                    y += dip(16.0f);
                }
            }
        }

        // 4. Outputs section
        {
            const std::string heading = translator.translate("nodeDocumentation.nodeDocs.outputs", "Outputs");
            append_section_heading(heading.c_str(), utf8_to_wide(heading));
            std::vector<const OutputSchema*> visible_outputs;
            for (const auto& out : schema->outputs) {
                if (out.has_handle) visible_outputs.push_back(&out);
            }

            if (visible_outputs.empty()) {
                append_empty_section(translator.translate("nodeDocumentation.nodeDocs.noOutputs", "This node has no outputs."));
            } else {
                y += dip(8.0f);
                for (const OutputSchema* out : visible_outputs) {
                    const DocTypePresentation type_info = describe_output_doc_type(
                        *out, *schema, *catalog, pal.is_light);

                    append_port_heading(out->label, type_info.handle_colors, false, is_output_sequenced(*schema, out->id));
                    if (!out->description.empty()) {
                        const auto blocks = parse_doc_markdown(out->description, *catalog);
                        // An entry's lines are stacked 4px apart.
                        emit_markdown_blocks(flow, blocks, detail_x, info_max_x, y, dip(4.0f), true);
                    }

                    append_port_type(type_info);
                    y += dip(16.0f);
                }
            }
        }

        // 5. See Also section
        if (!schema->see_also.empty()) {
            std::vector<const NodeSchema*> related;
            for (const auto& ref_id : schema->see_also) {
                if (const NodeSchema* target = catalog->find(ref_id)) {
                    related.push_back(target);
                }
            }
            if (!related.empty()) {
                const std::string heading = translator.translate("nodeDocumentation.nodeDocs.seeAlso", "See also");
            append_section_heading(heading.c_str(), utf8_to_wide(heading));
                // NodeDocs' "See also": a disc list indented 32px, one SchemaLink per item 8px apart, drawn as
                // bold italic link text on --bg-700 with a 4px radius (SchemaLink.tsx).
                y += dip(8.0f);
                const int marker_size = dip(6.0f);
                for (const NodeSchema* rel : related) {
                    DrawOp bullet{};
                    bullet.kind = DrawOpKind::Circle;
                    bullet.r = make_rect(detail_x - dip(14.5f) - marker_size / 2, y + (dip(24.0f) - marker_size) / 2,
                        marker_size, marker_size);
                    bullet.color = body_ink;
                    detail_ops.push_back(std::move(bullet));
                    flow.begin(detail_x, y, info_max_x);
                    flow.text_line_height = dip(24.0f);
                    const CategoryInfo* rc = catalog->find_category(rel->category);
                    const std::wstring tip = utf8_to_wide(
                        rc ? (rc->name + " — " + rel->name) : rel->name);
                    flow.emit_pill(
                        rel->name, FontId::BoldItalic, pal.link_fg, theme.bg_700, CLR_INVALID,
                        {}, CLR_INVALID, HitKind::SchemaLink, rel->schema_id, tip,
                        false, false, SelectableText::Include, PillStyle::SchemaLink
                    );
                    flow.finish_line(dip(8.0f));
                    y = flow.y;
                }
            }
        }

        // 6. Live Interactive NodeExample card
        int example_bottom = y;
        if (side_by_side) {
            // The card starts at the top of the scrolled content, like the text column.
            example_bottom = build_example_card(*schema, card_left, info_top);
        } else {
            y += dip(12.0f);
            example_bottom = build_example_card(*schema, card_left, y);
        }

        detail_content_h = std::max(y, example_bottom) + dip(28.0f);
        detail_scroll = std::clamp(detail_scroll, 0, detail_max_scroll());
        if (detail_selection && previous_text != detail_text) clear_detail_selection();
    }

    static bool is_example_edit_hit(const HitTarget& hit) noexcept {
        return hit.kind == HitKind::ExampleNumber || hit.kind == HitKind::ExamplePath || hit.kind == HitKind::ExampleText;
    }

    static bool is_detail_focus_hit(const HitTarget& hit) noexcept {
        switch (hit.kind) {
            case HitKind::ExternalLink:
                return is_safe_external_url(hit.target);
            case HitKind::ExampleDropdown:
            case HitKind::ExampleCheckbox:
            case HitKind::ExampleTab:
            case HitKind::ExampleSliderTrack:
            case HitKind::ExampleLinkedInputs:
            case HitKind::ExampleColorSwatch:
            case HitKind::ExampleSeed:
            case HitKind::ExampleOptional:
                return true;
            default:
                return is_example_edit_hit(hit);
        }
    }

    void set_detail_focus(std::optional<DetailFocusKey> next) {
        if (detail_focus == next) return;
        detail_focus = next;
        detail_space_press.reset();
        select_type_ahead.reset();
        automation.focus_changed(next ? automation_key(*next) : AxKey{});
    }

    int find_detail_hit(const DetailFocusKey& key) const noexcept {
        const auto hit = std::ranges::find_if(detail_hits, [&key](const HitTarget& target) {
            return target.focus_key() == key;
        });
        return hit == detail_hits.end() ? -1 : static_cast<int>(hit - detail_hits.begin());
    }

    AxKey automation_key(DetailFocusKey key) const {
        return {static_cast<uint32_t>(key.kind), {}, key.input_id, automation_view, key.item};
    }

    AxKey automation_tablist(int input_id) const {
        return {kExampleTabList, {}, input_id, automation_view};
    }

    bool automation_visible() const noexcept {
        return open && !closing() && modal && ::IsWindowVisible(modal);
    }

    bool has_virtual_control(const HitTarget& hit) const noexcept {
        if (hit.kind == HitKind::ExampleValidity) return true;
        return is_detail_focus_hit(hit) && !(is_example_edit_hit(hit) && hit.input_id == example_edit_input
            && example_edit && ::IsWindowVisible(example_edit));
    }

    int automation_hit_index(const AxKey& key) const noexcept {
        if (key.document != automation_view || key.kind == 0u
            || key.kind > static_cast<uint32_t>(HitKind::ExampleSeed)) return -1;
        const int index = find_detail_hit({static_cast<HitKind>(key.kind), key.part, key.detail});
        return index >= 0 && has_virtual_control(detail_hits[static_cast<size_t>(index)]) ? index : -1;
    }

    RECT automation_bounds(RECT bounds) const noexcept {
        const RECT viewport = detail_viewport();
        ::OffsetRect(&bounds, viewport.left, viewport.top - detail_scroll);
        RECT visible{};
        if (!::IntersectRect(&visible, &bounds, &viewport)) return {};
        return visible;
    }

    std::vector<AxKey> automation_children(const AxKey& parent) {
        if (!automation_visible() || (parent.kind != 0u
            && (parent.kind != kExampleTabList || parent.document != automation_view))) return {};
        ensure_detail_layout();
        std::vector<AxKey> children;
        for (const auto& hit : detail_hits) {
            if (parent.kind == kExampleTabList) {
                if (hit.kind == HitKind::ExampleTab && hit.input_id == parent.part) {
                    children.push_back(automation_key(hit.focus_key()));
                }
            } else if (hit.kind == HitKind::ExampleTab) {
                if (hit.option_index == 0) children.push_back(automation_tablist(hit.input_id));
            } else if (has_virtual_control(hit) && !hit.skip_tab) {
                children.push_back(automation_key(hit.focus_key()));
            }
        }
        return children;
    }

    std::optional<accessibility::Element> describe_automation(const AxKey& key) {
        if (!automation_visible()) return std::nullopt;
        accessibility::Element item;
        item.enabled = !popup_open;
        if (key.kind == 0u) {
            item.type = UIA_WindowControlTypeId;
            item.name = L"Node Documentation";
            item.automation_id = L"NodeDocumentation";
            item.focusable = item.enabled;
            item.focused = ::GetFocus() == modal && !detail_focus;
            ::GetClientRect(modal, &item.bounds);
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }
        if (key.document != automation_view) return std::nullopt;
        ensure_detail_layout();
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto* input = schema && key.part >= 0 ? schema->find_input(key.part) : nullptr;
        if (key.kind == kExampleTabList) {
            if (!input || find_detail_hit({HitKind::ExampleTab, key.part, 0}) < 0) return std::nullopt;
            item.type = UIA_TabControlTypeId;
            item.name = utf8_to_wide(input->label);
            item.automation_id = L"ExampleTabList." + std::to_wstring(key.part);
            item.patterns = accessibility::Selection;
            for (const auto& tab : detail_hits) {
                if (tab.kind == HitKind::ExampleTab && tab.input_id == key.part) {
                    const auto visible = automation_bounds(tab.r);
                    ::UnionRect(&item.bounds, &item.bounds, &visible);
                }
            }
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }

        const int index = automation_hit_index(key);
        if (index < 0) return std::nullopt;
        const auto& hit = detail_hits[static_cast<size_t>(index)];
        const auto focused = hit.focus_key();
        item.focused = ::GetFocus() == modal && detail_focus == focused;
        item.bounds = automation_bounds(::IsRectEmpty(&hit.keyboard_rect) ? hit.r : hit.keyboard_rect);
        if (hit.kind == HitKind::ExampleValidity) {
            item.type = UIA_TextControlTypeId;
            item.name = hit.tooltip;
            item.automation_id = L"ExampleValidity";
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }
        if (hit.kind == HitKind::ExternalLink) {
            item.type = UIA_HyperlinkControlTypeId;
            item.name = utf8_to_wide(hit.link_label);
            item.automation_id = L"DocumentationLink." + std::to_wstring(hit.markdown_link);
            item.patterns = accessibility::Invoke;
            item.focusable = item.enabled;
            for (const auto& segment : detail_hits) {
                if (segment.skip_tab && segment.focus_key() == focused) {
                    const auto visible = automation_bounds(segment.r);
                    ::UnionRect(&item.bounds, &item.bounds, &visible);
                }
            }
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }
        if (hit.kind == HitKind::ExampleOptional || hit.kind == HitKind::ExampleSeed || hit.kind == HitKind::ExampleColorSwatch) {
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke;
            item.name = hit.kind == HitKind::ExampleColorSwatch && input ? utf8_to_wide(input->label) : hit.tooltip;
            const std::wstring prefix = hit.kind == HitKind::ExampleSeed ? L"ExampleSeed."
                : hit.kind == HitKind::ExampleOptional ? L"ExampleOptional." : L"ExampleColor.";
            item.automation_id = prefix + std::to_wstring(hit.input_id);
            item.focusable = item.enabled;
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }
        if (hit.kind == HitKind::ExampleLinkedInputs) {
            const auto* state = example_link_state(hit.input_id);
            if (!schema || !state) return std::nullopt;
            const auto& group = schema->input_group_controls[static_cast<size_t>(hit.input_id)];
            item.type = UIA_ButtonControlTypeId;
            item.patterns = accessibility::Invoke | accessibility::Toggle;
            item.name = hit.tooltip;
            item.automation_id = L"ExampleLinkedInputs." + std::to_wstring(group.group_id);
            item.toggled = state->linked;
            item.focusable = item.enabled;
            item.offscreen = ::IsRectEmpty(&item.bounds);
            return item;
        }
        if (!input) return std::nullopt;

        item.name = utf8_to_wide(input->label);
        item.help = utf8_to_wide(input->description);
        item.automation_id = L"ExampleInput." + std::to_wstring(input->id);
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        switch (hit.kind) {
            case HitKind::ExampleCheckbox:
                item.type = UIA_CheckBoxControlTypeId;
                item.patterns = accessibility::Toggle;
                item.toggled = inline_dropdown_display_option(*input, value) == &input->options.front();
                break;
            case HitKind::ExampleDropdown: {
                const bool list = inline_dropdown_use_list(*input);
                const auto* option = inline_dropdown_display_option(*input, value);
                item.type = list ? UIA_ButtonControlTypeId : UIA_ComboBoxControlTypeId;
                item.patterns = accessibility::Invoke | accessibility::ExpandCollapse;
                item.expanded = example_dropdown_popup && example_dropdown_trigger == focused;
                item.enabled = item.expanded || (item.enabled && option);
                if (option && list) item.name = utf8_to_wide(option->label);
                if (!list) {
                    item.patterns |= accessibility::Value;
                    if (option) item.value = utf8_to_wide(option->label);
                }
                break;
            }
            case HitKind::ExampleTab:
                item.type = UIA_TabItemControlTypeId;
                item.parent = automation_tablist(input->id);
                item.name = utf8_to_wide(input->options[static_cast<size_t>(hit.option_index)].label);
                item.automation_id += L".Tab." + std::to_wstring(hit.option_index);
                item.patterns = accessibility::SelectionItem;
                item.selected = !hit.skip_tab;
                item.add_replaces_selection = true;
                break;
            case HitKind::ExampleSliderTrack:
            case HitKind::ExampleNumber: {
                const bool slider = hit.kind == HitKind::ExampleSliderTrack;
                item.type = slider ? UIA_SliderControlTypeId : UIA_SpinnerControlTypeId;
                item.automation_id += slider ? L".Slider" : L".Number";
                item.patterns = accessibility::RangeValue;
                item.number = value && value->is_number() ? value->as_number() : input->min_value.value_or(0.0);
                item.minimum = input->min_value.value_or(std::numeric_limits<double>::lowest());
                item.maximum = input->max_value.value_or(std::numeric_limits<double>::max());
                item.small_step = slider && input->slider_scale == "linear" && input->slider_step > 0.0
                    ? input->slider_step : number_draft_rules(*input).controls_step;
                item.large_step = item.small_step * 10.0;
                item.read_only = false;
                if (!slider) {
                    item.patterns |= accessibility::Value;
                    item.value = utf8_to_wide(format_number_for_input(*input, item.number));
                }
                break;
            }
            case HitKind::ExampleText:
            case HitKind::ExamplePath:
                item.type = UIA_EditControlTypeId;
                item.name = example_edit_name(hit, *input);
                item.patterns = accessibility::Value;
                item.read_only = hit.kind == HitKind::ExamplePath;
                if (value && value->is_string()) item.value = utf8_to_wide(example_path_display(*input, value->as_string()));
                break;
            default:
                return std::nullopt;
        }
        item.focusable = item.enabled && !item.expanded;
        item.offscreen = ::IsRectEmpty(&item.bounds);
        return item;
    }

    std::optional<AxKey> find_automation_at(POINT point) {
        if (!automation_visible()) return std::nullopt;
        POINT screen = point;
        if (::ClientToScreen(modal, &screen) && ::WindowFromPoint(screen) != modal) {
            // Native Close, Search and the active EDIT are already served by the HWND host.
            return std::nullopt;
        }
        const int index = hit_detail(point);
        if (index >= 0) {
            const auto& hit = detail_hits[static_cast<size_t>(index)];
            const auto bounds = automation_bounds(::IsRectEmpty(&hit.keyboard_rect) ? hit.r : hit.keyboard_rect);
            if (has_virtual_control(hit) && ::PtInRect(&bounds, point)) return automation_key(hit.focus_key());
        }
        return AxKey{};
    }

    std::optional<AxKey> automation_focus() {
        if (!automation_visible() || ::GetFocus() != modal) return std::nullopt;
        ensure_detail_layout();
        if (detail_focus) {
            auto key = automation_key(*detail_focus);
            if (automation_hit_index(key) >= 0) return key;
        }
        return AxKey{};
    }

    std::vector<AxKey> automation_selection(const AxKey& key) {
        if (key.kind != kExampleTabList || key.document != automation_view || !automation_visible()) return {};
        ensure_detail_layout();
        for (const auto& tab : detail_hits) {
            if (tab.kind == HitKind::ExampleTab && tab.input_id == key.part && !tab.skip_tab) {
                return {automation_key(tab.focus_key())};
            }
        }
        return {};
    }

    void bind_automation() {
        accessibility::Callbacks callbacks{};
        callbacks.describe = [this](const AxKey& key) { return describe_automation(key); };
        callbacks.children = [this](const AxKey& key) { return automation_children(key); };
        callbacks.hit = [this](POINT point) { return find_automation_at(point); };
        callbacks.focus = [this] { return automation_focus(); };
        callbacks.selection = [this](const AxKey& key) { return automation_selection(key); };
        callbacks.act = [this](const AxKey& key, const AxAction& action) { act_automation(key, action); };
        automation.bind(modal, std::move(callbacks));
    }

    bool focus_automation_control(const AxKey& key) {
        finish_example_edit(true);
        ensure_detail_layout();
        const int index = automation_hit_index(key);
        if (index < 0) return false;
        const auto& hit = detail_hits[static_cast<size_t>(index)];
        if (is_example_edit_hit(hit)) return focus_example_edit(hit.input_id, true);
        focus_detail_control(hit);
        invalidate();
        return true;
    }

    void act_automation(const AxKey& key, const AxAction& action) {
        if (!automation_visible()) return;
        if (key.kind == 0u) {
            if (!popup_open && action.command == AxCommand::Focus) {
                set_detail_focus(std::nullopt);
                ::SetFocus(modal);
                invalidate();
            }
            return;
        }
        ensure_detail_layout();
        const int index = automation_hit_index(key);
        if (index < 0) return;
        const auto target = detail_hits[static_cast<size_t>(index)].focus_key();
        if (target.kind == HitKind::ExampleValidity) return;
        if (popup_open) {
            if (action.command == AxCommand::Collapse && example_dropdown_trigger == target) close_example_dropdown();
            return;
        }
        if (action.command == AxCommand::Focus) {
            keyboard_focus_visible = true;
            focus_automation_control(key);
        } else if ((action.command == AxCommand::Expand || action.command == AxCommand::Invoke)
            && target.kind == HitKind::ExampleDropdown) {
            keyboard_focus_visible = true;
            if (focus_automation_control(key)) open_example_dropdown(target);
        } else if ((action.command == AxCommand::Invoke && (target.kind == HitKind::ExternalLink
                || target.kind == HitKind::ExampleColorSwatch || target.kind == HitKind::ExampleSeed || target.kind == HitKind::ExampleOptional))
            || (action.command == AxCommand::Toggle && target.kind == HitKind::ExampleCheckbox)
            || ((action.command == AxCommand::Invoke || action.command == AxCommand::Toggle)
                && target.kind == HitKind::ExampleLinkedInputs)
            || ((action.command == AxCommand::Select || action.command == AxCommand::AddToSelection)
                && target.kind == HitKind::ExampleTab)) {
            activate_detail_hit(index);
        } else if (action.command == AxCommand::SetNumberValue || action.command == AxCommand::SetTextValue) {
            const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
            const auto* input = schema ? schema->find_input(target.input_id) : nullptr;
            if (!input) return;
            if (target.kind == HitKind::ExampleText && action.command == AxCommand::SetTextValue) {
                const auto checked = validate_example_text(*input, action.value);
                if (checked.ok) set_example_value(input->id, checked.canonical_value);
            } else if (target.kind == HitKind::ExampleNumber || target.kind == HitKind::ExampleSliderTrack) {
                const auto number = action.command == AxCommand::SetNumberValue
                    ? normalize_number_draft(number_draft_rules(*input), action.amount)
                    : parse_number_draft(*input, wide_to_utf8(action.value));
                if (!number) return;
                set_example_value(input->id, JsonValue(*number));
                if (target.kind == HitKind::ExampleSliderTrack && example_edit && example_edit_input == input->id) {
                    const auto text = utf8_to_wide(format_number_for_input(*input, *number));
                    ::SetWindowTextW(example_edit, text.c_str());
                    example_edit_dirty = false;
                }
            }
        }
    }

    void reveal_detail_rect(RECT bounds) {
        const int first = static_cast<int>(bounds.top);
        const int last = static_cast<int>(bounds.bottom);
        if (first < detail_scroll) detail_scroll = std::max(0, first);
        else if (last > detail_scroll + detail_viewport_h()) {
            detail_scroll = std::min(detail_max_scroll(), last - detail_viewport_h());
        }
        detail_wheel_scroll.cancel();
    }

    static std::string_view example_path_display(const InputSchema& input, std::string_view path) noexcept {
        return input.kind == "file" ? file_input_display_basename(path) : path;
    }

    static const wchar_t* example_path_prompt(const InputSchema& input) noexcept {
        return input.kind == "directory" ? L"Click to select..." : L"Click to select a file...";
    }

    static std::wstring example_edit_name(const HitTarget& hit, const InputSchema& input) {
        if (hit.kind == HitKind::ExamplePath) return example_path_prompt(input);
        return utf8_to_wide(hit.kind == HitKind::ExampleText && !input.placeholder.empty() ? input.placeholder : input.label);
    }

    const HitTarget* example_hit(int input_id) const noexcept {
        const auto hit = std::ranges::find_if(detail_hits, [input_id](const HitTarget& entry) {
            return entry.input_id == input_id && is_example_edit_hit(entry);
        });
        return hit == detail_hits.end() ? nullptr : &*hit;
    }

    void position_example_edit() {
        if (!example_edit || example_edit_input < 0) return;
        const HitTarget* hit = example_hit(example_edit_input);
        const RECT viewport = detail_viewport();
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto* input = hit && schema ? schema->find_input(hit->input_id) : nullptr;
        const bool compact_number = input && input->kind == "slider";
        RECT field{};
        if (hit) {
            field = hit->editor_rect;
            ::OffsetRect(&field, viewport.left, viewport.top - detail_scroll);
            if (::IsRectEmpty(&field)) field = {};
        }
        const int font_height = dip(compact_number ? 12.0f : 14.0f);
        apply_edit_font(example_edit, font_height, presented_example_font, presented_example_font_height);
        if (!::IsRectEmpty(&field) && canvas_font && canvas_font->base_px > 0.0f
            && (::GetWindowLongPtrW(example_edit, GWL_STYLE) & ES_MULTILINE) == 0) {
            // As the node editor: one GDI line tall, with its baseline on the resting text's, so the EDIT's own
            // line repaints cover its whole client and caret.
            if (const HDC dc = ::GetDC(example_edit)) {
                const HGDIOBJ old = ::SelectObject(dc, presented_example_font);
                TEXTMETRICW metrics{};
                const BOOL measured = ::GetTextMetricsW(dc, &metrics);
                ::SelectObject(dc, old);
                ::ReleaseDC(example_edit, dc);
                if (measured) {
                    const float ascent = canvas_font->ascent * static_cast<float>(font_height) / canvas_font->base_px;
                    field.top += std::lround(ascent - static_cast<float>(metrics.tmAscent));
                    field.bottom = field.top + metrics.tmHeight;
                }
            }
        }

        const auto rect = field;
        const auto visible = viewport;
        const RECT full{0, 0, rect.right - rect.left, rect.bottom - rect.top};
        RECT clip{};
        if (::IntersectRect(&clip, &rect, &visible)) ::OffsetRect(&clip, -rect.left, -rect.top);
        const bool clipped = !::EqualRect(&clip, &full);
        if (clipped != presented_example_clip.has_value()
            || (presented_example_clip && !::EqualRect(&clip, &*presented_example_clip))) {
            const HRGN region = clipped ? ::CreateRectRgnIndirect(&clip) : nullptr;
            if ((clipped && !region) || !::SetWindowRgn(example_edit, region, TRUE)) {
                if (region) ::DeleteObject(region);
                finish_example_edit(true);
                return;
            }
            // Clip the full EDIT without changing its text origin at the viewport edge.
            presented_example_clip = clipped ? std::optional{clip} : std::nullopt;
        }
        if (!::EqualRect(&rect, &presented_example_bounds)) {
            if (!::SetWindowPos(example_edit, nullptr, rect.left, rect.top, full.right, full.bottom,
                SWP_NOZORDER | SWP_NOACTIVATE)) {
                finish_example_edit(true);
                return;
            }
            presented_example_bounds = rect;
        }
    }

    void copy_example_linked_value(
        const NodeSchema& schema, const InputGroupControlSchema& group, const JsonValue& value
    ) {
        for (const auto index : group.input_indices) example_input_data.set(schema.input_id_keys[index], value);
        example_invalid_reason.reset();
    }

    void set_example_value(int input_id, JsonValue value) {
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto input_index = schema ? schema->find_input_index(input_id) : std::nullopt;
        const int group_index = input_index ? example_linked_group(*schema, *input_index) : -1;
        auto* state = example_link_state(group_index);
        if (state) state->last_used_input = input_id;
        if (state && state->linked && value.is_number()) {
            copy_example_linked_value(*schema, schema->input_group_controls[static_cast<size_t>(group_index)], value);
        } else {
            example_input_data.set(std::to_string(input_id), std::move(value));
            example_invalid_reason.reset();
        }
        detail_dirty = true;
        if (input_index && classify_input_kind(schema->inputs[*input_index].kind) == InputEditorKind::Dropdown) {
            automation.structure_changed();
        }
        invalidate();
    }

    void toggle_example_link(const HitTarget& target) {
        const auto key = automation_key(target.focus_key());
        finish_example_edit(true);
        ensure_detail_layout();
        if (automation_hit_index(key) < 0) return;
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        auto* state = example_link_state(target.input_id);
        if (!schema || !state) return;
        const auto& group = schema->input_group_controls[static_cast<size_t>(target.input_id)];
        state->linked = !state->linked;
        if (state->linked) {
            // Documentation examples have no wired inputs.
            const size_t source = schema->find_input_index(state->last_used_input).value_or(group.input_indices.front());
            if (const auto* value = example_input_data.find(schema->input_id_keys[source])) {
                const JsonValue chosen = *value;
                copy_example_linked_value(*schema, group, chosen);
            }
        }
        detail_dirty = true;
        hide_tooltip();
        if (::UiaClientsAreListening()) {
            automation.name_changed(key, target.tooltip, example_link_label(translator, *schema, group, state->linked));
        }
        invalidate();
    }

    static InputValueValidation validate_example_text(const InputSchema& input, std::wstring draft) {
        const auto text = clean_native_edit_text(std::move(draft), utf8_to_wide(input.invalid_pattern), input.max_length);
        return validate_and_canonicalize_input_value(input, JsonValue(wide_to_utf8(text)));
    }

    void commit_example_edit() {
        if (!std::exchange(example_edit_dirty, false) || example_edit_input < 0 || !catalog) return;
        const auto* schema = catalog->find(selected_schema_id);
        const auto* input = schema ? schema->find_input(example_edit_input) : nullptr;
        if (!input) return;
        const auto kind = classify_input_kind(input->kind);
        const JsonValue* previous = resolve_effective_input_value(*schema, example_input_data, input->id);
        if (kind == InputEditorKind::Text) {
            const auto checked = validate_example_text(*input, read_edit_wide(example_edit));
            if (checked.ok && (!previous || *previous != checked.canonical_value)) {
                set_example_value(input->id, checked.canonical_value);
            } else if (!checked.ok && example_input_data.erase(std::to_string(input->id))) {
                example_invalid_reason.reset();
                detail_dirty = true;
                invalidate();
            }
        } else if (kind == InputEditorKind::Number || kind == InputEditorKind::Slider) {
            const auto value = parse_number_draft(*input, read_edit_utf8(example_edit));
            if (value) set_example_value(input->id, JsonValue(*value));
        }
    }

    bool step_example_number(bool increment) {
        const HitKind kind = increment ? HitKind::ExampleStepPlus : HitKind::ExampleStepMinus;
        const auto hit = std::ranges::find_if(detail_hits, [&](const HitTarget& target) {
            return target.input_id == example_edit_input && target.kind == kind;
        });
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(example_edit_input) : nullptr;
        if (!input || hit == detail_hits.end()) return false;
        commit_example_edit();
        activate_detail_hit(static_cast<int>(hit - detail_hits.begin()));
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        if (value && value->is_number()) {
            ::SetWindowTextW(example_edit, utf8_to_wide(format_number_for_input(*input, value->as_number())).c_str());
            ::SendMessageW(example_edit, EM_SETSEL, 0, -1);
            example_edit_dirty = false;
        }
        return true;
    }

    void finish_example_edit(bool commit) {
        if (example_edit_input < 0) return;
        if (commit) commit_example_edit();
        example_edit_input = -1;
        example_edit_dirty = false;
        ::ShowWindow(example_edit, SW_HIDE);
        automation.structure_changed();
        invalidate();
    }

    void discard_example_edit() noexcept {
        if (!example_edit) return;
        const HWND edit = std::exchange(example_edit, nullptr);
        if (last_focus == edit) last_focus = nullptr;
        accessibility::set_native_name(edit, nullptr);
        ::DestroyWindow(edit);
        example_edit_owner_input = -1;
        presented_example_bounds = {};
        presented_example_clip.reset();
        presented_example_font_height = 0;
    }

    void press_example_path(int input_id) {
        if (!open || closing() || popup_open) return;
        if (!focus_example_edit(input_id, false)) ::SetFocus(modal);
        ::SetCapture(modal);
        if (::GetCapture() == modal) pressed_example_path = input_id;
    }

    void cancel_example_path_press() noexcept {
        if (std::exchange(pressed_example_path, -1) >= 0 && ::GetCapture() == modal) ::ReleaseCapture();
    }

    void pick_example_path(int input_id) {
        if (!open || closing() || popup_open || !path_picker_cb) return;
        const auto catalog_before = catalog;
        const std::string schema_id = selected_schema_id;
        const auto* schema = catalog_before ? catalog_before->find(schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(input_id) : nullptr;
        if (!input || (input->kind != "file" && input->kind != "directory")) return;
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input_id);
        const std::string current = value && value->is_string() ? value->as_string() : std::string{};
        const HWND dialog = modal;
        hide_tooltip();
        popup_open = true;
        const auto picked = path_picker_cb(dialog, schema_id, *input, current);
        popup_open = false;

        if (!open || closing() || modal != dialog || selected_schema_id != schema_id) return;
        const auto* current_schema = catalog ? catalog->find(schema_id) : nullptr;
        const auto* current_input = current_schema ? current_schema->find_input(input_id) : nullptr;
        if (!current_input || current_input->kind != input->kind) return;
        if (picked && !picked->empty()) {
            set_example_value(input_id, JsonValue(*picked));
            if (example_edit_input == input_id) {
                const auto text = utf8_to_wide(example_path_display(*current_input, *picked));
                ::SetWindowTextW(example_edit, text.c_str());
                example_edit_dirty = false;
            }
        }
        if (::GetActiveWindow() == owner) ::SetActiveWindow(modal);
        if (::GetActiveWindow() == modal && focus_example_edit(input_id, false)) last_focus = example_edit;
    }

    bool focus_example_edit(int input_id, bool select_text) {
        if (example_edit_input != input_id) finish_example_edit(true);
        ensure_detail_layout();
        const auto* hit = example_hit(input_id);
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(input_id) : nullptr;
        if (!hit || !input) return false;
        if (example_edit_input == input_id) {
            ::SetFocus(example_edit);
            return true;
        }
        const bool path = hit->kind == HitKind::ExamplePath;
        const bool text_field = hit->kind == HitKind::ExampleText;
        const bool multiline = text_field && input->multiline;
        if (example_edit && example_edit_owner_input != input_id) {
            // The same native provider must never start acting on a different field.
            discard_example_edit();
        }
        if (!example_edit) {
            const DWORD style = WS_CHILD | WS_TABSTOP
                | (multiline ? ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN : ES_AUTOHSCROLL);
            example_edit = ::CreateWindowExW(0, L"EDIT", L"", style,
                0, 0, 0, 0, modal, reinterpret_cast<HMENU>(static_cast<UINT_PTR>(kDocExampleEditId)), hinstance, nullptr);
            if (!example_edit) return false;
            if (!::SetWindowSubclass(example_edit, example_edit_proc, 1u, reinterpret_cast<DWORD_PTR>(this))) {
                ::DestroyWindow(std::exchange(example_edit, nullptr));
                return false;
            }
            example_edit_owner_input = input_id;
        }

        const JsonValue* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        std::string text;
        if (path || text_field) {
            if (value && value->is_string()) text = path ? example_path_display(*input, value->as_string()) : value->as_string();
        } else {
            text = format_number_for_input(*input,
                value && value->is_number() ? value->as_number() : input->min_value.value_or(0.0));
        }
        std::wstring cue;
        if (path) cue = example_path_prompt(*input);
        else if (text_field) cue = utf8_to_wide(inline_text_placeholder(*input));
        ::SendMessageW(example_edit, EM_SETREADONLY, path, 0);
        constexpr size_t max_edit_text = 0x7FFFFFFEu;
        const size_t limit = text_field ? input->max_length.value_or(max_edit_text) : max_edit_text;
        ::SendMessageW(example_edit, EM_SETLIMITTEXT, std::min(limit, max_edit_text), 0);
        if (!attach_edit_cue(example_edit, std::move(cue), example_placeholder_ink())) {
            discard_example_edit();
            return false;
        }
        auto displayed = utf8_to_wide(text);
        if (multiline) displayed = multiline_display_text(displayed);
        ::SetWindowTextW(example_edit, displayed.c_str());
        accessibility::set_native_name(example_edit, example_edit_name(*hit, *input).c_str());
        example_edit_input = input_id;
        set_detail_focus(std::nullopt);
        reveal_detail_rect(hit->r);
        position_example_edit();
        if (example_edit_input != input_id) return false;
        ::ShowWindow(example_edit, SW_SHOWNA);
        automation.structure_changed();
        ::SetFocus(example_edit);
        if (select_text && !text_field) ::SendMessageW(example_edit, EM_SETSEL, 0, -1);
        invalidate();
        return true;
    }

    void move_tab_focus(bool backwards) {
        const HWND current = ::GetFocus();
        auto previous = current == modal ? detail_focus : std::nullopt;
        if (current == example_edit) {
            if (const auto* hit = example_hit(example_edit_input)) previous = hit->focus_key();
            finish_example_edit(true);
        }
        ensure_detail_layout();
        std::vector<DetailFocusKey> stops;
        for (const auto& hit : detail_hits) {
            if (!hit.skip_tab && is_detail_focus_hit(hit)) stops.push_back(hit.focus_key());
        }
        int active = -1;
        if (current == close_button) active = 0;
        else if (current == search_edit) active = 1;
        else if (previous) {
            const auto stop = std::ranges::find_if(stops, [&previous](const DetailFocusKey& candidate) {
                // An unselected tab may have roving focus, but its group has one Tab stop.
                return candidate == *previous || (candidate.kind == HitKind::ExampleTab
                    && previous->kind == candidate.kind && previous->input_id == candidate.input_id);
            });
            if (stop != stops.end()) active = static_cast<int>(stop - stops.begin()) + 2;
        }
        const int count = static_cast<int>(stops.size()) + 2;
        const int next = active < 0 ? 0 : (active + (backwards ? count - 1 : 1)) % count;
        set_detail_focus(std::nullopt);
        if (next == 0) {
            ::SetFocus(close_button);
        } else if (next == 1) {
            ::SetFocus(search_edit);
        } else {
            const auto& key = stops[static_cast<size_t>(next - 2)];
            const int hit_id = find_detail_hit(key);
            if (hit_id >= 0) {
                const auto& hit = detail_hits[static_cast<size_t>(hit_id)];
                if (is_example_edit_hit(hit)) {
                    if (!focus_example_edit(key.input_id, true)) ::SetFocus(close_button);
                } else {
                    focus_detail_control(hit);
                }
            }
        }
        invalidate();
    }

    void focus_detail_control(const HitTarget& hit) {
        const auto key = hit.focus_key();
        RECT bounds = hit.r;
        // Each Markdown link is a single control even when its text wraps.
        if (hit.kind == HitKind::ExternalLink) {
            for (const auto& segment : detail_hits) {
                if (segment.focus_key() == key) ::UnionRect(&bounds, &bounds, &segment.r);
            }
        }
        set_detail_focus(key);
        ::SetFocus(modal);
        reveal_detail_rect(bounds);
    }

    // -----------------------------------------------------------------------
    // Painting
    // -----------------------------------------------------------------------
    bool paint_icon(HDC dc, std::string_view name, const RECT& r, COLORREF color) {
        const auto mask = resolve_ui_icon_mask(icon_masks, name);
        return !mask.empty() && icon_painter.paint(dc, mask, r, color);
    }

    bool paint_selected_body_text(HDC dc, const DrawOp& op, const RECT& rect, HFONT font) const {
        if (!detail_selection || op.body_text_length == 0) return false;
        const auto [start, end] = std::minmax(detail_selection->first, detail_selection->second);
        const auto first = std::max(start, op.body_text_start);
        const auto last = std::min(end, op.body_text_start + op.body_text_length);
        if (first >= last) return false;
        const auto text = std::wstring_view(detail_text).substr(op.body_text_start, op.body_text_length);
        const DocGlyphRun run(dc, font, text);
        if (!run.layout) return false;
        const auto* metrics = ::ScriptString_pSize(run.layout);
        if (!metrics) return false;
        const int top = rect.top + (rect.bottom - rect.top - metrics->cy) / 2;
        ::SetTextColor(dc, op.color);
        ::SetBkMode(dc, TRANSPARENT);
        return SUCCEEDED(::ScriptStringOut(run.layout, rect.left, top, ETO_CLIPPED, &rect,
            static_cast<int>(first - op.body_text_start), static_cast<int>(last - op.body_text_start), FALSE));
    }

    void paint_modal(HDC dc) {
        if (modal_w <= 0 || modal_h <= 0) return;
        const RECT full{0, 0, modal_w, modal_h};
        fill_rect_color(dc, full, pal.modal_bg);

        if (needs_detail_layout()) {
            rebuild_detail_layout(dc);
        }
        position_example_edit();

        // 1. Modal Header (56 DIP)
        const int hh = header_h();
        const int icon_size = dip(20.0f);
        const RECT title_icon = make_rect(dip(24.0f), (hh - icon_size) / 2, icon_size, icon_size);
        paint_icon(dc, "BsFillJournalBookmarkFill", title_icon, pal.fg_primary);
        const int title_x = title_icon.right + dip(8.0f);
        const RECT close_r = close_button_rect();
        draw_text_with_highlights(
            dc, {title_x, 0, close_r.left - dip(12.0f), hh},
            "Node Documentation", get_font(FontId::Title), pal.body_ink, DT_LEFT, {}, pal, false, true
        );
        if (keyboard_focus_visible && ::GetFocus() == close_button) {
            RECT outline = close_r;
            ::InflateRect(&outline, dip(3.0f), dip(3.0f));
            draw_rounded_rect(dc, outline, dip(9.0f), blend_rgb(pal.modal_bg, RGB(66, 153, 225), 3, 5));
        }

        // 2. Left Sidebar (SearchBar + Categorized NodesList)
        const int lw = left_pane_w();
        const int lt = list_top();
        // The stock filled Input: a 2px border, transparent at rest; when focused the fill gives way to the
        // list's background and the border takes the focus colour (blue.300 dark, blue.500 light).
        const RECT field = search_field_rect();
        if (::GetFocus() == search_edit) {
            const int border = dip(2.0f);
            fill_rect_color(dc, field, pal.link_fg);
            fill_rect_color(dc, {field.left + border, field.top + border, field.right - border, field.bottom - border},
                search_field_fill());
        } else {
            fill_rect_color(dc, field, search_field_fill());
        }
        // The 40px left and right elements centre their icons; the clear icon is 66% of the 16px text.
        const int search_icon = dip(16.0f);
        paint_icon(dc, "SearchIcon", make_rect(field.left + (search_bar_h() - search_icon) / 2,
                   field.top + (search_bar_h() - search_icon) / 2, search_icon, search_icon), pal.fg_muted);
        if (!search_query.empty()) {
            const RECT cr = search_clear_rect();
            const int csz = dip(10.5f);
            const bool clear_hot = chrome_hover == 1 || chrome_press == 1;
            paint_icon(dc, "CloseIcon", make_rect((cr.left + cr.right - csz) / 2,
                       (cr.top + cr.bottom - csz) / 2, csz, csz), clear_hot ? pal.fg_primary : pal.fg_muted);
        }

        // Scrollable node list
        {
            const int saved = ::SaveDC(dc);
            ::IntersectClipRect(dc, 0, lt, lw, modal_h);
            const int sb_w = dip(11.0f);
            // Rows fill the list up to its always-present scrollbar track.
            const int row_right = list_scroll_track().left;
            // Chakra's body text: whiteAlpha.900 over the row in dark themes, gray.800 in light ones.
            const auto row_ink = [&](COLORREF bg) {
                return pal.is_light ? theme.body_ink : blend_rgb(bg, theme.body_ink, 92, 100);
            };
            for (size_t i = 0; i < list_rows.size(); ++i) {
                const auto& r = list_rows[i];
                const int y = lt + r.top - list_scroll;
                if (y + r.height < lt) continue;
                if (y >= modal_h) break;

                if (r.is_empty) {
                    draw_text_with_highlights(
                        dc, {dip(12.0f), y, lw - sb_w, y + r.height},
                        r.text, get_font(FontId::Regular), pal.fg_muted, DT_CENTER, {}, pal, false, true
                    );
                } else if (r.is_category) {
                    // Centred icon and name on the 24px line below the 16px top padding.
                    const int line_top = y + dip(16.0f);
                    const int line_h = dip(24.0f);
                    const int isz = dip(16.0f);
                    const int gap = dip(8.0f);
                    const HFONT font = get_font(FontId::Regular16);
                    const int text_w = std::min(static_cast<int>(measure_utf8_text(dc, font, r.text).cx),
                                                std::max(0, row_right - isz - gap - dip(16.0f)));
                    const int start_x = std::max(dip(8.0f), (row_right - isz - gap - text_w) / 2);
                    const RECT ir = make_rect(start_x, line_top + (line_h - isz) / 2, isz, isz);
                    if (!paint_icon(dc, r.icon, ir, r.accent)) {
                        paint_icon(dc, "BsQuestionDiamond", ir, theme.neutral_500);
                    }
                    draw_text_with_highlights(
                        dc, {ir.right + gap, line_top, ir.right + gap + text_w, line_top + line_h},
                        r.text, font, row_ink(pal.modal_bg), DT_LEFT, {}, pal, false, true
                    );
                    fill_rect_color(dc, {0, y + r.height - 1, row_right, y + r.height}, theme.neutral_500);
                } else {
                    const bool selected = (r.schema_id == selected_schema_id);
                    const bool hovered = (static_cast<int>(i) == list_hover_row);
                    const COLORREF bg = (selected || hovered) ? theme.bg_700 : pal.modal_bg;
                    const int bottom = y + r.height - 1;
                    fill_rect_color(dc, {0, y, row_right, bottom}, bg);
                    fill_rect_color(dc, {0, bottom, row_right, y + r.height}, theme.neutral_500);
                    // The category-coloured left border covers the divider, so the rows' borders form one bar.
                    const int border_w = dip(selected ? 8.0f : 4.0f);
                    fill_rect_color(dc, {0, y, border_w, y + r.height}, r.accent);

                    const COLORREF ink = row_ink(bg);
                    const int isz = dip(16.0f);
                    const RECT ir = make_rect(border_w + dip(8.0f), y + (bottom - y - isz) / 2, isz, isz);
                    if (!paint_icon(dc, r.icon, ir, ink)) {
                        paint_icon(dc, "BsQuestionDiamond", ir, theme.neutral_500);
                    }
                    draw_text_with_highlights(
                        dc, {ir.right + dip(8.0f), y + dip(8.0f), row_right - dip(8.0f), bottom - dip(8.0f)},
                        r.text, get_font(FontId::Regular16), ink, DT_LEFT, {}, pal, false, true
                    );
                }
            }
            ::RestoreDC(dc, saved);

            const RECT thumb = list_scroll_thumb();
            if (thumb.bottom > thumb.top) {
                draw_rounded_rect(dc, thumb, dip(4.5f), pal.scrollbar_thumb);
            }
        }


        // 3. Right Detail Pane
        {
            const RECT vp = detail_viewport();
            const int saved = ::SaveDC(dc);
            // The stock scroll area cuts content off inside the modal body's 8px vertical padding.
            ::IntersectClipRect(dc, vp.left, vp.top + dip(8.0f), vp.right, vp.bottom - dip(8.0f));

            const int ox = vp.left;
            const int oy = vp.top - detail_scroll;
            for (const auto& op : detail_ops) {
                const RECT r{op.r.left + ox, op.r.top + oy, op.r.right + ox, op.r.bottom + oy};
                if (r.bottom < vp.top || r.top > vp.bottom) continue;

                const bool is_hovered = (op.hit_id >= 0 && op.hit_id == detail_hover_hit);
                switch (op.kind) {
                    case DrawOpKind::Rect: {
                        COLORREF fill = op.color;
                        if (is_hovered && fill != CLR_INVALID) {
                            fill = blend_rgb(fill, pal.fg_primary, 1, 10);
                        }
                        draw_rounded_rect(dc, r, op.radius, fill, op.border);
                        break;
                    }
                    case DrawOpKind::ExampleCard:
                        example_painter.draw(dc, r.left, r.top);
                        break;
                    case DrawOpKind::Divider:
                        fill_rect_color(dc, r, op.color);
                        break;
                    case DrawOpKind::Circle:
                        draw_circle(dc, r, op.color, op.border);
                        break;
                    case DrawOpKind::Icon:
                        if (!paint_icon(dc, op.text, r, op.color)) {
                            paint_icon(dc, "BsQuestionDiamond", r, pal.fg_muted);
                        }
                        break;
                    case DrawOpKind::Text: {
                        const HFONT f = detail_text_font(op);
                        if (paint_selected_body_text(dc, op, r, f)) break;
                        draw_text_with_highlights(
                            dc, r, op.text, f, op.color, op.align,
                            search_result.matched_terms, pal, op.highlight_terms, false
                        );
                        break;
                    }
                }
            }
            if (example_edit && ::GetFocus() == example_edit) {
                if (const auto* hit = example_hit(example_edit_input)) {
                    RECT focused = ::IsRectEmpty(&hit->keyboard_rect) ? hit->r : hit->keyboard_rect;
                    ::OffsetRect(&focused, ox, oy);
                    draw_rounded_rect(dc, focused, dip(5.0f), CLR_INVALID, pal.link_fg);
                }
            } else if (keyboard_focus_visible && ::GetFocus() == modal && detail_focus) {
                const auto kind = detail_focus->kind;
                const int radius = kind == HitKind::ExternalLink ? 0 : dip(6.0f);
                const auto background = kind == HitKind::ExternalLink ? pal.modal_bg : pal.node_card_bg;
                const auto color = blend_rgb(background, RGB(66, 153, 225), 3, 5);
                const auto paint_focus = [&](RECT bounds) {
                    if (::IsRectEmpty(&bounds)) return;
                    ::OffsetRect(&bounds, ox, oy);
                    for (int inset = 0; inset < dip(3.0f); ++inset) {
                        ::InflateRect(&bounds, 1, 1);
                        draw_rounded_rect(dc, bounds, radius, CLR_INVALID, color);
                    }
                };
                RECT row{};
                for (const auto& hit : detail_hits) {
                    if (hit.focus_key() != *detail_focus) continue;
                    const RECT bounds = ::IsRectEmpty(&hit.keyboard_rect) ? hit.r : hit.keyboard_rect;
                    if (!::IsRectEmpty(&row) && row.top != bounds.top) {
                        paint_focus(row);
                        row = {};
                    }
                    ::UnionRect(&row, &row, &bounds);
                }
                paint_focus(row);
            }
            ::RestoreDC(dc, saved);

            const RECT thumb = detail_scroll_thumb();
            if (thumb.bottom > thumb.top) {
                draw_rounded_rect(dc, thumb, dip(4.5f), pal.scrollbar_thumb);
            }
        }

        // Crisp 1px outer modal border.
        draw_rounded_rect(dc, full, 0, CLR_INVALID, pal.divider);
    }

    // -----------------------------------------------------------------------
    // Hit Testing & Interactive Example Actions
    // -----------------------------------------------------------------------
    int hit_chrome(POINT pt) const noexcept {
        const RECT clear_r = search_clear_rect();
        if (!::IsRectEmpty(&clear_r) && ::PtInRect(&clear_r, pt)) return 1;
        return -1;
    }

    int hit_list_row(POINT pt) const noexcept {
        const int lw = left_pane_w();
        if (pt.x < 0 || pt.x >= lw - dip(9.0f) || pt.y < list_top() || pt.y >= modal_h) return -1;
        const int cy = pt.y - list_top() + list_scroll;
        for (size_t i = 0; i < list_rows.size(); ++i) {
            const auto& r = list_rows[i];
            if (cy >= r.top && cy < r.top + r.height) {
                return (!r.is_category && !r.is_empty) ? static_cast<int>(i) : -1;
            }
        }
        return -1;
    }

    int hit_detail(POINT pt) const noexcept {
        const RECT vp = detail_viewport();
        if (pt.x < vp.left || pt.x >= vp.right - dip(9.0f) || pt.y < vp.top || pt.y >= vp.bottom) {
            return -1;
        }
        const POINT local{pt.x - vp.left, pt.y - vp.top + detail_scroll};
        for (size_t i = detail_hits.size(); i > 0; --i) {
            const auto& h = detail_hits[i - 1];
            if (::PtInRect(&h.r, local)) return static_cast<int>(i - 1);
        }
        return -1;
    }

    const DrawOp* detail_text_run_at(POINT pt, bool extend) const noexcept {
        RECT vp = detail_viewport();
        vp.right -= dip(9.0f);
        if (::IsRectEmpty(&vp) || (!extend && !::PtInRect(&vp, pt))) return nullptr;
        const POINT local{std::clamp(pt.x, vp.left, vp.right - 1) - vp.left,
            std::clamp(pt.y, vp.top, vp.bottom - 1) - vp.top + detail_scroll};
        const DrawOp* closest = nullptr;
        LONG closest_y = std::numeric_limits<LONG>::max();
        LONG closest_x = std::numeric_limits<LONG>::max();
        for (const auto& op : detail_ops) {
            if (op.body_text_length == 0) continue;
            if (::PtInRect(&op.r, local)) return &op;
            if (!extend) continue;
            const LONG dy = std::max({op.r.top - local.y, local.y - op.r.bottom + 1, 0L});
            const LONG dx = std::max({op.r.left - local.x, local.x - op.r.right + 1, 0L});
            if (dy < closest_y || (dy == closest_y && dx < closest_x)) {
                closest = &op;
                closest_y = dy;
                closest_x = dx;
            }
        }
        return closest;
    }

    std::optional<size_t> detail_text_hit(POINT pt, bool extend) {
        ensure_detail_layout();
        const DrawOp* op = detail_text_run_at(pt, extend);
        if (!op) return std::nullopt;
        const auto text = std::wstring_view(detail_text).substr(op->body_text_start, op->body_text_length);
        const int x = std::min(pt.x, detail_viewport().right - dip(9.0f)) - detail_viewport().left - op->r.left;
        int offset = x < (op->r.right - op->r.left) / 2 ? 0 : static_cast<int>(text.size());
        if (const HDC dc = ::GetDC(modal)) {
            {
                const DocGlyphRun run(dc, detail_text_font(*op), text);
                int character = 0;
                int trailing = 0;
                if (run.layout && SUCCEEDED(::ScriptStringXtoCP(run.layout, x, &character, &trailing))) {
                    const int length = static_cast<int>(text.size());
                    offset = std::clamp(character + trailing, 0, length);
                    const auto* stops = ::ScriptString_pLogAttr(run.layout);
                    while (stops && offset > 0 && offset < length && !stops[offset].fCharStop) {
                        offset += trailing > 0 ? 1 : -1;
                    }
                }
            }
            ::ReleaseDC(modal, dc);
        }
        return op->body_text_start + static_cast<size_t>(offset);
    }

    int detail_selection_scroll_direction(POINT pt) const noexcept {
        const RECT vp = detail_viewport();
        if (pt.y < vp.top && detail_scroll > 0) return -1;
        if (pt.y >= vp.bottom && detail_scroll < detail_max_scroll()) return 1;
        return 0;
    }

    void extend_detail_selection(POINT pt) {
        if (!detail_selection_drag || !detail_selection) return;
        const auto position = detail_text_hit(pt, true);
        if (!detail_selection_drag || !detail_selection) return;
        auto& drag = *detail_selection_drag;
        drag.pointer = pt;
        if (position && *position != detail_selection->second) {
            detail_selection->second = *position;
            detail_press_hit = -1;
            invalidate();
        }
        if (std::abs(pt.x - drag.origin.x) > dip(3.0f) || std::abs(pt.y - drag.origin.y) > dip(3.0f)) {
            detail_press_hit = -1;
        }
        const bool should_scroll = detail_selection_scroll_direction(pt) != 0;
        if (should_scroll && !detail_selection_scroll_timer) {
            detail_selection_scroll_timer = ::SetTimer(modal, kDocSelectionScrollTimer, 30, nullptr) != 0;
        } else if (!should_scroll && std::exchange(detail_selection_scroll_timer, false)) {
            ::KillTimer(modal, kDocSelectionScrollTimer);
        }
    }

    bool is_clickable_hit(int hit_id) const noexcept {
        if (hit_id < 0 || static_cast<size_t>(hit_id) >= detail_hits.size()) return false;
        const HitKind k = detail_hits[static_cast<size_t>(hit_id)].kind;
        return k != HitKind::None && k != HitKind::TooltipOnly && k != HitKind::ExampleValidity;
    }

    void update_example_slider_from_mouse(int client_x) {
        if (slider_drag_input_id < 0 || !catalog) return;
        const NodeSchema* schema = catalog->find(selected_schema_id);
        const InputSchema* input = schema ? schema->find_input(slider_drag_input_id) : nullptr;
        if (!input) return;

        const RECT vp = detail_viewport();
        const int lx = client_x - vp.left;
        const int span = std::max(1, static_cast<int>(slider_drag_track.right - slider_drag_track.left));
        const double frac = std::clamp(static_cast<double>(lx - slider_drag_track.left) / span, 0.0, 1.0);
        double next_val = 0.0;
        if (const auto sv = slider_value_for_fraction(*input, frac)) {
            next_val = *sv;
        } else {
            const double lo = input->min_value.value_or(0.0);
            const double hi = input->max_value.value_or(100.0);
            next_val = lo + frac * (hi - lo);
        }
        next_val = clamp_number_for_input(*input, next_val);
        if (const auto index = schema->find_input_index(input->id);
            slider_drag_draft || (index && example_link_state(example_linked_group(*schema, *index)))) {
            // The thumb has a local draft while held; peers change on release.
            slider_drag_draft = next_val;
        } else {
            set_example_value(input->id, JsonValue(next_val));
            return;
        }
        detail_dirty = true;
        invalidate();
    }

    void activate_detail_hit(int hit_id) {
        if (hit_id < 0 || static_cast<size_t>(hit_id) >= detail_hits.size()) return;
        detail_wheel_scroll.cancel();
        const HitTarget ht = detail_hits[static_cast<size_t>(hit_id)];
        switch (ht.kind) {
            case HitKind::SchemaLink:
                select_schema(ht.target, true);
                break;
            case HitKind::ExternalLink: {
                if (!is_safe_external_url(ht.target)) return;
                const std::wstring wurl = utf8_to_wide(ht.target);
                const auto res = reinterpret_cast<intptr_t>(
                    ::ShellExecuteW(modal, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL));
                if (res <= 32 && notice_cb) {
                    notice_cb("Could not open link: " + ht.target, true);
                }
                break;
            }
            case HitKind::ExampleCheckbox: {
                const NodeSchema* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
                const InputSchema* input = schema ? schema->find_input(ht.input_id) : nullptr;
                if (!input || input->options.size() < 2) break;
                const JsonValue* cur = resolve_effective_input_value(*schema, example_input_data, input->id);
                const auto* option = inline_dropdown_display_option(*input, cur);
                const JsonValue& next = option == &input->options.front()
                    ? input->options[1].value : input->options[0].value;
                set_example_value(input->id, next);
                break;
            }
            case HitKind::ExampleTab: {
                const NodeSchema* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
                const InputSchema* input = schema ? schema->find_input(ht.input_id) : nullptr;
                if (!input || ht.option_index < 0
                    || static_cast<size_t>(ht.option_index) >= input->options.size()) break;
                set_example_value(input->id, input->options[static_cast<size_t>(ht.option_index)].value);
                automation.selection_changed(automation_key(ht.focus_key()));
                break;
            }
            case HitKind::ExampleLinkedInputs:
                toggle_example_link(ht);
                break;
            case HitKind::ExampleStepMinus:
            case HitKind::ExampleStepPlus: {
                const NodeSchema* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
                const InputSchema* input = schema ? schema->find_input(ht.input_id) : nullptr;
                if (!input) break;
                const JsonValue* cur = resolve_effective_input_value(*schema, example_input_data, input->id);
                const double val = (cur && cur->is_number())
                    ? cur->as_number() : input->min_value.value_or(0.0);
                const double next_val = clamp_number_for_input(*input, val + ht.step_delta);
                set_example_value(input->id, JsonValue(next_val));
                break;
            }
            case HitKind::ExampleColorSwatch:
                open_example_color(ht.focus_key());
                break;
            case HitKind::ExampleOptional:
                for (const auto& button : example_preview.geometry.optional_input_buttons()) {
                    if (button.group_id == ht.input_id && example_preview.geometry.reveal_optional_input(selected_schema_id, button)) {
                        detail_dirty = true;
                        automation.structure_changed();
                        invalidate();
                        break;
                    }
                }
                break;
            case HitKind::ExampleSeed: {
                static thread_local std::mt19937 random(std::random_device{}());
                set_example_value(ht.input_id, JsonValue(std::uniform_int_distribution<int>{0, 999999}(random)));
                break;
            }
            case HitKind::ExampleDropdown:
                open_example_dropdown(ht.focus_key());
                break;
            default:
                break;
        }
    }

    bool example_option_available(const NodeSchema& schema, const InputSchema& input, size_t option) const {
        const auto index = schema.find_input_index(input.id);
        if (!index || option >= input.options.size() || example_preview.geometry.empty()) return false;
        const auto flags = example_preview.geometry.card_state(0).option_flags_for(*index, input.options.size());
        return flags.empty() || flags[option] != 0;
    }

    std::optional<RECT> visible_example_dropdown(DetailFocusKey trigger) {
        ensure_detail_layout();
        const int hit_id = find_detail_hit(trigger);
        if (hit_id < 0) return std::nullopt;
        const RECT viewport = detail_viewport();
        RECT field = detail_hits[static_cast<size_t>(hit_id)].r;
        ::OffsetRect(&field, viewport.left, viewport.top - detail_scroll);
        RECT clipped{};
        if (!::IntersectRect(&clipped, &field, &viewport)) return std::nullopt;
        return clipped;
    }

    bool apply_outgoing_list_choice(HWND popup) {
        if (!open || closing() || !modal || popup_open || !::IsWindowVisible(modal)) return false;
        const HWND dialog = modal;
        const auto choice = take_outgoing_list_choice(dialog, popup);
        if (!choice) return false;
        const auto& id = choice->identity;
        const auto current = [&] {
            return open && !closing() && !popup_open && modal == dialog && ::GetActiveWindow() == dialog
                && ::IsWindowEnabled(dialog) && id.view == automation_view && id.item == selected_schema_id;
        };
        if (!current()) return false;
        finish_example_edit(true);
        if (!current()) return false;
        const DetailFocusKey trigger{HitKind::ExampleDropdown, id.input, -1};
        if (!visible_example_dropdown(trigger)) return false;
        const auto current_catalog = catalog;
        const auto* schema = current_catalog ? current_catalog->find(id.item) : nullptr;
        const auto* input = schema ? schema->find_input(id.input) : nullptr;
        if (!input || !is_inline_dropdown_trigger(*input) || !inline_dropdown_use_list(*input)) return false;
        const auto* option = find_dropdown_option(*input, choice->value);
        if (!option || !example_option_available(*schema, *input, static_cast<size_t>(option - input->options.data()))) return false;
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        const auto* previous = inline_dropdown_display_option(*input, value);
        const auto key = automation_key(trigger);
        set_example_value(input->id, option->value);
        if (current()) {
            keyboard_focus_visible = false;
            set_detail_focus(std::nullopt);
            automation.name_changed(key, previous ? utf8_to_wide(previous->label) : std::wstring{},
                utf8_to_wide(option->label));
        }
        return true;
    }

    bool is_plain_example_select(const HitTarget& hit) const noexcept {
        if (hit.kind != HitKind::ExampleDropdown || !catalog) return false;
        const auto* schema = catalog->find(selected_schema_id);
        const auto* input = schema ? schema->find_input(hit.input_id) : nullptr;
        return input && !inline_dropdown_use_list(*input);
    }

    void close_example_dropdown() noexcept {
        if (const HWND popup = std::exchange(example_dropdown_popup, nullptr)) {
            if (example_dropdown_trigger) {
                automation.expand_collapse_changed(automation_key(*example_dropdown_trigger), false);
            }
            ::SendMessageW(popup, WM_CLOSE, 0, 0);
        }
    }

    void open_example_color(DetailFocusKey trigger) {
        const auto source = catalog;
        const auto schema_id = selected_schema_id;
        const auto* schema = source ? source->find(schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(trigger.input_id) : nullptr;
        if (!input || !editor_shell || popup_open) return;
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        const auto initial = value && value->is_string() ? ColorValue::from_color_json_string(value->as_string()) : std::nullopt;
        const HWND dialog = modal;
        const auto current = [&] { return open && !closing() && modal == dialog && source == catalog && schema_id == selected_schema_id; };
        const auto placement = [&](UINT) -> InlinePopupPlacement {
            if (!current()) return {};
            const auto field = visible_example_dropdown(trigger);
            if (!field) return {};
            return {{float(field->left), float(field->top), float(field->right), float(field->bottom)}, scale};
        };
        const auto apply = [&](const ColorValue& color) {
            if (!current()) return false;
            set_example_value(trigger.input_id, JsonValue(color.to_color_json_string()));
            return true;
        };
        hide_tooltip();
        popup_open = true;
        const auto outside = edit_inline_color(dialog, hinstance, example_preview.store().document_id(), schema_id,
            *input, initial.value_or(ColorValue{}), placement, apply, *editor_shell, translator, canvas_chrome->theme);
        popup_open = false;
        if (outside && current()) dispatch_popup_message(*outside);
    }

    void open_example_dropdown(DetailFocusKey trigger) {
        if (!open || closing() || !modal || popup_open) return;
        const HWND dialog = modal;
        const auto catalog_before = catalog;
        const auto schema_id = selected_schema_id;
        const auto* schema = catalog_before ? catalog_before->find(schema_id) : nullptr;
        const auto* input = schema ? schema->find_input(trigger.input_id) : nullptr;
        if (!input || input->options.empty()) return;
        std::vector<bool> option_active;
        option_active.reserve(input->options.size());
        for (size_t i = 0; i < input->options.size(); ++i) option_active.push_back(example_option_available(*schema, *input, i));

        const auto current = [&] {
            return open && !closing() && modal == dialog && catalog == catalog_before && selected_schema_id == schema_id;
        };
        const auto placement = [&](UINT) -> InlinePopupPlacement {
            if (!current() || !::IsWindowVisible(dialog)) return {};
            const auto clipped = visible_example_dropdown(trigger);
            if (!clipped) return {};
            const RECT& anchor = *clipped;
            return {{static_cast<float>(anchor.left), static_cast<float>(anchor.top),
                     static_cast<float>(anchor.right), static_cast<float>(anchor.bottom)}, scale};
        };
        const PlainSelectPopupStyle style{has_open_sans ? L"Open Sans" : L"Segoe UI",
            theme.menu_bg, theme.body_ink, pal.is_light, 16.0f, 16, theme.accent};
        const auto* value = resolve_effective_input_value(*schema, example_input_data, input->id);
        const auto* current_option = inline_dropdown_display_option(*input, value);
        const auto key = automation_key(trigger);
        hide_tooltip();
        popup_open = true;
        example_dropdown_trigger = trigger;
        std::optional<MSG> owner_input;
        const auto chosen = show_schema_dropdown_popup(dialog, hinstance, *input, option_active, value,
            placement, style, [this, &key](HWND popup, const JsonValue*) {
                if (std::exchange(example_dropdown_popup, popup) != popup) {
                    automation.expand_collapse_changed(key, popup != nullptr);
                }
            },
            owner_input, [this](HWND window) { return backdrop.owns_window(window); },
            ListDropdownIdentity{automation_view, schema_id, trigger.input_id});
        popup_open = false;
        example_dropdown_trigger.reset();
        if (!current()) return;
        if (chosen) {
            set_example_value(trigger.input_id, *chosen);
            if (inline_dropdown_use_list(*input)) {
                const auto* next = inline_dropdown_display_option(*input, &*chosen);
                automation.name_changed(key, utf8_to_wide(current_option->label), utf8_to_wide(next->label));
            }
        }
        if (::GetActiveWindow() == owner) ::SetActiveWindow(dialog);
        if (::GetActiveWindow() == dialog && detail_focus == trigger) ::SetFocus(dialog);
        if (owner_input && !translate_message(*owner_input)) {
            if (owner_input->hwnd == dialog
                && (owner_input->message == WM_LBUTTONDOWN || owner_input->message == WM_LBUTTONDBLCLK)) {
                const POINT pos{GET_X_LPARAM(owner_input->lParam), GET_Y_LPARAM(owner_input->lParam)};
                const int hit_id = hit_detail(pos);
                if (hit_id >= 0 && detail_hits[static_cast<size_t>(hit_id)].focus_key() == trigger) return;
            }
            dispatch_popup_message(*owner_input);
        }
    }

    bool closed_example_select_key(const MSG& msg, int hit_id, const NodeSchema& schema,
                                   const InputSchema& input, bool alt, bool ctrl) {
        const WPARAM key = msg.wParam;
        if ((msg.message == WM_SYSKEYDOWN && !ctrl && alt && (key == VK_DOWN || key == VK_UP))
            || (msg.message == WM_KEYDOWN && !alt && !ctrl && key == VK_F4)) {
            activate_detail_hit(hit_id);
            return true;
        }
        const bool character = msg.message == WM_CHAR || msg.message == WM_SYSCHAR;
        if (input.options.empty() || (!character && msg.message != WM_KEYDOWN)) return false;
        const auto* value = resolve_effective_input_value(schema, example_input_data, input.id);
        const auto* current = inline_dropdown_display_option(input, value);
        const auto selected = static_cast<size_t>(current - input.options.data());
        std::optional<size_t> next;
        if (character) {
            const auto ch = static_cast<wchar_t>(key);
            if (ctrl != alt || (!SimpleSelectTypeAhead::accepts_character(ch) && ch != L'\r')) return false;
            const auto now = ::GetTickCount64();
            if (!ctrl && (ch == L'\r' || (ch == L' ' && !select_type_ahead.active(now)))) {
                activate_detail_hit(hit_id);
                return true;
            }
            next = select_type_ahead.match(ch, now, selected, input.options.size(), [&](size_t i) {
                const auto& option = input.options[i];
                return example_option_available(schema, input, i) ? utf8_to_wide(option.label) : std::wstring{};
            });
        } else {
            if (alt || ctrl || (::GetKeyState(VK_SHIFT) & 0x8000) != 0) return false;
            const bool backwards = key == VK_UP || key == VK_LEFT || key == VK_END;
            if (!backwards && key != VK_DOWN && key != VK_RIGHT && key != VK_HOME) return false;
            const int direction = backwards ? -1 : 1;
            const int count = static_cast<int>(input.options.size());
            const int start = key == VK_HOME ? -1 : key == VK_END ? count : static_cast<int>(selected);
            for (int i = start + direction; i >= 0 && i < count; i += direction) {
                if (example_option_available(schema, input, static_cast<size_t>(i))) {
                    next = static_cast<size_t>(i);
                    break;
                }
            }
        }
        if (next && *next != selected) set_example_value(input.id, input.options[*next].value);
        return true;
    }

    bool example_slider_key(WPARAM key, const NodeSchema& schema, const InputSchema& input) {
        const auto* value = resolve_effective_input_value(schema, example_input_data, input.id);
        const double current = value && value->is_number() ? value->as_number() : input.min_value.value_or(0.0);
        std::optional<double> next;
        if (key == VK_LEFT || key == VK_DOWN) next = slider_step_value(input, current, -1);
        else if (key == VK_RIGHT || key == VK_UP) next = slider_step_value(input, current, 1);
        else if (key == VK_HOME || key == VK_END) next = slider_value_for_fraction(input, key == VK_HOME ? 0.0 : 1.0);
        else if (key == VK_PRIOR || key == VK_NEXT) {
            if (const auto fraction = slider_fraction_for_value(input, current)) {
                next = slider_value_for_fraction(input, *fraction + (key == VK_PRIOR ? 0.1 : -0.1));
            }
        } else return false;
        if (next && *next != current) {
            set_example_value(input.id, JsonValue(*next));
            automation.range_value_changed(automation_key({HitKind::ExampleSliderTrack, input.id, -1}), current, *next);
        }
        return true;
    }

    bool translate_detail_key(const MSG& msg, int hit_id, bool alt, bool ctrl) {
        const auto& hit = detail_hits[static_cast<size_t>(hit_id)];
        const auto key = hit.focus_key();
        if (msg.message == WM_KEYUP && msg.wParam == VK_SPACE) {
            const auto pressed = std::exchange(detail_space_press, std::nullopt);
            if (!pressed) return false;
            if (!alt && !ctrl && key == *pressed) activate_detail_hit(hit_id);
            return true;
        }
        const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
        const auto* input = schema && hit.input_id >= 0 ? schema->find_input(hit.input_id) : nullptr;
        if (hit.kind == HitKind::ExampleDropdown && input && !inline_dropdown_use_list(*input)) {
            return closed_example_select_key(msg, hit_id, *schema, *input, alt, ctrl);
        }
        if (msg.message != WM_KEYDOWN || alt || ctrl) return false;

        if (hit.kind == HitKind::ExampleSliderTrack && input) return example_slider_key(msg.wParam, *schema, *input);
        if (hit.kind == HitKind::ExampleTab && input) {
            const int count = static_cast<int>(input->options.size());
            if (count <= 0) return false;
            int option = hit.option_index;
            if (msg.wParam == VK_LEFT) option = (option + count - 1) % count;
            else if (msg.wParam == VK_RIGHT) option = (option + 1) % count;
            else if (msg.wParam == VK_HOME) option = 0;
            else if (msg.wParam == VK_END) option = count - 1;
            // The stock tablist controls selection separately via pointer down.
            else return msg.wParam == VK_SPACE || msg.wParam == VK_RETURN;
            const int next = find_detail_hit({HitKind::ExampleTab, hit.input_id, option});
            if (next >= 0) focus_detail_control(detail_hits[static_cast<size_t>(next)]);
            invalidate();
            return true;
        }
        if (msg.wParam == VK_SPACE && (hit.kind == HitKind::ExampleCheckbox || hit.kind == HitKind::ExampleDropdown
            || hit.kind == HitKind::ExampleLinkedInputs || hit.kind == HitKind::ExampleColorSwatch
            || hit.kind == HitKind::ExampleOptional || hit.kind == HitKind::ExampleSeed)) {
            // React Flow's document-wide pan shortcut suppresses Space clicks on list dropdown buttons.
            if (hit.kind != HitKind::ExampleDropdown && (HIWORD(msg.lParam) & KF_REPEAT) == 0) {
                detail_space_press = key;
            }
            return true;
        }
        if (msg.wParam == VK_RETURN && (hit.kind == HitKind::ExternalLink || hit.kind == HitKind::ExampleDropdown
            || hit.kind == HitKind::ExampleLinkedInputs || hit.kind == HitKind::ExampleColorSwatch
            || hit.kind == HitKind::ExampleOptional || hit.kind == HitKind::ExampleSeed)) {
            if ((HIWORD(msg.lParam) & KF_REPEAT) == 0) activate_detail_hit(hit_id);
            return true;
        }
        return false;
    }

    bool move_list_selection(int delta) {
        std::vector<size_t> node_indices;
        int cur_pos = -1;
        for (size_t i = 0; i < list_rows.size(); ++i) {
            if (list_rows[i].is_category || list_rows[i].is_empty) continue;
            if (list_rows[i].schema_id == selected_schema_id) {
                cur_pos = static_cast<int>(node_indices.size());
            }
            node_indices.push_back(i);
        }
        if (node_indices.empty()) return false;
        int next_pos = (cur_pos < 0) ? (delta > 0 ? 0 : static_cast<int>(node_indices.size()) - 1)
                                     : std::clamp(cur_pos + delta, 0, static_cast<int>(node_indices.size()) - 1);
        if (next_pos == cur_pos) return true;
        select_schema(list_rows[node_indices[static_cast<size_t>(next_pos)]].schema_id, false);
        scroll_selected_node_into_view(false);
        return true;
    }

    // -----------------------------------------------------------------------
    // Window Procedures
    // -----------------------------------------------------------------------
    static Impl* from_hwnd(HWND hwnd, UINT msg, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        }
        return reinterpret_cast<Impl*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }

    static LRESULT CALLBACK close_button_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp,
                                             UINT_PTR id, DWORD_PTR data) {
        auto& self = *reinterpret_cast<Impl*>(data);
        if (msg == WM_MOUSEMOVE && !self.close_hovered) {
            self.close_hovered = true;
            TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, hwnd, 0};
            ::TrackMouseEvent(&track);
            ::InvalidateRect(hwnd, nullptr, FALSE);
        } else if (msg == WM_MOUSELEAVE) {
            self.close_hovered = false;
            ::InvalidateRect(hwnd, nullptr, FALSE);
        } else if (msg == WM_SETFOCUS || msg == WM_KILLFOCUS) {
            self.invalidate();
        } else if (msg == WM_SETCURSOR) {
            ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
            return TRUE;
        } else if (msg == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, close_button_proc, id);
        }
        return ::DefSubclassProc(hwnd, msg, wp, lp);
    }

    static LRESULT CALLBACK search_edit_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp,
                                            UINT_PTR id, DWORD_PTR data) {
        const auto& self = *reinterpret_cast<const Impl*>(data);
        if (msg == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, search_edit_proc, id);
        } else if (msg == WM_PAINT && ::GetWindowTextLengthW(hwnd) == 0) {
            const LRESULT result = ::DefSubclassProc(hwnd, msg, wp, lp);
            if (const HDC dc = ::GetDC(hwnd)) {
                RECT client{};
                ::GetClientRect(hwnd, &client);
                const HGDIOBJ old_font = ::SelectObject(dc, reinterpret_cast<HFONT>(::SendMessageW(hwnd, WM_GETFONT, 0, 0)));
                ::SetBkMode(dc, TRANSPARENT);
                // Chakra's *::placeholder colour: gray.500 in light themes, whiteAlpha.400 over the field in dark ones.
                ::SetTextColor(dc, self.pal.is_light ? self.theme.neutral_500
                    : blend_rgb(self.search_field_fill(), RGB(255, 255, 255), 24, 100));
                ::DrawTextW(dc, kSearchPrompt, -1, &client, DT_SINGLELINE | DT_VCENTER | DT_LEFT | DT_NOPREFIX);
                ::SelectObject(dc, old_font);
                ::ReleaseDC(hwnd, dc);
            }
            return result;
        }
        return ::DefSubclassProc(hwnd, msg, wp, lp);
    }

    static LRESULT CALLBACK example_edit_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp,
                                             UINT_PTR id, DWORD_PTR data) {
        auto& self = *reinterpret_cast<Impl*>(data);
        if (msg == WM_LBUTTONDOWN || msg == WM_LBUTTONDBLCLK || msg == WM_SETCURSOR) {
            const auto* hit = self.example_hit(self.example_edit_input);
            if (hit && hit->kind == HitKind::ExamplePath) {
                if (msg == WM_SETCURSOR && LOWORD(lp) == HTCLIENT) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                    return TRUE;
                }
                if (msg != WM_SETCURSOR) {
                    self.press_example_path(hit->input_id);
                    return 0;
                }
            }
        } else if (msg == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, example_edit_proc, id);
        }
        return ::DefSubclassProc(hwnd, msg, wp, lp);
    }

    void paint_close_button(const DRAWITEMSTRUCT& item) {
        const RECT r = item.rcItem;
        const float visual_scale = static_cast<float>(r.bottom - r.top) / 32.0f;
        const bool pressed = (item.itemState & ODS_SELECTED) != 0;
        const auto fill = pressed ? blend_rgb(pal.modal_bg, pal.fg_primary, 8, 100)
            : close_hovered ? blend_rgb(pal.modal_bg, pal.fg_primary, 6, 100) : pal.modal_bg;
        fill_rect_color(item.hDC, r, pal.modal_bg);
        draw_rounded_rect(item.hDC, r, scale_px(6.0f, visual_scale), fill);
        const int size = scale_px(12.0f, visual_scale);
        const RECT icon = make_rect((r.left + r.right - size) / 2, (r.top + r.bottom - size) / 2, size, size);
        if (!paint_icon(item.hDC, "CloseIcon", icon, pal.body_ink)) {
            draw_text_with_highlights(item.hDC, r, "×", get_font(FontId::Title), pal.body_ink,
                DT_CENTER, {}, pal, false, true);
        }
    }

    static LRESULT CALLBACK modal_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        auto* self = from_hwnd(hwnd, msg, lp);
        if (!self) return ::DefWindowProcW(hwnd, msg, wp, lp);
        return self->handle_modal(hwnd, msg, wp, lp);
    }

    LRESULT handle_modal(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == kWmOutgoingListChoice) return apply_outgoing_list_choice(reinterpret_cast<HWND>(wp));
        if (const auto handled = automation.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_SETFOCUS:
                automation.focus_changed(detail_focus ? automation_key(*detail_focus) : AxKey{});
                break;
            case WM_ACTIVATE:
                if (LOWORD(wp) == WA_INACTIVE) {
                    cancel_wheel_scrolls();
                    end_detail_selection_drag(true);
                    detail_space_press.reset();
                    const HWND focused = ::GetFocus();
                    if (focused && (focused == modal || ::IsChild(modal, focused))) last_focus = focused;
                }
                return ::DefWindowProcW(hwnd, msg, wp, lp);
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                const HDC target = ::BeginPaint(hwnd, &ps);
                if (target && modal_w > 0 && modal_h > 0) {
                    RECT client{};
                    ::GetClientRect(modal, &client);
                    ModalPaintBuffer paint(target, client);
                    if (const HDC dc = paint.dc()) paint_modal(dc);
                    paint.present();
                }
                ::EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_DRAWITEM: {
                const auto* item = reinterpret_cast<const DRAWITEMSTRUCT*>(lp);
                if (!item || item->hwndItem != close_button) break;
                paint_close_button(*item);
                return TRUE;
            }
            case WM_CTLCOLORSTATIC:
                if (reinterpret_cast<HWND>(lp) != example_edit) break;
                [[fallthrough]];
            case WM_CTLCOLOREDIT: {
                const HDC dc = reinterpret_cast<HDC>(wp);
                const bool example = reinterpret_cast<HWND>(lp) == example_edit;
                if (const auto* hit = example ? example_hit(example_edit_input) : nullptr;
                    hit && !::IsRectEmpty(&hit->editor_rect)) {
                    ::SetTextColor(dc, example_body_ink());
                    ::SetBkColor(dc, pal.node_card_bg);
                    ::SetDCBrushColor(dc, pal.node_card_bg);
                    return reinterpret_cast<LRESULT>(::GetStockObject(DC_BRUSH));
                }
                ::SetTextColor(dc, example ? pal.fg_primary : pal.body_ink);
                if (example) {
                    ::SetBkColor(dc, pal.node_input_bg);
                    return reinterpret_cast<LRESULT>(example_edit_brush);
                }
                const COLORREF field = search_field_fill();
                ::SetBkColor(dc, field);
                ::SetDCBrushColor(dc, field);
                return reinterpret_cast<LRESULT>(::GetStockObject(DC_BRUSH));
            }
            case WM_COMMAND:
                if (LOWORD(wp) == kDocCloseButtonId && HIWORD(wp) == BN_CLICKED) {
                    request_close();
                    return 0;
                }
                if (LOWORD(wp) == kDocSearchEditId && HIWORD(wp) == EN_SETFOCUS) {
                    clear_detail_selection();
                    invalidate();
                    // The field's fill follows the focus, and the edit control paints its own part of it.
                    ::InvalidateRect(search_edit, nullptr, TRUE);
                    return 0;
                }
                if (LOWORD(wp) == kDocSearchEditId && HIWORD(wp) == EN_KILLFOCUS) {
                    invalidate();
                    ::InvalidateRect(search_edit, nullptr, TRUE);
                    return 0;
                }
                if (LOWORD(wp) == kDocExampleEditId && example_edit_input >= 0) {
                    if (HIWORD(wp) == EN_CHANGE) example_edit_dirty = true;
                    else if (HIWORD(wp) == EN_KILLFOCUS && !popup_open) finish_example_edit(true);
                    return 0;
                }
                if (LOWORD(wp) == kDocSearchEditId && HIWORD(wp) == EN_CHANGE && !suppress_search_change) {
                    search_query = read_edit_utf8(search_edit);
                    list_scroll = 0;
                    position_controls();
                    refresh_search_results(true);
                    return 0;
                }
                break;
            case WM_TIMER:
                if (wp == kDocModalFadeTimer) {
                    advance_fade();
                } else if (wp == kDocTipTimer) {
                    show_tooltip();
                } else if (wp == kDocSelectionScrollTimer && detail_selection_scroll_timer && detail_selection_drag) {
                    POINT pt = detail_selection_drag->pointer;
                    POINT cursor{};
                    if (::GetCursorPos(&cursor) && ::ScreenToClient(hwnd, &cursor)) pt = cursor;
                    const int direction = detail_selection_scroll_direction(pt);
                    if (direction != 0) {
                        detail_wheel_scroll.cancel();
                        detail_scroll = std::clamp(detail_scroll + direction * dip(20.0f), 0, detail_max_scroll());
                        invalidate();
                    }
                    extend_detail_selection(pt);
                } else if (wp == kDocListWheelTimer) {
                    if (!open || !::IsWindowVisible(hwnd)) {
                        list_wheel_scroll.cancel();
                        return 0;
                    }
                    const int next = list_wheel_scroll.advance(list_scroll, list_max_scroll());
                    if (next != list_scroll) {
                        list_scroll = next;
                        invalidate();
                    }
                } else if (wp == kDocDetailWheelTimer) {
                    if (!open || !::IsWindowVisible(hwnd)) {
                        detail_wheel_scroll.cancel();
                        return 0;
                    }
                    ensure_detail_layout();
                    const int next = detail_wheel_scroll.advance(detail_scroll, detail_max_scroll());
                    if (next != detail_scroll) {
                        detail_scroll = next;
                        if (tip_target_id >= 0 && tip_target_id < 100000) hide_tooltip();
                        invalidate();
                        if (detail_selection_drag) {
                            POINT pt = detail_selection_drag->pointer;
                            POINT cursor{};
                            if (::GetCursorPos(&cursor) && ::ScreenToClient(hwnd, &cursor)) pt = cursor;
                            extend_detail_selection(pt);
                        }
                    }
                }
                return 0;
            case WM_SETCURSOR:
                if (LOWORD(lp) == HTCLIENT) {
                    POINT pt{};
                    if (::GetCursorPos(&pt) && ::ScreenToClient(hwnd, &pt)) {
                        const auto resize = example_resize ? std::optional{example_resize->hit} : example_resize_at(pt);
                        if (resize) {
                            const auto cursor = resize->handle == WidgetResizeHandle::Corner ? IDC_SIZENWSE
                                : resize->handle == WidgetResizeHandle::Right ? IDC_SIZEWE : IDC_SIZENS;
                            ::SetCursor(::LoadCursorW(nullptr, cursor));
                            return TRUE;
                        }
                        // Documentation text is selectable but keeps the arrow, also while a selection is dragged.
                        const auto show = [](LPCWSTR cursor) {
                            ::SetCursor(::LoadCursorW(nullptr, cursor));
                            return TRUE;
                        };
                        if (hit_chrome(pt) >= 0 || hit_list_row(pt) >= 0) return show(IDC_HAND);
                        // The search field is an input over its whole box, icons and padding included.
                        const RECT search_field = search_field_rect();
                        if (::PtInRect(&search_field, pt)) return show(IDC_IBEAM);
                        const int detail_hit = hit_detail(pt);
                        if (detail_hit >= 0) {
                            const HitKind kind = detail_hits[static_cast<size_t>(detail_hit)].kind;
                            if (kind == HitKind::ExampleNumber || kind == HitKind::ExampleText) return show(IDC_IBEAM);
                        }
                        if (is_clickable_hit(detail_hit)) return show(IDC_HAND);
                        if (example_step_at_limit(pt)) return show(IDC_NO);
                        if (example_socket_at(pt)) return show(IDC_CROSS);
                    }
                }
                break;
            case WM_MOUSEWHEEL: {
                if (!open || !::IsWindowVisible(hwnd)) return 0;
                const int delta = GET_WHEEL_DELTA_WPARAM(wp);
                if (delta == 0 || !wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(wp))) return 0;
                POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (!::ScreenToClient(hwnd, &pt)) return 0;
                const RECT list_vp = list_viewport();
                const RECT detail_vp = detail_viewport();
                if (!detail_selection_drag && ::PtInRect(&list_vp, pt)) {
                    hide_tooltip();
                    if (list_thumb_grab >= 0) return 0;
                    const int next = list_wheel_scroll.wheel(
                        hwnd, kDocListWheelTimer, list_scroll, list_max_scroll(), list_viewport_h(), delta);
                    if (next != list_scroll) {
                        list_scroll = next;
                        invalidate();
                    }
                } else if (detail_selection_drag || ::PtInRect(&detail_vp, pt)) {
                    hide_tooltip();
                    if (detail_thumb_grab >= 0) return 0;
                    ensure_detail_layout();
                    const int next = detail_wheel_scroll.wheel(
                        hwnd, kDocDetailWheelTimer, detail_scroll, detail_max_scroll(), detail_viewport_h(), delta);
                    if (next != detail_scroll) {
                        detail_scroll = next;
                        invalidate();
                        if (detail_selection_drag) extend_detail_selection(pt);
                    } else if (detail_selection_drag
                        && (pt.x != detail_selection_drag->pointer.x || pt.y != detail_selection_drag->pointer.y)) {
                        extend_detail_selection(pt);
                    }
                }
                return 0;
            }
            case WM_LBUTTONDOWN:
            case WM_LBUTTONDBLCLK: {
                const POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (tip_target_id < 0 || static_cast<size_t>(tip_target_id) >= detail_hits.size()
                    || detail_hits[static_cast<size_t>(tip_target_id)].kind != HitKind::ExampleValidity
                    || tip_target_id != hit_detail(pt)) hide_tooltip();
                if (const auto resize = example_resize_at(pt)) {
                    finish_example_edit(true);
                    example_resize = ResizeDrag{*resize, pt};
                    ::SetCapture(hwnd);
                    return 0;
                }
                // Header chrome buttons
                const int ch = hit_chrome(pt);
                if (ch >= 0) {
                    clear_detail_selection();
                    chrome_press = ch;
                    ::SetCapture(hwnd);
                    invalidate();
                    return 0;
                }
                // Click inside search bar background focuses search edit
                if (pt.x < left_pane_w() && pt.y >= header_h() && pt.y < list_top()) {
                    if (search_edit) ::SetFocus(search_edit);
                    return 0;
                }
                // Left scrollbar
                const RECT l_thumb = list_scroll_thumb();
                const RECT l_track = list_scroll_track();
                if (::PtInRect(&l_thumb, pt)) {
                    list_wheel_scroll.cancel();
                    clear_detail_selection();
                    list_thumb_grab = static_cast<int>(pt.y - l_thumb.top);
                    ::SetCapture(hwnd);
                    return 0;
                }
                if (::PtInRect(&l_track, pt) && list_max_scroll() > 0) {
                    list_wheel_scroll.cancel();
                    clear_detail_selection();
                    const int page = std::max(1, list_viewport_h() * 4 / 5);
                    list_scroll = std::clamp(list_scroll + (pt.y < l_thumb.top ? -page : page), 0, list_max_scroll());
                    invalidate();
                    return 0;
                }
                // Detail scrollbar
                const RECT d_thumb = detail_scroll_thumb();
                const RECT d_track = detail_scroll_track();
                if (::PtInRect(&d_thumb, pt)) {
                    detail_wheel_scroll.cancel();
                    detail_thumb_grab = static_cast<int>(pt.y - d_thumb.top);
                    ::SetCapture(hwnd);
                    return 0;
                }
                if (::PtInRect(&d_track, pt) && detail_max_scroll() > 0) {
                    detail_wheel_scroll.cancel();
                    const int page = std::max(1, detail_viewport_h() * 4 / 5);
                    detail_scroll = std::clamp(detail_scroll + (pt.y < d_thumb.top ? -page : page), 0, detail_max_scroll());
                    invalidate();
                    return 0;
                }
                // Left node list click
                const int row = hit_list_row(pt);
                if (row >= 0) {
                    clear_detail_selection();
                    set_detail_focus(std::nullopt);
                    ::SetFocus(hwnd);
                    select_schema(list_rows[static_cast<size_t>(row)].schema_id, false);
                    return 0;
                }
                // Right detail interactive hit
                const auto text_position = detail_text_hit(pt, false);
                const int dh = hit_detail(pt);
                if (text_position) {
                    detail_wheel_scroll.cancel();
                    const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
                    const bool focus_link = !shift && dh >= 0
                        && is_detail_focus_hit(detail_hits[static_cast<size_t>(dh)]);
                    set_detail_focus(focus_link ? std::optional{detail_hits[static_cast<size_t>(dh)].focus_key()} : std::nullopt);
                    ::SetFocus(hwnd);
                    const auto anchor = shift && detail_selection ? detail_selection->first : *text_position;
                    detail_selection.emplace(anchor, *text_position);
                    detail_selection_drag.emplace(DetailSelectionDrag{pt, pt});
                    detail_press_hit = !shift && is_clickable_hit(dh) ? dh : -1;
                    ::SetCapture(hwnd);
                    if (::GetCapture() != hwnd) end_detail_selection_drag();
                    invalidate();
                    return 0;
                }
                clear_detail_selection();
                if (dh >= 0 && is_clickable_hit(dh)) {
                    detail_wheel_scroll.cancel();
                    const auto& hit = detail_hits[static_cast<size_t>(dh)];
                    if (hit.kind == HitKind::ExamplePath) {
                        press_example_path(hit.input_id);
                        return 0;
                    }
                    if (is_example_edit_hit(hit)) {
                        if (focus_example_edit(hit.input_id, false) && example_edit) {
                            // Stock inputs put the caret where the click lands: past the text when right of it.
                            POINT point = pt;
                            ::MapWindowPoints(hwnd, example_edit, &point, 1);
                            RECT client{};
                            ::GetClientRect(example_edit, &client);
                            point.x = std::clamp(point.x, client.left, std::max(client.left, client.right - 1));
                            point.y = std::clamp(point.y, client.top, std::max(client.top, client.bottom - 1));
                            const LRESULT position = ::SendMessageW(example_edit, EM_CHARFROMPOS, 0,
                                MAKELPARAM(point.x, point.y));
                            ::SendMessageW(example_edit, EM_SETSEL, LOWORD(position), LOWORD(position));
                        }
                        return 0;
                    }
                    if (hit.kind == HitKind::ExampleLinkedInputs || hit.kind == HitKind::ExampleStepMinus
                        || hit.kind == HitKind::ExampleStepPlus) {
                        const auto focus = hit.focus_key();
                        const auto key = automation_key(focus);
                        const bool focusable = is_detail_focus_hit(hit);
                        finish_example_edit(true);
                        ensure_detail_layout();
                        const int updated_hit = hit_detail(pt);
                        if (updated_hit >= 0
                            && key == automation_key(detail_hits[static_cast<size_t>(updated_hit)].focus_key())) {
                            set_detail_focus(focusable ? std::optional{focus} : std::nullopt);
                            ::SetFocus(hwnd);
                            ::SetCapture(hwnd);
                            if (::GetCapture() == hwnd) pressed_example_button = key;
                        }
                        invalidate();
                        return 0;
                    }
                    set_detail_focus(is_detail_focus_hit(hit) ? std::optional{hit.focus_key()} : std::nullopt);
                    ::SetFocus(hwnd);
                    if (hit.kind == HitKind::ExampleTab || is_plain_example_select(hit)) {
                        activate_detail_hit(dh);
                    } else if (hit.kind == HitKind::ExampleSliderTrack) {
                        slider_drag_input_id = hit.input_id;
                        slider_drag_track = hit.r;
                        ::SetCapture(hwnd);
                        if (::GetCapture() == hwnd) update_example_slider_from_mouse(pt.x);
                        else clear_example_slider_drag();
                    } else {
                        detail_press_hit = dh;
                        ::SetCapture(hwnd);
                        invalidate();
                    }
                    return 0;
                }
                set_detail_focus(std::nullopt);
                ::SetFocus(hwnd);
                return 0;
            }
            case WM_MOUSEMOVE: {
                const POINT pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                if (example_resize) { update_example_resize(pt, false); return 0; }
                if (detail_selection_drag) {
                    extend_detail_selection(pt);
                    return 0;
                }
                if (list_thumb_grab >= 0) {
                    const RECT track = list_scroll_track();
                    const RECT thumb = list_scroll_thumb();
                    const int travel = static_cast<int>((track.bottom - track.top) - (thumb.bottom - thumb.top));
                    if (travel > 0) {
                        const double ratio = static_cast<double>(pt.y - list_thumb_grab - track.top) / travel;
                        list_scroll = std::clamp(static_cast<int>(std::lround(ratio * list_max_scroll())), 0, list_max_scroll());
                        invalidate();
                    }
                    return 0;
                }
                if (detail_thumb_grab >= 0) {
                    const RECT track = detail_scroll_track();
                    const RECT thumb = detail_scroll_thumb();
                    const int travel = static_cast<int>((track.bottom - track.top) - (thumb.bottom - thumb.top));
                    if (travel > 0) {
                        const double ratio = static_cast<double>(pt.y - detail_thumb_grab - track.top) / travel;
                        detail_scroll = std::clamp(static_cast<int>(std::lround(ratio * detail_max_scroll())), 0, detail_max_scroll());
                        invalidate();
                    }
                    return 0;
                }
                if (slider_drag_input_id >= 0) {
                    update_example_slider_from_mouse(pt.x);
                    return 0;
                }

                const int next_chrome = hit_chrome(pt);
                const int next_row = (next_chrome < 0) ? hit_list_row(pt) : -1;
                const int next_dh = (next_chrome < 0 && next_row < 0) ? hit_detail(pt) : -1;
                if (next_chrome != chrome_hover || next_row != list_hover_row || next_dh != detail_hover_hit) {
                    chrome_hover = next_chrome;
                    list_hover_row = next_row;
                    detail_hover_hit = next_dh;
                    invalidate();
                }

                if (next_chrome >= 0) {
                    schedule_tooltip(100000 + next_chrome);
                } else if (next_dh >= 0 && !detail_hits[static_cast<size_t>(next_dh)].tooltip.empty()
                    // The stock number arrows have no tooltip; their text names them for accessibility only.
                    && detail_hits[static_cast<size_t>(next_dh)].kind != HitKind::ExampleStepPlus
                    && detail_hits[static_cast<size_t>(next_dh)].kind != HitKind::ExampleStepMinus) {
                    const auto kind = detail_hits[static_cast<size_t>(next_dh)].kind;
                    const UINT delay = kind == HitKind::ExampleValidity ? 150u
                        : kind == HitKind::ExampleLinkedInputs ? 2000u : 420u;
                    schedule_tooltip(next_dh, delay);
                } else {
                    hide_tooltip();
                }

                TRACKMOUSEEVENT tme{sizeof(tme), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&tme);
                return 0;
            }
            case WM_MOUSELEAVE:
                chrome_hover = -1;
                list_hover_row = -1;
                detail_hover_hit = -1;
                hide_tooltip();
                invalidate();
                return 0;
            case WM_LBUTTONUP: {
                const POINT client{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
                const POINT pt = client;
                if (example_resize) { update_example_resize(pt, true); return 0; }
                if (detail_selection_drag) {
                    extend_detail_selection(pt);
                    end_detail_selection_drag();
                }
                const int pressed_path = std::exchange(pressed_example_path, -1);
                const auto pressed_button = std::exchange(pressed_example_button, std::nullopt);
                const int prev_chrome = std::exchange(chrome_press, -1);
                const int prev_dh = std::exchange(detail_press_hit, -1);
                if (slider_drag_draft) update_example_slider_from_mouse(pt.x);
                const int drag_input = slider_drag_input_id;
                const auto drag_value = slider_drag_draft;
                clear_example_slider_drag();
                list_thumb_grab = -1;
                detail_thumb_grab = -1;
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                invalidate();

                if (drag_value) {
                    const auto* schema = catalog ? catalog->find(selected_schema_id) : nullptr;
                    const auto index = schema ? schema->find_input_index(drag_input) : std::nullopt;
                    if (index && is_example_input_visible(*schema, *index, example_input_data)) {
                        set_example_value(drag_input, JsonValue(*drag_value));
                    }
                    return 0;
                }
                if (pressed_button) {
                    ensure_detail_layout();
                    const int hit = hit_detail(pt);
                    if (hit >= 0 && *pressed_button == automation_key(detail_hits[static_cast<size_t>(hit)].focus_key())) {
                        activate_detail_hit(hit);
                    }
                    return 0;
                }
                if (pressed_path >= 0) {
                    POINT screen = client;
                    if (::ClientToScreen(hwnd, &screen)) {
                        const HWND over = ::WindowFromPoint(screen);
                        const int hit = over && (over == modal || over == example_edit) ? hit_detail(pt) : -1;
                        if (hit >= 0 && detail_hits[static_cast<size_t>(hit)].kind == HitKind::ExamplePath
                            && detail_hits[static_cast<size_t>(hit)].input_id == pressed_path) {
                            pick_example_path(pressed_path);
                        }
                    }
                    return 0;
                }
                if (prev_chrome >= 0 && prev_chrome == hit_chrome(pt)) {
                    set_search_query_text("");
                    if (search_edit) ::SetFocus(search_edit);
                    return 0;
                }
                if (prev_dh >= 0 && prev_dh == hit_detail(pt)) {
                    activate_detail_hit(prev_dh);
                    return 0;
                }
                return 0;
            }
            case WM_CAPTURECHANGED:
                if (example_resize) {
                    example_preview.geometry.set_widget_resize(std::nullopt);
                    example_resize.reset();
                    detail_dirty = true;
                }
                end_detail_selection_drag();
                pressed_example_path = -1;
                pressed_example_button.reset();
                chrome_press = -1;
                detail_press_hit = -1;
                list_thumb_grab = -1;
                detail_thumb_grab = -1;
                if (slider_drag_draft) detail_dirty = true;
                clear_example_slider_drag();
                invalidate();
                return 0;
            case WM_CLOSE:
                request_close();
                return 0;
            case WM_DESTROY:
                automation.close();
                cancel_wheel_scrolls();
                break;
            default:
                break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    void finish_close() noexcept {
        fade_tick.stop();
        fade.reset();
        if (!open) return;
        cancel_wheel_scrolls();
        finish_example_edit(false);
        set_detail_focus(std::nullopt);
        clear_detail_selection();
        open = false;
        automation.close();
        close_example_dropdown();
        discard_example_edit();
        hide_tooltip();
        const HWND captured = ::GetCapture();
        if (captured && (captured == modal || ::IsChild(modal, captured))) ::ReleaseCapture();
        if (std::exchange(owner_disabled, false) && owner && ::IsWindow(owner)) ::EnableWindow(owner, TRUE);
        if (modal) ::ShowWindow(modal, SW_HIDE);
        backdrop.close();
        have_backdrop = false;
        restore_modal_presentation();
        close_hovered = false;
        if (owner && ::IsWindow(owner)) ::SetFocus(owner);
    }

    void request_close() {
        if (!open || closing()) return;
        close_example_dropdown();
        cancel_wheel_scrolls();
        finish_example_edit(false);
        clear_detail_selection();
        hide_tooltip();
        const HWND captured = ::GetCapture();
        if (captured && (captured == modal || ::IsChild(modal, captured))) ::ReleaseCapture();
        if (!have_backdrop || !::IsWindowVisible(modal) || !motion::enabled() || !begin_fade(true)) {
            finish_close();
        }
    }

    bool translate_message(const MSG& msg) {
        if (!open || !modal || popup_open) return false;
        const bool is_ours = (msg.hwnd == modal || backdrop.owns_window(msg.hwnd)
            || ::IsChild(modal, msg.hwnd) || msg.hwnd == owner);
        if (!is_ours) return false;
        if (closing() && ((msg.message >= WM_KEYFIRST && msg.message <= WM_KEYLAST)
            || (msg.message >= WM_MOUSEFIRST && msg.message <= WM_MOUSELAST))) return true;

        if ((msg.message == WM_LBUTTONDOWN || msg.message == WM_RBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK)
            && (keyboard_focus_visible || detail_space_press)) {
            detail_space_press.reset();
            if (std::exchange(keyboard_focus_visible, false)) invalidate();
        }
        if (msg.message < WM_KEYFIRST || msg.message > WM_KEYLAST) return false;
        const bool alt = (::GetKeyState(VK_MENU) & 0x8000) != 0;
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        int detail_hit_id = -1;
        if (msg.hwnd == modal && ::GetFocus() == modal && detail_focus) {
            ensure_detail_layout();
            detail_hit_id = find_detail_hit(*detail_focus);
        }
        if (detail_hit_id >= 0 && (msg.message != WM_KEYDOWN || alt)
            && translate_detail_key(msg, detail_hit_id, alt, ctrl)) return true;
        if (msg.message != WM_KEYDOWN) return false;
        if ((msg.hwnd == search_edit || msg.hwnd == example_edit) && accessibility::native_text_composing(msg.hwnd)) return false;

        if (alt) return false;
        if (msg.wParam == VK_ESCAPE) {
            request_close();
            return true;
        }
        if (ctrl && msg.wParam == 'F') {
            if (search_edit) {
                set_detail_focus(std::nullopt);
                ::SetFocus(search_edit);
                ::SendMessageW(search_edit, EM_SETSEL, 0, -1);
            }
            return true;
        }
        if (ctrl && msg.wParam == 'A' && msg.hwnd == search_edit) {
            ::SendMessageW(search_edit, EM_SETSEL, 0, -1);
            return true;
        }
        if (ctrl && msg.wParam == 'C' && (::GetKeyState(VK_SHIFT) & 0x8000) == 0
            && msg.hwnd == modal && ::GetFocus() == modal) {
            copy_detail_selection();
            return true;
        }
        if (ctrl) return false;
        if (!keyboard_focus_visible) {
            keyboard_focus_visible = true;
            invalidate();
        }

        if (msg.hwnd == close_button && msg.wParam == VK_RETURN) {
            request_close();
            return true;
        }
        if (msg.wParam == VK_TAB) {
            move_tab_focus((::GetKeyState(VK_SHIFT) & 0x8000) != 0);
            return true;
        }
        if (msg.hwnd == example_edit) {
            if (msg.wParam == VK_RETURN) {
                const auto* hit = example_hit(example_edit_input);
                if (!hit || hit->kind != HitKind::ExampleNumber) return false;
                commit_example_edit();
                return true;
            }
            if (msg.wParam == VK_UP || msg.wParam == VK_DOWN) {
                return step_example_number(msg.wParam == VK_UP);
            }
            return false;
        }

        if (detail_hit_id >= 0) return translate_detail_key(msg, detail_hit_id, alt, ctrl);

        if (msg.wParam == VK_UP) {
            return move_list_selection(-1);
        }
        if (msg.wParam == VK_DOWN) {
            return move_list_selection(1);
        }
        if (msg.wParam == VK_PRIOR || msg.wParam == VK_NEXT) {
            detail_wheel_scroll.cancel();
            const int page = std::max(dip(48.0f), detail_viewport_h() * 4 / 5);
            const int dir = (msg.wParam == VK_PRIOR) ? -1 : 1;
            const int next = std::clamp(detail_scroll + dir * page, 0, detail_max_scroll());
            if (next != detail_scroll) {
                detail_scroll = next;
                invalidate();
            }
            return true;
        }
        return false;
    }
};

NodeDocumentationDialog::NodeDocumentationDialog() : impl_(std::make_unique<Impl>()) {}
NodeDocumentationDialog::~NodeDocumentationDialog() = default;

void NodeDocumentationDialog::set_catalog(std::shared_ptr<const SchemaCatalog> catalog) {
    if (impl_->catalog == catalog) return;
    impl_->cancel_wheel_scrolls();
    impl_->close_example_dropdown();
    impl_->cancel_example_path_press();
    impl_->finish_example_edit(true);
    impl_->discard_example_edit();
    impl_->set_detail_focus(std::nullopt);
    ++impl_->automation_view;
    impl_->catalog = std::move(catalog);
    impl_->reset_example_data_for_selected();
    if (impl_->catalog && !impl_->catalog->empty()) {
        impl_->search_index.rebuild(*impl_->catalog);
    } else {
        impl_->search_index.clear();
    }
    impl_->refresh_search_results(false);
    impl_->automation.structure_changed();
}

void NodeDocumentationDialog::set_theme(const EditorShellTheme& theme) {
    if (impl_->theme == theme) return;
    impl_->theme = theme;
    impl_->pal = DocPalette::from_theme(theme);
    (void)impl_->backdrop.set_shadow(impl_->modal_shadow());
    if (impl_->modal) {
        impl_->recreate_brushes();
        if (impl_->search_edit) ::InvalidateRect(impl_->search_edit, nullptr, TRUE);
    }
    impl_->detail_dirty = true;
    impl_->invalidate();
}

void NodeDocumentationDialog::set_translator(const I18nTranslator& translator) {
    impl_->translator = translator;
    impl_->detail_dirty = true;
    impl_->invalidate();
}

void NodeDocumentationDialog::set_image_unavailable_caption(std::string_view caption) {
    if (impl_->image_unavailable_caption == caption) return;
    impl_->image_unavailable_caption.assign(caption);
    impl_->detail_dirty = true;
    impl_->invalidate();
}

void NodeDocumentationDialog::set_notice_callback(NoticeCallback callback) {
    impl_->notice_cb = std::move(callback);
}

void NodeDocumentationDialog::set_path_picker_callback(PathPickerCallback callback) {
    impl_->path_picker_cb = std::move(callback);
}

void NodeDocumentationDialog::open(HWND owner, HINSTANCE instance, EditorShell& shell, const UiChromeState& chrome,
                                   const FontAtlas& font, std::optional<std::string_view> schema_id) {
    impl_->editor_shell = &shell;
    impl_->canvas_chrome = &chrome;
    impl_->canvas_font = &font;
    if (!owner || !instance) return;
    if (!impl_->open) impl_->enter_clock.request();
    if (!impl_->ensure_windows(owner, instance)) return;
    if (impl_->closing()) return;

    impl_->cancel_wheel_scrolls();
    const bool opening = !impl_->open;
    if (opening) {
        impl_->resting_bounds = {};
        impl_->presented_opacity = 1.0f;
    }
    impl_->open = true;
    // Establish final modal dimensions and DPI scale before computing list scroll offset.
    if (!impl_->sync_owner_bounds(false)) {
        impl_->finish_close();
        return;
    }

    if (schema_id && !schema_id->empty()) {
        impl_->refresh_search_results(false);
        impl_->select_schema(*schema_id, true);
    } else {
        impl_->refresh_search_results(false);
        if (impl_->selected_schema_id.empty() && !impl_->search_result.highest_score_schema_id.empty()) {
            impl_->select_schema(impl_->search_result.highest_score_schema_id, false);
        } else {
            impl_->detail_dirty = true;
            impl_->scroll_selected_node_into_view(true);
        }
    }

    impl_->ensure_detail_layout();
    if (opening) {
        const bool animate = motion::enabled();
        const bool owner_enabled = ::IsWindowEnabled(owner) != FALSE;
        impl_->have_backdrop = owner_enabled && impl_->backdrop.open(owner, impl_->modal, instance,
            impl_->modal_shadow(), animate ? motion::kMinimumAlpha : EditorModalBackdrop::kRestingOpacity);
        impl_->owner_disabled = owner_enabled && !impl_->have_backdrop;
        if (impl_->owner_disabled) ::EnableWindow(owner, FALSE);
        INPUT_MESSAGE_SOURCE input{};
        impl_->keyboard_focus_visible = ::GetCurrentInputMessageSource(&input) && input.deviceType == IMDT_KEYBOARD;
        impl_->last_focus = impl_->close_button;
        impl_->bind_automation();
        if (animate && impl_->have_backdrop && !impl_->begin_fade(false) && !impl_->restore_modal_presentation()) {
            impl_->finish_close();
            return;
        }
        ::ShowWindow(impl_->modal, SW_SHOW);
        ::SetFocus(impl_->close_button);
    }
    impl_->invalidate();
}

void NodeDocumentationDialog::close() {
    impl_->finish_close();
}

void NodeDocumentationDialog::destroy() noexcept {
    impl_->destroy();
}

bool NodeDocumentationDialog::is_open() const noexcept {
    return impl_->open;
}

void NodeDocumentationDialog::sync_owner_bounds() {
    impl_->sync_owner_bounds();
}

void NodeDocumentationDialog::set_editor_scale(float scale) {
    if (impl_->editor_scale == scale) return;
    impl_->editor_scale = scale;
    impl_->sync_owner_bounds();
}

void NodeDocumentationDialog::restore_focus() {
    if (!impl_->open || impl_->closing() || impl_->popup_open || !::IsWindowVisible(impl_->modal)
        || ::GetActiveWindow() != impl_->owner) return;
    ::SetActiveWindow(impl_->modal);
    const HWND focus = impl_->last_focus;
    ::SetFocus(focus && ::IsWindowVisible(focus) ? focus : impl_->close_button);
}

bool NodeDocumentationDialog::translate_message(const MSG& msg) {
    return impl_->translate_message(msg);
}

const std::string& NodeDocumentationDialog::selected_schema_id() const noexcept {
    return impl_->selected_schema_id;
}

const std::string& NodeDocumentationDialog::search_query() const noexcept {
    return impl_->search_query;
}

} // namespace cn::app
