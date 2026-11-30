#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/selector_discovery.hpp"

#include "core/node_documentation_model.hpp"
#include "core/schema_catalog.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_modal_motion.hpp"
#include "platform/modal_client_projection.hpp"
#include "platform/stock_context_menu.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr wchar_t kTooltipClass[] = L"ChaiNNerCSelectorTooltip";

constexpr UINT kCmdToggleFavorite = 1u;
constexpr UINT kCmdOpenDocumentation = 2u;

constexpr float kTooltipMaxWidthDip = 320.0f;
constexpr float kInputHintMaxWidthDip = 384.0f;
constexpr float kInputHintGapDip = 8.0f;
constexpr float kInputHintParagraphGapDip = 6.0f;
constexpr float kTooltipPadXDip = 8.0f;
constexpr float kTooltipPadYDip = 4.0f;
constexpr float kOutputTagHintPadYDip = 2.0f;
constexpr float kTooltipRadiusDip = 8.0f;
constexpr float kTooltipFontDip = 14.0f;
constexpr float kTooltipCodeFontDip = 13.0f;
constexpr float kTooltipLineHeightDip = 21.0f;
constexpr float kTooltipArrowHeightDip = 5.0f;
constexpr float kTooltipGapDip = 3.0f;
constexpr float kHeaderTooltipGapDip = 8.0f;
constexpr float kHeaderTooltipMarginDip = 8.0f;
constexpr float kTooltipShadowPadDip = 6.0f;
constexpr UINT_PTR kViewerTooltipMotionTimer = 1u; // Each tooltip HWND owns its timer.
constexpr float kViewerTooltipClosedScale = 0.85f;

struct TooltipBitmap {
    HDC dc = nullptr;
    HBITMAP bitmap = nullptr;
    HGDIOBJ previous = nullptr;
    uint32_t* pixels = nullptr;
    SIZE size{};

    TooltipBitmap() = default;
    ~TooltipBitmap() { reset(); }
    TooltipBitmap(const TooltipBitmap&) = delete;
    TooltipBitmap& operator=(const TooltipBitmap&) = delete;

    void reset() noexcept {
        if (previous) ::SelectObject(dc, previous);
        if (bitmap) ::DeleteObject(bitmap);
        if (dc) ::DeleteDC(dc);
        dc = nullptr;
        bitmap = nullptr;
        previous = nullptr;
        pixels = nullptr;
        size = {};
    }

    bool ensure(HDC screen_dc, SIZE next) noexcept {
        if (pixels && size.cx == next.cx && size.cy == next.cy) return true;
        reset();
        dc = ::CreateCompatibleDC(screen_dc);
        if (!dc) return false;

        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = next.cx;
        info.bmiHeader.biHeight = -next.cy;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        void* data = nullptr;
        bitmap = ::CreateDIBSection(dc, &info, DIB_RGB_COLORS, &data, nullptr, 0);
        if (bitmap && data) {
            const auto old = ::SelectObject(dc, bitmap);
            if (old && old != HGDI_ERROR) {
                previous = old;
                pixels = static_cast<uint32_t*>(data);
                size = next;
                return true;
            }
        }
        reset();
        return false;
    }
};

struct ViewerTooltipMotion {
    editor_modal_motion::Clock::time_point started;
    float initial_opacity;
    float initial_scale;
    bool exiting;
};

float ease_in_out_quad(float t) noexcept {
    if (t <= 0.5f) return 2.0f * t * t;
    const float u = 1.0f - t;
    return 1.0f - 2.0f * u * u;
}

constexpr std::wstring_view kAddNodeHintText =
    L"Either double-click or drag and drop to add nodes to the canvas.";

int px(float dip, float scale) noexcept {
    return static_cast<int>(std::lround(dip * scale));
}

std::wstring utf8_to_wide(std::string_view text) {
    if (text.empty() || text.size() > static_cast<size_t>(std::numeric_limits<int>::max())) return {};
    const int count = static_cast<int>(text.size());
    const int size = ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, nullptr, 0);
    if (size <= 0) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, text.data(), count, out.data(), size);
    return out;
}

std::string_view extract_first_paragraph(std::string_view markdown) noexcept {
    auto is_space = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    while (!markdown.empty() && is_space(markdown.front())) {
        markdown.remove_prefix(1);
    }
    if (markdown.empty()) return {};

    // Match stock NodeRepresentative.tsx: description.split('\n\n')[0], also handling CRLF.
    for (size_t i = 0; i < markdown.size(); ++i) {
        if (markdown[i] == '\n') {
            if (i + 1u < markdown.size() && markdown[i + 1u] == '\n') {
                markdown = markdown.substr(0, i);
                break;
            }
            if (i + 2u < markdown.size() && markdown[i + 1u] == '\r' && markdown[i + 2u] == '\n') {
                markdown = markdown.substr(0, i);
                break;
            }
        }
    }
    while (!markdown.empty() && is_space(markdown.back())) {
        markdown.remove_suffix(1);
    }
    return markdown;
}

HFONT make_ui_font(int height_px, int weight, bool italic, const wchar_t* family) {
    return ::CreateFontW(
        -std::max(1, height_px), 0, 0, 0, weight,
        italic ? TRUE : FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        ANTIALIASED_QUALITY, DEFAULT_PITCH, family
    );
}

bool register_tooltip_class(HINSTANCE instance, WNDPROC proc) {
    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.lpfnWndProc = proc;
    wc.hInstance = instance;
    wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    wc.lpszClassName = kTooltipClass;
    return ::RegisterClassExW(&wc) != 0 || ::GetLastError() == ERROR_CLASS_ALREADY_EXISTS;
}

RECT owner_screen_client_rect(HWND owner) noexcept {
    RECT rc{};
    if (!owner || !::GetClientRect(owner, &rc)) return {};
    ::MapWindowPoints(owner, nullptr, reinterpret_cast<LPPOINT>(&rc), 2);
    return rc;
}

RECT monitor_work_area(POINT pt) noexcept {
    MONITORINFO mi{};
    mi.cbSize = sizeof(mi);
    const HMONITOR mon = ::MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
    if (mon && ::GetMonitorInfoW(mon, &mi)) {
        return mi.rcWork;
    }
    RECT fallback{};
    ::SystemParametersInfoW(SPI_GETWORKAREA, 0, &fallback, 0);
    return fallback;
}

RECT compute_clamp_rect(HWND owner, POINT ref_screen, int min_w, int min_h) noexcept {
    const RECT work = monitor_work_area(ref_screen);
    const RECT owner_rc = owner_screen_client_rect(owner);
    RECT inter{};
    if (::IntersectRect(&inter, &owner_rc, &work)
        && (inter.right - inter.left) >= min_w
        && (inter.bottom - inter.top) >= min_h) {
        return inter;
    }
    return work;
}

COLORREF blend_color(COLORREF a, COLORREF b, float t) noexcept {
    const auto mix = [t](BYTE ca, BYTE cb) noexcept {
        return static_cast<BYTE>(std::lround(
            static_cast<float>(ca) * (1.0f - t) + static_cast<float>(cb) * t));
    };
    return RGB(
        mix(GetRValue(a), GetRValue(b)),
        mix(GetGValue(a), GetGValue(b)),
        mix(GetBValue(a), GetBValue(b))
    );
}

void draw_rounded_rect(HDC dc, const RECT& r, int radius, COLORREF fill_color, COLORREF border_color) {
    const HGDIOBJ old_brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    const HGDIOBJ old_pen = ::SelectObject(dc, ::GetStockObject(
        border_color == CLR_INVALID ? NULL_PEN : DC_PEN));
    ::SetDCBrushColor(dc, fill_color);
    if (border_color != CLR_INVALID) ::SetDCPenColor(dc, border_color);
    ::RoundRect(dc, r.left, r.top, r.right, r.bottom, radius * 2, radius * 2);
    ::SelectObject(dc, old_pen);
    ::SelectObject(dc, old_brush);
}

float sdf_rounded_box(float px_x, float px_y, float left, float top, float right, float bottom, float r) noexcept {
    const float cx = (left + right) * 0.5f;
    const float cy = (top + bottom) * 0.5f;
    const float hx = std::max(0.0f, (right - left) * 0.5f - r);
    const float hy = std::max(0.0f, (bottom - top) * 0.5f - r);
    const float qx = std::abs(px_x - cx) - hx;
    const float qy = std::abs(px_y - cy) - hy;
    const float out_len = std::hypot(std::max(qx, 0.0f), std::max(qy, 0.0f));
    const float in_len = std::min(std::max(qx, qy), 0.0f);
    return out_len + in_len - r;
}

enum class RunStyle : uint8_t {
    Plain,
    Bold,
    Italic,
    BoldItalic,
    Code,
    ParagraphBreak,
};

struct StyledSpan {
    std::wstring text;
    RunStyle style = RunStyle::Plain;
    int x = 0;
    int width = 0;
};

struct WrappedLine {
    std::vector<StyledSpan> spans;
    int width = 0;
    int gap_before = 0;
};

enum class Placement : uint8_t {
    Bottom,
    Top,
    Right,
    Left,
};

} // namespace

struct SelectorDiscovery::Impl {
    HWND owner = nullptr;
    HWND tooltip_window = nullptr;
    bool has_open_sans = false;
    float scale = 1.0f;
    EditorShellTheme theme{};
    Callbacks callbacks;

    HFONT tip_font = nullptr;
    HFONT tip_bold = nullptr;
    HFONT tip_italic = nullptr;
    HFONT tip_bold_italic = nullptr;
    HFONT tip_code = nullptr;

    accessibility::Window tooltip_accessibility;
    StockContextMenu context_menu;
    std::string menu_schema_id;

    // Active tooltip state
    std::optional<TooltipKind> tooltip_kind;
    RECT tooltip_anchor_screen{};
    RECT tooltip_body_rect{};
    std::vector<WrappedLine> tooltip_lines;
    std::wstring tooltip_plain_text;
    std::wstring tooltip_window_text;
    int tooltip_box_w = 0;
    int tooltip_box_h = 0;
    Placement tooltip_placement = Placement::Bottom;
    int tooltip_arrow_axis = 0;
    int tooltip_win_w = 0;
    int tooltip_win_h = 0;
    POINT tooltip_win_pos{};
    RECT tooltip_presented_body{};
    TooltipBitmap viewer_tooltip_bitmap;
    TooltipBitmap viewer_tooltip_scaled;
    std::optional<ViewerTooltipMotion> viewer_tooltip_motion;
    float viewer_tooltip_opacity = 1.0f;
    float viewer_tooltip_scale = 1.0f;

    ~Impl() { destroy(); }

    int dip(float value) const noexcept { return px(value, scale); }

    bool tooltip_visible() const noexcept {
        return tooltip_kind.has_value() && tooltip_window && ::IsWindowVisible(tooltip_window) != FALSE;
    }

    static bool is_preview_control_hint(std::optional<TooltipKind> kind) noexcept {
        return kind == TooltipKind::ViewerControlHint || kind == TooltipKind::InlinePreviewHint;
    }

    bool uses_chakra_tooltip() const noexcept {
        return tooltip_kind == TooltipKind::HeaderTooltip || tooltip_kind == TooltipKind::PathFieldHint
            || is_preview_control_hint(tooltip_kind);
    }

    bool tooltip_has_arrow() const noexcept {
        return !uses_chakra_tooltip() || is_preview_control_hint(tooltip_kind);
    }

    int tooltip_pad_y() const noexcept {
        if (tooltip_kind == TooltipKind::PathFieldHint) return 0;
        const bool compact = tooltip_kind == TooltipKind::OutputTagHint || is_preview_control_hint(tooltip_kind);
        return dip(compact ? kOutputTagHintPadYDip : kTooltipPadYDip);
    }

    int active_arrow_height() const noexcept {
        return tooltip_has_arrow() ? std::max(3, dip(kTooltipArrowHeightDip)) : 0;
    }

    std::pair<COLORREF, COLORREF> active_tooltip_colors() const noexcept {
        if (uses_chakra_tooltip()) {
            if (theme.is_light) {
                // Stock Chakra Tooltip light mode: gray.700 bg, whiteAlpha.900 text.
                const COLORREF bg = theme.tooltip_bg;
                return {bg, blend_color(bg, RGB(255, 255, 255), 0.92f)};
            }
            // Stock Chakra Tooltip dark mode with theme.ts gray -> var(--theme-*): gray.300 bg, gray.900 text.
            return {theme.neutral_300, theme.neutral_900};
        }
        return {theme.tooltip_bg, theme.tooltip_fg};
    }

    bool menu_visible() const noexcept {
        return context_menu.visible();
    }

    HFONT font_for_style(RunStyle style) const noexcept {
        switch (style) {
            case RunStyle::Plain:
            case RunStyle::ParagraphBreak: return tip_font;
            case RunStyle::Bold: return tip_bold;
            case RunStyle::Italic: return tip_italic;
            case RunStyle::BoldItalic: return tip_bold_italic;
            case RunStyle::Code: return tip_code;
        }
        return tip_font;
    }

    void recreate_fonts() {
        for (HFONT* f : {&tip_font, &tip_bold, &tip_italic, &tip_bold_italic, &tip_code}) {
            if (*f) ::DeleteObject(std::exchange(*f, nullptr));
        }
        const wchar_t* family = has_open_sans ? L"Open Sans" : L"Segoe UI";
        const int tip_px = dip(kTooltipFontDip);
        tip_font = make_ui_font(tip_px, FW_MEDIUM, false, family);
        tip_bold = make_ui_font(tip_px, FW_BOLD, false, family);
        tip_italic = make_ui_font(tip_px, FW_MEDIUM, true, family);
        tip_bold_italic = make_ui_font(tip_px, FW_BOLD, true, family);
        tip_code = make_ui_font(dip(kTooltipCodeFontDip), FW_NORMAL, false, L"Consolas");
    }

    static Impl* instance_for(HWND hwnd, UINT msg, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lp);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        }
        return reinterpret_cast<Impl*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }

    static LRESULT CALLBACK tooltip_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (auto* self = instance_for(hwnd, msg, lp)) return self->handle_tooltip(hwnd, msg, wp, lp);
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    bool create_tooltip(HWND host_owner, HINSTANCE instance, bool open_sans) {
        owner = host_owner;
        has_open_sans = open_sans;

        if (!register_tooltip_class(instance, tooltip_proc)) {
            return false;
        }

        tooltip_window = ::CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
            kTooltipClass, L"", WS_POPUP,
            0, 0, 0, 0, owner, nullptr, instance, this
        );
        if (!tooltip_window) return false;
        recreate_fonts();
        bind_tooltip_accessibility();
        return true;
    }

    bool create(HWND host_owner, HWND host_sidebar, HINSTANCE instance,
                std::span<const uint8_t> masks, bool open_sans, Callbacks cbs) {
        destroy();
        if (!create_tooltip(host_owner, instance, open_sans)) return false;
        callbacks = std::move(cbs);

        StockContextMenu::Callbacks menu_callbacks{};
        menu_callbacks.on_command = [this](UINT command) {
            const std::string schema = std::exchange(menu_schema_id, {});
            if (!callbacks.on_menu_action || schema.empty()) return;
            if (command == kCmdToggleFavorite) {
                callbacks.on_menu_action(schema, MenuAction::ToggleFavorite);
            } else if (command == kCmdOpenDocumentation) {
                callbacks.on_menu_action(schema, MenuAction::OpenDocumentation);
            }
        };
        menu_callbacks.on_dismissed = [this](bool restore_focus) {
            menu_schema_id.clear();
            if (callbacks.on_menu_dismissed) {
                callbacks.on_menu_dismissed(restore_focus);
            }
        };
        if (!context_menu.create(host_sidebar ? host_sidebar : host_owner, instance, masks, open_sans, std::move(menu_callbacks))) {
            destroy();
            return false;
        }
        context_menu.set_theme(theme);
        context_menu.set_scale(scale);

        return true;
    }

    void destroy() noexcept {
        callbacks = {};
        menu_schema_id.clear();
        hide_tooltip();
        context_menu.destroy();
        tooltip_accessibility.close();
        if (tooltip_window && ::IsWindow(tooltip_window)) ::DestroyWindow(tooltip_window);
        tooltip_window = nullptr;
        for (HFONT* f : {&tip_font, &tip_bold, &tip_italic, &tip_bold_italic, &tip_code}) {
            if (*f) ::DeleteObject(std::exchange(*f, nullptr));
        }
        owner = nullptr;
    }

    void bind_tooltip_accessibility() {
        accessibility::Callbacks tip_cb{};
        tip_cb.describe = [this](const accessibility::Key& key) -> std::optional<accessibility::Element> {
            if (key.kind != 0u) return std::nullopt;
            accessibility::Element el{};
            el.type = UIA_ToolTipControlTypeId;
            el.name = tooltip_plain_text;
            el.automation_id = tooltip_kind == TooltipKind::AddNodeHint
                ? L"NodeSelectorClickHint" : tooltip_kind == TooltipKind::InputHint
                ? L"NodeInputHint" : L"NodeSelectorHoverTooltip";
            if (tooltip_kind == TooltipKind::OutputTagHint || tooltip_kind == TooltipKind::InlinePreviewHint) {
                el.automation_id = L"NodeOutputTypeTooltip";
            }
            if (tooltip_kind == TooltipKind::HeaderTooltip) el.automation_id = L"HeaderTooltip";
            if (tooltip_kind == TooltipKind::NodeControlHint) el.automation_id = L"NodeControlTooltip";
            if (tooltip_kind == TooltipKind::PathFieldHint) el.automation_id = L"NodePathFieldTooltip";
            if (tooltip_kind == TooltipKind::ViewerControlHint) el.automation_id = L"ViewerControlTooltip";
            el.bounds = tooltip_presented_body;
            el.offscreen = !tooltip_visible();
            el.focusable = false;
            return el;
        };
        tip_cb.children = [](const accessibility::Key&) { return std::vector<accessibility::Key>{}; };
        tooltip_accessibility.bind(tooltip_window, std::move(tip_cb));
    }

    // -----------------------------------------------------------------------
    // Tooltip Layout, SDF+Markdown Rendering & Positioning
    // -----------------------------------------------------------------------

    static RunStyle style_from_doc_run(DocInlineRun::Kind kind) noexcept {
        switch (kind) {
            case DocInlineRun::Kind::Plain:
            case DocInlineRun::Kind::ExternalLink:
                return RunStyle::Plain;
            case DocInlineRun::Kind::Bold:
                return RunStyle::Bold;
            case DocInlineRun::Kind::Italic:
            case DocInlineRun::Kind::SchemaLink:
                return RunStyle::Italic;
            case DocInlineRun::Kind::BoldItalic:
                return RunStyle::BoldItalic;
            case DocInlineRun::Kind::Code:
                return RunStyle::Code;
        }
        return RunStyle::Plain;
    }

    void layout_tooltip_runs(const std::vector<std::pair<std::wstring, RunStyle>>& runs, int max_box_w) {
        tooltip_lines.clear();
        tooltip_plain_text.clear();

        HDC dc = ::CreateCompatibleDC(nullptr);
        if (!dc) return;

        const int pad_x = dip(kTooltipPadXDip);
        const int pad_y = tooltip_pad_y();
        const int max_content_w = std::max(1, max_box_w - pad_x * 2);
        const int code_pad = std::max(1, dip(3));
        auto measure = [&](std::wstring_view text, RunStyle style) -> int {
            if (text.empty()) return 0;
            const HGDIOBJ old = ::SelectObject(dc, font_for_style(style));
            SIZE sz{};
            ::GetTextExtentPoint32W(dc, text.data(), static_cast<int>(text.size()), &sz);
            ::SelectObject(dc, old);
            return static_cast<int>(sz.cx) + (style == RunStyle::Code ? code_pad * 2 : 0);
        };

        struct Token {
            std::wstring text;
            RunStyle style = RunStyle::Plain;
            bool is_space = false;
            bool is_newline = false;
        };

        std::vector<Token> tokens;
        for (const auto& [raw_text, style] : runs) {
            if (raw_text.empty()) continue;
            tooltip_plain_text += raw_text;

            if (style == RunStyle::Code) {
                tokens.push_back({raw_text, style, false, false});
                continue;
            }
            size_t i = 0;
            while (i < raw_text.size()) {
                const wchar_t ch = raw_text[i];
                if (ch == L'\n') {
                    tokens.push_back({L"", style, false, true});
                    ++i;
                    continue;
                }
                if (ch == L' ' || ch == L'\t' || ch == L'\r') {
                    while (i < raw_text.size()
                           && (raw_text[i] == L' ' || raw_text[i] == L'\t' || raw_text[i] == L'\r')) {
                        ++i;
                    }
                    tokens.push_back({L" ", style, true, false});
                    continue;
                }
                const size_t start = i;
                while (i < raw_text.size() && raw_text[i] != L' ' && raw_text[i] != L'\t'
                       && raw_text[i] != L'\r' && raw_text[i] != L'\n') {
                    ++i;
                }
                tokens.push_back({raw_text.substr(start, i - start), style, false, false});
            }
        }

        WrappedLine current{};
        bool wrapped = false;
        auto flush_line = [&] {
            while (!current.spans.empty() && current.spans.back().text == L" ") {
                current.width -= current.spans.back().width;
                current.spans.pop_back();
            }
            tooltip_lines.push_back(std::move(current));
            current = {};
        };

        auto append_word_broken = [&](std::wstring_view word, RunStyle style) {
            const int extra = (style == RunStyle::Code) ? code_pad * 2 : 0;
            size_t pos = 0;
            while (pos < word.size()) {
                const int avail = std::max(1, max_content_w - current.width - extra);
                const HGDIOBJ old = ::SelectObject(dc, font_for_style(style));
                int fit = 0;
                SIZE sz{};
                ::GetTextExtentExPointW(
                    dc, word.data() + pos, static_cast<int>(word.size() - pos),
                    avail, &fit, nullptr, &sz
                );
                ::SelectObject(dc, old);
                if (fit <= 0) {
                    if (current.width > 0) {
                        wrapped = true;
                        flush_line();
                        continue;
                    }
                    fit = 1;
                }
                const std::wstring piece(word.substr(pos, static_cast<size_t>(fit)));
                const int w = measure(piece, style);
                current.spans.push_back({piece, style, current.width, w});
                current.width += w;
                pos += static_cast<size_t>(fit);
                if (pos < word.size()) flush_line();
            }
        };

        for (const Token& tok : tokens) {
            if (tok.is_newline) {
                flush_line();
                if (tok.style == RunStyle::ParagraphBreak) current.gap_before = dip(kInputHintParagraphGapDip);
                continue;
            }
            if (tok.is_space) {
                if (current.spans.empty()) continue;
                const int w = measure(tok.text, tok.style);
                if (current.width + w <= max_content_w) {
                    current.spans.push_back({tok.text, tok.style, current.width, w});
                    current.width += w;
                } else {
                    wrapped = true;
                    flush_line();
                }
                continue;
            }
            const int w = measure(tok.text, tok.style);
            if (current.width > 0 && current.width + w > max_content_w) {
                wrapped = true;
                flush_line();
            }
            if (w > max_content_w) {
                wrapped = true;
                append_word_broken(tok.text, tok.style);
            } else {
                current.spans.push_back({tok.text, tok.style, current.width, w});
                current.width += w;
            }
        }
        if (!current.spans.empty() || tooltip_lines.empty()) {
            flush_line();
        }
        while (tooltip_lines.size() > 1u && tooltip_lines.back().spans.empty()) {
            tooltip_lines.pop_back();
        }

        ::DeleteDC(dc);

        int max_line_w = 0;
        int gaps = 0;
        for (const auto& line : tooltip_lines) {
            max_line_w = std::max(max_line_w, line.width);
            gaps += line.gap_before;
        }
        const int line_h = std::max(1, dip(kTooltipLineHeightDip));
        const float min_width_dip = kTooltipRadiusDip * 2.0f
            + (tooltip_has_arrow() ? kTooltipArrowHeightDip * 2.0f : 0.0f);
        const int min_box_w = std::max(pad_x * 2 + 1, dip(min_width_dip));
        tooltip_box_w = wrapped && (tooltip_kind == TooltipKind::InputHint || tooltip_kind == TooltipKind::OutputTagHint)
            ? max_box_w : std::clamp(max_line_w + pad_x * 2, std::min(min_box_w, max_box_w), max_box_w);
        const int line_count = static_cast<int>(tooltip_lines.size());
        const int text_h = tooltip_kind == TooltipKind::OutputTagHint
            ? dip(line_count * kTooltipLineHeightDip) : line_count * line_h;
        tooltip_box_h = text_h + pad_y * 2 + gaps;
    }

    void position_and_render_tooltip(Placement preferred) {
        if (!tooltip_window || tooltip_lines.empty()) return;

        const bool has_arrow = tooltip_has_arrow();
        const int shadow_pad = std::max(2, dip(kTooltipShadowPadDip));
        const int arrow_h = active_arrow_height();
        const int gap = has_arrow ? std::max(2, dip(kTooltipGapDip)) : dip(kHeaderTooltipGapDip);
        const int radius = std::min(dip(kTooltipRadiusDip), std::min(tooltip_box_w, tooltip_box_h) / 2);

        const POINT anchor_center{
            (tooltip_anchor_screen.left + tooltip_anchor_screen.right) / 2,
            (tooltip_anchor_screen.top + tooltip_anchor_screen.bottom) / 2
        };
        const bool preview_control = is_preview_control_hint(tooltip_kind);
        const int edge_margin = tooltip_kind == TooltipKind::PathFieldHint ? 0
            : dip(has_arrow ? 4.0f : kHeaderTooltipMarginDip);
        const RECT clamp = preview_control ? owner_screen_client_rect(owner) : compute_clamp_rect(
            owner, anchor_center,
            tooltip_box_w + edge_margin * 2,
            tooltip_box_h + arrow_h + edge_margin * 2
        );

        const int below_top = static_cast<int>(tooltip_anchor_screen.bottom) + gap + arrow_h;
        const int above_top = static_cast<int>(tooltip_anchor_screen.top) - gap - arrow_h - tooltip_box_h;
        const bool fits_below = (below_top + tooltip_box_h <= clamp.bottom - edge_margin);
        const bool fits_above = (above_top >= clamp.top + edge_margin);

        Placement chosen = preferred;
        if (preferred == Placement::Bottom && !fits_below && fits_above) {
            chosen = Placement::Top;
        } else if (preferred == Placement::Top && !fits_above && fits_below) {
            chosen = Placement::Bottom;
        }
        tooltip_placement = chosen;

        const int horizontal_margin = preview_control ? 0 : edge_margin;
        const int min_pill_x = static_cast<int>(clamp.left) + horizontal_margin;
        const int max_pill_x = std::max(min_pill_x, static_cast<int>(clamp.right) - horizontal_margin - tooltip_box_w);
        const int pill_left = std::clamp(
            static_cast<int>(anchor_center.x) - tooltip_box_w / 2, min_pill_x, max_pill_x);

        int pill_top = (chosen == Placement::Bottom) ? below_top : above_top;
        const int min_pill_y = static_cast<int>(clamp.top) + edge_margin + (chosen == Placement::Bottom ? arrow_h : 0);
        const int max_pill_y = std::max(
            min_pill_y,
            static_cast<int>(clamp.bottom) - edge_margin - tooltip_box_h - (chosen == Placement::Top ? arrow_h : 0)
        );
        pill_top = std::clamp(pill_top, min_pill_y, max_pill_y);

        tooltip_win_w = tooltip_box_w + shadow_pad * 2;
        tooltip_win_h = tooltip_box_h + arrow_h + shadow_pad * 2;
        tooltip_win_pos.x = pill_left - shadow_pad;
        tooltip_win_pos.y = pill_top - shadow_pad - (chosen == Placement::Bottom ? arrow_h : 0);

        if (chosen == Placement::Bottom) {
            tooltip_body_rect = {
                shadow_pad, shadow_pad + arrow_h,
                shadow_pad + tooltip_box_w, shadow_pad + arrow_h + tooltip_box_h
            };
        } else {
            tooltip_body_rect = {
                shadow_pad, shadow_pad,
                shadow_pad + tooltip_box_w, shadow_pad + tooltip_box_h
            };
        }

        if (has_arrow) {
            const int min_arrow_x = static_cast<int>(tooltip_body_rect.left) + std::max(radius, arrow_h) + 1;
            const int max_arrow_x = std::max(
                min_arrow_x, static_cast<int>(tooltip_body_rect.right) - std::max(radius, arrow_h) - 1);
            tooltip_arrow_axis = std::clamp(
                static_cast<int>(anchor_center.x) - static_cast<int>(tooltip_win_pos.x),
                min_arrow_x, max_arrow_x);
        } else {
            tooltip_arrow_axis = 0;
        }

        render_tooltip_layered(radius, arrow_h);
    }

    void position_input_hint(const RECT& bounds, POINT center, bool align_start) {
        if (tooltip_lines.empty()) return;
        const int margin = dip(4);
        const int shadow = std::max(2, dip(kTooltipShadowPadDip));
        const int arrow = std::max(3, dip(kTooltipArrowHeightDip));
        const int gap = dip(kInputHintGapDip);
        const int right = tooltip_anchor_screen.right + gap;
        const int left = tooltip_anchor_screen.left - gap - tooltip_box_w;
        const bool flip = right + tooltip_box_w > bounds.right - margin
            && (left >= bounds.left + margin
                || tooltip_anchor_screen.left - bounds.left > bounds.right - tooltip_anchor_screen.right);
        tooltip_placement = flip ? Placement::Left : Placement::Right;
        const int min_x = bounds.left + margin + (flip ? 0 : arrow);
        const int max_x = std::max(min_x, static_cast<int>(bounds.right) - margin - tooltip_box_w - (flip ? arrow : 0));
        const int body_x = std::clamp(flip ? left : right, min_x, max_x);
        const int min_y = bounds.top + margin;
        const int max_y = std::max(min_y, static_cast<int>(bounds.bottom) - margin - tooltip_box_h);
        const int body_y = std::clamp(align_start ? static_cast<int>(tooltip_anchor_screen.top)
            : static_cast<int>(center.y) - tooltip_box_h / 2, min_y, max_y);
        const int body_left = shadow + (flip ? 0 : arrow);
        tooltip_win_pos = {body_x - body_left, body_y - shadow};
        tooltip_win_w = tooltip_box_w + arrow + shadow * 2;
        tooltip_win_h = tooltip_box_h + shadow * 2;
        tooltip_body_rect = {body_left, shadow, body_left + tooltip_box_w, shadow + tooltip_box_h};
        const int arrow_pad = std::min(tooltip_box_h / 2, dip(kTooltipRadiusDip + 4.0f));
        tooltip_arrow_axis = std::clamp(static_cast<int>(center.y - tooltip_win_pos.y),
            shadow + arrow_pad, shadow + tooltip_box_h - arrow_pad);
        const int radius = std::min(dip(kTooltipRadiusDip), std::min(tooltip_box_w, tooltip_box_h) / 2);
        render_tooltip_layered(radius, arrow);
    }

    void render_tooltip_layered(int radius, int arrow_h) {
        if (!tooltip_window || tooltip_win_w <= 0 || tooltip_win_h <= 0) return;

        const bool preview_control = is_preview_control_hint(tooltip_kind);
        if (!preview_control) stop_viewer_tooltip_motion();
        HDC screen_dc = ::GetDC(nullptr);
        if (!screen_dc) return;
        TooltipBitmap scratch;
        auto& raster = preview_control ? viewer_tooltip_bitmap : scratch;
        if (!raster.ensure(screen_dc, {tooltip_win_w, tooltip_win_h})) {
            ::ReleaseDC(nullptr, screen_dc);
            if (preview_control) hide_tooltip();
            return;
        }
        const HDC mem_dc = raster.dc;
        auto* pixels = raster.pixels;
        const size_t total_pixels = static_cast<size_t>(tooltip_win_w) * static_cast<size_t>(tooltip_win_h);
        std::vector<uint8_t> saved_alpha(total_pixels, 0u);

        const float bl = static_cast<float>(tooltip_body_rect.left);
        const float bt = static_cast<float>(tooltip_body_rect.top);
        const float br = static_cast<float>(tooltip_body_rect.right);
        const float bb = static_cast<float>(tooltip_body_rect.bottom);
        const float rf = static_cast<float>(radius);
        const float axis = static_cast<float>(tooltip_arrow_axis) + 0.5f;
        const float ah = static_cast<float>(arrow_h);
        const float shadow_dy = static_cast<float>(std::max(1, dip(2)));
        const float shadow_blur = static_cast<float>(std::max(2, dip(5)));
        constexpr float kInvSqrt2 = 0.70710678f;

        const auto [tip_bg, tip_fg] = active_tooltip_colors();
        const float bg_r = static_cast<float>(GetRValue(tip_bg));
        const float bg_g = static_cast<float>(GetGValue(tip_bg));
        const float bg_b = static_cast<float>(GetBValue(tip_bg));

        auto shape_sdf = [&](float x, float y) noexcept -> float {
            const float d_pill = sdf_rounded_box(x, y, bl, bt, br, bb, rf);
            if (arrow_h <= 0) return d_pill;
            float depth = 0.0f;
            float across = x;
            switch (tooltip_placement) {
                case Placement::Bottom: depth = y - bt; break;
                case Placement::Top: depth = bb - y; break;
                case Placement::Right: depth = x - bl; across = y; break;
                case Placement::Left: depth = br - x; across = y; break;
            }
            const float d_arrow = std::max((std::abs(across - axis) - (depth + ah)) * kInvSqrt2, depth - 1.5f);
            return std::min(d_pill, d_arrow);
        };

        for (int py = 0; py < tooltip_win_h; ++py) {
            const float fy = static_cast<float>(py) + 0.5f;
            for (int px_i = 0; px_i < tooltip_win_w; ++px_i) {
                const float fx = static_cast<float>(px_i) + 0.5f;
                const float d = shape_sdf(fx, fy);
                const float shape_a = std::clamp(0.5f - d, 0.0f, 1.0f);

                float shadow_a = 0.0f;
                if (shape_a < 1.0f) {
                    const float ds = shape_sdf(fx, fy - shadow_dy);
                    if (ds < shadow_blur) {
                        const float t = std::clamp((ds + 1.0f) / (shadow_blur + 1.0f), 0.0f, 1.0f);
                        shadow_a = 0.24f * (1.0f - t) * (1.0f - t);
                    }
                }

                const float out_a = shape_a + shadow_a * (1.0f - shape_a);
                const auto a8 = static_cast<uint8_t>(std::clamp(std::lround(out_a * 255.0f), 0L, 255L));
                const auto r8 = static_cast<uint8_t>(std::clamp(std::lround(bg_r * shape_a), 0L, 255L));
                const auto g8 = static_cast<uint8_t>(std::clamp(std::lround(bg_g * shape_a), 0L, 255L));
                const auto b8 = static_cast<uint8_t>(std::clamp(std::lround(bg_b * shape_a), 0L, 255L));
                const size_t idx = static_cast<size_t>(py) * static_cast<size_t>(tooltip_win_w) + static_cast<size_t>(px_i);
                pixels[idx] = (static_cast<uint32_t>(a8) << 24)
                            | (static_cast<uint32_t>(r8) << 16)
                            | (static_cast<uint32_t>(g8) << 8)
                            | static_cast<uint32_t>(b8);
                saved_alpha[idx] = a8;
            }
        }

        const int pad_x = dip(kTooltipPadXDip);
        const bool center_text = tooltip_kind == TooltipKind::OutputTagHint;
        const int pad_y = tooltip_pad_y();
        const int default_line_h = std::max(1, dip(kTooltipLineHeightDip));
        const int code_pad = std::max(1, dip(3));
        const COLORREF code_bg = tooltip_kind == TooltipKind::InputHint
            ? blend_color(tip_bg, RGB(128, 128, 128), 0.35f)
            : blend_color(tip_bg, tip_fg, 0.12f);

        ::SetBkMode(mem_dc, TRANSPARENT);
        ::SetTextColor(mem_dc, tip_fg);
        const int clip_saved = ::SaveDC(mem_dc);
        ::IntersectClipRect(
            mem_dc,
            tooltip_body_rect.left + 1, tooltip_body_rect.top + 1,
            tooltip_body_rect.right - 1, tooltip_body_rect.bottom - 1
        );

        int y = tooltip_body_rect.top + pad_y;
        int line_number = 0;
        for (const auto& line : tooltip_lines) {
            y += line.gap_before;
            if (y >= tooltip_body_rect.bottom - pad_y) break;
            const int inset = center_text ? std::max(0, (tooltip_box_w - 2 * pad_x - line.width) / 2) : 0;
            const int line_h = center_text
                ? dip((line_number + 1) * kTooltipLineHeightDip) - dip(line_number * kTooltipLineHeightDip)
                : default_line_h;
            for (const auto& span : line.spans) {
                const int left = tooltip_body_rect.left + pad_x + inset + span.x;
                RECT r{left, y, left + span.width, y + line_h};
                if (span.style == RunStyle::Code) {
                    RECT pill = r;
                    pill.top += std::max(1, dip(2));
                    pill.bottom -= std::max(1, dip(2));
                    draw_rounded_rect(mem_dc, pill, std::max(2, dip(3)), code_bg, CLR_INVALID);
                    r.left += code_pad;
                    r.right -= code_pad;
                }
                const HGDIOBJ old_font = ::SelectObject(mem_dc, font_for_style(span.style));
                ::DrawTextW(
                    mem_dc, span.text.c_str(), static_cast<int>(span.text.size()), &r,
                    DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX | DT_NOCLIP
                );
                ::SelectObject(mem_dc, old_font);
            }
            y += line_h;
            ++line_number;
        }
        if (clip_saved != 0) ::RestoreDC(mem_dc, clip_saved);

        ::GdiFlush();
        for (int py = tooltip_body_rect.top; py < tooltip_body_rect.bottom; ++py) {
            const size_t row_off = static_cast<size_t>(py) * static_cast<size_t>(tooltip_win_w);
            for (int px_i = tooltip_body_rect.left; px_i < tooltip_body_rect.right; ++px_i) {
                const size_t idx = row_off + static_cast<size_t>(px_i);
                const uint8_t a = saved_alpha[idx];
                if (a == 255u) {
                    pixels[idx] |= 0xFF000000u;
                } else {
                    const uint32_t c = pixels[idx];
                    const uint32_t r = (((c >> 16) & 0xFFu) * a + 127u) / 255u;
                    const uint32_t g = (((c >> 8) & 0xFFu) * a + 127u) / 255u;
                    const uint32_t b = ((c & 0xFFu) * a + 127u) / 255u;
                    pixels[idx] = (static_cast<uint32_t>(a) << 24) | (r << 16) | (g << 8) | b;
                }
            }
        }

        if (preview_control) present_viewer_tooltip(screen_dc);
        else present_tooltip(screen_dc, raster, tooltip_win_pos, raster.size, tooltip_body_rect, 255);
        ::ReleaseDC(nullptr, screen_dc);
    }

    bool present_tooltip(HDC screen_dc, const TooltipBitmap& raster, POINT origin, SIZE size,
                         RECT body, BYTE alpha) {
        POINT source{0, 0};
        if (is_preview_control_hint(tooltip_kind)) {
            // The browser clips the tooltip and its shadow at the client edge,
            // including the small overshoot during the scale animation.
            const RECT viewport = owner_screen_client_rect(owner);
            const RECT frame{origin.x, origin.y, origin.x + size.cx, origin.y + size.cy};
            RECT visible{};
            if (!::IntersectRect(&visible, &viewport, &frame)) return false;
            source = {visible.left - origin.x, visible.top - origin.y};
            origin = {visible.left, visible.top};
            size = {visible.right - visible.left, visible.bottom - visible.top};
            ::OffsetRect(&body, -source.x, -source.y);
            const RECT client{0, 0, size.cx, size.cy};
            ::IntersectRect(&body, &body, &client);
        }
        BLENDFUNCTION blend{AC_SRC_OVER, 0, alpha, AC_SRC_ALPHA};
        if (!::UpdateLayeredWindow(tooltip_window, screen_dc, &origin, &size, raster.dc, &source, 0, &blend, ULW_ALPHA)) {
            return false;
        }

        const bool was_visible = ::IsWindowVisible(tooltip_window) != FALSE;
        const bool renamed = tooltip_window_text != tooltip_plain_text;
        tooltip_presented_body = body;
        if (!was_visible || renamed) {
            tooltip_window_text = tooltip_plain_text;
            ::SetWindowTextW(tooltip_window, tooltip_plain_text.c_str());
        }
        if (!was_visible) {
            if (tooltip_kind == TooltipKind::InputHint
                || tooltip_kind == TooltipKind::OutputTagHint
                || uses_chakra_tooltip()) {
                ::SetWindowPos(tooltip_window, HWND_TOP, 0, 0, 0, 0,
                    SWP_NOACTIVATE | SWP_NOOWNERZORDER | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW);
            } else {
                ::ShowWindow(tooltip_window, SW_SHOWNOACTIVATE);
            }
        }
        if (!was_visible || renamed || !is_preview_control_hint(tooltip_kind)) {
            tooltip_accessibility.structure_changed();
        }
        return true;
    }

    void stop_viewer_tooltip_motion() noexcept {
        if (!viewer_tooltip_motion) return;
        viewer_tooltip_motion.reset();
        if (tooltip_window) ::KillTimer(tooltip_window, kViewerTooltipMotionTimer);
    }

    bool start_viewer_tooltip_motion(bool exiting) {
        if (!editor_modal_motion::enabled() || !::SetTimer(tooltip_window, kViewerTooltipMotionTimer, 16, nullptr)) {
            stop_viewer_tooltip_motion();
            return false;
        }
        const bool from_shown_pose = exiting || viewer_tooltip_motion.has_value();
        viewer_tooltip_motion = ViewerTooltipMotion{editor_modal_motion::Clock::now(),
            from_shown_pose ? viewer_tooltip_opacity : 0.0f,
            from_shown_pose ? viewer_tooltip_scale : kViewerTooltipClosedScale, exiting};
        return true;
    }

    void present_viewer_tooltip(HDC screen_dc) {
        const auto& raster = viewer_tooltip_bitmap;
        if (!raster.pixels) return;
        const bool exiting = viewer_tooltip_motion && viewer_tooltip_motion->exiting;
        float opacity = 1.0f;
        float factor = 1.0f;
        bool finished = true;
        if (viewer_tooltip_motion) {
            const auto& motion = *viewer_tooltip_motion;
            const auto age = editor_modal_motion::Clock::now() - motion.started;
            const float elapsed = std::chrono::duration<float, std::milli>(age).count();
            const float progress = std::clamp(elapsed / 200.0f, 0.0f, 1.0f);
            const float alpha_progress = std::min(elapsed / (exiting ? 150.0f : 200.0f), 1.0f);
            finished = progress == 1.0f;
            if (exiting && finished) {
                hide_tooltip();
                return;
            }
            opacity = std::lerp(motion.initial_opacity, exiting ? 0.0f : 1.0f,
                ease_in_out_quad(alpha_progress));
            const float scale_progress = exiting ? ease_in_out_quad(progress)
                : editor_modal_motion::bezier_ease(progress, 0.175f, 0.885f, 0.4f, 1.1f);
            factor = std::lerp(motion.initial_scale, exiting ? kViewerTooltipClosedScale : 1.0f, scale_progress);
        }

        const RECT resting{tooltip_win_pos.x, tooltip_win_pos.y,
            tooltip_win_pos.x + raster.size.cx, tooltip_win_pos.y + raster.size.cy};
        const POINT transform_origin{(tooltip_body_rect.left + tooltip_body_rect.right) / 2,
            tooltip_placement == Placement::Top ? tooltip_body_rect.bottom : tooltip_body_rect.top};
        const auto shown = scale_anchored_bounds(resting, transform_origin, factor);
        const SIZE shown_size{shown.right - shown.left, shown.bottom - shown.top};
        const ModalClientProjection projection{raster.size, shown_size};
        const BYTE alpha = static_cast<BYTE>(std::lround(opacity * 255.0f));
        const TooltipBitmap* surface = &raster;
        if (projection.scaled()) {
            // Reserve room for the scale curve's overshoot. Reuse the premultiplied
            // surface and the destination across ticks, without rerasterizing text.
            const SIZE capacity{std::lround(1.02f * raster.size.cx) + 2,
                std::lround(1.02f * raster.size.cy) + 2};
            auto& scaled = viewer_tooltip_scaled;
            if (scaled.ensure(screen_dc, capacity)) {
                std::fill_n(scaled.pixels, static_cast<size_t>(capacity.cx) * capacity.cy, 0u);
                if (::AlphaBlend(scaled.dc, 0, 0, shown_size.cx, shown_size.cy,
                        raster.dc, 0, 0, raster.size.cx, raster.size.cy, {AC_SRC_OVER, 0, 255, AC_SRC_ALPHA})) {
                    ::GdiFlush();
                    surface = &scaled;
                }
            }
        }

        if ((!projection.scaled() || surface != &raster)
            && present_tooltip(screen_dc, *surface, {shown.left, shown.top}, shown_size,
                projection.to_presented(tooltip_body_rect), alpha)) {
            viewer_tooltip_opacity = opacity;
            viewer_tooltip_scale = factor;
            if (finished) stop_viewer_tooltip_motion();
            return;
        }

        // A failed native bitmap or composition API should leave neither a stale
        // popup nor a live transition timer.
        stop_viewer_tooltip_motion();
        if (exiting || !present_tooltip(screen_dc, raster, tooltip_win_pos, raster.size, tooltip_body_rect, 255)) {
            hide_tooltip();
        } else {
            viewer_tooltip_opacity = 1.0f;
            viewer_tooltip_scale = 1.0f;
        }
    }

    void fade_viewer_tooltip() {
        if (viewer_tooltip_motion && viewer_tooltip_motion->exiting) return;
        if (!tooltip_visible() || viewer_tooltip_opacity <= 0.0f || !start_viewer_tooltip_motion(true)) hide_tooltip();
    }

    void show_markdown_tooltip(TooltipKind kind, const RECT& anchor_screen_rect,
                               std::string_view markdown, const SchemaCatalog& catalog, bool align_start) {
        if (!tooltip_window || menu_visible()) return;
        if (markdown.empty()) {
            hide_tooltip();
            return;
        }

        const bool input_hint = kind == TooltipKind::InputHint;
        const auto blocks = parse_doc_markdown(markdown, catalog);
        std::vector<std::pair<std::wstring, RunStyle>> runs;
        for (size_t bi = 0; bi < blocks.size(); ++bi) {
            const auto& block = blocks[bi];
            if (bi > 0u) {
                const bool consecutive_items = block.kind == DocMarkdownBlock::Kind::BulletItem
                    && blocks[bi - 1].kind == DocMarkdownBlock::Kind::BulletItem;
                runs.push_back({L"\n", input_hint && !consecutive_items ? RunStyle::ParagraphBreak : RunStyle::Plain});
            }
            if (block.kind == DocMarkdownBlock::Kind::BulletItem) {
                runs.push_back({L"\u2022 ", RunStyle::Plain});
            }
            if (block.kind == DocMarkdownBlock::Kind::CodeBlock) {
                if (!block.code_text.empty()) {
                    runs.push_back({utf8_to_wide(block.code_text), RunStyle::Code});
                }
            } else {
                for (const auto& r : block.runs) {
                    if (!r.text.empty()) {
                        runs.push_back({utf8_to_wide(r.text), style_from_doc_run(r.kind)});
                    }
                }
            }
        }
        if (runs.empty()) {
            hide_tooltip();
            return;
        }

        tooltip_kind = kind;
        tooltip_anchor_screen = anchor_screen_rect;
        if (input_hint) {
            const POINT center{anchor_screen_rect.left + (anchor_screen_rect.right - anchor_screen_rect.left) / 2,
                anchor_screen_rect.top + (anchor_screen_rect.bottom - anchor_screen_rect.top) / 2};
            const RECT bounds = compute_clamp_rect(owner, center, 1, 1);
            const int max_w = std::max(1L, bounds.right - bounds.left - dip(16));
            const int max_h = std::max(1L, bounds.bottom - bounds.top - dip(8));
            layout_tooltip_runs(runs, std::min(max_w, dip(kInputHintMaxWidthDip)));
            tooltip_box_h = std::min(tooltip_box_h, max_h);
            position_input_hint(bounds, center, align_start);
        } else {
            layout_tooltip_runs(runs, dip(kTooltipMaxWidthDip));
            position_and_render_tooltip(Placement::Bottom);
        }
    }

    void show_click_hint(const RECT& anchor_screen_rect) {
        if (!tooltip_window || menu_visible()) return;
        std::vector<std::pair<std::wstring, RunStyle>> runs;
        runs.push_back({std::wstring(kAddNodeHintText), RunStyle::Plain});

        tooltip_kind = TooltipKind::AddNodeHint;
        tooltip_anchor_screen = anchor_screen_rect;
        layout_tooltip_runs(runs, dip(kTooltipMaxWidthDip));
        position_and_render_tooltip(Placement::Top);
    }

    void show_plain_hint(TooltipKind kind, const RECT& anchor_screen_rect, std::string_view text) {
        if (!tooltip_window || menu_visible()) return;
        auto plain = utf8_to_wide(text);
        if (plain.empty()) {
            hide_tooltip();
            return;
        }
        std::replace_if(plain.begin(), plain.end(), [](wchar_t ch) {
            return ch == L'\r' || ch == L'\n' || ch == L'\t';
        }, L' ');
        tooltip_kind = kind;
        tooltip_anchor_screen = anchor_screen_rect;
        const POINT center{(anchor_screen_rect.left + anchor_screen_rect.right) / 2,
            (anchor_screen_rect.top + anchor_screen_rect.bottom) / 2};
        const RECT bounds = compute_clamp_rect(owner, center, 1, 1);
        const int max_w = std::max(1L, bounds.right - bounds.left - dip(8));
        const int max_h = std::max(1L, bounds.bottom - bounds.top - dip(16));
        layout_tooltip_runs({{std::move(plain), RunStyle::Plain}}, std::min(max_w, dip(kTooltipMaxWidthDip)));
        tooltip_box_h = std::min(tooltip_box_h, max_h);
        position_and_render_tooltip(Placement::Bottom);
    }

    void show_chakra_tooltip(TooltipKind kind, const RECT& anchor_screen_rect, std::wstring_view text) {
        if (!tooltip_window || menu_visible()) return;
        if (text.empty() || ::IsRectEmpty(&anchor_screen_rect)) {
            hide_tooltip();
            return;
        }
        if (tooltip_visible()
            && tooltip_kind == kind
            && (!viewer_tooltip_motion || !viewer_tooltip_motion->exiting)
            && tooltip_plain_text == text
            && ::EqualRect(&tooltip_anchor_screen, &anchor_screen_rect) != FALSE) {
            return;
        }
        const bool preview_control = is_preview_control_hint(kind);
        if (preview_control
            && (tooltip_kind != kind || !tooltip_visible() || (viewer_tooltip_motion && viewer_tooltip_motion->exiting))) {
            start_viewer_tooltip_motion(false);
        }
        tooltip_kind = kind;
        tooltip_anchor_screen = anchor_screen_rect;
        const POINT center{
            (anchor_screen_rect.left + anchor_screen_rect.right) / 2,
            (anchor_screen_rect.top + anchor_screen_rect.bottom) / 2
        };
        const RECT bounds = preview_control ? owner_screen_client_rect(owner) : compute_clamp_rect(owner, center, 1, 1);
        const bool path = kind == TooltipKind::PathFieldHint;
        const int vertical_margin = path ? 0 : dip(preview_control ? 8.0f : kHeaderTooltipMarginDip * 2.0f);
        const int max_w = std::max(1L, bounds.right - bounds.left - (preview_control ? 0 : vertical_margin));
        const int max_h = std::max(1L, bounds.bottom - bounds.top - vertical_margin);
        // Path fields use Chakra's maxW="auto" while header labels keep the standard width limit.
        layout_tooltip_runs({{std::wstring(text), RunStyle::Plain}}, path ? max_w : std::min(max_w, dip(kTooltipMaxWidthDip)));
        tooltip_box_h = std::min(tooltip_box_h, max_h);
        position_and_render_tooltip(Placement::Bottom);
    }

    void hide_tooltip() noexcept {
        const bool was_visible = tooltip_kind.has_value();
        stop_viewer_tooltip_motion();
        viewer_tooltip_bitmap.reset();
        viewer_tooltip_scaled.reset();
        viewer_tooltip_opacity = 1.0f;
        viewer_tooltip_scale = 1.0f;
        tooltip_kind.reset();
        tooltip_lines.clear();
        tooltip_plain_text.clear();
        tooltip_window_text.clear();
        tooltip_body_rect = {};
        tooltip_presented_body = {};
        if (tooltip_window && ::IsWindow(tooltip_window) && ::IsWindowVisible(tooltip_window)) {
            ::ShowWindow(tooltip_window, SW_HIDE);
        }
        if (was_visible) {
            tooltip_accessibility.structure_changed();
        }
    }

    LRESULT handle_tooltip(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (const auto handled = tooltip_accessibility.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_TIMER:
                if (wp == kViewerTooltipMotionTimer) {
                    if (viewer_tooltip_motion) {
                        if (HDC screen_dc = ::GetDC(nullptr)) {
                            present_viewer_tooltip(screen_dc);
                            ::ReleaseDC(nullptr, screen_dc);
                        }
                    }
                    return 0;
                }
                break;
            case WM_NCHITTEST: return HTTRANSPARENT;
            case WM_MOUSEACTIVATE: return MA_NOACTIVATE;
            case WM_NCDESTROY:
                tooltip_accessibility.close();
                tooltip_window = nullptr;
                ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                break;
            default: break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    // -----------------------------------------------------------------------
    // Sidebar Context Menu (Delegated to Shared StockContextMenu)
    // -----------------------------------------------------------------------

    bool show_context_menu(const MenuRequest& request) {
        if (!owner || request.schema_id.empty()) return false;
        hide_tooltip();
        menu_schema_id = request.schema_id;
        const std::array<StockContextMenuItem, 2> items = {{
            {kCmdToggleFavorite, request.favorite_label, {}, "StarIcon", true, false, {}},
            {kCmdOpenDocumentation, request.documentation_label, {}, "BsFillJournalBookmarkFill", true, false, {}},
        }};
        if (!context_menu.show(request.anchor_screen, items, request.opened_by_keyboard, L"Node actions")) {
            menu_schema_id.clear();
            return false;
        }
        return true;
    }

    bool translate_message(const MSG& msg) {
        switch (msg.message) {
            case WM_LBUTTONDOWN:
            case WM_RBUTTONDOWN:
            case WM_MBUTTONDOWN:
            case WM_NCLBUTTONDOWN:
            case WM_NCRBUTTONDOWN:
            case WM_NCMBUTTONDOWN:
            case WM_MOUSEWHEEL: {
                // The editor handles a preview button's client press after testing the actual target.
                const bool inline_preview_press = tooltip_kind == TooltipKind::InlinePreviewHint
                    && msg.hwnd == owner && msg.message == WM_LBUTTONDOWN;
                if (tooltip_visible() && tooltip_kind != TooltipKind::HeaderTooltip
                    && tooltip_kind != TooltipKind::ViewerControlHint && !inline_preview_press) hide_tooltip();
                break;
            }
            default:
                break;
        }
        return context_menu.translate_message(msg);
    }
};

SelectorDiscovery::SelectorDiscovery() : impl_(std::make_unique<Impl>()) {}
SelectorDiscovery::~SelectorDiscovery() = default;

bool SelectorDiscovery::create(HWND owner, HWND sidebar, HINSTANCE instance,
                               std::span<const uint8_t> icon_masks, bool has_open_sans,
                               Callbacks callbacks) {
    secondary_viewer_hint_.reset();
    return impl_->create(owner, sidebar, instance, icon_masks, has_open_sans, std::move(callbacks));
}

void SelectorDiscovery::destroy() noexcept {
    secondary_viewer_hint_.reset();
    impl_->destroy();
}

void SelectorDiscovery::set_theme(const EditorShellTheme& theme) {
    if (impl_->theme == theme) return;
    impl_->context_menu.set_theme(theme);
    for (auto* tooltip : {impl_.get(), secondary_viewer_hint_.get()}) {
        if (!tooltip) continue;
        tooltip->theme = theme;
        if (tooltip->tooltip_visible()) {
            const int radius = std::min(tooltip->dip(kTooltipRadiusDip),
                                        std::min(tooltip->tooltip_box_w, tooltip->tooltip_box_h) / 2);
            tooltip->render_tooltip_layered(radius, tooltip->active_arrow_height());
        }
    }
}

void SelectorDiscovery::set_scale(float scale) {
    if (scale <= 0.0f || impl_->scale == scale) return;
    impl_->context_menu.set_scale(scale);
    for (auto* tooltip : {impl_.get(), secondary_viewer_hint_.get()}) {
        if (!tooltip) continue;
        tooltip->scale = scale;
        tooltip->recreate_fonts();
        if (tooltip->tooltip_kind == TooltipKind::ViewerControlHint && tooltip->tooltip_visible()
            && (!tooltip->viewer_tooltip_motion || !tooltip->viewer_tooltip_motion->exiting)) {
            const auto anchor = std::exchange(tooltip->tooltip_anchor_screen, RECT{});
            const auto text = tooltip->tooltip_plain_text;
            tooltip->show_chakra_tooltip(TooltipKind::ViewerControlHint, anchor, text);
        } else {
            tooltip->hide_tooltip();
        }
    }
}

void SelectorDiscovery::show_hover_tooltip(const RECT& anchor_screen_rect,
                                           std::string_view description_markdown,
                                           const SchemaCatalog& catalog) {
    impl_->show_markdown_tooltip(TooltipKind::HoverDescription, anchor_screen_rect,
        extract_first_paragraph(description_markdown), catalog, true);
}

void SelectorDiscovery::show_click_hint(const RECT& anchor_screen_rect) {
    impl_->show_click_hint(anchor_screen_rect);
}

void SelectorDiscovery::show_input_hint(const RECT& anchor_screen_rect, std::string_view description_markdown,
                                        const SchemaCatalog& catalog, bool align_start) {
    impl_->show_markdown_tooltip(TooltipKind::InputHint, anchor_screen_rect, description_markdown, catalog, align_start);
}

void SelectorDiscovery::show_output_tag_hint(const RECT& anchor_screen_rect, std::string_view text) {
    impl_->show_plain_hint(TooltipKind::OutputTagHint, anchor_screen_rect, text);
}

void SelectorDiscovery::show_node_control_hint(const RECT& anchor_screen_rect, std::string_view text) {
    impl_->show_plain_hint(TooltipKind::NodeControlHint, anchor_screen_rect, text);
}

void SelectorDiscovery::show_header_tooltip(const RECT& anchor_screen_rect, std::wstring_view text) {
    impl_->show_chakra_tooltip(TooltipKind::HeaderTooltip, anchor_screen_rect, text);
}

void SelectorDiscovery::show_path_field_hint(const RECT& anchor_screen_rect, std::string_view text) {
    impl_->show_chakra_tooltip(TooltipKind::PathFieldHint, anchor_screen_rect, utf8_to_wide(text));
}

void SelectorDiscovery::show_viewer_control_hint(const RECT& anchor_screen_rect, std::string_view text, bool secondary) {
    if (!impl_->owner || impl_->menu_visible()) return;
    if (secondary && !secondary_viewer_hint_) {
        auto tooltip = std::make_unique<Impl>();
        tooltip->theme = impl_->theme;
        tooltip->scale = impl_->scale;
        const auto instance = reinterpret_cast<HINSTANCE>(::GetWindowLongPtrW(impl_->owner, GWLP_HINSTANCE));
        if (!tooltip->create_tooltip(impl_->owner, instance, impl_->has_open_sans)) return;
        secondary_viewer_hint_ = std::move(tooltip);
    }
    auto& tooltip = secondary ? *secondary_viewer_hint_ : *impl_;
    tooltip.show_chakra_tooltip(TooltipKind::ViewerControlHint, anchor_screen_rect, utf8_to_wide(text));
}

void SelectorDiscovery::hide_viewer_control_hint(bool secondary, bool immediate) noexcept {
    auto* tooltip = secondary ? secondary_viewer_hint_.get() : impl_.get();
    if (!tooltip || tooltip->tooltip_kind != TooltipKind::ViewerControlHint) return;
    if (immediate) tooltip->hide_tooltip();
    else tooltip->fade_viewer_tooltip();
}

void SelectorDiscovery::show_inline_preview_hint(const RECT& anchor_screen_rect, std::string_view text) {
    impl_->show_chakra_tooltip(TooltipKind::InlinePreviewHint, anchor_screen_rect, utf8_to_wide(text));
}

void SelectorDiscovery::update_inline_preview_hint_text(std::string_view text) {
    if (impl_->tooltip_kind != TooltipKind::InlinePreviewHint || !impl_->tooltip_visible()
        || (impl_->viewer_tooltip_motion && impl_->viewer_tooltip_motion->exiting)) return;
    show_inline_preview_hint(impl_->tooltip_anchor_screen, text);
}

void SelectorDiscovery::hide_inline_preview_hint(bool animate) noexcept {
    if (impl_->tooltip_kind != TooltipKind::InlinePreviewHint) return;
    if (animate) impl_->fade_viewer_tooltip();
    else impl_->hide_tooltip();
}

void SelectorDiscovery::hide_tooltip() noexcept { impl_->hide_tooltip(); }
bool SelectorDiscovery::tooltip_visible() const noexcept { return impl_->tooltip_visible(); }
std::optional<SelectorDiscovery::TooltipKind> SelectorDiscovery::active_tooltip_kind() const noexcept {
    return impl_->tooltip_visible() ? impl_->tooltip_kind : std::nullopt;
}

bool SelectorDiscovery::show_context_menu(const MenuRequest& request) {
    return impl_->show_context_menu(request);
}

void SelectorDiscovery::dismiss_context_menu(bool restore_focus) {
    impl_->context_menu.dismiss(restore_focus);
}

bool SelectorDiscovery::menu_visible() const noexcept { return impl_->menu_visible(); }

void SelectorDiscovery::dismiss_all(bool restore_focus) {
    impl_->hide_tooltip();
    hide_viewer_control_hint(true, true);
    impl_->context_menu.dismiss(restore_focus);
}

bool SelectorDiscovery::translate_message(const MSG& message) {
    return impl_->translate_message(message);
}

} // namespace cn::app
