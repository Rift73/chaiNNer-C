#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/pane_search_popup.hpp"

#include "core/i18n.hpp"
#include "core/settings.hpp"
#include "platform/editor_automation.hpp"
#include "platform/editor_menu_bar.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/stock_icon_painter.hpp"
#include "render/stock_icons.hpp"

#include <commctrl.h>
#include <dwrite_1.h>
#include <windowsx.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <utility>

namespace cn::app {
namespace {

// The Filter Library's rows in the results (set_filter_library): this prefix, then a catalog identifier.
constexpr std::string_view kFilterLibraryRow = "filter-library:";
constexpr size_t kFilterLibraryHits = 8;

constexpr wchar_t kPopupClass[] = L"ChaiNNerCPaneSearch";
constexpr UINT kCheckFocus = WM_APP + 1;
constexpr UINT_PTR kWheelScrollTimer = 1u;

void fill(HDC dc, const RECT& area, COLORREF color) {
    ::SetDCBrushColor(dc, color);
    ::FillRect(dc, &area, static_cast<HBRUSH>(::GetStockObject(DC_BRUSH)));
}

void rounded(HDC dc, const RECT& area, int radius, COLORREF color, COLORREF border) {
    const auto pen = ::SelectObject(dc, ::GetStockObject(DC_PEN));
    const auto brush = ::SelectObject(dc, ::GetStockObject(DC_BRUSH));
    ::SetDCPenColor(dc, border);
    ::SetDCBrushColor(dc, color);
    ::RoundRect(dc, area.left, area.top, area.right, area.bottom, radius * 2, radius * 2);
    ::SelectObject(dc, brush);
    ::SelectObject(dc, pen);
}

void row_gradient(HDC dc, const RECT& area, int radius, COLORREF left, COLORREF right, COLORREF border) {
    rounded(dc, area, radius, right, border);
    const HRGN inner = ::CreateRoundRectRgn(area.left + 1, area.top + 1, area.right - 1, area.bottom - 1,
                                           radius * 2, radius * 2);
    if (!inner) return;
    const int saved = ::SaveDC(dc);
    if (saved != 0) {
        ::ExtSelectClipRgn(dc, inner, RGN_AND);
        const auto vertex = [](LONG x, LONG y, COLORREF color) {
            return TRIVERTEX{x, y, static_cast<COLOR16>(GetRValue(color) << 8),
                static_cast<COLOR16>(GetGValue(color) << 8), static_cast<COLOR16>(GetBValue(color) << 8), 0};
        };
        TRIVERTEX vertices[]{vertex(area.left, area.top, left), vertex(area.right, area.bottom, right)};
        GRADIENT_RECT rectangle{0, 1};
        ::GradientFill(dc, vertices, 2, &rectangle, 1, GRADIENT_FILL_RECT_H);
        ::RestoreDC(dc, saved);
    }
    ::DeleteObject(inner);
}

std::wstring wide(std::string_view text) {
    const int bytes = static_cast<int>(text.size());
    const int size = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, nullptr, 0);
    if (!size) return {};
    std::wstring out(static_cast<size_t>(size), L'\0');
    ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, text.data(), bytes, out.data(), size);
    return out;
}

std::string read_search(HWND edit) {
    std::array<wchar_t, 257> text{};
    const int count = ::GetWindowTextW(edit, text.data(), static_cast<int>(text.size()));
    const int bytes = ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), count, nullptr, 0, nullptr, nullptr);
    if (!bytes) return {};
    std::string out(static_cast<size_t>(bytes), '\0');
    ::WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, text.data(), count, out.data(), bytes, nullptr, nullptr);
    return out;
}

void label(HDC dc, RECT area, std::wstring_view text, HFONT font, COLORREF color, bool centered = false) {
    const auto old = ::SelectObject(dc, font);
    ::SetBkMode(dc, TRANSPARENT);
    ::SetTextColor(dc, color);
    ::DrawTextW(dc, text.data(), static_cast<int>(text.size()), &area,
                DT_NOPREFIX | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS | (centered ? DT_CENTER : DT_LEFT));
    ::SelectObject(dc, old);
}

COLORREF accent_color(const std::array<float, 3>& accent) noexcept {
    const auto channel = [](float value) {
        return static_cast<BYTE>(std::lround(std::clamp(value, 0.0f, 1.0f) * 255.0f));
    };
    return RGB(channel(accent[0]), channel(accent[1]), channel(accent[2]));
}

COLORREF row_gradient_start(COLORREF accent, COLORREF background) noexcept {
    const auto normalized = [](COLORREF color) {
        return std::array{GetRValue(color) / 255.0f, GetGValue(color) / 255.0f, GetBValue(color) / 255.0f};
    };
    return accent_color(interpolate_linear_rgb(normalized(accent), normalized(background), 0.95f));
}

COLORREF mix_rgb(COLORREF from, COLORREF to, float amount) noexcept {
    const auto mix = [amount](BYTE a, BYTE b) {
        return static_cast<BYTE>(std::lround(std::lerp(static_cast<float>(a), static_cast<float>(b), amount)));
    };
    return RGB(mix(GetRValue(from), GetRValue(to)), mix(GetGValue(from), GetGValue(to)),
        mix(GetBValue(from), GetBValue(to)));
}

COLORREF body_text_color(const EditorShellTheme& theme, COLORREF surface) noexcept {
    return theme.is_light ? theme.body_ink : mix_rgb(surface, theme.body_ink, 0.92f);
}

int text_width(HDC dc, HFONT font, std::wstring_view text) {
    if (!dc || !font || text.empty()) return 0;
    const HGDIOBJ old = ::SelectObject(dc, font);
    SIZE size{};
    const BOOL ok = ::GetTextExtentPoint32W(dc, text.data(), static_cast<int>(text.size()), &size);
    ::SelectObject(dc, old);
    return ok ? static_cast<int>(size.cx) : 0;
}

// Chromium 156.0.8078.49 TextFieldIntrinsicInlineSize (layout_box.cc), GetAvgCharWidth
// (layout_text_control.cc), Windows SimpleFontData (simple_font_data.cc), and Skia DirectWrite
// SkScalerContext_DW::generateFontMetrics (zero fAvgCharWidth -> lowercase 'x' advance;
// fMaxCharWidth from whole-font glyph bounds glyphBoxRight - glyphBoxLeft, fallback 2 * ascent).
int text_field_intrinsic_content_width(HFONT font, float font_px) {
    if (!font || !std::isfinite(font_px) || font_px <= 0.0f) return 0;
    HDC dc = ::CreateCompatibleDC(nullptr);
    if (!dc) return 0;
    const HGDIOBJ old_font = ::SelectObject(dc, font);

    float raw_avg = 0.0f;
    float max_width = 0.0f;
    float ascent = 0.0f;

    Microsoft::WRL::ComPtr<IDWriteFactory> factory;
    HRESULT hr = ::DWriteCreateFactory(
        DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory),
        reinterpret_cast<IUnknown**>(factory.GetAddressOf()));
    if (FAILED(hr) || !factory) {
        hr = ::DWriteCreateFactory(
            DWRITE_FACTORY_TYPE_ISOLATED, __uuidof(IDWriteFactory),
            reinterpret_cast<IUnknown**>(factory.ReleaseAndGetAddressOf()));
    }
    Microsoft::WRL::ComPtr<IDWriteGdiInterop> interop;
    Microsoft::WRL::ComPtr<IDWriteFontFace> face;
    if (SUCCEEDED(hr) && factory
        && SUCCEEDED(factory->GetGdiInterop(interop.GetAddressOf())) && interop
        && SUCCEEDED(interop->CreateFontFaceFromHdc(dc, face.GetAddressOf())) && face) {
        UINT16 upem = 0u;
        UINT16 dw_ascent = 0u;
        int box_width = 0;
        Microsoft::WRL::ComPtr<IDWriteFontFace1> face1;
        if (SUCCEEDED(face.As(&face1)) && face1) {
            DWRITE_FONT_METRICS1 metrics{};
            face1->GetMetrics(&metrics);
            upem = metrics.designUnitsPerEm;
            dw_ascent = metrics.ascent;
            box_width = static_cast<int>(metrics.glyphBoxRight) - static_cast<int>(metrics.glyphBoxLeft);
        } else {
            DWRITE_FONT_METRICS metrics{};
            face->GetMetrics(&metrics);
            upem = metrics.designUnitsPerEm;
            dw_ascent = metrics.ascent;
        }
        if (upem > 0u) {
            const float unit_scale = font_px / static_cast<float>(upem);
            if (dw_ascent > 0u) ascent = static_cast<float>(dw_ascent) * unit_scale;
            if (box_width > 0) max_width = std::round(static_cast<float>(box_width) * unit_scale);
            const UINT32 codepoint = 0x0078u; // lowercase 'x'
            UINT16 glyph_index = 0u;
            DWRITE_GLYPH_METRICS glyph_metrics{};
            if (SUCCEEDED(face->GetGlyphIndices(&codepoint, 1u, &glyph_index)) && glyph_index != 0u
                && SUCCEEDED(face->GetDesignGlyphMetrics(&glyph_index, 1u, &glyph_metrics, FALSE))
                && glyph_metrics.advanceWidth > 0u) {
                raw_avg = static_cast<float>(glyph_metrics.advanceWidth) * unit_scale;
            }
        }
    }

    TEXTMETRICW tm{};
    const bool has_tm = ::GetTextMetricsW(dc, &tm) != FALSE;
    if (ascent <= 0.0f && has_tm && tm.tmAscent > 0) {
        ascent = static_cast<float>(tm.tmAscent);
    }
    if (raw_avg <= 0.0f) {
        ABCFLOAT abc{};
        SIZE sz{};
        if (::GetCharABCWidthsFloatW(dc, L'x', L'x', &abc)) {
            raw_avg = abc.abcfA + abc.abcfB + abc.abcfC;
        } else if (::GetTextExtentPoint32W(dc, L"x", 1, &sz)) {
            raw_avg = static_cast<float>(sz.cx);
        } else if (has_tm && tm.tmAveCharWidth > 0) {
            raw_avg = static_cast<float>(tm.tmAveCharWidth);
        }
    }
    if (max_width <= 0.0f && ascent > 0.0f) {
        max_width = std::round(2.0f * ascent);
    }

    ::SelectObject(dc, old_font);
    ::DeleteDC(dc);

    if (!std::isfinite(raw_avg) || raw_avg <= 0.0f) return 0;
    const float avg = std::max(raw_avg, std::round(raw_avg));
    return static_cast<int>(std::ceil(20.0f * avg + std::max(0.0f, max_width - avg)));
}

} // namespace

struct PaneSearchPopup::Impl {
    HWND owner = nullptr;
    HWND window = nullptr;
    HWND edit = nullptr;
    HFONT font = nullptr;
    HFONT small_font = nullptr;
    HBRUSH search_brush = nullptr;
    float scale = 0.0f;
    POINT origin{};
    preview::PaneRect canvas;
    EditorShellTheme theme;
    std::shared_ptr<const SchemaCatalog> catalog;
    std::shared_ptr<const FeatureStateMap> feature_states;
    std::shared_ptr<const FilterCatalog> filter_catalog;
    std::function<void(std::string)> open_filter;
    std::string available_title = "Available to install";
    std::string add_filter_title = "Add filter...";
    std::vector<PanePaletteCandidate> candidates;
    std::vector<std::string> favorites;
    Choose choose;
    std::string query;
    PanePaletteRows rows;
    std::vector<int> offsets;
    std::span<const uint8_t> icon_masks;
    StockIconPainter icons;
    int width = 0;
    int height = 0;
    int input_intrinsic_width = 0;
    int region_width = 0;
    int region_height = 0;
    int region_radius = 0;
    int scroll = 0;
    PaneWheelScroll wheel_scroll;
    int thumb_offset = -1;
    bool custom_cue = false;
    WPARAM show_generation = 0u;
    std::wstring search_placeholder = L"Search...";
    std::wstring no_compatible_nodes = L"No compatible nodes found.";
    std::wstring favorites_title = L"Favorites";
    std::optional<size_t> pressed;
    std::optional<size_t> hovered;

    ~Impl() { destroy(); }
    int px(float dip) const noexcept { return static_cast<int>(std::lround(dip * scale)); }
    int border_px(float css_px = 1.0f) const noexcept {
        return std::max(1, static_cast<int>(std::floor(css_px * scale)));
    }
    int corner_radius() const noexcept { return std::max(2, px(6)); }
    int search_input_border_px() const noexcept { return border_px(2.0f); }
    int search_box_height() const noexcept { return px(40); }
    int search_height() const noexcept { return search_box_height() + border_px(); }
    int body_height() const noexcept { return std::max(height - search_height(), 0); }
    int content_height() const noexcept { return offsets.empty() ? px(32) : offsets.back() + px(4); }
    int max_scroll() const noexcept { return std::max(content_height() - body_height(), 0); }
    bool visible() const noexcept { return window && ::IsWindowVisible(window); }
    bool owns(HWND hwnd) const noexcept { return hwnd && (hwnd == window || ::IsChild(window, hwnd)); }
    void redraw() const { if (window) ::InvalidateRect(window, nullptr, FALSE); }

    static LRESULT CALLBACK edit_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR context) {
        if (msg == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, edit_proc, id);
        if (msg == WM_MOUSEWHEEL) {
            auto& self = *reinterpret_cast<Impl*>(context);
            if (self.visible()) {
                (void)self.route_wheel(hwnd, wp, lp);
                return 0;
            }
        }
        if (msg == WM_LBUTTONDOWN) reinterpret_cast<Impl*>(context)->wheel_scroll.cancel();
        const LRESULT result = ::DefSubclassProc(hwnd, msg, wp, lp);
        if (msg != WM_PAINT && msg != WM_PRINTCLIENT) return result;
        const auto& self = *reinterpret_cast<const Impl*>(context);
        if (!self.font || ::GetWindowTextLengthW(hwnd) != 0 || accessibility::native_text_composing(hwnd)) return result;
        const HDC dc = msg == WM_PAINT ? ::GetDC(hwnd) : reinterpret_cast<HDC>(wp);
        if (dc) {
            RECT area{};
            ::GetClientRect(hwnd, &area);
            const bool hide_caret = msg == WM_PAINT && ::GetFocus() == hwnd;
            if (hide_caret) ::HideCaret(hwnd);
            // Chakra's default placeholder colour (gray.500; whiteAlpha.400 over the field in dark mode).
            const COLORREF surface = self.theme.node_selector_bg;
            const auto over = [&](BYTE back) { return static_cast<BYTE>(std::lround(back + (255 - back) * 0.24f)); };
            label(dc, area, self.search_placeholder, self.font, self.theme.is_light ? self.theme.neutral_500
                : RGB(over(GetRValue(surface)), over(GetGValue(surface)), over(GetBValue(surface))));
            if (hide_caret) ::ShowCaret(hwnd);
            if (msg == WM_PAINT) ::ReleaseDC(hwnd, dc);
        }
        return result;
    }

    std::wstring row_label(const PanePaletteRow& row) const {
        return row.favorites_heading ? favorites_title : wide(row.name);
    }

    void set_translator(const I18nTranslator& translator) {
        available_title = translator.translate("filterLibrary.nodeSearch.available", "Available to install");
        add_filter_title = translator.translate("filterLibrary.nodeSearch.addFilter", "Add filter...");
        std::wstring next_placeholder = wide(translator.translate("search.placeholder", "Search..."));
        if (next_placeholder.empty()) next_placeholder = L"Search...";
        std::wstring next_empty = wide(translator.translate("search.noCompatibleNodes", "No compatible nodes found."));
        if (next_empty.empty()) next_empty = L"No compatible nodes found.";
        std::wstring next_favorites = wide(translator.translate("favorites.title", "Favorites"));
        if (next_favorites.empty()) next_favorites = L"Favorites";
        const bool placeholder_changed = (next_placeholder != search_placeholder);
        const bool empty_changed = (next_empty != no_compatible_nodes);
        const bool favorites_changed = (next_favorites != favorites_title);
        if (!placeholder_changed && !empty_changed && !favorites_changed) return;
        search_placeholder = std::move(next_placeholder);
        no_compatible_nodes = std::move(next_empty);
        favorites_title = std::move(next_favorites);
        if (edit && placeholder_changed) {
            if (!custom_cue) {
                ::SendMessageW(edit, EM_SETCUEBANNER, TRUE, reinterpret_cast<LPARAM>(search_placeholder.c_str()));
            }
            accessibility::set_native_name(edit, search_placeholder.c_str());
            ::InvalidateRect(edit, nullptr, TRUE);
        }
        if (visible()) {
            const bool has_favorites_heading = favorites_changed
                && std::ranges::any_of(rows.rows, &PanePaletteRow::favorites_heading);
            if (has_favorites_heading || (empty_changed && rows.rows.empty())) arrange();
            else if (placeholder_changed) redraw();
        }
    }

    static LRESULT CALLBACK proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        if (msg == WM_NCCREATE) {
            const auto* creation = reinterpret_cast<const CREATESTRUCTW*>(lp);
            auto* self = static_cast<Impl*>(creation->lpCreateParams);
            self->window = hwnd;
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        auto* self = reinterpret_cast<Impl*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        return self ? self->handle(hwnd, msg, wp, lp) : ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    bool create(HWND host, HINSTANCE instance) {
        if (window) return true;
        owner = host;
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.hInstance = instance;
        wc.lpszClassName = kPopupClass;
        wc.lpfnWndProc = proc;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        if (!::RegisterClassExW(&wc) && ::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return false;
        window = ::CreateWindowExW(0, kPopupClass, L"Add Node", WS_CHILD | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                                   0, 0, 0, 0, owner, nullptr, instance, this);
        if (!window) return false;
        edit = ::CreateWindowExW(0, L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_TABSTOP | ES_AUTOHSCROLL,
                                 0, 0, 0, 0, window, nullptr, instance, nullptr);
        if (!edit) {
            destroy();
            return false;
        }
        ::SendMessageW(edit, EM_SETLIMITTEXT, 256, 0);
        custom_cue = ::SetWindowSubclass(edit, edit_proc, 1u, reinterpret_cast<DWORD_PTR>(this)) != FALSE;
        if (!custom_cue) {
            ::SendMessageW(edit, EM_SETCUEBANNER, TRUE, reinterpret_cast<LPARAM>(search_placeholder.c_str()));
        }
        accessibility::set_native_name(edit, search_placeholder.c_str());
        icon_masks = load_stock_icon_masks(instance);
        return true;
    }

    void destroy() noexcept {
        dismiss(false);
        if (window && ::IsWindow(window)) ::DestroyWindow(window);
        window = edit = nullptr;
        if (font) ::DeleteObject(std::exchange(font, nullptr));
        if (small_font) ::DeleteObject(std::exchange(small_font, nullptr));
        if (search_brush) ::DeleteObject(std::exchange(search_brush, nullptr));
        scale = 0.0f;
        input_intrinsic_width = 0;
        region_width = region_height = region_radius = 0;
        custom_cue = false;
        icons.reset();
    }

    void dismiss(bool return_focus) {
        const bool restore = return_focus && visible() && owns(::GetFocus());
        ++show_generation;
        wheel_scroll.cancel();
        if (window && ::GetCapture() == window) ::ReleaseCapture();
        if (visible()) ::ShowWindow(window, SW_HIDE);
        candidates.clear();
        catalog.reset();
        choose = {};
        rows = {};
        offsets.clear();
        pressed.reset();
        hovered.reset();
        thumb_offset = -1;
        if (restore && owner && ::IsWindow(owner)) ::SetFocus(owner);
    }

    void configure(float dpi_scale, const EditorShellTheme& next) {
        const float safe_scale = (std::isfinite(dpi_scale) && dpi_scale > 0.0f) ? dpi_scale : 1.0f;
        if (scale != safe_scale) {
            scale = safe_scale;
            const auto make_font = [this](float size) {
                return ::CreateFontW(-std::max(1, px(size)), 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                                     OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, ANTIALIASED_QUALITY,
                                     DEFAULT_PITCH, L"Open Sans");
            };
            const HFONT old = std::exchange(font, make_font(16));
            ::SendMessageW(edit, WM_SETFONT, reinterpret_cast<WPARAM>(font), FALSE);
            ::SendMessageW(edit, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
            if (old) ::DeleteObject(old);
            if (small_font) ::DeleteObject(small_font);
            small_font = make_font(12);
            // Stock Chakra InputGroup (40px left/right adornments) + filled Input (2px left/right borders).
            const int content_w = text_field_intrinsic_content_width(font, 16.0f * scale);
            input_intrinsic_width = content_w > 0
                ? (content_w + 2 * search_box_height() + 2 * search_input_border_px())
                : 0;
        }
        theme = next;
        if (const auto brush = ::CreateSolidBrush(theme.node_selector_bg)) {
            if (const auto old = std::exchange(search_brush, brush)) ::DeleteObject(old);
        }
        if (edit) ::InvalidateRect(edit, nullptr, TRUE);
    }

    void update_region() {
        const int radius = corner_radius();
        if (!window || (region_width == width && region_height == height && region_radius == radius)) return;
        if (HRGN rgn = ::CreateRoundRectRgn(0, 0, width + 1, height + 1, radius * 2, radius * 2)) {
            if (::SetWindowRgn(window, rgn, TRUE)) {
                region_width = width;
                region_height = height;
                region_radius = radius;
            } else {
                ::DeleteObject(rgn);
            }
        }
    }

    int intrinsic_width() const {
        // Stock Chakra MenuList minW="3xs" (14rem = 224 CSS px) vs search InputGroup intrinsic size.
        int needed = std::max(px(224), input_intrinsic_width);
        if (HDC dc = ::CreateCompatibleDC(nullptr)) {
            // Stock PaneNodeSearchMenu.tsx: <Box overflowY="scroll" p={1}> with 9px ::-webkit-scrollbar.
            // Item rows sit inside <IfVisible style={{ contain: 'layout size' }}>, so only group
            // headings and the empty-state message contribute to MenuList intrinsic inline size.
            const int body_chrome = 2 * px(4) + px(9);
            if (rows.rows.empty()) {
                needed = std::max(needed, body_chrome + text_width(dc, font, no_compatible_nodes));
            } else {
                const int heading_chrome = body_chrome + 2 * px(4) + px(12) + px(8);
                for (const auto& row : rows.rows) {
                    if (!row.schema_id.empty()) continue;
                    needed = std::max(needed, heading_chrome + text_width(dc, small_font, row_label(row)));
                }
            }
            ::DeleteDC(dc);
        }
        return needed;
    }

    void arrange() {
        if (!catalog || !owner || !::IsWindow(owner)) return;
        wheel_scroll.cancel();
        const RECT client = editor_content_client_rect(owner);
        const int client_w = static_cast<int>(client.right - client.left);
        const int client_h = static_cast<int>(client.bottom - client.top);
        const int avail_body = client_h - search_height();
        width = std::min(intrinsic_width(), client_w);
        if (width < px(80) || avail_body <= 0) {
            dismiss(false);
            return;
        }
        // Stock PaneNodeSearchMenu.tsx: maxH="calc(min(400px, 50vh - 50px))".
        const int stock_max_body = std::min(px(400), client_h / 2 - px(50));
        const int max_body = std::clamp(stock_max_body, std::min(px(32), avail_body), avail_body);
        height = search_height() + std::min(content_height(), max_body);
        if (height > client_h) {
            dismiss(false);
            return;
        }
        // Stock Chakra Menu (@chakra-ui/popper + @popperjs/core flip/preventOverflow):
        // Zero-size drop anchor at `origin`, trying bottom-start, bottom-end, top-start, top-end
        // with 8 CSS px flip clearance, then clamping overflow into the renderer viewport.
        const int pad = px(8);
        struct Candidate {
            int x;
            int y;
            bool main_ok;
            bool variation_ok;
        };
        const int ox = static_cast<int>(origin.x - client.left);
        const int oy = static_cast<int>(origin.y - client.top);
        const bool bottom_ok = oy + height <= client_h - pad;
        const bool top_ok = oy - height >= pad;
        const bool start_ok = ox + width <= client_w - pad;
        const bool end_ok = ox - width >= pad;
        const std::array<Candidate, 4> placements{{
            {ox, oy, bottom_ok, start_ok},             // bottom-start
            {ox - width, oy, bottom_ok, end_ok},       // bottom-end
            {ox, oy - height, top_ok, start_ok},       // top-start
            {ox - width, oy - height, top_ok, end_ok}, // top-end
        }};
        const Candidate* chosen = nullptr;
        for (const auto& c : placements) {
            if (c.main_ok && c.variation_ok) {
                chosen = &c;
                break;
            }
        }
        if (!chosen) {
            for (const auto& c : placements) {
                if (c.main_ok) {
                    chosen = &c;
                    break;
                }
            }
        }
        int x = ox;
        int y = oy;
        if (chosen) {
            x = chosen->x;
            y = chosen->y;
        } else {
            const bool prefer_top = oy > client_h - oy;
            const bool use_end = !start_ok && end_ok;
            x = use_end ? (ox - width) : ox;
            y = prefer_top ? (oy - height) : oy;
        }
        x = std::clamp(x, 0, std::max(0, client_w - width));
        y = std::clamp(y, 0, std::max(0, client_h - height));
        const int edit_h = std::max(1, px(24));
        const int edit_y = std::max(1, (search_box_height() - edit_h) / 2);
        const int edit_x = search_box_height() + search_input_border_px();
        // The retained EDIT may still have bounds from a previous width or zoom.
        if (!::MoveWindow(edit, edit_x, edit_y, std::max(width - 2 * edit_x, 1), edit_h, FALSE)) return;
        scroll = std::clamp(scroll, 0, max_scroll());
        update_region();
        ::SetWindowPos(window, HWND_TOP, x + client.left, y + client.top, width, height, SWP_SHOWWINDOW | SWP_NOACTIVATE);
        // The owner's frame draws the menu shadow around these bounds; a growing popup exposes no owner area.
        ::InvalidateRect(owner, nullptr, FALSE);
        ::InvalidateRect(edit, nullptr, TRUE);
        redraw();
    }

    void apply_scroll(int value) {
        const int next = std::clamp(value, 0, max_scroll());
        if (next == scroll) return;
        scroll = next;
        hovered.reset();
        redraw();
    }

    void set_scroll(int value) {
        wheel_scroll.cancel();
        apply_scroll(value);
    }

    void reveal_selection() {
        if (!rows.selected || *rows.selected + 1u >= offsets.size()) return;
        const size_t selected = *rows.selected;
        set_scroll((offsets[selected] + offsets[selected + 1u] - body_height()) / 2);
    }

    void rebuild_offsets() {
        offsets.clear();
        if (!rows.rows.empty()) {
            offsets.push_back(px(4));
            for (const auto& row : rows.rows) offsets.push_back(offsets.back() + px(row.schema_id.empty() ? 24.0f : 30.0f));
        }
    }

    void rebuild(const PanePaletteRow* previous = nullptr) {
        if (!catalog) return;
        query = read_search(edit);
        rows = search_pane_palette(*catalog, candidates, favorites, query, feature_states.get());
        if (open_filter) {
            // The library's rows carry kFilterLibraryRow and the entry's identifier in place of a schema id.
            rows.rows.push_back({available_title, "DownloadIcon", {}, {0.26f, 0.6f, 0.88f}, false, {}});
            if (filter_catalog) {
                for (const FilterCatalogEntry* entry : filter_install_hits(*filter_catalog, query, kFilterLibraryHits)) {
                    rows.rows.push_back({entry->name, "MdFilterAlt", std::string(kFilterLibraryRow) + entry->identifier,
                        {0.26f, 0.6f, 0.88f}, false, {}});
                }
            }
            rows.rows.push_back({add_filter_title, "MdFilterAlt", std::string(kFilterLibraryRow), {0.26f, 0.6f, 0.88f},
                false, {}});
            if (!rows.selected) rows.selected = rows.rows.size() - 1u;
        }
        if (previous) {
            const auto same = std::ranges::find_if(rows.rows, [&](const auto& row) {
                return previous->schema_id == row.schema_id && previous->name == row.name
                    && previous->initial_inputs == row.initial_inputs;
            });
            if (same != rows.rows.end()) rows.selected = static_cast<size_t>(same - rows.rows.begin());
        }
        rebuild_offsets();
        scroll = 0;
        pressed.reset();
        hovered.reset();
        arrange();
        reveal_selection();
    }

    void navigate(int direction) {
        if (!rows.selected || rows.rows.empty()) return;
        const auto count = static_cast<int>(rows.rows.size());
        int next = static_cast<int>(*rows.selected);
        for (int tries = 0; tries < count; ++tries) {
            next = (next + count + direction) % count;
            if (!rows.rows[static_cast<size_t>(next)].schema_id.empty()) {
                rows.selected = static_cast<size_t>(next);
                reveal_selection();
                redraw();
                return;
            }
        }
    }

    void pick(size_t index) {
        if (!choose || index >= rows.rows.size() || rows.rows[index].schema_id.empty()) return;
        PanePaletteRow row = std::move(rows.rows[index]);
        if (row.schema_id.starts_with(kFilterLibraryRow)) {
            const auto open = open_filter;
            choose = {};
            dismiss(true);
            if (open) open(row.schema_id.substr(kFilterLibraryRow.size()));
            return;
        }
        auto callback = std::exchange(choose, {});
        dismiss(true);
        callback(std::move(row));
    }

    void icon(HDC dc, std::string_view name, int x, int y, int size, COLORREF color) {
        auto index = find_stock_icon(name);
        if (!index) index = find_stock_icon("BsQuestionDiamond");
        if (index) icons.paint(dc, stock_icon_pixels(icon_masks, *index), {x, y, x + size, y + size}, color);
    }

    RECT scroll_track() const noexcept { return {width - px(9), search_height(), width, height}; }
    RECT scroll_thumb() const noexcept {
        if (max_scroll() <= 0) return {};
        const int thumb = std::max(px(20), body_height() * body_height() / content_height());
        const int y = search_height() + scroll * (body_height() - thumb) / max_scroll();
        return {width - px(8), y, width - px(2), y + thumb};
    }

    RECT choice_bounds(int top, int bottom) const noexcept {
        return {px(8), top + px(1), width - px(16), bottom - px(1)};
    }

    std::optional<size_t> row_at(POINT point) const {
        const int body_top = search_height();
        if (offsets.empty() || point.y < body_top || point.y >= height) return std::nullopt;
        const int scrolled_top = body_top - scroll;
        const auto end = std::upper_bound(offsets.begin(), offsets.end(), point.y - scrolled_top);
        if (end == offsets.begin() || end == offsets.end()) return std::nullopt;
        const size_t index = static_cast<size_t>(end - offsets.begin() - 1);
        if (rows.rows[index].schema_id.empty()) return std::nullopt;
        const RECT bounds = choice_bounds(scrolled_top + offsets[index], scrolled_top + offsets[index + 1u]);
        return ::PtInRect(&bounds, point) ? std::optional(index) : std::nullopt;
    }

    void paint(HWND hwnd) {
        PAINTSTRUCT ps{};
        const HDC dc = ::BeginPaint(hwnd, &ps);
        if (!dc) return;
        const auto base = theme.node_selector_bg;
        fill(dc, {0, 0, width, height}, base);
        const int search_box_h = search_box_height();
        RECT search_box{0, 0, width, search_box_h};
        const int radius = corner_radius();
        if (::GetFocus() == edit) {
            const int stroke = search_input_border_px();
            rounded(dc, search_box, radius, theme.accent, theme.accent);
            ::InflateRect(&search_box, -stroke, -stroke);
            rounded(dc, search_box, radius - stroke, base, base);
        } else {
            rounded(dc, search_box, radius, base, theme.divider);
        }
        fill(dc, {0, search_box_h, width, search_height()}, theme.divider);
        icon(dc, "SearchIcon", px(12), (search_box_h - px(16)) / 2, px(16), theme.fg_300);
        if (!query.empty()) icon(dc, "CloseIcon", width - px(25), (search_box_h - px(10)) / 2, px(10), theme.fg_300);
        const int saved = ::SaveDC(dc);
        ::IntersectClipRect(dc, 0, search_height(), width, height);
        if (rows.rows.empty()) {
            label(dc, {0, search_height(), width, height}, no_compatible_nodes, font, theme.fg_300, true);
        } else {
            for (size_t i = 0; i < rows.rows.size(); ++i) {
                const int top = search_height() + offsets[i] - scroll;
                const int bottom = search_height() + offsets[i + 1u] - scroll;
                if (bottom <= search_height()) continue;
                if (top >= height) break;
                const auto& row = rows.rows[i];
                const bool heading = row.schema_id.empty();
                const bool selected = rows.selected == i;
                const auto highlighted = selected || hovered == i;
                const COLORREF accent = accent_color(row.accent);
                const COLORREF right = highlighted ? theme.bg_700 : base;
                const int size = px(heading ? 12.0f : 16.0f);
                const int left = px(heading ? 8.0f : 16.0f);
                const int text_left = left + size + px(8);
                // The allocated row also contains the next item's 2px gap.
                const int content_bottom = bottom - px(2);
                COLORREF surface = base;
                if (!heading) {
                    const RECT bounds = choice_bounds(top, bottom);
                    const COLORREF start = row_gradient_start(accent, right);
                    row_gradient(dc, bounds, px(6), start, right, selected ? theme.fg_000 : right);
                    const float position = static_cast<float>(text_left - bounds.left)
                        / std::max<LONG>(1, bounds.right - bounds.left);
                    surface = mix_rgb(start, right, std::clamp(position, 0.0f, 1.0f));
                }
                icon(dc, row.icon, left, top + ((content_bottom - top) - size) / 2, size,
                     heading ? accent : theme.pane_icon);
                label(dc, {text_left, top, width - px(row.favorite ? 35.0f : 22.0f), content_bottom},
                      row_label(row), heading ? small_font : font, body_text_color(theme, surface));
                if (row.favorite) icon(dc, "StarIcon", width - px(30), top + px(10), px(10), theme.subheading);
            }
        }
        ::RestoreDC(dc, saved);
        if (const auto thumb = scroll_thumb(); !::IsRectEmpty(&thumb)) {
            const COLORREF thumb_color = theme.is_light ? theme.neutral_300 : theme.bg_700;
            rounded(dc, thumb, px(3), thumb_color, thumb_color);
        }
        ::EndPaint(hwnd, &ps);
    }

    LRESULT handle(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        const POINT point{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
        switch (msg) {
            case WM_PAINT: paint(hwnd); return 0;
            case WM_ERASEBKGND: return 1;
            case WM_SETCURSOR:
                if (LOWORD(lp) == HTCLIENT && !query.empty()) {
                    POINT cur{};
                    if (::GetCursorPos(&cur) && ::ScreenToClient(hwnd, &cur)
                        && cur.y < search_box_height() && cur.x >= width - px(40)) {
                        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                        return TRUE;
                    }
                }
                break;
            case WM_CTLCOLOREDIT: {
                const HDC dc = reinterpret_cast<HDC>(wp);
                ::SetTextColor(dc, body_text_color(theme, theme.node_selector_bg));
                ::SetBkColor(dc, theme.node_selector_bg);
                return reinterpret_cast<LRESULT>(search_brush);
            }
            case WM_COMMAND:
                if (reinterpret_cast<HWND>(lp) == edit) {
                    if (HIWORD(wp) == EN_CHANGE) rebuild();
                    else if (HIWORD(wp) == EN_SETFOCUS) redraw();
                    else if (HIWORD(wp) == EN_KILLFOCUS) {
                        redraw();
                        if (catalog && visible()) {
                            ::PostMessageW(hwnd, kCheckFocus, show_generation, 0);
                        }
                    }
                    return 0;
                }
                break;
            case kCheckFocus:
                if (catalog && visible() && wp == show_generation && !owns(::GetFocus())) dismiss(false);
                return 0;
            case WM_MOUSEWHEEL:
                (void)route_wheel(hwnd, wp, lp);
                return 0;
            case WM_TIMER:
                if (wp == kWheelScrollTimer) {
                    if (visible() && catalog) apply_scroll(wheel_scroll.advance(scroll, max_scroll()));
                    else wheel_scroll.cancel();
                    return 0;
                }
                break;
            case WM_LBUTTONDOWN: {
                wheel_scroll.cancel();
                if (point.y < search_height()) {
                    if (point.x >= width - px(40) && !query.empty()) ::SetWindowTextW(edit, L"");
                    ::SetFocus(edit);
                    return 0;
                }
                const auto thumb = scroll_thumb();
                const auto track = scroll_track();
                if (::PtInRect(&thumb, point)) {
                    thumb_offset = static_cast<int>(point.y - thumb.top);
                    ::SetCapture(hwnd);
                } else if (max_scroll() && ::PtInRect(&track, point)) {
                    set_scroll(scroll + (point.y < thumb.top ? -body_height() : body_height()));
                } else if ((pressed = row_at(point))) {
                    ::SetCapture(hwnd);
                }
                return 0;
            }
            case WM_MOUSEMOVE:
                if (thumb_offset >= 0) {
                    const auto thumb = scroll_thumb();
                    const int travel = body_height() - (thumb.bottom - thumb.top);
                    if (travel > 0) {
                        const double position = static_cast<double>(point.y - thumb_offset - search_height()) / travel;
                        set_scroll(static_cast<int>(std::lround(position * max_scroll())));
                    }
                } else {
                    const auto next = row_at(point);
                    if (next != hovered) {
                        hovered = next;
                        redraw();
                    }
                    TRACKMOUSEEVENT track{sizeof(TRACKMOUSEEVENT), TME_LEAVE, hwnd, 0};
                    ::TrackMouseEvent(&track);
                }
                return 0;
            case WM_MOUSELEAVE: hovered.reset(); redraw(); return 0;
            case WM_LBUTTONUP: {
                const auto clicked = std::exchange(pressed, std::nullopt);
                thumb_offset = -1;
                if (::GetCapture() == hwnd) ::ReleaseCapture();
                if (clicked && row_at(point) == clicked) pick(*clicked);
                return 0;
            }
            case WM_CAPTURECHANGED: pressed.reset(); thumb_offset = -1; return 0;
            case WM_NCDESTROY:
                wheel_scroll.cancel();
                window = edit = nullptr;
                region_width = region_height = region_radius = 0;
                custom_cue = false;
                ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }

    bool route_wheel(HWND msg_hwnd, WPARAM wp, LPARAM lp) {
        const POINT screen_pt{GET_X_LPARAM(lp), GET_Y_LPARAM(lp)};
        POINT popup_pt = screen_pt;
        const RECT popup_bounds{0, 0, width, height};
        if (window && ::ScreenToClient(window, &popup_pt) && ::PtInRect(&popup_bounds, popup_pt)) {
            // The Search header is outside the list scrollport.
            if (popup_pt.y >= search_height() && !pressed && thumb_offset < 0
                && wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(wp))) {
                apply_scroll(wheel_scroll.wheel(window, kWheelScrollTimer, scroll, max_scroll(), body_height(),
                    GET_WHEEL_DELTA_WPARAM(wp)));
            }
            return true;
        }
        if (!owns(msg_hwnd)) {
            return false;
        }
        if (lp == 0) return true;
        HWND target = nullptr;
        if (owner && ::IsWindow(owner)) {
            POINT client_pt = screen_pt;
            RECT owner_client{};
            if (::GetClientRect(owner, &owner_client) && ::ScreenToClient(owner, &client_pt)
                && ::PtInRect(&owner_client, client_pt)) {
                const HWND child = ::ChildWindowFromPointEx(
                    owner, client_pt, CWP_SKIPINVISIBLE | CWP_SKIPDISABLED | CWP_SKIPTRANSPARENT);
                target = (child && !owns(child)) ? child : owner;
            }
        }
        if (!target) {
            if (HWND under = ::WindowFromPoint(screen_pt);
                under && !owns(under) && ::GetWindowThreadProcessId(under, nullptr) == ::GetCurrentThreadId()) {
                target = under;
            }
        }
        if (target) {
            ::SendMessageW(target, WM_MOUSEWHEEL, wp, lp);
        }
        return true;
    }

    bool translate(const MSG& msg) {
        if (!visible()) return false;
        switch (msg.message) {
            case WM_LBUTTONDOWN: case WM_LBUTTONDBLCLK:
            case WM_RBUTTONDOWN: case WM_RBUTTONDBLCLK:
            case WM_MBUTTONDOWN: case WM_MBUTTONDBLCLK:
            case WM_XBUTTONDOWN:
            case WM_NCLBUTTONDOWN: case WM_NCLBUTTONDBLCLK:
            case WM_NCRBUTTONDOWN: case WM_NCMBUTTONDOWN: case WM_NCXBUTTONDOWN:
                if (!owns(msg.hwnd)) dismiss(false);
                return false;
            case WM_MOUSEWHEEL:
                return route_wheel(msg.hwnd, msg.wParam, msg.lParam);
            case WM_KEYDOWN: break;
            default: return false;
        }
        const bool in_popup = owns(msg.hwnd);
        if ((!in_popup && msg.hwnd != owner) || (::GetKeyState(VK_MENU) & 0x8000)) return false;
        if (in_popup && accessibility::native_text_composing(edit)) return false;
        const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
        const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
        if (in_popup && ctrl && !shift && msg.wParam == 'A') {
            ::SendMessageW(edit, EM_SETSEL, 0, -1);
            return true;
        }
        if (ctrl && msg.wParam == 'S') {
            dismiss(true);
            return false;
        }
        if (ctrl) return false;
        switch (msg.wParam) {
            case VK_ESCAPE:
                dismiss(true);
                return true;
            case VK_TAB:
                // Stock Chakra MenuList calls preventDefault() on Tab/Shift+Tab, keeping focus in search.
                if (!in_popup && edit) ::SetFocus(edit);
                return true;
            case VK_RETURN:
                if (rows.selected) pick(*rows.selected);
                return true;
            case VK_UP:
                navigate(-1);
                return true;
            case VK_DOWN:
                navigate(1);
                return true;
            default:
                return false;
        }
    }
};

PaneSearchPopup::PaneSearchPopup() : impl_(std::make_unique<Impl>()) {}
PaneSearchPopup::~PaneSearchPopup() = default;

bool PaneSearchPopup::show(HWND owner, HINSTANCE instance, POINT client_origin, const preview::PaneRect& canvas,
                           float scale, const EditorShellTheme& theme, std::shared_ptr<const SchemaCatalog> catalog,
                           std::vector<PanePaletteCandidate> candidates, std::span<const std::string> favorites,
                           Choose choose) {
    if (!catalog || !canvas.valid() || !impl_->create(owner, instance)) return false;
    impl_->dismiss(false);
    impl_->origin = client_origin;
    impl_->canvas = canvas;
    impl_->configure(scale, theme);
    ::SetWindowTextW(impl_->edit, L"");
    impl_->catalog = std::move(catalog);
    impl_->candidates = std::move(candidates);
    impl_->favorites.assign(favorites.begin(), favorites.end());
    impl_->choose = std::move(choose);
    impl_->rebuild();
    if (impl_->visible()) {
        ::SetFocus(impl_->edit);
        ::SendMessageW(impl_->edit, EM_SETSEL, 0, 0);
        impl_->redraw();
    }
    return impl_->visible();
}

void PaneSearchPopup::dismiss(bool return_focus) { impl_->dismiss(return_focus); }
void PaneSearchPopup::destroy() noexcept { impl_->destroy(); }
bool PaneSearchPopup::visible() const noexcept { return impl_->visible(); }
preview::PaneRect PaneSearchPopup::bounds() const noexcept {
    if (!visible()) return {};
    RECT area{};
    if (!::GetWindowRect(impl_->window, &area)) return {};
    ::MapWindowPoints(nullptr, impl_->owner, reinterpret_cast<LPPOINT>(&area), 2);
    return {static_cast<float>(area.left), static_cast<float>(area.top),
            static_cast<float>(area.right), static_cast<float>(area.bottom)};
}
bool PaneSearchPopup::translate_message(const MSG& message) { return impl_->translate(message); }
void PaneSearchPopup::set_translator(const I18nTranslator& translator) { impl_->set_translator(translator); }
void PaneSearchPopup::set_candidates(std::shared_ptr<const SchemaCatalog> catalog,
                                     std::vector<PanePaletteCandidate> candidates) {
    auto& popup = *impl_;
    if (!visible() || (catalog == popup.catalog && candidates == popup.candidates)) return;
    const auto selected = popup.rows.selected ? std::optional(popup.rows.rows[*popup.rows.selected]) : std::nullopt;
    popup.catalog = std::move(catalog);
    popup.candidates = std::move(candidates);
    popup.rebuild(selected ? &*selected : nullptr);
}

void PaneSearchPopup::set_filter_library(std::shared_ptr<const FilterCatalog> catalog,
                                         std::function<void(std::string)> open) {
    impl_->filter_catalog = std::move(catalog);
    impl_->open_filter = std::move(open);
}

void PaneSearchPopup::set_feature_states(std::shared_ptr<const FeatureStateMap> feature_states) {
    // Feature changes affect the next query's ranking while the visible selection stays in place.
    impl_->feature_states = std::move(feature_states);
}

void PaneSearchPopup::layout(const preview::PaneRect& canvas, float scale) {
    auto& popup = *impl_;
    if (!visible()) return;
    const float next_scale = (std::isfinite(scale) && scale > 0.0f) ? scale : 1.0f;
    if (canvas == popup.canvas && next_scale == popup.scale) return;
    if (!canvas.valid()) {
        dismiss(true);
        return;
    }
    popup.canvas = canvas;
    if (next_scale != popup.scale) {
        const float ratio = popup.scale > 0.0f ? (next_scale / popup.scale) : 1.0f;
        popup.origin.x = static_cast<LONG>(std::lround(static_cast<float>(popup.origin.x) * ratio));
        popup.origin.y = static_cast<LONG>(std::lround(static_cast<float>(popup.origin.y) * ratio));
        popup.scroll = static_cast<int>(std::lround(static_cast<float>(popup.scroll) * ratio));
        popup.configure(next_scale, popup.theme);
        popup.rebuild_offsets();
        if (::GetCapture() == popup.window) ::ReleaseCapture();
        popup.pressed.reset();
        popup.hovered.reset();
    }
    popup.arrange();
}

} // namespace cn::app
