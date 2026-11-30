#include "platform/settings_dialog.hpp"

#include "core/path_field_display.hpp"
#include "platform/editor_scale.hpp"
#include "platform/inline_dropdown_popup.hpp"
#include "platform/modal_paint_buffer.hpp"
#include "platform/open_dialog.hpp"
#include "platform/simple_select_type_ahead.hpp"
#include "platform/stock_commands.hpp"
#include "render/text_shaper.hpp"

#include <commctrl.h>
#include <shlobj.h>
#include <windowsx.h>
#include <wrl/implements.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <string_view>
#include <utility>

namespace cn::app {
namespace motion = editor_modal_motion;
namespace {

constexpr wchar_t kSettingsModalClassName[] = L"ChaiNNerCSettingsModalWnd";
constexpr wchar_t kSettingsViewportClassName[] = L"ChaiNNerCSettingsViewportWnd";
constexpr wchar_t kSettingsComboSubclassProp[] = L"ChaiNNerSettingsComboSub";
constexpr int kCtrlIdBase = 8100;
constexpr int kSwitchCtrlIdBase = 0x4000;
constexpr UINT_PTR kSwitchControlSubclass = 1;
constexpr UINT kWmSettingsRefreshLocale = WM_APP + 21;
constexpr UINT kWmSettingsOpenSelect = WM_APP + 22;
constexpr UINT kWmSettingsSelectStateChanged = WM_APP + 23;
constexpr UINT_PTR kTimerNumberSpinner = 0x7421;
constexpr UINT_PTR kTimerWheelScroll = 0x7422;
constexpr UINT_PTR kTimerScrollbarPage = 0x7423;
constexpr UINT_PTR kTimerSwitchAnimation = 0x7424;
constexpr UINT_PTR kTimerTemplateHint = 0x7425;
constexpr UINT_PTR kTimerModalFade = 0x7426;
constexpr UINT_PTR kTimerTabAnimation = 0x7427;
constexpr UINT kTemplateHintDelayMs = 500;
constexpr int kSwitchWidthCss = 50;
constexpr int kSwitchHeightCss = 28;
constexpr int kSwitchPaddingCss = 2;
constexpr int kSwitchThumbCss = 24;
constexpr int kSwitchTravelCss = 22;
constexpr int kSwitchHaloCss = 3;
constexpr float kSwitchTrackMs = 150.0f;
constexpr float kSwitchThumbMs = 200.0f;
constexpr float kTabTransitionMs = 200.0f;
constexpr int kTabFocusSpreadCss = 3;
constexpr UINT kNumberSpinnerInitialDelayMs = 300u;
constexpr UINT kNumberSpinnerRepeatIntervalMs = 50u;
constexpr UINT kScrollbarPageInitialDelayMs = 250u;
constexpr UINT kScrollbarPageRepeatDelayMs = 50u;
constexpr std::string_view kSettingsTabIcons[] = {"BsPaletteFill", "BsFillPencilFill", "FaPython", "FaTools"};
constexpr int kLabelFontCss = 16;
constexpr int kLabelLineCss = 24;
constexpr int kTabHorizontalPadCss = 16;
constexpr int kSettingsContentPadCss = 32;
constexpr int kSettingsScrollbarGutterCss = 9;
constexpr int kDescriptionFontCss = 12;
constexpr int kDescriptionLineCss = 18;
constexpr int kStackSpacingCss = 8;
constexpr int kNumberHeightCss = 40;
constexpr int kSelectHeightCss = 40;
constexpr int kSelectOptionHeightCss = 26;
constexpr int kSelectRadiusCss = 6;
constexpr int kSelectPadStartCss = 16;
constexpr int kSelectPadEndCss = 32;
constexpr int kSelectArrowSizeCss = 20;
constexpr int kSelectArrowCenterInsetCss = 20; // 8px inset plus half the 24px wrapper.
constexpr int kSelectSmallWidthCss = 171;
constexpr int kSelectLargeWidthCss = 350;
constexpr int kNumberStepperWidthCss = 24;
constexpr int kNumberPaddingStartCss = 16;
constexpr int kNumberPaddingEndCss = 32;
constexpr UINT_PTR kNumberEditSubclass = 1u;
constexpr UINT_PTR kTemplateEditSubclass = 2u;
constexpr UINT_PTR kTemplateClearSubclass = 3u;
constexpr int kTemplateIntrinsicInputWidthCss = 250;
constexpr int kTemplateInputHeightCss = 40;
constexpr int kTemplateIconInsetCss = 40;
constexpr int kTemplateInputPadEndCss = 16;
constexpr int kTemplateClearWidthCss = 24;
constexpr int kTemplateTextDragThresholdDip = 4; // Chromium's Windows text drag threshold.
constexpr FORMATETC kTemplateTextFormats[]{
    {CF_UNICODETEXT, nullptr, DVASPECT_CONTENT, -1, TYMED_HGLOBAL},
    {CF_TEXT, nullptr, DVASPECT_CONTENT, -1, TYMED_HGLOBAL},
};
constexpr RgbaColor kChakraWhite{1.0f, 1.0f, 1.0f, 1.0f};
constexpr RgbaColor kChakraLightText{26.0f / 255.0f, 32.0f / 255.0f, 44.0f / 255.0f, 1.0f};

struct ComboSubclassState {
    SettingsDialog* dialog = nullptr;
    WNDPROC orig_proc = nullptr;
    SimpleSelectTypeAhead type_ahead;
    bool hovered = false;
    bool open_requested = false;
};

void apply_window_theme(HWND hwnd, const wchar_t* sub_app_name, const wchar_t* sub_id_list = nullptr) noexcept {
    if (!hwnd || !::IsWindow(hwnd)) return;
    using SetWindowThemeFn = HRESULT(WINAPI*)(HWND, LPCWSTR, LPCWSTR);
    static const SetWindowThemeFn fn = []() noexcept -> SetWindowThemeFn {
        HMODULE mod = ::GetModuleHandleW(L"uxtheme.dll");
        if (!mod) {
            mod = ::LoadLibraryW(L"uxtheme.dll");
        }
        if (!mod) return nullptr;
        return reinterpret_cast<SetWindowThemeFn>(
            reinterpret_cast<uintptr_t>(::GetProcAddress(mod, "SetWindowTheme"))
        );
    }();
    if (fn) {
        (void)fn(hwnd, sub_app_name, sub_id_list);
    }
}

struct ScopedFlag {
    bool& flag;
    bool prev;
    explicit ScopedFlag(bool& f, bool val = true) noexcept : flag(f), prev(f) { flag = val; }
    ~ScopedFlag() { flag = prev; }
    ScopedFlag(const ScopedFlag&) = delete;
    ScopedFlag& operator=(const ScopedFlag&) = delete;
};

SIZE extent(RECT rectangle) noexcept {
    return {rectangle.right - rectangle.left, rectangle.bottom - rectangle.top};
}

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::wstring package_tab_label(const PackageSettingsGroup& package) {
    if (package.id == "chaiNNer_standard") return L"chaiNNer";
    return utf8_to_wide(package.name.empty() ? package.id : package.name);
}

std::string wide_to_utf8(std::wstring_view ws) {
    if (ws.empty()) return {};
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr);
    return out;
}

std::wstring switch_control_title(std::string_view title) {
    auto text = utf8_to_wide(title);
    // Native button names treat a single ampersand as a mnemonic marker.
    for (size_t pos = text.find(L'&'); pos != std::wstring::npos; pos = text.find(L'&', pos + 2)) {
        text.insert(pos, 1, L'&');
    }
    return text;
}

std::wstring get_ctrl_text(HWND hwnd) {
    if (!hwnd) return {};
    const int len = ::GetWindowTextLengthW(hwnd);
    if (len <= 0) return {};
    std::wstring buf(static_cast<size_t>(len) + 1u, L'\0');
    const int copied = ::GetWindowTextW(hwnd, buf.data(), len + 1);
    if (copied <= 0) return {};
    buf.resize(static_cast<size_t>(copied));
    return buf;
}

std::string get_ctrl_utf8(HWND hwnd) {
    return wide_to_utf8(get_ctrl_text(hwnd));
}

std::pair<DWORD, DWORD> get_ctrl_selection(HWND edit) noexcept {
    DWORD start = 0, end = 0;
    ::SendMessageW(edit, EM_GETSEL, reinterpret_cast<WPARAM>(&start), reinterpret_cast<LPARAM>(&end));
    if (end < start) std::swap(start, end);
    return {start, end};
}

void set_ctrl_utf8(HWND hwnd, std::string_view text) {
    if (!hwnd) return;
    const std::wstring w = utf8_to_wide(text);
    ::SetWindowTextW(hwnd, w.c_str());
}

void set_edit_utf8_caret_end(HWND edit, std::string_view text) {
    if (!edit) return;
    const std::wstring w = utf8_to_wide(text);
    ::SetWindowTextW(edit, w.c_str());
    const auto end_pos = static_cast<LPARAM>(w.size());
    ::SendMessageW(edit, EM_SETSEL, static_cast<WPARAM>(end_pos), end_pos);
}

bool parse_decimal_number(std::string_view raw, double& out_val) noexcept {
    size_t start = 0;
    size_t end = raw.size();
    while (start < end && (raw[start] == ' ' || raw[start] == '\t')) ++start;
    while (end > start && (raw[end - 1u] == ' ' || raw[end - 1u] == '\t')) --end;
    if (start >= end) return false;

    const std::string_view s = raw.substr(start, end - start);
    size_t pos = 0;
    if (s[pos] == '+' || s[pos] == '-') ++pos;
    if (pos >= s.size()) return false;

    bool has_digits = false;
    while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
        has_digits = true;
        ++pos;
    }
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            has_digits = true;
            ++pos;
        }
    }
    if (!has_digits) return false;
    if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
        ++pos;
        if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
        bool has_exp = false;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            has_exp = true;
            ++pos;
        }
        if (!has_exp) return false;
    }
    if (pos != s.size()) return false;

    const std::string copy(s);
    char* endp = nullptr;
    const double parsed = std::strtod(copy.c_str(), &endp);
    if (!endp || endp != copy.c_str() + copy.size() || !std::isfinite(parsed)) {
        return false;
    }
    out_val = (parsed == 0.0) ? 0.0 : parsed;
    return true;
}

UINT query_dpi(HWND hwnd) noexcept {
    using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
    static const GetDpiForWindowFn fn = []() noexcept -> GetDpiForWindowFn {
        if (HMODULE user32 = ::GetModuleHandleW(L"user32.dll")) {
            return reinterpret_cast<GetDpiForWindowFn>(
                reinterpret_cast<uintptr_t>(::GetProcAddress(user32, "GetDpiForWindow"))
            );
        }
        return nullptr;
    }();
    if (fn && hwnd) {
        const UINT d = fn(hwnd);
        if (d >= 48u && d <= 480u) return d;
    }
    if (HDC hdc = ::GetDC(hwnd)) {
        const int px = ::GetDeviceCaps(hdc, LOGPIXELSX);
        ::ReleaseDC(hwnd, hdc);
        if (px >= 48 && px <= 480) return static_cast<UINT>(px);
    }
    return 96u;
}

int dp(int css_px, UINT dpi) noexcept {
    return ::MulDiv(css_px, static_cast<int>(dpi), 96);
}

int css_border_pixels(int css_px, UINT dpi) noexcept {
    return std::max(1, css_px * static_cast<int>(dpi) / 96);
}

int package_tab_chrome_width(UINT dpi) noexcept {
    return 2 * dp(kTabHorizontalPadCss, dpi) + dp(kLabelFontCss, dpi) + dp(kStackSpacingCss, dpi);
}

int package_tab_label_limit(int tab_width, UINT dpi) noexcept {
    const int inner = std::max(1, tab_width - dp(kLabelFontCss, dpi) - dp(kStackSpacingCss, dpi));
    const int pad = std::min(dp(kTabHorizontalPadCss, dpi), inner / 4);
    return inner - 2 * pad;
}

int tab_label_width(HDC dc, std::wstring_view label, UINT dpi) {
    if (label.empty()) return 0;
    SIZE extent{};
    if (dc && ::GetTextExtentPoint32W(dc, label.data(), static_cast<int>(label.size()), &extent)) return extent.cx;
    return static_cast<int>(label.size()) * dp(kLabelFontCss, dpi);
}

std::vector<std::wstring_view> wrap_package_tab_label(HDC dc, std::wstring_view label, int available) {
    std::vector<std::wstring_view> lines;
    while (!label.empty()) {
        SIZE extent{};
        int fit = 0;
        if (!dc || !::GetTextExtentExPointW(dc, label.data(), static_cast<int>(label.size()), available,
                &fit, nullptr, &extent)) {
            lines.push_back(label);
            break;
        }
        size_t count = std::min(static_cast<size_t>(std::max(1, fit)), label.size());
        if (count < label.size()) {
            const wchar_t last = label[count - 1];
            const wchar_t next = label[count];
            if (last >= 0xd800 && last <= 0xdbff && next >= 0xdc00 && next <= 0xdfff)
                count = count > 1 ? count - 1 : count + 1;
            const auto space = label.rfind(L' ', count - 1);
            if (space != std::wstring_view::npos && space > 0) count = space;
        }
        lines.push_back(label.substr(0, count));
        label.remove_prefix(count);
        const auto next = label.find_first_not_of(L' ');
        if (next == std::wstring_view::npos) break;
        label.remove_prefix(next);
    }
    return lines;
}

void sync_closed_select_height(HWND combo, int desired) noexcept {
    constexpr WPARAM selection_field = static_cast<WPARAM>(-1);
    RECT bounds{};
    const auto item = ::SendMessageW(combo, CB_GETITEMHEIGHT, selection_field, 0);
    if (item <= 0 || !::GetWindowRect(combo, &bounds)) return;
    const int actual = static_cast<int>(bounds.bottom - bounds.top);
    if (actual > 0 && actual != desired) {
        // USER32 adds its current chrome height to the selection field, measured on this HWND.
        const int field = std::max(1, static_cast<int>(item) + desired - actual);
        ::SendMessageW(combo, CB_SETITEMHEIGHT, selection_field, static_cast<LPARAM>(field));
    }
}

int tab_bar_height(UINT dpi) noexcept {
    return dp(2 * kStackSpacingCss + kLabelLineCss, dpi) + css_border_pixels(2, dpi);
}

// The lines are measured with the GDI font that draws them, so no drawn line is wider than the area.
std::vector<std::wstring> wrap_setting_text(HDC dc, HFONT font, std::string_view text, int width_px) {
    if (text.empty() || width_px <= 0) return {};
    // The stock Text elements use normal CSS whitespace.
    std::string collapsed;
    collapsed.reserve(text.size());
    bool separator = false;
    for (const char c : text) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f') {
            separator = !collapsed.empty();
        } else {
            if (std::exchange(separator, false)) collapsed.push_back(' ');
            collapsed.push_back(c);
        }
    }
    const std::wstring wide = utf8_to_wide(collapsed);
    const HGDIOBJ old_font = dc && font ? ::SelectObject(dc, font) : nullptr;
    std::vector<std::wstring> lines;
    for (const auto line : wrap_package_tab_label(dc, wide, width_px)) lines.emplace_back(line);
    if (old_font) ::SelectObject(dc, old_font);
    return lines;
}

void draw_setting_text(
    HDC dc, HFONT font, const std::vector<std::wstring>& lines, RECT area, int line_css, UINT dpi
) {
    if (lines.empty() || ::IsRectEmpty(&area)) return;
    const HGDIOBJ old_font = ::SelectObject(dc, font);
    const LONG first_top = area.top;
    for (size_t i = 0; i < lines.size(); ++i) {
        RECT line = area;
        line.top = first_top + dp(static_cast<int>(i) * line_css, dpi);
        line.bottom = std::min(area.bottom, first_top + dp(static_cast<int>(i + 1u) * line_css, dpi));
        const auto& text = lines[i];
        ::DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &line,
            DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    }
    ::SelectObject(dc, old_font);
}

COLORREF to_colorref(RgbaColor c) noexcept {
    return RGB(c.r8(), c.g8(), c.b8());
}

RgbaColor blend_rgb(RgbaColor a, RgbaColor b, float t) noexcept {
    const float u = 1.0f - t;
    return {a.r * u + b.r * t, a.g * u + b.g * t, a.b * u + b.b * t, 1.0f};
}

COLORREF blend_colorref(RgbaColor a, RgbaColor b, float t) noexcept {
    return to_colorref(blend_rgb(a, b, t));
}

RgbaColor settings_tab_baseline(const ThemePalette& theme) noexcept {
    // Chakra line tabs inherit gray.200 in light mode and whiteAlpha.300 in dark mode.
    if (theme.is_light) return theme.shade_200;
    const auto color = theme.chain_editor_bg;
    const auto channel = [](uint8_t background) {
        // Match Chromium's byte compositing for a 16% white border.
        return static_cast<float>(background + (255 - background) * 16 / 100) / 255.0f;
    };
    return {channel(color.r8()), channel(color.g8()), channel(color.b8()), 1.0f};
}

COLORREF settings_text_color(const ThemePalette& theme) noexcept {
    // ModalContent changes its background but inherits Chakra's body text color.
    return theme.is_light ? RGB(26, 32, 44)
        : blend_colorref(theme.chain_editor_bg, {1.0f, 1.0f, 1.0f, 1.0f}, 0.92f);
}

COLORREF number_text_color(const ThemePalette& theme, bool disabled) noexcept {
    return blend_colorref(theme.chain_editor_bg, theme.is_light ? kChakraLightText : kChakraWhite,
        (theme.is_light ? 1.0f : 0.92f) * (disabled ? 0.4f : 1.0f));
}

bool pt_in_rect(const RECT& rc, int x, int y) noexcept {
    return x >= rc.left && x < rc.right && y >= rc.top && y < rc.bottom;
}

HFONT create_font(UINT dpi, int css_px, int weight, const wchar_t* face) noexcept {
    const int h = -dp(css_px, dpi);
    return ::CreateFontW(
        h, 0, 0, 0, weight, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, DEFAULT_PITCH | FF_SWISS, face
    );
}

void fill_rect_solid(HDC hdc, const RECT& rc, COLORREF col) noexcept {
    HBRUSH br = ::CreateSolidBrush(col);
    ::FillRect(hdc, &rc, br);
    ::DeleteObject(br);
}

void draw_round_box(
    HDC hdc,
    const RECT& rc,
    int radius,
    COLORREF fill,
    COLORREF border,
    int border_w = 1
) noexcept {
    HBRUSH br = ::CreateSolidBrush(fill);
    HPEN pen = (border_w > 0)
        ? ::CreatePen((border_w > 1) ? PS_INSIDEFRAME : PS_SOLID, border_w, border)
        : static_cast<HPEN>(::GetStockObject(NULL_PEN));
    HGDIOBJ old_br = ::SelectObject(hdc, br);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    ::RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, radius * 2, radius * 2);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(br);
    if (border_w > 0) {
        ::DeleteObject(pen);
    }
}

void draw_focus_outline(HDC hdc, const RECT& rc, int radius, COLORREF accent, UINT dpi) noexcept {
    const int pad = std::max(1, dp(2, dpi));
    RECT fr{rc.left - pad, rc.top - pad, rc.right + pad, rc.bottom + pad};
    HGDIOBJ old_br = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi)), accent);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    ::RoundRect(hdc, fr.left, fr.top, fr.right, fr.bottom, (radius + pad) * 2, (radius + pad) * 2);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(pen);
}

void draw_tab_focus_shadow(HDC dc, const RECT& tab, float focus, UINT dpi) noexcept {
    const auto spread = static_cast<int>(std::lround(kTabFocusSpreadCss * (dpi / 96.0f) * focus));
    if (spread <= 0 || ::IsRectEmpty(&tab)) return;
    const HDC source = ::CreateCompatibleDC(dc);
    if (!source) return;
    const HBITMAP pixel = ::CreateCompatibleBitmap(dc, 1, 1);
    if (pixel) {
        const HGDIOBJ previous = ::SelectObject(source, pixel);
        if (previous && previous != HGDI_ERROR) {
            fill_rect_solid(source, {0, 0, 1, 1}, RGB(66, 153, 225));
            const BLENDFUNCTION blend{AC_SRC_OVER, 0u, static_cast<BYTE>(std::lround(153.0f * focus)), 0u};
            const auto width = static_cast<int>(tab.right - tab.left);
            const auto height = static_cast<int>(tab.bottom - tab.top);
            ::AlphaBlend(dc, tab.left - spread, tab.top - spread, width + 2 * spread, spread, source, 0, 0, 1, 1, blend);
            ::AlphaBlend(dc, tab.left - spread, tab.bottom, width + 2 * spread, spread, source, 0, 0, 1, 1, blend);
            ::AlphaBlend(dc, tab.left - spread, tab.top, spread, height, source, 0, 0, 1, 1, blend);
            ::AlphaBlend(dc, tab.right, tab.top, spread, height, source, 0, 0, 1, 1, blend);
            ::SelectObject(source, previous);
        }
        ::DeleteObject(pixel);
    }
    ::DeleteDC(source);
}

void draw_settings_button_background(
    HDC hdc, const RECT& bounds, COLORREF fill, RgbaColor surface, bool focused, UINT dpi
) noexcept {
    if (::IsRectEmpty(&bounds)) return;
    const int radius = dp(6, dpi);
    if (focused) {
        const int width = dp(3, dpi);
        RECT shadow = bounds;
        ::InflateRect(&shadow, width, width);
        const RgbaColor blue_400{66.0f / 255.0f, 153.0f / 255.0f, 225.0f / 255.0f, 1.0f};
        const COLORREF ring = blend_colorref(surface, blue_400, 0.6f);
        draw_round_box(hdc, shadow, radius + width, ring, ring, 0);
    }
    draw_round_box(hdc, bounds, radius, fill, fill, 0);
}

float circle_coverage(float dx, float dy, float radius) noexcept {
    const float squared_distance = dx * dx + dy * dy;
    const float inner = radius - 0.5f;
    const float outer = radius + 0.5f;
    if (squared_distance <= inner * inner) return 1.0f;
    if (squared_distance >= outer * outer) return 0.0f;
    return std::clamp(outer - std::sqrt(squared_distance), 0.0f, 1.0f);
}

RgbaColor switch_track_color(const ThemePalette& theme, float checked) noexcept {
    // CSS interpolates legacy sRGB colors in premultiplied alpha space.
    const auto off = theme.is_light ? theme.shade_300 : RgbaColor{1.0f, 1.0f, 1.0f, 0.24f};
    const auto on = theme.is_light
        ? RgbaColor{49.0f / 255.0f, 130.0f / 255.0f, 206.0f / 255.0f, 1.0f}
        : RgbaColor{144.0f / 255.0f, 205.0f / 255.0f, 244.0f / 255.0f, 1.0f};
    return {
        std::lerp(off.r * off.a, on.r, checked),
        std::lerp(off.g * off.a, on.g, checked),
        std::lerp(off.b * off.a, on.b, checked),
        std::lerp(off.a, on.a, checked),
    };
}

// Reuse the same small premultiplied bitmap for the visible switches in this paint.
class SwitchPaintTile {
public:
    SwitchPaintTile(HDC target, UINT dpi) noexcept
        : scale_(static_cast<float>(dpi) / 96.0f), pad_(dp(kSwitchHaloCss, dpi) + 1),
          width_(dp(kSwitchWidthCss, dpi) + 2 * pad_), height_(dp(kSwitchHeightCss, dpi) + 2 * pad_) {
        dc_ = ::CreateCompatibleDC(target);
        if (!dc_) return;
        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = width_;
        info.bmiHeader.biHeight = -height_;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;
        void* pixels = nullptr;
        bitmap_ = ::CreateDIBSection(dc_, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
        if (!bitmap_) return;
        previous_ = ::SelectObject(dc_, bitmap_);
        if (previous_ && previous_ != HGDI_ERROR) pixels_ = static_cast<uint32_t*>(pixels);
    }

    SwitchPaintTile(const SwitchPaintTile&) = delete;
    SwitchPaintTile& operator=(const SwitchPaintTile&) = delete;

    ~SwitchPaintTile() {
        if (pixels_) ::SelectObject(dc_, previous_);
        if (bitmap_) ::DeleteObject(bitmap_);
        if (dc_) ::DeleteDC(dc_);
    }

    void paint(HDC target, const RECT& rect, const ThemePalette& theme,
        float checked_color, float checked_thumb, float focus, bool disabled) noexcept {
        const auto track = switch_track_color(theme, checked_color);
        const float opacity = disabled ? 0.4f : 1.0f;
        const float h = static_cast<float>(rect.bottom - rect.top);
        const float w = static_cast<float>(rect.right - rect.left);
        const float radius = h * 0.5f;
        const float knob_radius = kSwitchThumbCss * scale_ * 0.5f;
        const float knob_center = (kSwitchPaddingCss + kSwitchTravelCss * checked_thumb) * scale_ + knob_radius;
        const float spread = kSwitchHaloCss * scale_ * focus;
        if (!pixels_) {
            const auto bg = theme.chain_editor_bg;
            const auto composite = [&](RgbaColor premultiplied) {
                const float under = 1.0f - premultiplied.a * opacity;
                return to_colorref({premultiplied.r * opacity + bg.r * under,
                    premultiplied.g * opacity + bg.g * under, premultiplied.b * opacity + bg.b * under, 1.0f});
            };
            const int r = static_cast<int>(radius);
            const int margin = static_cast<int>(std::lround(spread));
            if (margin > 0) {
                RECT halo = rect;
                ::InflateRect(&halo, margin, margin);
                const float alpha = 0.6f * focus;
                const auto ink = composite({alpha * 66.0f / 255.0f, alpha * 153.0f / 255.0f,
                    alpha * 225.0f / 255.0f, alpha});
                draw_round_box(target, halo, r + margin, ink, ink, 0);
            }
            const auto track_color = composite(track);
            draw_round_box(target, rect, r, track_color, track_color, 0);
            const RECT thumb{
                rect.left + std::lround(knob_center - knob_radius), rect.top + std::lround(radius - knob_radius),
                rect.left + std::lround(knob_center + knob_radius), rect.top + std::lround(radius + knob_radius),
            };
            const auto white = composite({1.0f, 1.0f, 1.0f, 1.0f});
            draw_round_box(target, thumb, static_cast<int>(knob_radius), white, white, 0);
            return;
        }

        const auto channel = [opacity](float value) noexcept {
            return static_cast<uint32_t>(std::clamp(value * opacity * 255.0f + 0.5f, 0.0f, 255.0f));
        };
        auto* pixel = pixels_;
        for (int y = 0; y < height_; ++y) {
            const float dy = static_cast<float>(y - pad_) + 0.5f - radius;
            for (int x = 0; x < width_; ++x) {
                const float px = static_cast<float>(x - pad_) + 0.5f;
                const float dx = px - std::clamp(px, radius, w - radius);
                const float fill = circle_coverage(dx, dy, radius);
                const float ring = focus > 0.0f
                    ? (circle_coverage(dx, dy, radius + spread) - fill) * (focus * 0.6f) : 0.0f;
                const float thumb = circle_coverage(px - knob_center, dy, knob_radius);
                const float below_thumb = 1.0f - thumb;
                const float a = thumb + below_thumb * (fill * track.a + ring);
                const float r = thumb + below_thumb * (fill * track.r + ring * (66.0f / 255.0f));
                const float g = thumb + below_thumb * (fill * track.g + ring * (153.0f / 255.0f));
                const float b = thumb + below_thumb * (fill * track.b + ring * (225.0f / 255.0f));
                *pixel++ = (channel(a) << 24) | (channel(r) << 16) | (channel(g) << 8) | channel(b);
            }
        }
        const BLENDFUNCTION blend{AC_SRC_OVER, 0u, 255u, AC_SRC_ALPHA};
        ::AlphaBlend(target, rect.left - pad_, rect.top - pad_, width_, height_,
            dc_, 0, 0, width_, height_, blend);
        // The next row can overwrite the tile's pixels only after GDI consumes this blend.
        ::GdiFlush();
    }

private:
    float scale_;
    int pad_;
    int width_;
    int height_;
    HDC dc_ = nullptr;
    HBITMAP bitmap_ = nullptr;
    HGDIOBJ previous_ = nullptr;
    uint32_t* pixels_ = nullptr;
};

std::string format_number_clean(double v, bool is_integer) {
    if (!std::isfinite(v)) return "0";
    if (is_integer || std::trunc(v) == v) {
        return std::to_string(static_cast<int64_t>(std::llround(v)));
    }
    return format_js_number(v);
}

} // namespace

SettingsDialog::~SettingsDialog() {
    modal_fade_tick_.stop();
    destroy_viewport_controls();
    if (modal_hwnd_) {
        ::DestroyWindow(modal_hwnd_);
        modal_hwnd_ = nullptr;
        viewport_hwnd_ = nullptr;
    }
    destroy_theme_resources();
}

void SettingsDialog::request_close() noexcept {
    close_requested_ = true;
    cancel_template_hint();
    modal_fade_tick_.stop();
    tab_animation_tick_.stop();
    modal_fade_.reset();
    cancel_modal_press();
    cancel_python_tab_press();
    cancel_row_control_press();
    stop_scrollbar_gesture();
    stop_number_spinner();
    wheel_scroll_.cancel();
    space_pressed_focus_ = -1;
    discard_settings_select();
    select_owner_message_.reset();
    if (modal_hwnd_) {
        ::PostMessageW(modal_hwnd_, WM_NULL, 0, 0);
    }
}

void SettingsDialog::close_from_user(bool want_restart) {
    if (closing()) return;
    cancel_template_hint();
    stop_number_spinner();
    commit_all_number_rows(true);
    if (want_restart) {
        restart_requested_ = true;
    } else if (!in_child_file_dialog_ && motion::enabled() && begin_modal_fade(true)) {
        cancel_modal_press();
        cancel_python_tab_press();
        cancel_row_control_press();
        stop_scrollbar_gesture();
        wheel_scroll_.cancel();
        space_pressed_focus_ = -1;
        discard_settings_select();
        select_owner_message_.reset();
        return;
    }
    request_close();
}

bool SettingsDialog::begin_modal_fade(bool exiting) noexcept {
    const float from = motion::start_opacity(exiting, modal_opacity_);
    if (!modal_hwnd_ || (exiting && from == 0.0f)) return false;
    if (!motion::set_layered(modal_hwnd_, true) || !set_modal_opacity(from)) {
        restore_modal_opacity();
        return false;
    }
    if (!exiting) {
        motion::present_first_frame(modal_hwnd_);
        modal_enter_clock_.paint_finished();
    }
    if (!modal_fade_tick_.start(modal_hwnd_, kTimerModalFade)) {
        restore_modal_opacity();
        return false;
    }
    modal_fade_ = motion::Fade{AnimationClock::now(), from, exiting};
    return true;
}

bool SettingsDialog::set_modal_opacity(float opacity) noexcept {
    if (!motion::apply_opacity(modal_hwnd_, backdrop_, opacity)) return false;
    modal_opacity_ = opacity;
    return true;
}

void SettingsDialog::advance_modal_fade() noexcept {
    if (!modal_fade_ || !modal_fade_tick_.consume()) return;
    if (!modal_fade_->exiting && modal_enter_clock_.start(*modal_fade_, "Settings")) {
        if (!modal_fade_tick_.request()) restore_modal_opacity();
        return;
    }
    const auto fade = *modal_fade_;
    const auto sample = motion::sample(fade, AnimationClock::now());
    if (!sample.finished) {
        if (set_modal_opacity(sample.opacity) && modal_fade_tick_.request()) return;
        restore_modal_opacity();
        if (fade.exiting && !close_requested_) request_close();
        return;
    }
    if (fade.exiting) request_close();
    else restore_modal_opacity();
}

void SettingsDialog::restore_modal_opacity() noexcept {
    modal_fade_tick_.stop();
    modal_fade_.reset();
    modal_opacity_ = 1.0f;
    if (!motion::restore_opacity(modal_hwnd_, backdrop_)) request_close();
}

void SettingsDialog::notify_backend_updated(
    BackendLifecycle lifecycle,
    std::shared_ptr<const std::vector<PackageSettingsGroup>> packages
) {
    const bool packages_changed = packages_ != packages;
    std::string active_package;
    if (packages_changed && modal_hwnd_) {
        const auto previous = packages_with_settings();
        if (active_python_sub_tab_ < previous.size()) active_package = previous[active_python_sub_tab_]->id;
    }
    backend_lifecycle_ = lifecycle;
    packages_ = std::move(packages);
    if (!modal_hwnd_) return;
    if (!active_package.empty()) {
        const auto current = packages_with_settings();
        const auto selected = std::ranges::find(current, active_package, &PackageSettingsGroup::id);
        active_python_sub_tab_ = selected == current.end() ? 0u : static_cast<size_t>(selected - current.begin());
    }
    if (active_tab_ == SettingsModalTab::Python) {
        stop_number_spinner();
        commit_all_number_rows(true);
        const FocusAnchor anchor = capture_focus_anchor();
        const int saved_scroll = scroll_y_;
        rebuild_tab_rows();
        if (packages_changed) compute_and_apply_window_bounds();
        layout_modal_and_viewport();
        set_scroll_y(saved_scroll);
        restore_focus_anchor(anchor, true);
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        if (viewport_hwnd_) {
            ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
        }
    } else if (packages_changed && compute_and_apply_window_bounds()) {
        layout_modal_and_viewport();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::notify_settings_loaded(const ChainnerSettings& settings, const ThemePalette& theme) {
    if (!modal_hwnd_) return;
    stop_number_spinner();
    settings_ = settings;
    settings_.theme = normalize_theme_id(settings_.theme);
    settings_.language = normalize_language_code(settings_.language);
    settings_.snap_to_grid_amount = std::clamp(settings_.snap_to_grid_amount, 1, 45);
    settings_.viewport_export_padding = std::clamp(settings_.viewport_export_padding, 0, 100);
    theme_ = theme;

    const FocusAnchor anchor = capture_focus_anchor();
    const int saved_scroll = scroll_y_;
    refresh_theme_brushes_and_controls();
    rebuild_tab_rows();
    layout_modal_and_viewport();
    set_scroll_y(saved_scroll);
    restore_focus_anchor(anchor, false);
    ::RedrawWindow(modal_hwnd_, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW);
}

void SettingsDialog::notify_theme_updated(const ThemePalette& theme) {
    if (theme_ == theme) return;
    discard_settings_select();
    theme_ = theme;
    refresh_theme_brushes_and_controls();
}

std::string SettingsDialog::tr(std::string_view key, std::string_view fallback) const {
    return translator_.translate(key, fallback);
}

void SettingsDialog::notify_translator_updated(I18nTranslator translator) {
    translator_ = std::move(translator);
    if (!modal_hwnd_) {
        return;
    }
    pending_locale_refresh_ = true;
    ::PostMessageW(modal_hwnd_, kWmSettingsRefreshLocale, 0, 0);
}

void SettingsDialog::apply_pending_locale_refresh() {
    if (!pending_locale_refresh_ || !modal_hwnd_) {
        return;
    }
    pending_locale_refresh_ = false;
    stop_number_spinner();
    commit_all_number_rows(true);

    const int saved_scroll = scroll_y_;
    const FocusAnchor anchor = capture_focus_anchor();

    const std::wstring wtitle = utf8_to_wide(tr("settings.title", "Settings"));
    ::SetWindowTextW(modal_hwnd_, wtitle.c_str());

    rebuild_tab_rows();
    layout_modal_and_viewport();
    set_scroll_y(saved_scroll);
    restore_focus_anchor(anchor, false);

    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::notify_status_message(std::string message) {
    footer_status_ = std::move(message);
    if (modal_hwnd_) {
        invalidate_layout_rect(modal_hwnd_, footer_rect_);
    }
}

void SettingsDialog::notify_package_cache_enabled(
    const JsonValue& package_settings, std::string_view package_id, std::string_view setting_key
) {
    if (!modal_hwnd_) return;
    // Keep other controls' future settings snapshots current even if this row is not displayed.
    settings_.package_settings = package_settings;
    if (closing() || !viewport_hwnd_ || active_tab_ != SettingsModalTab::Python) return;

    for (size_t i = 0; i < rows_.size(); ++i) {
        RowModel& row = rows_[i];
        if (row.kind == RowKind::PackageCache && row.package_id == package_id && row.setting_key == setting_key) {
            const auto* value = get_settings_package_value(settings_, package_id, setting_key);
            if (!value || !value->is_string()) return;
            row.current_string = value->as_string();
            row.current_bool = !row.current_string.empty();
            refresh_package_cache_row(i);
            return;
        }
    }
}

bool SettingsDialog::show_modal(
    HINSTANCE hinstance,
    HWND owner_hwnd,
    const ChainnerSettings& initial_settings,
    const ThemePalette& initial_theme,
    I18nTranslator initial_translator,
    BackendLifecycle backend_lifecycle,
    std::shared_ptr<const std::vector<PackageSettingsGroup>> packages,
    const SettingsDialogHostCallbacks& callbacks,
    const wchar_t* body_font_face,
    float editor_zoom,
    SettingsModalTab initial_tab,
    bool keyboard_focus_visible
) {
    if (modal_hwnd_ || !owner_hwnd || !::IsWindow(owner_hwnd)) {
        return false;
    }
    modal_enter_clock_.request();
    const UINT initial_dpi = editor_css_dpi(query_dpi(owner_hwnd), editor_zoom);
    hinstance_ = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    icon_masks_ = load_stock_icon_masks(hinstance_);
    owner_hwnd_ = owner_hwnd;
    body_font_face_ = body_font_face;
    settings_ = initial_settings;
    settings_.theme = normalize_theme_id(settings_.theme);
    settings_.language = normalize_language_code(settings_.language);
    settings_.snap_to_grid_amount = std::clamp(settings_.snap_to_grid_amount, 1, 45);
    settings_.viewport_export_padding = std::clamp(settings_.viewport_export_padding, 0, 100);
    theme_ = initial_theme;
    translator_ = std::move(initial_translator);
    backend_lifecycle_ = backend_lifecycle;
    packages_ = std::move(packages);
    callbacks_ = callbacks;
    active_tab_ = initial_tab;
    active_python_sub_tab_ = 0;
    main_tab_visuals_ = {};
    main_tab_visuals_[static_cast<size_t>(active_tab_)].selection = ToggleTransition(true);
    python_tab_visuals_.clear();
    next_switch_control_id_ = kSwitchCtrlIdBase;
    focused_index_ = -1;
    keyboard_focus_visible_ = keyboard_focus_visible;
    scroll_y_ = 0;
    max_scroll_y_ = 0;
    hover_modal_part_ = ModalPart::None;
    pressed_modal_part_ = ModalPart::None;
    pressed_python_tab_ = -1;
    hover_row_ = -1;
    hover_row_part_ = 0;
    footer_status_.clear();
    // Stock initializes this local state from the full template path until a successful pick.
    startup_template_last_path_ = settings_.startup_template;
    spinner_row_ = -1;
    spinner_dir_ = 0;
    spinner_repeating_ = false;
    pending_package_fallback_emit_ = false;
    pending_locale_refresh_ = false;
    applying_window_bounds_ = false;
    close_requested_ = false;
    restart_requested_ = false;
    modal_opacity_ = 1.0f;

    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kSettingsModalClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &SettingsDialog::modal_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = kSettingsModalClassName;
        if (!::RegisterClassExW(&wc)) {
            return false;
        }
    }

    existing = {};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kSettingsViewportClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW | CS_DBLCLKS;
        wc.lpfnWndProc = &SettingsDialog::viewport_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = kSettingsViewportClassName;
        if (!::RegisterClassExW(&wc)) {
            return false;
        }
    }

    editor_zoom_ = editor_zoom;
    dpi_ = initial_dpi;
    rebuild_fonts_for_dpi();
    const auto initial_bounds = settings_modal_bounds(owner_hwnd_, dpi_, preferred_dialog_width());
    if (!initial_bounds) {
        destroy_theme_resources();
        return false;
    }
    resting_modal_bounds_ = *initial_bounds;
    refresh_theme_brushes_and_controls();

    const std::wstring wmodal_title = utf8_to_wide(tr("settings.title", "Settings"));
    modal_hwnd_ = ::CreateWindowExW(
        0,
        kSettingsModalClassName,
        wmodal_title.c_str(),
        WS_POPUP | WS_CLIPCHILDREN,
        initial_bounds->left, initial_bounds->top,
        initial_bounds->right - initial_bounds->left,
        initial_bounds->bottom - initial_bounds->top,
        owner_hwnd_,
        nullptr,
        hinstance_,
        this
    );
    if (!modal_hwnd_) {
        destroy_theme_resources();
        return false;
    }

    viewport_hwnd_ = ::CreateWindowExW(
        0,
        kSettingsViewportClassName,
        L"",
        WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN,
        0, 0, 100, 100,
        modal_hwnd_,
        nullptr,
        hinstance_,
        this
    );
    if (!viewport_hwnd_) {
        ::DestroyWindow(modal_hwnd_);
        modal_hwnd_ = nullptr;
        destroy_theme_resources();
        return false;
    }

    apply_window_theme(viewport_hwnd_, theme_.is_light ? L"Explorer" : L"DarkMode_Explorer", nullptr);
    round_editor_modal_window(modal_hwnd_, dpi_);
    rebuild_tab_rows();
    layout_modal_and_viewport();
    bind_scroll_accessibility();

    // True modal ownership: disable owner window BEFORE showing modal and re-enable
    // owner BEFORE destroying modal so Windows never drops z-order behind other apps.
    const BOOL owner_was_enabled = ::IsWindowEnabled(owner_hwnd_);
    const bool animate_entry = motion::enabled();
    const bool have_backdrop = owner_was_enabled && backdrop_.open(owner_hwnd_, modal_hwnd_, hinstance_,
        {theme_.is_light, dpi_}, animate_entry ? motion::kMinimumAlpha : EditorModalBackdrop::kRestingOpacity);
    const bool owner_disabled = owner_was_enabled && !have_backdrop;
    if (owner_disabled) {
        ::EnableWindow(owner_hwnd_, FALSE);
    }
    if (animate_entry && have_backdrop) begin_modal_fade(false);

    ::ShowWindow(modal_hwnd_, SW_SHOW);
    ::SetForegroundWindow(modal_hwnd_);
    // Match stock Chakra Modal initial focus: first tabbable element is HeaderClose (X button),
    // followed by selected tab (roving), focusable TabPanel, active tab controls, and footer buttons.
    if (!focus_order_.empty()) {
        int initial_focus = find_focus_index(FocusKind::HeaderClose);
        if (initial_focus < 0) {
            initial_focus = 0;
        }
        apply_focus_to_index(initial_focus);
    } else {
        ::SetFocus(modal_hwnd_);
    }

    bool saw_quit = false;
    WPARAM quit_code = 0;
    const auto dispatch = [this](MSG& message) {
        if (!closing() && !in_child_file_dialog_ && translate_editor_menu(owner_hwnd_, message)) return;
        if (!handle_modal_key_down(message)) dispatch_popup_message(message);
    };
    while (!close_requested_ && modal_hwnd_ != nullptr && ::IsWindow(modal_hwnd_)) {
        // Deliver the original press before its queued release, after the picker has committed.
        if (auto outside = std::exchange(select_owner_message_, std::nullopt)) {
            if (::IsWindow(outside->message.hwnd)) {
                if (outside->message.message == WM_LBUTTONDOWN || outside->message.message == WM_LBUTTONDBLCLK) {
                    POINT point = outside->message.pt;
                    if (::ScreenToClient(outside->message.hwnd, &point)) {
                        outside->message.lParam = MAKELPARAM(point.x, point.y);
                    }
                }
                suppress_select_reopen_ = outside->previous_trigger;
                dispatch(outside->message);
                suppress_select_reopen_ = nullptr;
            }
            continue;
        }
        MSG msg{};
        const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
        if (gm <= 0) {
            if (gm == 0) {
                saw_quit = true;
                quit_code = msg.wParam;
            }
            break;
        }
        dispatch(msg);
    }

    modal_fade_tick_.stop();
    tab_animation_tick_.stop();
    modal_fade_.reset();
    select_owner_message_.reset();
    stop_number_spinner();
    backdrop_.close();
    if (owner_hwnd_ && ::IsWindow(owner_hwnd_) && owner_was_enabled) {
        if (owner_disabled) ::EnableWindow(owner_hwnd_, TRUE);
        ::SetActiveWindow(owner_hwnd_);
        ::SetFocus(owner_hwnd_);
    }

    destroy_viewport_controls();
    if (modal_hwnd_ && ::IsWindow(modal_hwnd_)) {
        ::DestroyWindow(modal_hwnd_);
    }
    modal_hwnd_ = nullptr;
    viewport_hwnd_ = nullptr;
    rows_.clear();
    focus_order_.clear();
    sub_tab_rects_.clear();
    focused_index_ = -1;
    destroy_theme_resources();

    if (saw_quit) {
        ::PostQuitMessage(static_cast<int>(quit_code));
    }

    const bool wants_restart = restart_requested_;
    if (wants_restart && callbacks_.on_restart_requested) {
        callbacks_.on_restart_requested();
    }
    return wants_restart;
}

bool SettingsDialog::compute_and_apply_window_bounds(bool force_round) {
    if (!modal_hwnd_ || !owner_hwnd_) return false;
    const auto bounds = settings_modal_bounds(owner_hwnd_, dpi_, preferred_dialog_width());
    if (!bounds) return false;
    const RECT previous = resting_modal_bounds_;
    resting_modal_bounds_ = *bounds;
    if (!position_modal(force_round)) {
        resting_modal_bounds_ = previous;
        return false;
    }
    const SIZE before = extent(previous);
    const SIZE after = extent(*bounds);
    return before.cx != after.cx || before.cy != after.cy;
}

bool SettingsDialog::position_modal(bool force_round) noexcept {
    if (!modal_hwnd_ || ::IsRectEmpty(&resting_modal_bounds_)) return false;
    const RECT bounds = resting_modal_bounds_;
    const SIZE size = extent(bounds);
    RECT before{};
    const bool have_before = ::GetWindowRect(modal_hwnd_, &before) != FALSE;
    const SIZE old_size = extent(before);
    const bool moved = !have_before || before.left != bounds.left || before.top != bounds.top;
    const bool resized = !have_before || old_size.cx != size.cx || old_size.cy != size.cy;
    ScopedFlag guard(applying_window_bounds_, true);
    if (moved || resized) {
        UINT flags = SWP_NOZORDER | SWP_NOACTIVATE;
        if (!moved) flags |= SWP_NOMOVE;
        if (!resized) flags |= SWP_NOSIZE;
        if (!::SetWindowPos(modal_hwnd_, nullptr, bounds.left, bounds.top, size.cx, size.cy, flags)) return false;
    }
    if (force_round || resized) {
        round_editor_modal_window(modal_hwnd_, dpi_);
    }
    return true;
}

bool SettingsDialog::position_viewport() noexcept {
    const SIZE size = extent(viewport_rect_);
    return viewport_hwnd_ && ::SetWindowPos(viewport_hwnd_, nullptr, viewport_rect_.left, viewport_rect_.top,
        std::max(1L, size.cx), std::max(1L, size.cy), SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOREDRAW);
}

RECT SettingsDialog::viewport_bounds() const noexcept {
    const SIZE size = extent(viewport_rect_);
    return {0, 0, std::max(1L, size.cx), std::max(1L, size.cy)};
}

void SettingsDialog::invalidate_layout_rect(HWND window, RECT rectangle) const noexcept {
    if (!window) return;
    ::InvalidateRect(window, &rectangle, FALSE);
}

void SettingsDialog::sync_owner_bounds() {
    if (!modal_hwnd_ || !owner_hwnd_ || applying_window_bounds_) return;
    if (::IsWindow(owner_hwnd_) && ::IsWindowVisible(owner_hwnd_) && !::IsIconic(owner_hwnd_)) {
        const UINT previous_dpi = dpi_;
        update_content_dpi(query_dpi(owner_hwnd_));
        const bool dpi_changed = dpi_ != previous_dpi;
        const bool size_changed = compute_and_apply_window_bounds(dpi_changed);
        // The shadow is painted around the dialog's new bounds at its new scale.
        (void)backdrop_.set_shadow({theme_.is_light, dpi_});
        backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
        if (size_changed || dpi_changed) {
            layout_modal_and_viewport();
            if (dpi_changed) {
                ::RedrawWindow(modal_hwnd_, nullptr, nullptr, RDW_INVALIDATE | RDW_ALLCHILDREN);
            } else {
                ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
            }
        } else {
            refresh_anchored_windows();
        }
    } else {
        backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
        template_hint_under_pointer_ = false;
        cancel_template_hint();
        if (modal_fade_) {
            if (modal_fade_->exiting) request_close();
            else restore_modal_opacity();
        }
    }
}

void SettingsDialog::restore_focus() {
    const HWND active = ::GetActiveWindow();
    if (!accepts_editor_zoom() || (active != owner_hwnd_ && active != modal_hwnd_)) return;
    HWND focused = nullptr;
    if (focused_index_ >= 0 && static_cast<size_t>(focused_index_) < focus_order_.size()
        && focus_order_[static_cast<size_t>(focused_index_)].enabled) {
        focused = focus_order_[static_cast<size_t>(focused_index_)].hwnd;
    }
    ::SetActiveWindow(modal_hwnd_);
    ::SetFocus(focused && ::IsWindowVisible(focused) && ::IsWindowEnabled(focused) ? focused : modal_hwnd_);
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::update_content_dpi(UINT monitor_dpi) {
    const UINT next = editor_css_dpi(monitor_dpi, editor_zoom_);
    if (next == dpi_) return;
    wheel_scroll_.cancel();
    scroll_y_ = ::MulDiv(scroll_y_, static_cast<int>(next), static_cast<int>(dpi_));
    dpi_ = next;
    rebuild_fonts_for_dpi();
}

void SettingsDialog::notify_editor_zoom(float editor_zoom) {
    if (!modal_hwnd_ || editor_zoom == editor_zoom_) return;
    editor_zoom_ = editor_zoom;
    sync_owner_bounds();
}

void SettingsDialog::rebuild_fonts_for_dpi() {
    HFONT next_title = create_font(dpi_, 20, FW_SEMIBOLD, body_font_face_);
    HFONT next_label = create_font(dpi_, kLabelFontCss, FW_NORMAL, body_font_face_);
    HFONT next_tab_glyph = create_font(dpi_, kLabelFontCss, FW_BOLD, body_font_face_);
    HFONT next_footer = create_font(dpi_, kLabelFontCss, FW_SEMIBOLD, body_font_face_);
    HFONT next_body = create_font(dpi_, 14, FW_NORMAL, body_font_face_);
    HFONT next_desc = create_font(dpi_, kDescriptionFontCss, FW_NORMAL, body_font_face_);
    HFONT next_small = create_font(dpi_, 13, FW_MEDIUM, body_font_face_);

    if (next_label) {
        if (HDC dc = ::GetDC(viewport_hwnd_ ? viewport_hwnd_ : modal_hwnd_)) {
            HGDIOBJ old_f = ::SelectObject(dc, next_label);
            TEXTMETRICW tm{};
            if (::GetTextMetricsW(dc, &tm) && tm.tmHeight > 0) {
                number_text_h_ = tm.tmHeight;
            } else {
                number_text_h_ = dp(22, dpi_);
            }
            ::SelectObject(dc, old_f);
            ::ReleaseDC(viewport_hwnd_ ? viewport_hwnd_ : modal_hwnd_, dc);
        } else {
            number_text_h_ = dp(22, dpi_);
        }
    }

    for (const auto& row : rows_) {
        if (!row.native_ctrl) continue;
        const bool is_combo = (row.kind == RowKind::AppearanceTheme
            || row.kind == RowKind::AppearanceLanguage
            || row.kind == RowKind::PackageDropdown);
        ::SendMessageW(row.native_ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(next_label), FALSE);
        if (is_combo) {
            ::SendMessageW(row.native_ctrl, CB_SETITEMHEIGHT, 0, static_cast<LPARAM>(dp(kSelectOptionHeightCss, dpi_)));
            sync_closed_select_height(row.native_ctrl, dp(kSelectHeightCss, dpi_));
        }
    }

    destroy_fonts();
    title_font_ = next_title;
    label_font_ = next_label;
    tab_glyph_font_ = next_tab_glyph;
    footer_font_ = next_footer;
    body_font_ = next_body;
    desc_font_ = next_desc;
    small_font_ = next_small;
}

void SettingsDialog::destroy_fonts() noexcept {
    auto del = [](HFONT& f) noexcept {
        if (f) {
            ::DeleteObject(f);
            f = nullptr;
        }
    };
    del(title_font_);
    del(label_font_);
    del(tab_glyph_font_);
    del(footer_font_);
    del(body_font_);
    del(desc_font_);
    del(small_font_);
}

void SettingsDialog::refresh_theme_brushes_and_controls() {
    // A theme switched while the dialog is open repaints the backdrop's shadow once.
    (void)backdrop_.set_shadow({theme_.is_light, dpi_});
    HBRUSH next_brush = ::CreateSolidBrush(to_colorref(theme_.input_bg));
    if (next_brush) {
        if (HBRUSH old = std::exchange(input_bg_brush_, next_brush)) {
            ::DeleteObject(old);
        }
    }
    if (HBRUSH number_brush = ::CreateSolidBrush(to_colorref(theme_.chain_editor_bg))) {
        if (HBRUSH old = std::exchange(number_bg_brush_, number_brush)) {
            ::DeleteObject(old);
        }
    }

    if (viewport_hwnd_) {
        apply_window_theme(viewport_hwnd_, theme_.is_light ? L"Explorer" : L"DarkMode_Explorer", nullptr);
    }
    for (const auto& row : rows_) {
        if (!row.native_ctrl) continue;
        const bool is_combo = (row.kind == RowKind::AppearanceTheme
            || row.kind == RowKind::AppearanceLanguage
            || row.kind == RowKind::PackageDropdown);
        apply_control_theme(row.native_ctrl, is_combo);
    }

    if (modal_hwnd_ && ::IsWindow(modal_hwnd_)) {
        ::RedrawWindow(
            modal_hwnd_,
            nullptr,
            nullptr,
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW
        );
    }
    if (viewport_hwnd_ && ::IsWindow(viewport_hwnd_)) {
        ::RedrawWindow(
            viewport_hwnd_,
            nullptr,
            nullptr,
            RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN | RDW_UPDATENOW
        );
    }
}

void SettingsDialog::destroy_brushes() noexcept {
    if (input_bg_brush_) {
        ::DeleteObject(input_bg_brush_);
        input_bg_brush_ = nullptr;
    }
    if (HBRUSH brush = std::exchange(number_bg_brush_, nullptr)) {
        ::DeleteObject(brush);
    }
}

void SettingsDialog::destroy_theme_resources() noexcept {
    destroy_fonts();
    destroy_brushes();
}

LRESULT CALLBACK SettingsDialog::number_edit_proc(
    HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
) {
    auto& dialog = *reinterpret_cast<SettingsDialog*>(data);
    if (msg == WM_MOUSEMOVE) {
        TRACKMOUSEEVENT tracking{sizeof(TRACKMOUSEEVENT), TME_LEAVE, hwnd, 0};
        ::TrackMouseEvent(&tracking);
        POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
        ::MapWindowPoints(hwnd, dialog.viewport_hwnd_, &point, 1);
        dialog.handle_viewport_mouse_move(point.x, point.y);
    } else if (msg == WM_MOUSELEAVE) {
        dialog.refresh_viewport_hover();
    } else if (msg == WM_PAINT && !::IsWindowEnabled(hwnd)) {
        // USER32 paints a disabled EDIT with COLOR_GRAYTEXT regardless of WM_CTLCOLORSTATIC.
        PAINTSTRUCT paint{};
        HDC dc = ::BeginPaint(hwnd, &paint);
        RECT rect{};
        ::GetClientRect(hwnd, &rect);
        fill_rect_solid(dc, rect, to_colorref(dialog.theme_.chain_editor_bg));
        const HFONT font = reinterpret_cast<HFONT>(::SendMessageW(hwnd, WM_GETFONT, 0, 0));
        const HGDIOBJ old_font = font ? ::SelectObject(dc, font) : nullptr;
        ::SetTextColor(dc, number_text_color(dialog.theme_, true));
        ::SetBkMode(dc, TRANSPARENT);
        const LRESULT margins = ::SendMessageW(hwnd, EM_GETMARGINS, 0, 0);
        rect.left += LOWORD(margins);
        rect.right -= HIWORD(margins);
        wchar_t text[128]{};
        const int length = ::GetWindowTextW(hwnd, text, static_cast<int>(std::size(text)));
        ::ExtTextOutW(dc, rect.left, rect.top, ETO_CLIPPED, &rect, text, static_cast<UINT>(length), nullptr);
        if (old_font) ::SelectObject(dc, old_font);
        ::EndPaint(hwnd, &paint);
        return 0;
    } else if (msg == WM_NCDESTROY) {
        ::RemoveWindowSubclass(hwnd, number_edit_proc, id);
    }
    return ::DefSubclassProc(hwnd, msg, wparam, lparam);
}

void SettingsDialog::paint_template_edit(HWND edit, HDC dc) {
    RECT rect{};
    ::GetClientRect(edit, &rect);
    const bool empty = ::GetWindowTextLengthW(edit) == 0;
    std::wstring text;
    if (empty) {
        text = utf8_to_wide(tr("settings.environment.startupTemplate.placeholder", "Select a file..."));
    } else {
        text = utf8_to_wide(file_input_display_basename(settings_.startup_template));
    }
    fill_rect_solid(dc, rect, to_colorref(theme_.chain_editor_bg));
    const HFONT font = label_font_;
    const HGDIOBJ old_font = font ? ::SelectObject(dc, font) : nullptr;
    const COLORREF placeholder = theme_.is_light ? to_colorref(theme_.shade_500)
        : blend_colorref(theme_.chain_editor_bg, kChakraWhite, 0.24f);
    ::SetTextColor(dc, empty ? placeholder : settings_text_color(theme_));
    ::SetBkMode(dc, TRANSPARENT);
    ::DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &rect,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    if (old_font) ::SelectObject(dc, old_font);
}

class SettingsDialog::TemplateTextDrag final
    : public Microsoft::WRL::RuntimeClass<Microsoft::WRL::RuntimeClassFlags<Microsoft::WRL::ClassicCom>,
          IDataObject, IDropSource> {
public:
    TemplateTextDrag(SettingsDialog& dialog, HWND edit, std::wstring text)
        : dialog_(&dialog), edit_(edit), text_(std::move(text)), utf8_(wide_to_utf8(text_)) {}

    void detach() noexcept { dialog_ = nullptr; }

    STDMETHODIMP QueryContinueDrag(BOOL escape, DWORD keys) override {
        if (escape || !dialog_ || dialog_->closing() || !::IsWindow(edit_)) return DRAGDROP_S_CANCEL;
        return (keys & (MK_LBUTTON | MK_RBUTTON)) ? S_OK : DRAGDROP_S_DROP;
    }

    STDMETHODIMP GiveFeedback(DWORD) override { return DRAGDROP_S_USEDEFAULTCURSORS; }

    STDMETHODIMP QueryGetData(FORMATETC* format) override {
        if (!format) return E_POINTER;
        if (format->cfFormat != CF_UNICODETEXT && format->cfFormat != CF_TEXT) return DV_E_FORMATETC;
        if (format->dwAspect != DVASPECT_CONTENT) return DV_E_DVASPECT;
        if (format->lindex != -1) return DV_E_LINDEX;
        return (format->tymed & TYMED_HGLOBAL) ? S_OK : DV_E_TYMED;
    }

    STDMETHODIMP GetData(FORMATETC* format, STGMEDIUM* result) override {
        if (!result) return E_POINTER;
        *result = {};
        if (const HRESULT hr = QueryGetData(format); FAILED(hr)) return hr;
        const bool unicode = format->cfFormat == CF_UNICODETEXT;
        const size_t bytes = unicode ? (text_.size() + 1) * sizeof(wchar_t) : utf8_.size() + 1;
        const void* source = unicode ? static_cast<const void*>(text_.c_str()) : utf8_.c_str();
        const HGLOBAL memory = ::GlobalAlloc(GMEM_MOVEABLE, bytes);
        if (!memory) return E_OUTOFMEMORY;
        void* buffer = ::GlobalLock(memory);
        if (!buffer) {
            ::GlobalFree(memory);
            return E_OUTOFMEMORY;
        }
        std::memcpy(buffer, source, bytes);
        ::GlobalUnlock(memory);
        result->tymed = TYMED_HGLOBAL;
        result->hGlobal = memory;
        return S_OK;
    }

    STDMETHODIMP EnumFormatEtc(DWORD direction, IEnumFORMATETC** result) override {
        if (!result) return E_POINTER;
        *result = nullptr;
        if (direction != DATADIR_GET) return E_NOTIMPL;
        return ::SHCreateStdEnumFmtEtc(static_cast<UINT>(std::size(kTemplateTextFormats)), kTemplateTextFormats, result);
    }

    STDMETHODIMP GetDataHere(FORMATETC*, STGMEDIUM*) override { return E_NOTIMPL; }
    STDMETHODIMP GetCanonicalFormatEtc(FORMATETC*, FORMATETC* result) override {
        if (result) result->ptd = nullptr;
        return E_NOTIMPL;
    }
    STDMETHODIMP SetData(FORMATETC*, STGMEDIUM*, BOOL) override { return E_NOTIMPL; }
    STDMETHODIMP DAdvise(FORMATETC*, DWORD, IAdviseSink*, DWORD*) override { return OLE_E_ADVISENOTSUPPORTED; }
    STDMETHODIMP DUnadvise(DWORD) override { return OLE_E_ADVISENOTSUPPORTED; }
    STDMETHODIMP EnumDAdvise(IEnumSTATDATA**) override { return OLE_E_ADVISENOTSUPPORTED; }

private:
    SettingsDialog* dialog_;
    HWND edit_;
    std::wstring text_;
    // The pinned Windows Chromium provider also sends UTF-8 bytes under CF_TEXT.
    std::string utf8_;
};

bool SettingsDialog::defer_template_selection_press(HWND edit, WPARAM keys, LPARAM position) noexcept {
    if (closing() || in_child_file_dialog_ || template_text_drag_active_ || (keys & MK_SHIFT)
        || ::GetFocus() != edit || rows_.empty() || rows_.front().native_ctrl != edit) return false;
    const auto [start, end] = get_ctrl_selection(edit);
    if (start == end) return false;
    const LRESULT hit = ::SendMessageW(edit, EM_CHARFROMPOS, 0, position);
    const DWORD index = LOWORD(hit);
    if (HIWORD(hit) != 0 || index < start || index > end) return false;

    POINT screen{GET_X_LPARAM(position), GET_Y_LPARAM(position)};
    if (!::ClientToScreen(edit, &screen)) return false;
    ::SetCapture(edit);
    begin_row_control_press(FocusKind::RowTemplatePick, 0, edit);
    if (!pressed_row_control_ || pressed_row_control_->capture != edit) {
        if (::GetCapture() == edit) ::ReleaseCapture();
        return false;
    }
    // Preserve the native selection, including its anchor direction, until this is a click or drag.
    pressed_row_control_->template_selection.emplace(TemplateSelectionPress{keys, position, screen, start, end});
    return true;
}

void SettingsDialog::try_start_template_text_drag(HWND edit, LPARAM position) {
    auto& selection = *pressed_row_control_->template_selection;
    if (selection.tried_drag || closing() || ::GetCapture() != edit || ::GetFocus() != edit) return;
    POINT screen{GET_X_LPARAM(position), GET_Y_LPARAM(position)};
    if (!::ClientToScreen(edit, &screen)) return;
    const int threshold = dp(kTemplateTextDragThresholdDip, query_dpi(edit));
    if (std::abs(screen.x - selection.screen.x) < threshold && std::abs(screen.y - selection.screen.y) < threshold) return;
    selection.tried_drag = true;
    const auto [start, end] = get_ctrl_selection(edit);
    if (start != selection.start || end != selection.end) return;
    const auto value = get_ctrl_text(edit);
    if (end > value.size()) return;
    auto text = value.substr(start, end - start);
    std::replace(text.begin(), text.end(), L'\u00a0', L' ');
    auto drag = Microsoft::WRL::Make<TemplateTextDrag>(*this, edit, std::move(text));
    if (!drag) return;

    ScopedFlag active(template_text_drag_active_, true);
    cancel_template_hint();
    cancel_row_control_press();
    if (closing() || ::GetFocus() != edit) return;
    DWORD effect = DROPEFFECT_NONE;
    (void)::DoDragDrop(drag.Get(), drag.Get(), DROPEFFECT_COPY | DROPEFFECT_MOVE | DROPEFFECT_LINK, &effect);
    drag.Get()->detach();
}

LRESULT CALLBACK SettingsDialog::switch_control_proc(
    HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
) {
    auto& dialog = *reinterpret_cast<SettingsDialog*>(data);
    switch (msg) {
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK:
        case WM_LBUTTONUP:
        case WM_MOUSEMOVE: {
            POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            ::MapWindowPoints(hwnd, dialog.viewport_hwnd_, &point, 1);
            if (msg == WM_MOUSEMOVE) {
                TRACKMOUSEEVENT tracking{sizeof(TRACKMOUSEEVENT), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&tracking);
                dialog.handle_viewport_mouse_move(point.x, point.y);
            } else {
                // The viewport owns pointer capture and clips release to the visible track.
                return ::SendMessageW(dialog.viewport_hwnd_, msg, wparam, MAKELPARAM(point.x, point.y));
            }
            break;
        }
        case WM_MOUSELEAVE:
            dialog.refresh_viewport_hover();
            break;
        case WM_SETCURSOR:
            if (LOWORD(lparam) == HTCLIENT) {
                ::SetCursor(::LoadCursorW(nullptr, ::IsWindowEnabled(hwnd) ? IDC_HAND : IDC_NO));
                return TRUE;
            }
            break;
        case BM_CLICK:
            // The native CheckBox provider invokes this action through BM_CLICK.
            if (::IsWindowEnabled(hwnd) && ::IsWindowVisible(hwnd) && !dialog.in_child_file_dialog_) {
                return ::SendMessageW(dialog.viewport_hwnd_, WM_COMMAND,
                    MAKEWPARAM(::GetDlgCtrlID(hwnd), BN_CLICKED), reinterpret_cast<LPARAM>(hwnd));
            }
            return 0;
        case WM_NCDESTROY:
            ::RemoveWindowSubclass(hwnd, switch_control_proc, id);
            break;
    }
    return ::DefSubclassProc(hwnd, msg, wparam, lparam);
}

LRESULT CALLBACK SettingsDialog::template_control_proc(
    HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
) {
    auto& dialog = *reinterpret_cast<SettingsDialog*>(data);
    const bool filename_edit = id == kTemplateEditSubclass;
    const auto viewport_point = [&] {
        POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
        ::MapWindowPoints(hwnd, dialog.viewport_hwnd_, &point, 1);
        return point;
    };
    if (msg == WM_NCDESTROY) {
        if (filename_edit) accessibility::set_native_name(hwnd, nullptr);
        ::RemoveWindowSubclass(hwnd, template_control_proc, id);
    }
    switch (msg) {
        case WM_MOUSEMOVE: {
            TRACKMOUSEEVENT leave{sizeof(TRACKMOUSEEVENT), TME_LEAVE, hwnd, 0};
            ::TrackMouseEvent(&leave);
            const auto point = viewport_point();
            dialog.handle_viewport_mouse_move(point.x, point.y);
            if (filename_edit && dialog.pressed_row_control_ && dialog.pressed_row_control_->capture == hwnd
                && dialog.pressed_row_control_->template_selection) {
                if (wparam & MK_LBUTTON) dialog.try_start_template_text_drag(hwnd, lparam);
                else dialog.cancel_row_control_press();
                return 0;
            }
            break;
        }
        case WM_MOUSELEAVE:
            dialog.refresh_viewport_hover();
            break;
        case WM_SETCURSOR:
            if (LOWORD(lparam) == HTCLIENT) {
                ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                return TRUE;
            }
            break;
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK: {
            if (!filename_edit) break;
            if (msg == WM_LBUTTONDOWN && dialog.defer_template_selection_press(hwnd, wparam, lparam)) return 0;
            const auto result = ::DefSubclassProc(hwnd, msg, wparam, lparam);
            if (::GetFocus() == hwnd && !dialog.rows_.empty() && dialog.rows_.front().native_ctrl == hwnd) {
                // Keep USER32's capture when it is tracking text selection.
                dialog.begin_row_control_press(FocusKind::RowTemplatePick, 0, hwnd);
            }
            return result;
        }
        case WM_LBUTTONUP: {
            if (!filename_edit) break;
            bool pick = false;
            if (dialog.pressed_row_control_ && dialog.pressed_row_control_->kind == FocusKind::RowTemplatePick
                && dialog.pressed_row_control_->capture == hwnd) {
                const auto press = std::exchange(dialog.pressed_row_control_, std::nullopt);
                pick = dialog.row_control_release_inside(*press, viewport_point());
                if (const auto& selection = press->template_selection) {
                    if (!pick) {
                        if (::GetCapture() == hwnd) ::ReleaseCapture();
                        return 0;
                    }
                    // An ordinary release still gets the native caret and selection behavior.
                    ::DefSubclassProc(hwnd, WM_LBUTTONDOWN, selection->keys, selection->position);
                }
            }
            // Stock onClick runs on release even when the gesture changed the selection.
            const auto result = ::DefSubclassProc(hwnd, msg, wparam, lparam);
            if (pick && ::GetFocus() == hwnd && !dialog.rows_.empty() && dialog.rows_.front().native_ctrl == hwnd) {
                dialog.pick_startup_template();
            }
            return result;
        }
        case WM_CHAR:
            if (filename_edit && wparam == 1) { // Ctrl+A in a standard single-line EDIT.
                ::SendMessageW(hwnd, EM_SETSEL, 0, -1);
                return 0;
            }
            break;
        case WM_PAINT:
        case WM_PRINTCLIENT:
            // The unfocused HTML field ellipsizes. A focused edit must maintain its real caret,
            // selection and horizontal scroll. An empty edit can also paint the placeholder.
            if (filename_edit && (::GetFocus() != hwnd || ::GetWindowTextLengthW(hwnd) == 0)) {
                if (msg == WM_PAINT) {
                    PAINTSTRUCT paint{};
                    dialog.paint_template_edit(hwnd, ::BeginPaint(hwnd, &paint));
                    ::EndPaint(hwnd, &paint);
                } else {
                    dialog.paint_template_edit(hwnd, reinterpret_cast<HDC>(wparam));
                }
                return 0;
            }
            break;
        case WM_NCDESTROY:
        case WM_CANCELMODE:
        case WM_CAPTURECHANGED:
        case WM_KILLFOCUS:
            if (dialog.pressed_row_control_ && dialog.pressed_row_control_->capture == hwnd) {
                if (dialog.pressed_row_control_->template_selection) dialog.cancel_row_control_press();
                else dialog.pressed_row_control_.reset();
            }
            break;
    }
    return ::DefSubclassProc(hwnd, msg, wparam, lparam);
}

void SettingsDialog::paint_template_clear(const DRAWITEMSTRUCT& item) {
    const UINT dpi = dpi_;
    const bool hover = hover_row_ == 0 && hover_row_part_ == 2;
    const bool focused = keyboard_focus_visible_ && ::GetFocus() == item.hwndItem;
    const bool pressed = (item.itemState & ODS_SELECTED) || (focused && space_pressed_focus_ == focused_index_);
    const size_t state = pressed ? 2u : hover ? 1u : 0u;
    const RgbaColor surface = theme_.chain_editor_bg;
    constexpr float dark_fill[] = {0.08f, 0.16f, 0.24f};
    const RgbaColor light_fill[] = {theme_.shade_100, theme_.shade_200, theme_.shade_300};
    const COLORREF fill = theme_.is_light ? to_colorref(light_fill[state])
        : blend_colorref(surface, kChakraWhite, dark_fill[state]);
    const COLORREF ink = theme_.is_light ? to_colorref(theme_.shade_800)
        : blend_colorref(surface, kChakraWhite, 0.92f + 0.08f * dark_fill[state]);
    fill_rect_solid(item.hDC, item.rcItem, to_colorref(surface));
    draw_settings_button_background(item.hDC, item.rcItem, fill, surface, focused, dpi);
    const int size = dp(12, dpi);
    if (item.rcItem.right - item.rcItem.left >= size) {
        const int x = item.rcItem.left + (item.rcItem.right - item.rcItem.left - size) / 2;
        const int y = item.rcItem.top + (item.rcItem.bottom - item.rcItem.top - size) / 2;
        icon_painter_.paint(item.hDC, resolve_ui_icon_mask(icon_masks_, "SmallCloseIcon"),
            {x, y, x + size, y + size}, ink);
    }
}

void SettingsDialog::apply_control_theme(HWND ctrl, bool is_combo) noexcept {
    if (!ctrl || !::IsWindow(ctrl)) return;
    if (is_combo) {
        apply_window_theme(ctrl, theme_.is_light ? L"CFD" : L"DarkMode_CFD", nullptr);
        COMBOBOXINFO cbi{};
        cbi.cbSize = sizeof(cbi);
        if (::GetComboBoxInfo(ctrl, &cbi) && cbi.hwndList && ::IsWindow(cbi.hwndList)) {
            apply_window_theme(cbi.hwndList, theme_.is_light ? L"Explorer" : L"DarkMode_Explorer", nullptr);
            if (::IsWindowVisible(cbi.hwndList)) {
                ::RedrawWindow(cbi.hwndList, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_UPDATENOW);
            }
        }
        sync_closed_select_height(ctrl, dp(kSelectHeightCss, dpi_));
    } else {
        apply_window_theme(ctrl, theme_.is_light ? L"Explorer" : L"DarkMode_Explorer", nullptr);
    }
    ::RedrawWindow(ctrl, nullptr, nullptr, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME);
}

void SettingsDialog::attach_combo_subclass(HWND combo) noexcept {
    if (!combo || !::IsWindow(combo)) return;
    if (::GetPropW(combo, kSettingsComboSubclassProp) != nullptr) return;
    auto* state = new (std::nothrow) ComboSubclassState{};
    if (!state) return;
    state->dialog = this;
    if (!::SetPropW(combo, kSettingsComboSubclassProp, state)) {
        delete state;
        return;
    }
    state->orig_proc = reinterpret_cast<WNDPROC>(
        ::SetWindowLongPtrW(combo, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(&SettingsDialog::combo_subclass_proc))
    );
    if (!state->orig_proc) {
        ::RemovePropW(combo, kSettingsComboSubclassProp);
        delete state;
    }
}

LRESULT CALLBACK SettingsDialog::combo_subclass_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    auto* state = reinterpret_cast<ComboSubclassState*>(::GetPropW(hwnd, kSettingsComboSubclassProp));
    if (!state || !state->orig_proc) {
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
    const WNDPROC orig = state->orig_proc;
    if (msg == WM_NCDESTROY) {
        if (hwnd == state->dialog->select_trigger_) state->dialog->discard_settings_select();
        ::RemovePropW(hwnd, kSettingsComboSubclassProp);
        ::SetWindowLongPtrW(hwnd, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(orig));
        delete state;
        return ::CallWindowProcW(orig, hwnd, msg, wparam, lparam);
    }
    auto& dialog = *state->dialog;
    if (msg == CB_GETDROPPEDSTATE) {
        return hwnd == dialog.select_trigger_ && ::IsWindow(dialog.select_popup_);
    }
    if (msg == CB_SHOWDROPDOWN) {
        if (wparam) {
            if (!state->open_requested && !dialog.select_trigger_ && !dialog.closing() && ::IsWindowEnabled(hwnd)) {
                // Win32 accessibility can send this synchronously. Enter the picker on the modal pump.
                state->open_requested = ::PostMessageW(hwnd, kWmSettingsOpenSelect, 0, 0) != FALSE;
            }
        } else {
            state->open_requested = false;
            if (hwnd == dialog.select_trigger_ && dialog.select_popup_) {
                ::SendMessageW(dialog.select_popup_, WM_CLOSE, 0, 0);
            }
        }
        return TRUE;
    }
    if (msg == kWmSettingsOpenSelect) {
        if (std::exchange(state->open_requested, false)) dialog.show_settings_select(hwnd);
        return 0;
    }
    if (msg == kWmSettingsSelectStateChanged) {
        ::NotifyWinEvent(EVENT_OBJECT_STATECHANGE, hwnd, OBJID_CLIENT, CHILDID_SELF);
        return 0;
    }
    if (msg == WM_LBUTTONDOWN || msg == WM_LBUTTONDBLCLK) {
        dialog.show_settings_select(hwnd);
        return 0;
    }
    if (msg == WM_LBUTTONUP) return 0;
    if (dialog.handle_closed_select_key(hwnd, state->type_ahead, msg, wparam)) return 0;
    if (msg == WM_KILLFOCUS && hwnd != dialog.select_trigger_) state->type_ahead.reset();
    if (msg == WM_ERASEBKGND) {
        return 1;
    }
    if (msg == WM_PAINT) {
        PAINTSTRUCT ps{};
        HDC hdc = ::BeginPaint(hwnd, &ps);
        if (hdc && state->dialog) {
            state->dialog->paint_themed_combo(hwnd, hdc, state->hovered);
        }
        ::EndPaint(hwnd, &ps);
        return 0;
    }
    if (msg == WM_PRINTCLIENT) {
        if (wparam && state->dialog) {
            state->dialog->paint_themed_combo(hwnd, reinterpret_cast<HDC>(wparam), state->hovered);
        }
        return 0;
    }
    if (msg == WM_DPICHANGED_AFTERPARENT) {
        const LRESULT result = ::CallWindowProcW(orig, hwnd, msg, wparam, lparam);
        const auto* live = reinterpret_cast<ComboSubclassState*>(::GetPropW(hwnd, kSettingsComboSubclassProp));
        if (live && live->dialog) {
            sync_closed_select_height(hwnd, dp(kSelectHeightCss, live->dialog->dpi_));
        }
        return result;
    }
    if (msg == WM_MOUSEMOVE) {
        if (!state->hovered) {
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = hwnd;
            ::TrackMouseEvent(&tme);
            state->hovered = true;
            ::InvalidateRect(hwnd, nullptr, FALSE);
        }
    } else if (msg == WM_MOUSELEAVE) {
        if (state->hovered) {
            state->hovered = false;
            ::InvalidateRect(hwnd, nullptr, FALSE);
        }
    } else if (msg == WM_SETFOCUS || msg == WM_KILLFOCUS || msg == WM_ENABLE) {
        ::InvalidateRect(hwnd, nullptr, FALSE);
    } else if (msg == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT) {
        ::SetCursor(::LoadCursorW(nullptr, ::IsWindowEnabled(hwnd) ? IDC_ARROW : IDC_NO));
        return TRUE;
    }
    if ((msg == WM_MOUSEMOVE || msg == WM_MOUSELEAVE) && ::GetCapture() != hwnd
        && ::SendMessageW(hwnd, CB_GETDROPPEDSTATE, 0, 0) == 0) {
        // The closed field paints its own hover border instead of USER32's direct-DC hot tint.
        return 0;
    }
    return ::CallWindowProcW(orig, hwnd, msg, wparam, lparam);
}

bool SettingsDialog::select_focus_visible(HWND combo) const noexcept {
    return keyboard_focus_visible_ && combo && ::GetFocus() == combo && ::IsWindowEnabled(combo);
}

int SettingsDialog::measure_select_width(const RowModel& row, int available) const {
    int wanted = dp(row.dropdown_small ? kSelectSmallWidthCss : kSelectLargeWidthCss, dpi_);
    if (HDC dc = ::GetDC(viewport_hwnd_)) {
        const HGDIOBJ font = label_font_ ? ::SelectObject(dc, label_font_) : nullptr;
        int longest = 0;
        const auto measure = [&](std::string_view label) {
            const auto wide = utf8_to_wide(label);
            SIZE size{};
            if (::GetTextExtentPoint32W(dc, wide.data(), static_cast<int>(wide.size()), &size)) {
                longest = std::max(longest, static_cast<int>(size.cx));
            }
        };
        if (row.options.empty()) {
            measure(tr("settings.noOptionsFound", "No options found."));
        } else {
            for (const auto& option : row.options) measure(option.second);
        }
        if (font) ::SelectObject(dc, font);
        ::ReleaseDC(viewport_hwnd_, dc);
        const int chrome = dp(kSelectPadStartCss + kSelectPadEndCss, dpi_) + 2 * css_border_pixels(1, dpi_);
        wanted = std::max(wanted, longest + chrome);
    }
    return std::max(1, std::min(wanted, available));
}

void SettingsDialog::paint_themed_combo(HWND combo, HDC hdc, bool hovered) {
    const UINT dpi = dpi_;
    RECT rc{};
    ::GetClientRect(combo, &rc);
    const int w = std::max(1, static_cast<int>(rc.right - rc.left));
    const int h = std::max(1, static_cast<int>(rc.bottom - rc.top));

    HDC target = hdc;
    HDC mem = ::CreateCompatibleDC(hdc);
    HBITMAP bmp = mem ? ::CreateCompatibleBitmap(hdc, w, h) : nullptr;
    HGDIOBJ old_bmp = nullptr;
    if (mem && bmp) {
        old_bmp = ::SelectObject(mem, bmp);
        target = mem;
    }

    const bool enabled = ::IsWindowEnabled(combo) != FALSE;
    const bool focused = select_focus_visible(combo);
    const bool hot = enabled && hovered;
    const auto background = theme_.chain_editor_bg;
    const COLORREF bg = to_colorref(background);
    const COLORREF focus_ink = to_colorref(theme_.accent);
    const int border_width = css_border_pixels(1, dpi);
    const int radius = dp(kSelectRadiusCss, dpi);
    COLORREF border = focus_ink;
    if (!focused) {
        const float opacity = enabled ? 1.0f : 0.4f;
        if (theme_.is_light) {
            border = blend_colorref(background, hot ? theme_.shade_300 : theme_.shade_200, opacity);
        } else {
            const float alpha = (hot ? 0.24f : 0.16f) * opacity;
            // Match the composited 8-bit dark outline, e.g. #3e434d over the default modal surface.
            const auto channel = [alpha](uint8_t v) {
                return static_cast<BYTE>(static_cast<float>(v) + (255.0f - static_cast<float>(v)) * alpha);
            };
            border = RGB(channel(background.r8()), channel(background.g8()), channel(background.b8()));
        }
    }
    fill_rect_solid(target, rc, bg);
    if (focused) {
        const int spread = dp(1, dpi);
        RECT halo = rc;
        ::InflateRect(&halo, spread, spread);
        draw_round_box(target, halo, radius + spread, focus_ink, focus_ink, 0);
    }
    draw_round_box(target, rc, radius, bg, border, border_width);

    const RgbaColor foreground = theme_.is_light ? theme_.shade_800 : kChakraWhite;
    const float opacity = theme_.is_light ? 1.0f : 0.92f;
    const COLORREF text_col = blend_colorref(background, foreground, opacity * (enabled ? 1.0f : 0.4f));
    const COLORREF arrow_col = blend_colorref(background, foreground, opacity * (enabled ? 1.0f : 0.5f));
    const int sel = static_cast<int>(::SendMessageW(combo, CB_GETCURSEL, 0, 0));
    if (sel >= 0) {
        const LRESULT text_len = ::SendMessageW(combo, CB_GETLBTEXTLEN, static_cast<WPARAM>(sel), 0);
        if (text_len > 0 && text_len != CB_ERR) {
            std::wstring label(static_cast<size_t>(text_len) + 1u, L'\0');
            const LRESULT copied = ::SendMessageW(combo, CB_GETLBTEXT, static_cast<WPARAM>(sel), reinterpret_cast<LPARAM>(label.data()));
            if (copied > 0 && copied != CB_ERR) {
                label.resize(static_cast<size_t>(copied));
                const HFONT font = label_font_;
                HGDIOBJ old_f = font ? ::SelectObject(target, font) : nullptr;
                ::SetBkMode(target, TRANSPARENT);
                ::SetTextColor(target, text_col);
                RECT tr{rc.left + border_width + dp(kSelectPadStartCss, dpi), rc.top + border_width,
                    rc.right - border_width - dp(kSelectPadEndCss, dpi), rc.bottom - border_width - dp(1, dpi)};
                if (!::IsRectEmpty(&tr)) {
                    ::DrawTextW(target, label.c_str(), static_cast<int>(label.size()), &tr,
                        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
                }
                if (old_f) ::SelectObject(target, old_f);
            }
        }
    }

    const int arrow_size = dp(kSelectArrowSizeCss, dpi);
    const int arrow_left = rc.right - dp(kSelectArrowCenterInsetCss, dpi) - arrow_size / 2;
    const int arrow_top = rc.top + (h - arrow_size) / 2;
    // The default Select SVG and Chakra ChevronDownIcon share their 24×24 viewBox and exact path.
    icon_painter_.paint(target, resolve_ui_icon_mask(icon_masks_, "ChevronDownIcon"),
        {arrow_left, arrow_top, arrow_left + arrow_size, arrow_top + arrow_size}, arrow_col);

    if (target == mem) {
        ::BitBlt(hdc, 0, 0, w, h, mem, 0, 0, SRCCOPY);
        ::SelectObject(mem, old_bmp);
    }
    if (bmp) ::DeleteObject(bmp);
    if (mem) ::DeleteDC(mem);
}

bool SettingsDialog::handle_combo_draw_item(const DRAWITEMSTRUCT& dis) {
    if (dis.CtlType != ODT_COMBOBOX || !dis.hDC) return false;
    if ((dis.itemState & ODS_COMBOBOXEDIT) != 0) {
        // The closed selection field is painted by the combo subclass.
        if (dis.hwndItem) ::InvalidateRect(dis.hwndItem, nullptr, FALSE);
        return true;
    }
    const bool selected = (dis.itemState & ODS_SELECTED) != 0;
    const bool disabled = (dis.itemState & ODS_DISABLED) != 0;

    const COLORREF bg_col = selected
        ? to_colorref(theme_.accent)
        : to_colorref(theme_.input_bg);
    const COLORREF fg_col = selected
        ? to_colorref(theme_.accent_fg)
        : to_colorref(disabled ? theme_.fg_300 : theme_.fg_000);

    fill_rect_solid(dis.hDC, dis.rcItem, bg_col);

    if (dis.itemID != static_cast<UINT>(-1) && dis.hwndItem) {
        const LRESULT len = ::SendMessageW(dis.hwndItem, CB_GETLBTEXTLEN, dis.itemID, 0);
        if (len > 0 && len != CB_ERR) {
            std::wstring label(static_cast<size_t>(len) + 1u, L'\0');
            const LRESULT copied = ::SendMessageW(dis.hwndItem, CB_GETLBTEXT, dis.itemID, reinterpret_cast<LPARAM>(label.data()));
            if (copied > 0 && copied != CB_ERR) {
                label.resize(static_cast<size_t>(copied));
                HGDIOBJ old_f = body_font_ ? ::SelectObject(dis.hDC, body_font_) : nullptr;
                ::SetBkMode(dis.hDC, TRANSPARENT);
                ::SetTextColor(dis.hDC, fg_col);
                RECT tr = dis.rcItem;
                tr.left += dp(8, dpi_);
                tr.right -= dp(6, dpi_);
                ::DrawTextW(dis.hDC, label.c_str(), static_cast<int>(label.size()), &tr,
                    DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
                if (old_f) ::SelectObject(dis.hDC, old_f);
            }
        }
    }
    return true;
}

std::optional<size_t> SettingsDialog::dropdown_row_for(HWND combo) const {
    if (!combo || !::IsWindowEnabled(combo)) return std::nullopt;
    const auto row = std::ranges::find(rows_, combo, &RowModel::native_ctrl);
    if (row == rows_.end() || row->disabled || row->options.empty()) return std::nullopt;
    return static_cast<size_t>(row - rows_.begin());
}

bool SettingsDialog::handle_closed_select_key(
    HWND combo, SimpleSelectTypeAhead& type_ahead, UINT message, WPARAM key
) {
    const bool character = message == WM_CHAR || message == WM_SYSCHAR;
    if (!character && message != WM_KEYDOWN && message != WM_SYSKEYDOWN) return false;
    if (select_trigger_ || in_child_file_dialog_ || closing() || ::GetFocus() != combo) return false;
    const auto index = dropdown_row_for(combo);
    if (!index) return false;

    const auto modifiers = query_key_modifiers();
    const bool meta = (::GetKeyState(VK_LWIN) & 0x8000) || (::GetKeyState(VK_RWIN) & 0x8000);
    const bool alt_open = (key == VK_UP || key == VK_DOWN) && modifiers.alt && !modifiers.altgr;
    const bool f4_open = key == VK_F4 && !modifiers.alt && !modifiers.ctrl;
    if (!character && !meta && (alt_open || f4_open)) {
        set_keyboard_focus_visible(true);
        show_settings_select(combo);
        return true;
    }
    const bool alt_graph_character = character && modifiers.ctrl && modifiers.alt;
    if (meta || (!modifiers.unmodified_or_shift() && !alt_graph_character)) return false;

    const auto& options = rows_[*index].options;
    const int current = static_cast<int>(::SendMessageW(combo, CB_GETCURSEL, 0, 0));
    const int last = static_cast<int>(options.size()) - 1;
    int next = current;
    if (character) {
        const auto now = ::GetTickCount64();
        const auto ch = static_cast<wchar_t>(key);
        if (ch == L'\r' || (ch == L' ' && !type_ahead.active(now))) {
            show_settings_select(combo);
            return true;
        }
        if (!SimpleSelectTypeAhead::accepts_character(ch)) return false;
        const auto selected = current >= 0 ? std::optional{static_cast<size_t>(current)} : std::nullopt;
        if (const auto match = type_ahead.match(ch, now, selected, options.size(),
                [&](size_t row) { return utf8_to_wide(options[row].second); })) {
            next = static_cast<int>(*match);
        }
    } else {
        switch (key) {
            // The Settings pump translates these to WM_CHAR before dispatching WM_KEYDOWN.
            case VK_RETURN:
            case VK_SPACE: return true;
            case VK_LEFT:
            case VK_UP: next = current - 1; break;
            case VK_RIGHT:
            case VK_DOWN: next = current + 1; break;
            case VK_PRIOR: next = current - 3; break;
            case VK_NEXT: next = current + 3; break;
            case VK_HOME: next = 0; break;
            case VK_END: next = last; break;
            default: return false;
        }
        if (modifiers.shift) return true;
    }
    next = std::clamp(next, 0, last);
    if (next != current && ::SendMessageW(combo, CB_SETCURSEL, static_cast<WPARAM>(next), 0) != CB_ERR) {
        ::InvalidateRect(combo, nullptr, FALSE);
        commit_dropdown_row(*index);
    }
    return true;
}

void SettingsDialog::show_settings_select(HWND combo) {
    if (!modal_hwnd_ || in_child_file_dialog_ || closing() || select_trigger_ || !dropdown_row_for(combo)) return;
    cancel_modal_press();
    cancel_row_control_press();
    stop_scrollbar_gesture();
    stop_number_spinner();
    wheel_scroll_.cancel();
    ::SetFocus(combo);
    if (combo == suppress_select_reopen_) return;
    const auto index = dropdown_row_for(combo);
    if (!index) return;
    select_trigger_ = combo;
    const auto update_choice = [this, combo](std::string_view value, bool commit) {
        const auto row_index = dropdown_row_for(combo);
        if (!row_index) return;
        const auto& options = rows_[*row_index].options;
        const auto option = std::ranges::find_if(options, [&](const auto& entry) { return entry.first == value; });
        if (option == options.end()) return;
        const auto next = static_cast<WPARAM>(option - options.begin());
        if (::SendMessageW(combo, CB_SETCURSEL, next, 0) == CB_ERR) return;
        ::InvalidateRect(combo, nullptr, FALSE);
        if (commit) commit_dropdown_row(*row_index);
    };
    const auto placement = [this, combo](UINT zoom) -> InlinePopupPlacement {
        if (zoom && callbacks_.on_editor_zoom) callbacks_.on_editor_zoom(zoom);
        RECT field{}, viewport{}, clipped{};
        if (combo != select_trigger_ || !::GetWindowRect(combo, &field)
            || !::GetClientRect(viewport_hwnd_, &viewport)) return {};
        ::MapWindowPoints(viewport_hwnd_, nullptr, reinterpret_cast<POINT*>(&viewport), 2);
        if (!::IntersectRect(&clipped, &viewport, &field)) return {};
        ::MapWindowPoints(nullptr, modal_hwnd_, reinterpret_cast<POINT*>(&clipped), 2);
        return {{static_cast<float>(clipped.left), static_cast<float>(clipped.top),
                 static_cast<float>(clipped.right), static_cast<float>(clipped.bottom)},
                static_cast<float>(dpi_) / 96.0f};
    };
    const auto update = [this, combo, &update_choice](HWND popup, const JsonValue* value) {
        if (combo == select_trigger_) select_popup_ = popup;
        if (value) {
            if (combo == select_trigger_) update_choice(value->as_string(), false);
        } else if (::IsWindow(combo)) {
            ::InvalidateRect(combo, nullptr, FALSE);
            ::PostMessageW(combo, kWmSettingsSelectStateChanged, 0, 0);
        }
    };
    const auto& row = rows_[*index];
    const PlainSelectPopupStyle style{body_font_face_,
        theme_.is_light ? RGB(255, 255, 255) : to_colorref(theme_.bg_700),
        theme_.is_light ? RGB(26, 32, 44) : blend_colorref(theme_.bg_700, kChakraWhite, 0.92f),
        theme_.is_light, 16.0f, 16};
    std::optional<MSG> owner_input;
    const auto chosen = show_plain_select_popup(modal_hwnd_, hinstance_, row.options, row.title, row.current_string,
        placement, style, update, owner_input, [this](HWND target) { return backdrop_.owns_window(target); });
    const bool current = std::exchange(select_trigger_, nullptr) == combo;
    select_popup_ = nullptr;
    if (current && owner_input && !closing()) {
        select_owner_message_ = SelectOwnerMessage{*owner_input, combo};
    }
    if (current && chosen && !closing()) {
        update_choice(chosen->as_string(), true);
    } else if (const auto existing = dropdown_row_for(combo)) {
        update_choice(rows_[*existing].current_string, false);
    }
}

void SettingsDialog::discard_settings_select() noexcept {
    select_trigger_ = nullptr;
    if (const HWND popup = std::exchange(select_popup_, nullptr)) {
        ::SendMessageW(popup, WM_CLOSE, 0, 0);
    }
}

HWND SettingsDialog::find_dropped_combo() const noexcept {
    for (const auto& r : rows_) {
        if (!r.native_ctrl) continue;
        const bool is_combo = (r.kind == RowKind::AppearanceTheme
            || r.kind == RowKind::AppearanceLanguage
            || r.kind == RowKind::PackageDropdown);
        if (is_combo && ::SendMessageW(r.native_ctrl, CB_GETDROPPEDSTATE, 0, 0) != 0) {
            return r.native_ctrl;
        }
    }
    return nullptr;
}

bool SettingsDialog::is_owned_modal_hwnd(HWND hwnd) const noexcept {
    if (!hwnd || !modal_hwnd_) return false;
    if (hwnd == modal_hwnd_ || ::IsChild(modal_hwnd_, hwnd)) {
        return true;
    }
    for (const auto& r : rows_) {
        if (!r.native_ctrl) continue;
        const bool is_combo = (r.kind == RowKind::AppearanceTheme
            || r.kind == RowKind::AppearanceLanguage
            || r.kind == RowKind::PackageDropdown);
        if (!is_combo) continue;
        COMBOBOXINFO cbi{};
        cbi.cbSize = sizeof(cbi);
        if (::GetComboBoxInfo(r.native_ctrl, &cbi) && cbi.hwndList == hwnd) {
            return true;
        }
    }
    return false;
}

void SettingsDialog::destroy_viewport_controls() {
    template_hint_under_pointer_ = false;
    cancel_template_hint();
    discard_settings_select();
    stop_number_spinner();
    cancel_row_control_press();
    space_pressed_focus_ = -1;
    switch_animation_tick_.stop();
    ScopedFlag guard(suppress_control_events_);
    if (HWND button = std::exchange(template_clear_hwnd_, nullptr); button && ::IsWindow(button)) {
        ::DestroyWindow(button);
    }
    for (auto& row : rows_) {
        if (row.native_ctrl && ::IsWindow(row.native_ctrl)) {
            ::DestroyWindow(row.native_ctrl);
        }
        row.native_ctrl = nullptr;
    }
}

std::vector<const PackageSettingsGroup*> SettingsDialog::packages_with_settings() const {
    std::vector<const PackageSettingsGroup*> result;
    if (!packages_) return result;
    for (const auto& pkg : *packages_) {
        if (!pkg.settings.empty()) {
            result.push_back(&pkg);
        }
    }
    return result;
}

int SettingsDialog::preferred_dialog_width() const {
    const auto packages = packages_with_settings();
    if (packages.empty()) return 0;
    HDC dc = ::GetDC(owner_hwnd_);
    const HGDIOBJ old_font = dc && label_font_ ? ::SelectObject(dc, label_font_) : nullptr;
    int width = 2 * dp(kSettingsContentPadCss, dpi_) + css_border_pixels(kSettingsScrollbarGutterCss, dpi_);
    for (const auto* package : packages) {
        width += package_tab_chrome_width(dpi_) + tab_label_width(dc, package_tab_label(*package), dpi_);
    }
    if (old_font) ::SelectObject(dc, old_font);
    if (dc) ::ReleaseDC(owner_hwnd_, dc);
    return width;
}

void SettingsDialog::set_package_setting_value(
    const std::string& pkg_id,
    const std::string& key,
    JsonValue val
) {
    set_settings_package_value(settings_, pkg_id, key, std::move(val));
    emit_settings_change();
}

void SettingsDialog::emit_settings_change() {
    if (callbacks_.on_settings_changed) {
        const ThemePalette next_theme = callbacks_.on_settings_changed(settings_);
        notify_theme_updated(next_theme);
    }
}

bool SettingsDialog::is_switch_kind(RowKind kind) noexcept {
    switch (kind) {
        case RowKind::AppearanceAnimateChain:
        case RowKind::AppearanceShowMinimap:
        case RowKind::AppearanceSnapToGrid:
        case RowKind::AdvancedCheckUpdates:
        case RowKind::AdvancedHardwareAcceleration:
        case RowKind::AdvancedAllowMultipleInstances:
        case RowKind::PackageToggle:
        case RowKind::PackageCache:
            return true;
        default:
            return false;
    }
}

void SettingsDialog::switch_main_tab(SettingsModalTab tab) {
    if (active_tab_ == tab) return;
    stop_number_spinner();
    commit_all_number_rows(true);
    cancel_python_tab_press();
    python_tab_visuals_.clear();
    space_pressed_focus_ = -1;
    active_tab_ = tab;
    hover_row_ = -1;
    hover_row_part_ = 0;
    rebuild_tab_rows();
    layout_modal_and_viewport();
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::switch_python_sub_tab(size_t index) {
    const auto pkgs = packages_with_settings();
    if (pkgs.empty()) return;
    const size_t clamped = std::min(index, pkgs.size() - 1u);
    if (active_python_sub_tab_ == clamped) return;
    stop_number_spinner();
    commit_all_number_rows(true);
    space_pressed_focus_ = -1;
    active_python_sub_tab_ = clamped;
    hover_row_ = -1;
    hover_row_part_ = 0;
    rebuild_tab_rows();
    layout_modal_and_viewport();
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::rebuild_tab_rows() {
    struct RetainedSwitch {
        RowKind kind;
        std::string package_id;
        std::string setting_key;
        std::string title;
        HWND hwnd;
        int control_id;
        std::optional<SwitchVisual> visual;
    };
    std::vector<RetainedSwitch> retained_switches;
    {
        ScopedFlag guard(suppress_control_events_);
        for (auto& row : rows_) {
            if (row.native_ctrl && is_switch_kind(row.kind)) {
                ::ShowWindow(row.native_ctrl, SW_HIDE);
                retained_switches.push_back({row.kind, std::move(row.package_id), std::move(row.setting_key),
                    std::move(row.title), std::exchange(row.native_ctrl, nullptr), row.control_id, std::move(row.switch_visual)});
            }
        }
    }
    destroy_viewport_controls();
    rows_.clear();
    focus_order_.clear();
    sub_tab_rects_.clear();
    sub_tab_bar_h_ = 0;
    pending_package_fallback_emit_ = false;

    auto make_dropdown_ctrl = [&](RowModel& row, int id) {
        if (!viewport_hwnd_) return;
        ScopedFlag guard(suppress_control_events_);
        HWND cb = ::CreateWindowExW(
            0,
            L"COMBOBOX",
            L"",
            WS_CHILD | WS_VSCROLL | CBS_DROPDOWNLIST | CBS_OWNERDRAWFIXED | CBS_HASSTRINGS,
            0, 0, dp(row.dropdown_small ? kSelectSmallWidthCss : kSelectLargeWidthCss, dpi_), dp(240, dpi_),
            viewport_hwnd_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
            hinstance_,
            nullptr
        );
        if (cb) {
            if (label_font_) {
                ::SendMessageW(cb, WM_SETFONT, reinterpret_cast<WPARAM>(label_font_), FALSE);
            }
            ::SendMessageW(cb, CB_SETITEMHEIGHT, 0, static_cast<LPARAM>(dp(kSelectOptionHeightCss, dpi_)));
            int sel_idx = -1;
            if (row.options.empty()) {
                const std::wstring wnone = utf8_to_wide(tr("settings.noOptionsFound", "No options found."));
                ::SendMessageW(cb, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(wnone.c_str()));
                sel_idx = 0;
                ::EnableWindow(cb, FALSE);
            } else {
                for (size_t i = 0; i < row.options.size(); ++i) {
                    const std::wstring wlbl = utf8_to_wide(row.options[i].second);
                    const int idx = static_cast<int>(::SendMessageW(
                        cb, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(wlbl.c_str())
                    ));
                    if (row.options[i].first == row.current_string && idx != CB_ERR) {
                        sel_idx = idx;
                    }
                }
                if (sel_idx < 0) {
                    sel_idx = 0;
                    row.current_string = row.options[0].first;
                    // Match stock DropdownSetting (components.tsx:43-49): persist valid first option fallback.
                    if (row.kind == RowKind::PackageDropdown && !row.disabled) {
                        set_settings_package_value(settings_, row.package_id, row.setting_key, JsonValue(row.current_string));
                        pending_package_fallback_emit_ = true;
                    }
                }
                ::EnableWindow(cb, row.disabled ? FALSE : TRUE);
            }
            if (sel_idx >= 0) {
                ::SendMessageW(cb, CB_SETCURSEL, static_cast<WPARAM>(sel_idx), 0);
            }
            attach_combo_subclass(cb);
            apply_control_theme(cb, true);
            row.native_ctrl = cb;
            row.control_id = id;
        }
    };

    auto make_number_ctrl = [&](RowModel& row, int id) {
        if (!viewport_hwnd_) return;
        ScopedFlag guard(suppress_control_events_);
        HWND ed = ::CreateWindowExW(
            0,
            L"EDIT",
            L"",
            WS_CHILD | ES_AUTOHSCROLL,
            0, 0, dp(145, dpi_), dp(24, dpi_),
            viewport_hwnd_,
            reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)),
            hinstance_,
            nullptr
        );
        if (ed) {
            if (label_font_) {
                ::SendMessageW(ed, WM_SETFONT, reinterpret_cast<WPARAM>(label_font_), FALSE);
            }
            set_edit_utf8_caret_end(ed, format_number_clean(row.current_number, row.is_integer));
            ::SetWindowSubclass(ed, number_edit_proc, kNumberEditSubclass, reinterpret_cast<DWORD_PTR>(this));
            ::EnableWindow(ed, row.disabled ? FALSE : TRUE);
            apply_control_theme(ed, false);
            row.native_ctrl = ed;
            row.control_id = id;
        }
    };

    int next_ctrl_id = kCtrlIdBase;

    if (active_tab_ == SettingsModalTab::Appearance) {
        // Exact stock order & i18n keys from src/renderer/components/SettingsModal.tsx:45-234
        {
            RowModel r;
            r.kind = RowKind::AppearanceTheme;
            r.title = tr("settings.appearance.colorTheme.label", "Color Theme");
            r.description = tr("settings.appearance.colorTheme.description", "Choose the Theme for chaiNNer's appearance.");
            r.dropdown_small = true;
            r.current_string = normalize_theme_id(settings_.theme);
            for (const auto& opt : stock_theme_options()) {
                r.options.emplace_back(opt.value, tr(stock_theme_label_i18n_key(opt.value), opt.label));
            }
            make_dropdown_ctrl(r, next_ctrl_id++);
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceLanguage;
            r.title = tr("settings.appearance.language.label", "Language");
            r.description = tr("settings.appearance.language.description", "Choose the language for chaiNNer's interface.");
            r.dropdown_small = true;
            r.current_string = normalize_language_code(settings_.language);
            for (const auto& opt : stock_language_options()) {
                r.options.emplace_back(opt.value, opt.label);
            }
            make_dropdown_ctrl(r, next_ctrl_id++);
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceAnimateChain;
            r.title = tr("settings.appearance.chainAnimation.label", "Chain animation");
            r.description = tr("settings.appearance.chainAnimation.description", "Enable animations that show the processing state of the chain.");
            r.current_bool = settings_.animate_chain;
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceShowMinimap;
            r.title = tr("settings.appearance.minimap.label", "Minimap");
            r.description = tr("settings.appearance.minimap.description", "Enable a minimap of the current chain in the bottom right corner of the node editor.");
            r.current_bool = settings_.show_minimap;
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceSnapToGrid;
            r.title = tr("settings.appearance.snapToGrid.label", "Snap to grid");
            r.description = tr("settings.appearance.snapToGrid.description", "Enable node grid snapping.");
            r.current_bool = settings_.snap_to_grid;
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceSnapToGridAmount;
            r.title = tr("settings.appearance.snapToGridAmount.label", "Snap to grid amount");
            r.description = tr("settings.appearance.snapToGridAmount.description", "The amount to snap the grid to.");
            r.current_number = static_cast<double>(settings_.snap_to_grid_amount);
            r.min_number = 1.0;
            r.max_number = 45.0;
            r.is_integer = true;
            make_number_ctrl(r, next_ctrl_id++);
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AppearanceViewportExportPadding;
            r.title = tr("settings.appearance.viewportExportPadding.label", "Viewport PNG export padding");
            r.description = tr("settings.appearance.viewportExportPadding.description", "The amount of padding for the viewport PNG export.");
            r.current_number = static_cast<double>(settings_.viewport_export_padding);
            r.min_number = 0.0;
            r.max_number = 100.0;
            r.is_integer = true;
            make_number_ctrl(r, next_ctrl_id++);
            rows_.push_back(std::move(r));
        }
    } else if (active_tab_ == SettingsModalTab::Environment) {
        RowModel r;
        r.kind = RowKind::EnvironmentStartupTemplate;
        r.title = tr("settings.environment.startupTemplate.label", "Startup Template");
        r.description = tr("settings.environment.startupTemplate.description", "Set a chain template to use by default when chaiNNer starts up.");
        r.current_string = settings_.startup_template;
        const auto basename = utf8_to_wide(file_input_display_basename(r.current_string));
        r.control_id = next_ctrl_id++;
        r.native_ctrl = ::CreateWindowExW(0, L"EDIT", basename.c_str(),
            WS_CHILD | WS_TABSTOP | ES_READONLY | ES_AUTOHSCROLL,
            0, 0, 0, 0, viewport_hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(r.control_id)),
            hinstance_, nullptr);
        if (r.native_ctrl) {
            ::SendMessageW(r.native_ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(label_font_), FALSE);
            ::SendMessageW(r.native_ctrl, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
            ::SetWindowSubclass(r.native_ctrl, template_control_proc, kTemplateEditSubclass, reinterpret_cast<DWORD_PTR>(this));
            const auto name = utf8_to_wide(tr("settings.environment.startupTemplate.pickFile", "Pick startup template file"));
            accessibility::set_native_name(r.native_ctrl, name.c_str());
            apply_control_theme(r.native_ctrl, false);
        }
        const auto clear_name = utf8_to_wide(tr("settings.environment.startupTemplate.clear", "clear"));
        template_clear_hwnd_ = ::CreateWindowExW(0, L"BUTTON", clear_name.c_str(),
            WS_CHILD | WS_TABSTOP | BS_OWNERDRAW | BS_NOTIFY,
            0, 0, 0, 0, viewport_hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(next_ctrl_id++)),
            hinstance_, nullptr);
        if (template_clear_hwnd_) {
            ::SetWindowSubclass(template_clear_hwnd_, template_control_proc, kTemplateClearSubclass,
                reinterpret_cast<DWORD_PTR>(this));
        }
        rows_.push_back(std::move(r));
    } else if (active_tab_ == SettingsModalTab::Python) {
        const auto pkgs = packages_with_settings();
        if (pkgs.empty()) {
            RowModel r;
            r.kind = RowKind::InfoBanner;
            if (backend_lifecycle_ == BackendLifecycle::Starting
                || backend_lifecycle_ == BackendLifecycle::LoadingNodes) {
                r.title = tr("setup.loading", "Loading...");
                r.disabled = true;
            } else if (backend_lifecycle_ == BackendLifecycle::Ready) {
                r.title = tr("settings.noOptionsFound", "No options found.");
                r.disabled = true;
            } else {
                r.title = tr("settings.noOptionsFound", "No options found.");
                r.disabled = false;
            }
            rows_.push_back(std::move(r));
        } else {
            if (active_python_sub_tab_ >= pkgs.size()) {
                active_python_sub_tab_ = 0;
            }
            const PackageSettingsGroup& pkg = *pkgs[active_python_sub_tab_];
            for (const PackageSettingSchema& ps : pkg.settings) {
                const JsonValue* stored = get_settings_package_value(settings_, pkg.id, ps.key);
                RowModel r;
                r.title = ps.label;
                r.description = ps.description;
                r.disabled = ps.disabled || pkg.disabled;
                r.package_id = pkg.id;
                r.setting_key = ps.key;

                switch (ps.type) {
                    case PackageSettingType::Toggle:
                        r.kind = RowKind::PackageToggle;
                        r.current_bool = (stored && stored->is_bool())
                            ? stored->as_bool()
                            : ps.default_value.as_bool(false);
                        break;
                    case PackageSettingType::Dropdown:
                        r.kind = RowKind::PackageDropdown;
                        r.dropdown_small = ps.small_dropdown;
                        for (const auto& opt : ps.options) {
                            r.options.emplace_back(opt.value, opt.label);
                        }
                        if (stored && stored->is_string()) {
                            r.current_string = stored->as_string();
                        } else if (ps.default_value.is_string()) {
                            r.current_string = ps.default_value.as_string();
                        }
                        make_dropdown_ctrl(r, next_ctrl_id++);
                        break;
                    case PackageSettingType::Number:
                        r.kind = RowKind::PackageNumber;
                        r.min_number = ps.min_value;
                        r.max_number = ps.max_value;
                        r.is_integer = (std::trunc(ps.min_value) == ps.min_value
                            && std::trunc(ps.max_value) == ps.max_value
                            && std::trunc(ps.default_value.as_number(0.0)) == ps.default_value.as_number(0.0));
                        r.current_number = std::clamp(
                            (stored && stored->is_number() && std::isfinite(stored->as_number()))
                                ? stored->as_number()
                                : ps.default_value.as_number(ps.min_value),
                            ps.min_value,
                            ps.max_value
                        );
                        if (r.is_integer) {
                            r.current_number = std::clamp(std::round(r.current_number), ps.min_value, ps.max_value);
                        }
                        if (r.current_number == 0.0) r.current_number = 0.0;
                        make_number_ctrl(r, next_ctrl_id++);
                        break;
                    case PackageSettingType::Cache:
                        r.kind = RowKind::PackageCache;
                        r.cache_directory_key = ps.cache_directory;
                        if (stored && stored->is_string()) {
                            r.current_string = stored->as_string();
                        } else if (ps.default_value.is_string()) {
                            r.current_string = ps.default_value.as_string();
                        }
                        r.current_bool = !r.current_string.empty();
                        break;
                }
                rows_.push_back(std::move(r));
            }
        }
    } else if (active_tab_ == SettingsModalTab::Advanced) {
        // Exact stock i18n keys from src/renderer/components/SettingsModal.tsx:383-444 (Windows: !isMac)
        {
            RowModel r;
            r.kind = RowKind::AdvancedCheckUpdates;
            r.title = tr("settings.advanced.checkForUpdates.label", "Check for Update on Start-up");
            r.description = tr("settings.advanced.checkForUpdates.description", "Toggles checking for updates on start-up. An update is only announced: nothing is downloaded or installed.");
            r.current_bool = settings_.check_for_updates_on_startup;
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AdvancedHardwareAcceleration;
            r.title = tr("settings.advanced.hardwareAcceleration.label", "Enable Hardware Acceleration (requires restart)");
            r.description = tr("settings.advanced.hardwareAcceleration.description", "Enable GPU rendering for the GUI. Use with caution, as it may severely decrease GPU performance for image processing.");
            r.current_bool = settings_.hardware_acceleration;
            rows_.push_back(std::move(r));
        }
        {
            RowModel r;
            r.kind = RowKind::AdvancedAllowMultipleInstances;
            r.title = tr("settings.advanced.allowMultipleInstances.label", "Allow multiple concurrent instances");
            r.description = tr("settings.advanced.allowMultipleInstances.description", "Enable multiple concurrent instances of chaiNNer. This is not recommended, but if your chain is not using enough of your system resources, you might find this helpful for running things concurrently.");
            r.current_bool = settings_.allow_multiple_instances;
            rows_.push_back(std::move(r));
        }
    }

    {
        ScopedFlag guard(suppress_control_events_);
        static const bool native_buttons_ready = [] {
            const INITCOMMONCONTROLSEX controls{sizeof(INITCOMMONCONTROLSEX), ICC_STANDARD_CLASSES};
            return ::InitCommonControlsEx(&controls) != FALSE;
        }();
        for (auto& row : rows_) {
            if (!is_switch_kind(row.kind)) continue;
            const auto previous = std::ranges::find_if(retained_switches, [&](const RetainedSwitch& item) {
                return item.hwnd && item.kind == row.kind && item.package_id == row.package_id
                    && item.setting_key == row.setting_key;
            });
            if (previous != retained_switches.end()) {
                row.native_ctrl = std::exchange(previous->hwnd, nullptr);
                row.control_id = previous->control_id;
                row.switch_visual = std::move(previous->visual);
                if (row.title != previous->title) {
                    ::SetWindowTextW(row.native_ctrl, switch_control_title(row.title).c_str());
                }
            } else {
                if (!native_buttons_ready) continue;
                const int id = next_switch_control_id_++;
                HWND button = ::CreateWindowExW(0, L"BUTTON", switch_control_title(row.title).c_str(),
                    WS_CHILD | WS_TABSTOP | BS_CHECKBOX | BS_NOTIFY, 0, 0, 0, 0,
                    viewport_hwnd_, reinterpret_cast<HMENU>(static_cast<INT_PTR>(id)), hinstance_, nullptr);
                if (!button) continue;
                if (!::SetWindowSubclass(button, switch_control_proc, kSwitchControlSubclass,
                        reinterpret_cast<DWORD_PTR>(this))) {
                    ::DestroyWindow(button);
                    continue;
                }
                row.native_ctrl = button;
                row.control_id = id;
            }
            ::EnableWindow(row.native_ctrl, !row.disabled);
            sync_switch_check(row);
        }
        for (const auto& previous : retained_switches) {
            if (previous.hwnd) ::DestroyWindow(previous.hwnd);
        }
    }

    if (pending_package_fallback_emit_) {
        pending_package_fallback_emit_ = false;
        emit_settings_change();
    }
}

void SettingsDialog::layout_modal_and_viewport() {
    if (!modal_hwnd_ || !viewport_hwnd_) return;

    const SIZE size = extent(resting_modal_bounds_);
    const int cw = std::max(1L, size.cx);
    const int ch = std::max(1L, size.cy);

    const int header_h = dp(62, dpi_);
    const int tab_h = tab_bar_height(dpi_);
    const int footer_h = dp(72, dpi_);

    header_rect_ = {0, 0, cw, header_h};
    const int x_sz = dp(32, dpi_);
    const int x_right = cw - dp(12, dpi_);
    const int x_top = dp(8, dpi_);
    close_x_rect_ = {x_right - x_sz, x_top, x_right, x_top + x_sz};

    tab_bar_rect_ = {0, header_h, cw, header_h + tab_h};
    for (int i = 0; i < 4; ++i) {
        tab_rects_[i] = {::MulDiv(cw, i, 4), tab_bar_rect_.top,
            ::MulDiv(cw, i + 1, 4), tab_bar_rect_.bottom};
    }

    footer_rect_ = {0, std::max<LONG>(tab_bar_rect_.bottom, ch - footer_h), cw, ch};
    const int btn_h = dp(40, dpi_);
    const int btn_y = std::min(ch, static_cast<int>(footer_rect_.top) + dp(16, dpi_));
    const int btn_bottom = std::min(ch, btn_y + btn_h);
    int close_w = btn_h;
    int restart_w = btn_h;
    int clear_cache_btn_w = btn_h;
    if (HDC mdc = ::GetDC(modal_hwnd_)) {
        const HGDIOBJ old_f = ::SelectObject(mdc, footer_font_);
        const auto measure_text = [&](const std::string& s) {
            const std::wstring ws = utf8_to_wide(s);
            SIZE sz{};
            ::GetTextExtentPoint32W(mdc, ws.c_str(), static_cast<int>(ws.size()), &sz);
            return static_cast<int>(sz.cx);
        };
        close_w = std::max(btn_h, measure_text(tr("common.close", "Close")) + dp(32, dpi_));
        restart_w = std::max(btn_h, measure_text(tr("settings.restartChaiNNer", "Restart chaiNNer")) + dp(32, dpi_));
        clear_cache_btn_w = std::max(btn_h, measure_text(tr("settings.clearCache", "Clear Cache")) + dp(32, dpi_));
        ::SelectObject(mdc, old_f);
        ::ReleaseDC(modal_hwnd_, mdc);
    }
    const int right_pad = dp(36, dpi_);
    const int btn_gap = dp(kStackSpacingCss, dpi_);
    const int buttons_space = std::max(0, cw - right_pad - dp(24, dpi_) - btn_gap);
    close_w = std::min(close_w, buttons_space);
    restart_w = std::min(restart_w, buttons_space - close_w);
    close_btn_rect_ = {cw - right_pad - close_w, btn_y, cw - right_pad, btn_bottom};
    restart_btn_rect_ = {close_btn_rect_.left - btn_gap - restart_w, btn_y, close_btn_rect_.left - btn_gap, btn_bottom};

    viewport_rect_ = {0, tab_bar_rect_.bottom, cw, footer_rect_.top};
    position_viewport();

    // Stock TabPanels uses overflow-y: scroll, reserving the 9 CSS px gutter on every tab.
    scroll_track_ = viewport_bounds();
    const LONG gutter = css_border_pixels(kSettingsScrollbarGutterCss, dpi_);
    scroll_track_.left = std::max(scroll_track_.left, scroll_track_.right - gutter);
    const int vw = static_cast<int>(scroll_track_.left);

    content_left_ = std::min(dp(kSettingsContentPadCss, dpi_), std::max(0, (vw - 1) / 2));
    content_width_ = vw - 2 * content_left_;
    const int pad_x = content_left_;
    const int content_w = content_width_;
    const double scale = static_cast<double>(dpi_) / 96.0;
    const auto snap = [](double position) { return static_cast<int>(std::lround(position)); };
    double y = 16.0 * scale;

    // Optional Python package sub-tab strip at top of viewport content
    sub_tab_rects_.clear();
    sub_tab_bar_h_ = 0;
    const auto pkgs = (active_tab_ == SettingsModalTab::Python)
        ? packages_with_settings()
        : std::vector<const PackageSettingsGroup*>{};
    if (!pkgs.empty()) {
        HDC dc = ::GetDC(viewport_hwnd_);
        const HGDIOBJ old_font = dc && label_font_ ? ::SelectObject(dc, label_font_) : nullptr;
        std::vector<int> widths;
        widths.reserve(pkgs.size());
        for (const auto* pkg : pkgs) {
            widths.push_back(package_tab_chrome_width(dpi_) + tab_label_width(dc, package_tab_label(*pkg), dpi_));
        }
        const int available = std::max(1, content_w);
        const int strip_top = snap(y);
        int top = strip_top;
        for (size_t first = 0; first < pkgs.size();) {
            size_t past = first;
            int used = 0;
            int height = tab_bar_height(dpi_);
            while (past < widths.size() && widths[past] <= available - used) {
                used += widths[past++];
            }
            if (first == past) {
                // A label wider than a full row wraps within its own tab.
                const auto label = package_tab_label(*pkgs[first]);
                const auto lines = wrap_package_tab_label(dc, label, package_tab_label_limit(available, dpi_));
                height += dp(kLabelLineCss, dpi_) * (static_cast<int>(std::max<size_t>(1, lines.size())) - 1);
                widths[past++] = available;
                used = available;
            }
            const int count = static_cast<int>(past - first);
            const int room = available - used;
            int left = pad_x;
            for (int i = 0; i < count; ++i) {
                const int width = widths[first + i] + ::MulDiv(room, i + 1, count) - ::MulDiv(room, i, count);
                sub_tab_rects_.push_back({left, top, left + width, top + height});
                left += width;
            }
            top += height;
            first = past;
        }
        if (old_font) ::SelectObject(dc, old_font);
        if (dc) ::ReleaseDC(viewport_hwnd_, dc);
        sub_tab_bar_h_ = top - strip_top;
        y += sub_tab_bar_h_ + 16.0 * scale;
    }

    const double spacing = kStackSpacingCss * scale;
    const int divider_height = css_border_pixels(1, dpi_);

    for (size_t i = 0; i < rows_.size(); ++i) {
        RowModel& r = rows_[i];
        int ctrl_w = dp(52, dpi_);
        int ctrl_h = dp(32, dpi_);

        switch (r.kind) {
            case RowKind::AppearanceTheme:
            case RowKind::AppearanceLanguage:
            case RowKind::PackageDropdown:
                ctrl_w = measure_select_width(r, content_w);
                ctrl_h = dp(kSelectHeightCss, dpi_);
                break;
            case RowKind::AppearanceSnapToGridAmount:
            case RowKind::AppearanceViewportExportPadding:
            case RowKind::PackageNumber:
                ctrl_w = dp(171, dpi_);
                ctrl_h = dp(kNumberHeightCss, dpi_);
                break;
            case RowKind::AppearanceAnimateChain:
            case RowKind::AppearanceShowMinimap:
            case RowKind::AppearanceSnapToGrid:
            case RowKind::AdvancedCheckUpdates:
            case RowKind::AdvancedHardwareAcceleration:
            case RowKind::AdvancedAllowMultipleInstances:
            case RowKind::PackageToggle:
                ctrl_w = dp(kSwitchWidthCss, dpi_);
                ctrl_h = dp(kSwitchHeightCss, dpi_);
                break;
            case RowKind::EnvironmentStartupTemplate: {
                // Stock SettingContainer shrinks its full-width label and intrinsic control group
                // in proportion to their flex bases. The read-only input's base is value-independent.
                const double group_width = (kTemplateIntrinsicInputWidthCss + kStackSpacingCss
                    + kTemplateClearWidthCss) * scale;
                ctrl_w = snap(content_w * group_width / (content_w + group_width));
                ctrl_h = dp(kTemplateInputHeightCss, dpi_);
                break;
            }
            case RowKind::PackageCache:
                ctrl_w = clear_cache_btn_w + dp(8, dpi_) + dp(kSwitchWidthCss, dpi_);
                ctrl_h = btn_h;
                break;
            case RowKind::InfoBanner:
                ctrl_w = r.disabled ? 0 : dp(136, dpi_);
                ctrl_h = dp(34, dpi_);
                break;
        }

        r.divider_rect = {};
        if (i != 0u) {
            const int divider_y = snap(y + spacing);
            r.divider_rect = {pad_x, divider_y, pad_x + content_w, divider_y + divider_height};
            y += 2.0 * spacing + divider_height;
        }

        const int ctrl_right = pad_x + content_w;
        const int ctrl_left = ctrl_right - ctrl_w;
        const int text_w = std::max(0, ctrl_left - pad_x);
        const HDC text_dc = ::GetDC(viewport_hwnd_);
        r.title_lines = wrap_setting_text(text_dc, label_font_, r.title, text_w);
        r.description_lines = wrap_setting_text(text_dc, desc_font_, r.description, text_w);
        if (text_dc) ::ReleaseDC(viewport_hwnd_, text_dc);
        const double title_h = kLabelLineCss * scale * static_cast<double>(r.title_lines.size());
        const double desc_h = kDescriptionLineCss * scale * static_cast<double>(r.description_lines.size());
        const double label_gap = title_h > 0.0 && desc_h > 0.0 ? spacing : 0.0;
        const double text_h = title_h + label_gap + desc_h;
        const double row_h = std::max(static_cast<double>(ctrl_h), text_h);
        r.y0 = snap(y);
        r.y1 = snap(y + row_h);
        const double title_top = y + (row_h - text_h) / 2.0;
        const double desc_top = title_top + title_h + label_gap;
        r.title_rect = {pad_x, snap(title_top), ctrl_left, snap(title_top + title_h)};
        r.description_rect = {pad_x, snap(desc_top), ctrl_left, snap(desc_top + desc_h)};
        const int ctrl_top = snap(y + (row_h - ctrl_h) / 2.0);

        r.primary_rect = {ctrl_left, ctrl_top, ctrl_right, ctrl_top + ctrl_h};
        r.secondary_rect = {};
        r.tertiary_rect = {};

        if (r.kind == RowKind::AppearanceSnapToGridAmount
            || r.kind == RowKind::AppearanceViewportExportPadding
            || r.kind == RowKind::PackageNumber) {
            // The full-width NumberInputField lies under the 1 CSS px inset stepper group.
            const int inset = dp(1, dpi_);
            const int step_right = ctrl_right - inset;
            const int step_left = step_right - dp(kNumberStepperWidthCss, dpi_);
            const int step_top = ctrl_top + inset;
            const int step_bottom = ctrl_top + ctrl_h - inset;
            const int border = css_border_pixels(1, dpi_);
            // Equal flex contents, with a top border and negative margin on the lower stepper.
            const int step_mid = step_top + (step_bottom - step_top + inset - border) / 2;
            r.secondary_rect = {step_left, step_top, step_right, step_mid};
            r.tertiary_rect = {step_left, step_mid - inset, step_right, step_bottom};

            const int text_h = std::min(number_text_h_ + dp(2, dpi_), ctrl_h - border * 2);
            const int text_y = ctrl_top + (ctrl_h - text_h) / 2;
            r.number_edit_rect = {ctrl_left + border, text_y, step_left, text_y + text_h};
        } else if (r.kind == RowKind::EnvironmentStartupTemplate) {
            const int clr_sz = dp(kTemplateClearWidthCss, dpi_);
            const int gap_x = dp(kStackSpacingCss, dpi_);
            const int input_right = std::max(ctrl_left, ctrl_right - clr_sz - gap_x);
            r.primary_rect = {ctrl_left, ctrl_top, input_right, ctrl_top + ctrl_h};
            const int clr_y = ctrl_top + (ctrl_h - clr_sz) / 2;
            r.secondary_rect = {std::max(ctrl_left, ctrl_right - clr_sz), clr_y, ctrl_right, clr_y + clr_sz};
            const int border = css_border_pixels(1, dpi_);
            const int text_h = std::max(0, std::min(number_text_h_ + dp(2, dpi_), ctrl_h - border * 2));
            const int text_y = ctrl_top + (ctrl_h - text_h) / 2;
            const int text_left = std::min(input_right, ctrl_left + border + dp(kTemplateIconInsetCss, dpi_));
            r.template_edit_rect = {text_left, text_y,
                std::max(text_left, input_right - border - dp(kTemplateInputPadEndCss, dpi_)), text_y + text_h};
        } else if (r.kind == RowKind::PackageCache) {
            const int sw_w = dp(kSwitchWidthCss, dpi_);
            const int sw_h = dp(kSwitchHeightCss, dpi_);
            const int sw_y = ctrl_top + (ctrl_h - sw_h) / 2;
            const int gap_x = dp(8, dpi_);
            r.primary_rect = {ctrl_right - sw_w, sw_y, ctrl_right, sw_y + sw_h};
            r.secondary_rect = {ctrl_left, ctrl_top, ctrl_right - sw_w - gap_x, ctrl_top + ctrl_h};
        }

        y += row_h;
    }

    content_height_ = snap(y + 16.0 * scale);
    update_scrollbar();

    // Build deterministic focus order strictly inside the modal matching stock Chakra Modal/Tabs:
    // HeaderClose -> MainTabBar (roving selected tab) -> MainTabPanel (tabIndex=0) ->
    // [PythonSubTabBar -> PythonSubTabPanel] -> active tab controls -> FooterRestart -> FooterClose.
    focus_order_.clear();
    focus_order_.push_back({FocusKind::HeaderClose, -1, nullptr, 0, 0, true});
    focus_order_.push_back({FocusKind::MainTabBar, -1, nullptr, 0, 0, true});
    focus_order_.push_back({FocusKind::MainTabPanel, -1, nullptr, 0, 0, true});
    if (!sub_tab_rects_.empty()) {
        const auto& tab = sub_tab_rects_[std::min(active_python_sub_tab_, sub_tab_rects_.size() - 1u)];
        focus_order_.push_back({FocusKind::PythonSubTabBar, -1, nullptr, tab.top, tab.bottom, true});
        focus_order_.push_back({FocusKind::PythonSubTabPanel, -1, nullptr, 0, 0, true});
    }
    for (int i = 0; i < static_cast<int>(rows_.size()); ++i) {
        const RowModel& r = rows_[static_cast<size_t>(i)];
        switch (r.kind) {
            case RowKind::AppearanceTheme:
            case RowKind::AppearanceLanguage:
            case RowKind::PackageDropdown:
                if (r.native_ctrl) {
                    focus_order_.push_back({
                        FocusKind::NativeControl, i, r.native_ctrl, r.y0, r.y1, !r.disabled && !r.options.empty()
                    });
                }
                break;
            case RowKind::AppearanceSnapToGridAmount:
            case RowKind::AppearanceViewportExportPadding:
            case RowKind::PackageNumber:
                if (r.native_ctrl) {
                    focus_order_.push_back({
                        FocusKind::NativeControl, i, r.native_ctrl, r.y0, r.y1, !r.disabled
                    });
                }
                break;
            case RowKind::AppearanceAnimateChain:
            case RowKind::AppearanceShowMinimap:
            case RowKind::AppearanceSnapToGrid:
            case RowKind::AdvancedCheckUpdates:
            case RowKind::AdvancedHardwareAcceleration:
            case RowKind::AdvancedAllowMultipleInstances:
            case RowKind::PackageToggle:
                focus_order_.push_back({
                    FocusKind::RowToggle, i, r.native_ctrl, r.y0, r.y1, !r.disabled
                });
                break;
            case RowKind::EnvironmentStartupTemplate:
                if (r.native_ctrl && !::IsRectEmpty(&r.template_edit_rect)) {
                    focus_order_.push_back({FocusKind::NativeControl, i, r.native_ctrl, r.y0, r.y1, true});
                }
                if (template_clear_hwnd_ && !::IsRectEmpty(&r.secondary_rect)) {
                    focus_order_.push_back({FocusKind::RowTemplateClear, i, template_clear_hwnd_, r.y0, r.y1, true});
                }
                break;
            case RowKind::PackageCache:
                focus_order_.push_back({FocusKind::RowCacheClear, i, nullptr, r.y0, r.y1, !r.disabled && r.current_bool});
                focus_order_.push_back({FocusKind::RowToggle, i, r.native_ctrl, r.y0, r.y1, !r.disabled});
                break;
            case RowKind::InfoBanner:
                if (!r.disabled) {
                    focus_order_.push_back({FocusKind::RowStartBackend, i, nullptr, r.y0, r.y1, true});
                }
                break;
        }
    }
    focus_order_.push_back({FocusKind::FooterRestart, -1, nullptr, 0, 0, !::IsRectEmpty(&restart_btn_rect_)});
    focus_order_.push_back({FocusKind::FooterClose, -1, nullptr, 0, 0, !::IsRectEmpty(&close_btn_rect_)});

    if (focused_index_ >= static_cast<int>(focus_order_.size())) {
        focused_index_ = -1;
    }

    // Place and show the native controls at their final bounds, with fresh metrics.
    place_scrolled_controls();
    refresh_anchored_windows();
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::bind_scroll_accessibility() {
    accessibility::Callbacks callbacks;
    callbacks.describe = [this](const accessibility::Key& key) -> std::optional<accessibility::Element> {
        if (key.kind != 0u || !viewport_hwnd_) return std::nullopt;
        accessibility::Element pane;
        pane.type = UIA_PaneControlTypeId;
        pane.name = utf8_to_wide(tr("settings.title", "Settings"));
        pane.automation_id = L"SettingsViewport";
        pane.enabled = !closing() && !in_child_file_dialog_ && ::IsWindowEnabled(modal_hwnd_) != FALSE;
        pane.offscreen = ::IsWindowVisible(viewport_hwnd_) == FALSE;
        ::GetClientRect(viewport_hwnd_, &pane.bounds);
        const auto visible = viewport_bounds().bottom;
        if (max_scroll_y_ > 0 && visible > 0) {
            pane.patterns = accessibility::Scroll;
            pane.scroll_percent = 100.0 * scroll_y_ / max_scroll_y_;
            pane.scroll_view_size = 100.0 * visible / (visible + max_scroll_y_);
        }
        return pane;
    };
    callbacks.act = [this](const accessibility::Key&, const accessibility::Action& action) {
        if (closing()) return;
        if (action.command == accessibility::Command::ScrollTo) {
            set_scroll_y(static_cast<int>(std::lround(max_scroll_y_ * action.amount / 100.0)));
        } else if (action.command == accessibility::Command::ScrollBy) {
            // The existing Scroll provider uses +/-3 for large steps. Chromium's large
            // step is a viewport; its small step is 40 device-independent pixels.
            const int page = static_cast<int>(scroll_track_.bottom - scroll_track_.top);
            const int step = std::abs(action.amount) > 1.0 ? page : dp(40, query_dpi(viewport_hwnd_));
            set_scroll_y(scroll_y_ + (action.amount < 0.0 ? -step : step));
        }
    };
    scroll_accessibility_.bind_host_scroll(viewport_hwnd_, std::move(callbacks));
}

void SettingsDialog::update_scrollbar() {
    stop_scrollbar_gesture();
    wheel_scroll_.cancel();
    const int visible = static_cast<int>(scroll_track_.bottom - scroll_track_.top);
    max_scroll_y_ = std::max(0, content_height_ - visible);
    // The outer TabPanels scroller is shared across tabs. Only its range changes.
    scroll_y_ = std::clamp(scroll_y_, 0, max_scroll_y_);
    scroll_thumb_length_ = 0;
    if (visible > 0 && max_scroll_y_ > 0) {
        const int minimum = std::max(1, ::GetSystemMetricsForDpi(SM_CYVTHUMB, dpi_));
        scroll_thumb_length_ = std::min(visible, std::max(minimum, ::MulDiv(visible, visible, content_height_)));
    }
}

RECT SettingsDialog::scrollbar_thumb() const noexcept {
    if (scroll_thumb_length_ == 0) return {};
    const int travel = static_cast<int>(scroll_track_.bottom - scroll_track_.top) - scroll_thumb_length_;
    const auto offset = static_cast<int>(static_cast<int64_t>(travel) * scroll_y_ / max_scroll_y_);
    const int top = static_cast<int>(scroll_track_.top) + (travel > 0 && scroll_y_ > 0 ? std::max(1, offset) : 0);
    return {scroll_track_.left, top, scroll_track_.right, top + scroll_thumb_length_};
}

int SettingsDialog::scrollbar_page_direction(POINT point) const noexcept {
    if (scroll_thumb_length_ == 0 || !::PtInRect(&scroll_track_, point)) return 0;
    const RECT thumb = scrollbar_thumb();
    if (point.y < thumb.top) return -1;
    return point.y >= thumb.bottom ? 1 : 0;
}

bool SettingsDialog::begin_scrollbar_gesture(POINT point, bool center_thumb) {
    if (!::PtInRect(&scroll_track_, point)) return false;
    stop_number_spinner();
    wheel_scroll_.cancel();
    clear_viewport_hover();
    if (scroll_thumb_length_ == 0) return true;

    const RECT thumb = scrollbar_thumb();
    const bool on_thumb = ::PtInRect(&thumb, point);
    ::SetCapture(viewport_hwnd_);
    const bool captured = ::GetCapture() == viewport_hwnd_;
    if (on_thumb || center_thumb) {
        scroll_thumb_grab_ = on_thumb ? static_cast<int>(point.y - thumb.top) : scroll_thumb_length_ / 2;
        if (!on_thumb) move_scrollbar_thumb(static_cast<int>(point.y));
    } else {
        scroll_page_direction_ = scrollbar_page_direction(point);
        page_scrollbar();
        if (captured) update_scrollbar_page_timer(point, kScrollbarPageInitialDelayMs);
    }
    if (!captured) stop_scrollbar_gesture();
    return true;
}

void SettingsDialog::move_scrollbar_thumb(int pointer_y) {
    const int travel = static_cast<int>(scroll_track_.bottom - scroll_track_.top) - scroll_thumb_length_;
    if (scroll_thumb_length_ == 0 || travel <= 0) return;
    const int top = std::clamp(pointer_y - scroll_thumb_grab_ - static_cast<int>(scroll_track_.top), 0, travel);
    const RECT thumb = scrollbar_thumb();
    if (top == thumb.top - scroll_track_.top) return;
    // Choose an integral scroll offset whose projected thumb stays under the grabbed point.
    const auto next = static_cast<int>((static_cast<int64_t>(top) * max_scroll_y_ + travel - 1) / travel);
    if (next != scroll_y_) set_scroll_y(next);
}

void SettingsDialog::page_scrollbar() {
    // Chromium's Windows page step is 7/8 of the visible scrollport.
    const int page = std::max(1, static_cast<int>(scroll_track_.bottom - scroll_track_.top) * 7 / 8);
    const int next = std::clamp(scroll_y_ + scroll_page_direction_ * page, 0, max_scroll_y_);
    if (next != scroll_y_) set_scroll_y(next);
}

void SettingsDialog::update_scrollbar_page_timer(POINT point, UINT delay) noexcept {
    const bool repeat = scroll_page_direction_ != 0 && scrollbar_page_direction(point) == scroll_page_direction_;
    if (repeat == scroll_page_timer_armed_) return;
    if (repeat) {
        scroll_page_timer_armed_ = ::SetTimer(viewport_hwnd_, kTimerScrollbarPage, delay, nullptr) != 0;
    } else {
        ::KillTimer(viewport_hwnd_, kTimerScrollbarPage);
        scroll_page_timer_armed_ = false;
    }
}

void SettingsDialog::stop_scrollbar_gesture() noexcept {
    const bool had_capture = scroll_thumb_grab_ >= 0 || scroll_page_direction_ != 0;
    if (scroll_page_timer_armed_) ::KillTimer(viewport_hwnd_, kTimerScrollbarPage);
    scroll_page_timer_armed_ = false;
    scroll_page_direction_ = 0;
    scroll_thumb_grab_ = -1;
    if (had_capture && ::GetCapture() == viewport_hwnd_) ::ReleaseCapture();
}

void SettingsDialog::set_scroll_y(int next_y) {
    wheel_scroll_.cancel();
    apply_scroll_y(next_y);
}

void SettingsDialog::apply_scroll_y(int next_y) {
    const int previous_scroll_y = scroll_y_;
    scroll_y_ = std::clamp(next_y, 0, max_scroll_y_);
    if (!viewport_hwnd_) return;
    place_scrolled_controls(previous_scroll_y);
    refresh_anchored_windows();
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

bool SettingsDialog::place_scrolled_controls(std::optional<int> previous_scroll_y) noexcept {
    if (!viewport_hwnd_) return false;
    const bool scrolling = previous_scroll_y.has_value();
    const bool has_template_clear = template_clear_hwnd_ && !rows_.empty();
    int native_count = has_template_clear ? 1 : 0;
    for (const auto& r : rows_) {
        if (r.native_ctrl) ++native_count;
    }
    const auto is_combo = [](const RowModel& row) {
        return row.kind == RowKind::AppearanceTheme || row.kind == RowKind::AppearanceLanguage
            || row.kind == RowKind::PackageDropdown;
    };
    const auto scrolled_bounds = [&](RECT rect, int scroll) {
        ::OffsetRect(&rect, 0, -scroll);
        return rect;
    };
    if (native_count > 0) {
        const auto place_controls = [&](const auto& place) {
            const auto place_rect = [&](HWND child, RECT rect, bool show) {
                UINT flags = SWP_NOZORDER | SWP_NOACTIVATE;
                const bool visible_style = (::GetWindowLongPtrW(child, GWL_STYLE) & WS_VISIBLE) != 0;
                if (show != visible_style) flags |= show ? SWP_SHOWWINDOW : SWP_HIDEWINDOW;
                const RECT displayed = scrolled_bounds(rect, scroll_y_);
                const auto size = extent(displayed);
                if (scrolling && !(flags & SWP_SHOWWINDOW)) flags |= SWP_NOSIZE;
                place(child, displayed.left, displayed.top,
                    std::max(1L, size.cx), std::max(1L, size.cy), flags);
            };
            for (const auto& r : rows_) {
                if (!r.native_ctrl) continue;
                const bool combo = is_combo(r);
                const bool is_template = r.kind == RowKind::EnvironmentStartupTemplate;
                RECT rect = combo || is_switch_kind(r.kind) ? r.primary_rect
                    : is_template ? r.template_edit_rect : r.number_edit_rect;
                if (combo) rect.bottom = rect.top + dp(240, dpi_);
                place_rect(r.native_ctrl, rect, !is_template || !::IsRectEmpty(&rect));
            }
            if (has_template_clear) {
                const auto& rect = rows_.front().secondary_rect;
                place_rect(template_clear_hwnd_, rect, !::IsRectEmpty(&rect));
            }
        };

        HDWP hdwp = ::BeginDeferWindowPos(native_count);
        place_controls([&](HWND child, int x, int y, int w, int h, UINT flags) {
            if (hdwp) {
                hdwp = ::DeferWindowPos(hdwp, child, nullptr, x, y, w, h, flags);
            }
        });
        // A failed batch can discard positions queued before the failure. Replay every child.
        if (!hdwp || !::EndDeferWindowPos(hdwp)) {
            bool placed = true;
            place_controls([&](HWND child, int x, int y, int w, int h, UINT flags) {
                placed = (::SetWindowPos(child, nullptr, x, y, w, h, flags) != FALSE) && placed;
            });
            if (!placed) return false;
        }
    }

    if (scrolling) return true;

    for (const auto& r : rows_) {
        if (!r.native_ctrl || is_switch_kind(r.kind)) continue;
        if (reinterpret_cast<HFONT>(::SendMessageW(r.native_ctrl, WM_GETFONT, 0, 0)) != label_font_) {
            ::SendMessageW(r.native_ctrl, WM_SETFONT, reinterpret_cast<WPARAM>(label_font_), FALSE);
        }
        if (is_combo(r)) {
            const auto field = scrolled_bounds(r.primary_rect, scroll_y_);
            const LONG option_height = dp(kSelectOptionHeightCss, dpi_);
            if (::SendMessageW(r.native_ctrl, CB_GETITEMHEIGHT, 0, 0) != option_height) {
                ::SendMessageW(r.native_ctrl, CB_SETITEMHEIGHT, 0, option_height);
            }
            sync_closed_select_height(r.native_ctrl, static_cast<int>(field.bottom - field.top));
        } else {
            const bool number = r.kind != RowKind::EnvironmentStartupTemplate;
            const int left = number ? dp(kNumberPaddingStartCss, dpi_) : 0;
            const int right = number ? std::max(0, dp(kNumberPaddingEndCss, dpi_) + css_border_pixels(1, dpi_)
                - static_cast<int>(r.primary_rect.right - r.number_edit_rect.right)) : 0;
            const auto packed = MAKELPARAM(left, right);
            if (::SendMessageW(r.native_ctrl, EM_GETMARGINS, 0, 0) != packed) {
                ::SendMessageW(r.native_ctrl, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, packed);
            }
        }
    }
    return true;
}

void SettingsDialog::refresh_anchored_windows() {
    refresh_template_hint();
    reposition_inline_dropdown_popup(select_popup_);
}

void SettingsDialog::ensure_content_range_visible(int y0, int y1) {
    if (!viewport_hwnd_) return;
    wheel_scroll_.cancel();
    const int vh = viewport_bounds().bottom;
    const int margin = dp(12, dpi_);
    if (y0 - margin < scroll_y_) {
        apply_scroll_y(y0 - margin);
    } else if (y1 + margin > scroll_y_ + vh) {
        apply_scroll_y(y1 + margin - vh);
    }
}

void SettingsDialog::reveal_python_tab_header() {
    if (sub_tab_rects_.empty()) return;
    wheel_scroll_.cancel();
    const auto& tab = sub_tab_rects_[std::min(active_python_sub_tab_, sub_tab_rects_.size() - 1u)];
    const int top = static_cast<int>(tab.top);
    const int bottom = static_cast<int>(tab.bottom);
    const int visible = static_cast<int>(scroll_track_.bottom - scroll_track_.top);
    const int view_bottom = scroll_y_ + visible;
    // Blink leaves a visible focus target in place, centers a hidden target,
    // and uses the closest edge for a partially visible target.
    if ((top >= scroll_y_ && bottom <= view_bottom) || (top <= scroll_y_ && bottom >= view_bottom)) return;
    if (bottom <= scroll_y_ || top >= view_bottom) {
        apply_scroll_y(static_cast<int>(std::lround((top + bottom - visible) / 2.0)));
        return;
    }
    const int height = bottom - top;
    const bool align_bottom = (bottom > view_bottom && height < visible)
        || (bottom < view_bottom && height > visible);
    apply_scroll_y(align_bottom ? bottom - visible : top);
}

void SettingsDialog::draw_tab_contents(
    HDC hdc, const RECT& tab, std::string_view icon, std::wstring_view label, COLORREF ink, bool full_label
) {
    const int tab_w = static_cast<int>(tab.right - tab.left);
    if (tab_w <= 0) return;

    // Chakra Tab padding and its centred HStack of a 1em icon and a label.
    const int icon_size = std::min(tab_w, dp(kLabelFontCss, dpi_));
    const int gap = dp(kStackSpacingCss, dpi_);
    const int max_label_w = full_label ? package_tab_label_limit(tab_w, dpi_)
        : std::max(0, tab_w - 2 * dp(kTabHorizontalPadCss, dpi_) - icon_size - gap);
    const int measured = tab_label_width(hdc, label, dpi_);
    int label_w = std::min(max_label_w, measured);
    std::vector<std::wstring_view> lines;
    if (full_label && measured > max_label_w) {
        lines = wrap_package_tab_label(hdc, label, max_label_w);
        label_w = 0;
        for (const auto line : lines) {
            label_w = std::max(label_w, std::min(max_label_w, tab_label_width(hdc, line, dpi_)));
        }
    }
    const int used_gap = label_w > 0 ? gap : 0;
    const int left = tab.left + (tab_w - icon_size - used_gap - label_w) / 2;
    const int title_top = tab.top + dp(kStackSpacingCss, dpi_);
    const int line_height = dp(kLabelLineCss, dpi_);
    const int title_bottom = tab.top + dp(kStackSpacingCss + kLabelLineCss, dpi_)
        + line_height * (static_cast<int>(std::max<size_t>(1, lines.size())) - 1);
    const int icon_top = title_top + (title_bottom - title_top - icon_size) / 2;
    RECT icon_rect{left, icon_top, left + icon_size, icon_top + icon_size};

    ::SetTextColor(hdc, ink);
    if (const auto mask = resolve_ui_icon_mask(icon_masks_, icon); !mask.empty()) {
        icon_painter_.paint(hdc, mask, icon_rect, ink);
    } else if (!icon.empty() && utf8_next_cluster_boundary(icon, 0u) == icon.size()) {
        const std::wstring glyph = utf8_to_wide(icon);
        const HGDIOBJ old_font = tab_glyph_font_ ? ::SelectObject(hdc, tab_glyph_font_) : nullptr;
        ::DrawTextW(hdc, glyph.c_str(), static_cast<int>(glyph.size()), &icon_rect,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        if (old_font) ::SelectObject(hdc, old_font);
    } else {
        icon_painter_.paint(hdc, resolve_ui_icon_mask(icon_masks_, "BsQuestionDiamond"),
            icon_rect, to_colorref(theme_.shade_500));
    }

    if (label_w > 0) {
        const int label_left = left + icon_size + used_gap;
        const UINT flags = DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX | (full_label ? 0 : DT_END_ELLIPSIS);
        if (lines.empty()) {
            RECT title{label_left, title_top, label_left + label_w, title_bottom};
            ::DrawTextW(hdc, label.data(), static_cast<int>(label.size()), &title, flags);
        } else {
            RECT title{label_left, title_top, label_left + label_w, title_top + line_height};
            for (const auto line : lines) {
                ::DrawTextW(hdc, line.data(), static_cast<int>(line.size()), &title, flags);
                ::OffsetRect(&title, 0, line_height);
            }
        }
    }
}

COLORREF SettingsDialog::paint_tab_background(
    HDC hdc, const RECT& tab, TabVisual& visual, bool selected, bool pressed, bool focused,
    AnimationClock::time_point now
) {
    float selection = visual.selection.update(selected, kTabTransitionMs, now);
    float press = visual.press.update(pressed, kTabTransitionMs, now);
    visual.focus.update(focused, kTabTransitionMs, now);
    if (visual.active() && !tab_animation_tick_.active()
        && !tab_animation_tick_.start(modal_hwnd_, kTimerTabAnimation)) {
        visual.selection.finish();
        visual.press.finish();
        visual.focus.finish();
        selection = selected ? 1.0f : 0.0f;
        press = pressed ? 1.0f : 0.0f;
    }

    const auto base = theme_.chain_editor_bg;
    const auto active_bg = theme_.is_light ? theme_.shade_200 : kChakraWhite;
    const float active_alpha = press * (theme_.is_light ? 1.0f : 0.16f);
    const auto background = blend_rgb(base, active_bg, active_alpha);
    if (active_alpha > 0.0f) fill_rect_solid(hdc, tab, to_colorref(background));

    // The selected tab's border follows its animating currentColor as its own alpha changes.
    const auto resting_ink = theme_.is_light ? kChakraLightText : kChakraWhite;
    const auto selected_ink = theme_.is_light ? theme_.accent_hover : theme_.accent;
    const float ink_alpha = selection + (1.0f - selection) * (theme_.is_light ? 1.0f : 0.92f);
    const auto ink = blend_rgb(resting_ink, selected_ink, selection / ink_alpha);
    if (selection > 0.0f || active_alpha > 0.0f) {
        RECT border = tab;
        border.top = border.bottom - css_border_pixels(2, dpi_);
        const auto underneath = blend_rgb(settings_tab_baseline(theme_), active_bg, active_alpha);
        fill_rect_solid(hdc, border, blend_colorref(underneath, ink, selection * ink_alpha));
    }
    return blend_colorref(background, ink, ink_alpha);
}

void SettingsDialog::paint_modal(HDC hdc) {
    const SIZE size = extent(resting_modal_bounds_);
    const RECT rc{0, 0, size.cx, size.cy};
    RECT client{};
    ::GetClientRect(modal_hwnd_, &client);
    const ModalPaintBuffer buffer(hdc, client);
    const HDC mem = buffer.dc();
    if (!mem) return;

    const COLORREF bg_col = to_colorref(theme_.chain_editor_bg);
    const COLORREF fg_col = settings_text_color(theme_);
    const COLORREF muted_col = to_colorref(theme_.fg_300);
    const auto button_state = [&](ModalPart part) -> size_t {
        if (hover_modal_part_ != part) return 0u;
        return pressed_modal_part_ == part ? 2u : 1u;
    };

    fill_rect_solid(mem, rc, bg_col);
    ::SetBkMode(mem, TRANSPARENT);
    const auto* focus = visible_focus_entry();

    // 1. Modal Header ("Settings" + X close button)
    {
        const std::wstring wtitle = utf8_to_wide(tr("settings.title", "Settings"));
        HGDIOBJ old_f = ::SelectObject(mem, title_font_);
        ::SetTextColor(mem, fg_col);
        RECT title_rc{dp(24, dpi_), header_rect_.top + dp(16, dpi_),
            close_x_rect_.left - dp(12, dpi_), header_rect_.top + dp(46, dpi_)};
        ::DrawTextW(mem, wtitle.c_str(), static_cast<int>(wtitle.size()), &title_rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
        ::SelectObject(mem, old_f);

        const bool x_focused = focus && focus->kind == FocusKind::HeaderClose;
        // Chakra CloseButton uses the .100 and .200 alpha tokens on hover and press.
        constexpr float x_alpha[]{0.0f, 0.06f, 0.08f};
        const RgbaColor contrast = theme_.is_light ? RgbaColor{0.0f, 0.0f, 0.0f, 1.0f}
            : RgbaColor{1.0f, 1.0f, 1.0f, 1.0f};
        const auto x_fill = blend_colorref(theme_.chain_editor_bg, contrast, x_alpha[button_state(ModalPart::HeaderClose)]);
        draw_settings_button_background(mem, close_x_rect_, x_fill, theme_.chain_editor_bg, x_focused, dpi_);
        const int x_size = dp(12, dpi_); // CloseButton size md uses fontSize xs and a 1em icon.
        const LONG x = close_x_rect_.left + (close_x_rect_.right - close_x_rect_.left - x_size) / 2;
        const LONG y = close_x_rect_.top + (close_x_rect_.bottom - close_x_rect_.top - x_size) / 2;
        const COLORREF x_ink = theme_.is_light ? fg_col : RGB(255, 255, 255);
        const BYTE x_opacity = theme_.is_light ? BYTE{255u} : BYTE{235u};
        icon_painter_.paint(mem, resolve_ui_icon_mask(icon_masks_, "CloseIcon"), {x, y, x + x_size, y + x_size},
            x_ink, x_opacity);
    }

    // 2. Fitted 4-Tab TabList (Appearance | Environment | Python | Advanced)
    {
        const std::wstring tab_labels[4] = {
            utf8_to_wide(tr("settings.tabs.appearance", "Appearance")),
            utf8_to_wide(tr("settings.tabs.environment", "Environment")),
            utf8_to_wide(tr("settings.tabs.python", "Python")),
            utf8_to_wide(tr("settings.tabs.advanced", "Advanced")),
        };
        const bool tab_bar_focused = focus && focus->kind == FocusKind::MainTabBar;
        const bool keyboard_pressed = tab_bar_focused && space_pressed_focus_ == focused_index_;
        const auto now = AnimationClock::now();

        const int underline = css_border_pixels(2, dpi_);
        RECT base_div{tab_bar_rect_.left, tab_bar_rect_.bottom - underline, tab_bar_rect_.right, tab_bar_rect_.bottom};
        fill_rect_solid(mem, base_div, to_colorref(settings_tab_baseline(theme_)));

        HGDIOBJ old_f = ::SelectObject(mem, label_font_);
        for (int i = 0; i < 4; ++i) {
            const bool active = (static_cast<int>(active_tab_) == i);
            const RECT& tab_rc = tab_rects_[i];
            const COLORREF col = paint_tab_background(mem, tab_rc, main_tab_visuals_[i], active,
                pressed_modal_part_ == modal_tab_part(i) || (active && keyboard_pressed),
                active && tab_bar_focused, now);
            draw_tab_contents(mem, tab_rc, kSettingsTabIcons[i], tab_labels[i], col);
        }
        ::SelectObject(mem, old_f);
        for (size_t i = 0; i < main_tab_visuals_.size(); ++i) {
            draw_tab_focus_shadow(mem, tab_rects_[i], main_tab_visuals_[i].focus.value(now), dpi_);
        }
    }

    // 3. Modal Footer (optional status + Restart chaiNNer + Close)
    {
        if (!footer_status_.empty()) {
            HGDIOBJ old_f = ::SelectObject(mem, desc_font_);
            ::SetTextColor(mem, muted_col);
            RECT sr{dp(24, dpi_), footer_rect_.top, restart_btn_rect_.left - dp(12, dpi_), footer_rect_.bottom};
            const std::wstring ws = utf8_to_wide(footer_status_);
            ::DrawTextW(mem, ws.c_str(), static_cast<int>(ws.size()), &sr, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            ::SelectObject(mem, old_f);
        }

        const bool restart_focused = focus && focus->kind == FocusKind::FooterRestart;
        const bool close_focused = focus && focus->kind == FocusKind::FooterClose;

        // Ghost button: "Restart chaiNNer"
        const size_t restart_state = button_state(ModalPart::FooterRestart);
        constexpr float ghost_alpha[]{0.0f, 0.08f, 0.16f};
        const RgbaColor white{1.0f, 1.0f, 1.0f, 1.0f};
        const COLORREF light_ghost[]{bg_col, to_colorref(theme_.shade_100), to_colorref(theme_.shade_200)};
        const COLORREF restart_fill = theme_.is_light ? light_ghost[restart_state]
            : blend_colorref(theme_.chain_editor_bg, white, ghost_alpha[restart_state]);
        draw_settings_button_background(mem, restart_btn_rect_, restart_fill, theme_.chain_editor_bg, restart_focused, dpi_);
        {
            const std::wstring wrestart = utf8_to_wide(tr("settings.restartChaiNNer", "Restart chaiNNer"));
            HGDIOBJ old_f = ::SelectObject(mem, footer_font_);
            const COLORREF ink = theme_.is_light ? to_colorref(theme_.shade_800)
                : blend_colorref(theme_.chain_editor_bg, white, 0.92f + 0.08f * ghost_alpha[restart_state]);
            ::SetTextColor(mem, ink);
            RECT rrc = restart_btn_rect_;
            ::DrawTextW(mem, wrestart.c_str(), static_cast<int>(wrestart.size()), &rrc, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            ::SelectObject(mem, old_f);
        }
        // Chakra solid blue uses 500/600/700 in light mode and 200/300/400 in dark.
        constexpr COLORREF blue_light[]{RGB(49, 130, 206), RGB(43, 108, 176), RGB(44, 82, 130)};
        constexpr COLORREF blue_dark[]{RGB(144, 205, 244), RGB(99, 179, 237), RGB(66, 153, 225)};
        const size_t close_state = button_state(ModalPart::FooterClose);
        const COLORREF close_fill = theme_.is_light ? blue_light[close_state] : blue_dark[close_state];
        draw_settings_button_background(mem, close_btn_rect_, close_fill, theme_.chain_editor_bg, close_focused, dpi_);
        {
            const std::wstring wclose = utf8_to_wide(tr("common.close", "Close"));
            HGDIOBJ old_f = ::SelectObject(mem, footer_font_);
            ::SetTextColor(mem, theme_.is_light ? RGB(255, 255, 255) : to_colorref(theme_.shade_800));
            RECT crc_btn = close_btn_rect_;
            ::DrawTextW(mem, wclose.c_str(), static_cast<int>(wclose.size()), &crc_btn, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            ::SelectObject(mem, old_f);
        }
    }

    buffer.present();
}

void SettingsDialog::paint_viewport(HDC hdc) {
    const RECT rc = viewport_bounds();
    const int vh = std::max(1, static_cast<int>(rc.bottom - rc.top));

    RECT client{};
    ::GetClientRect(viewport_hwnd_, &client);
    const ModalPaintBuffer buffer(hdc, client);
    const HDC mem = buffer.dc();
    if (!mem) return;
    const RECT& dirty = buffer.dirty();

    const COLORREF bg_col = to_colorref(theme_.chain_editor_bg);
    const COLORREF caption_col = settings_text_color(theme_);
    const COLORREF muted_col = to_colorref(theme_.fg_300);
    const COLORREF div_col = to_colorref(theme_.divider);
    const COLORREF accent_col = to_colorref(theme_.accent);
    const COLORREF accent_hov = to_colorref(theme_.accent_hover);
    const COLORREF accent_fg = to_colorref(theme_.accent_fg);
    fill_rect_solid(mem, rc, bg_col);
    ::SetBkMode(mem, TRANSPARENT);
    const auto* focus = visible_focus_entry();

    const int pad_x = content_left_;
    const int content_right = static_cast<int>(scroll_track_.left);
    const int content_w = content_width_;

    // 1. Optional Python package sub-tab bar
    const int shadow_pad = dp(kTabFocusSpreadCss, dpi_);
    if (!sub_tab_rects_.empty() && sub_tab_rects_.front().top - scroll_y_ - shadow_pad < dirty.bottom
        && sub_tab_rects_.back().bottom - scroll_y_ + shadow_pad > dirty.top) {
        const auto pkgs = packages_with_settings();
        const bool sub_focused = focus && focus->kind == FocusKind::PythonSubTabBar;
        const bool keyboard_pressed = sub_focused && space_pressed_focus_ == focused_index_;
        const auto now = AnimationClock::now();
        if (python_tab_visuals_.size() != sub_tab_rects_.size()) {
            python_tab_visuals_.assign(sub_tab_rects_.size(), TabVisual{});
            if (active_python_sub_tab_ < python_tab_visuals_.size()) {
                python_tab_visuals_[active_python_sub_tab_].selection = ToggleTransition(true);
            }
        }
        const int underline = css_border_pixels(2, dpi_);
        const COLORREF tab_baseline = to_colorref(settings_tab_baseline(theme_));
        for (size_t i = 0; i < sub_tab_rects_.size(); ++i) {
            const LONG bottom = sub_tab_rects_[i].bottom;
            if (i > 0 && bottom == sub_tab_rects_[i - 1].bottom) continue;
            const LONG bar_bot = bottom - scroll_y_;
            fill_rect_solid(mem, {pad_x, bar_bot - underline, pad_x + content_w, bar_bot}, tab_baseline);
        }

        HGDIOBJ old_f = ::SelectObject(mem, label_font_);
        for (size_t i = 0; i < sub_tab_rects_.size() && i < pkgs.size(); ++i) {
            RECT tr = sub_tab_rects_[i];
            ::OffsetRect(&tr, 0, -scroll_y_);
            const bool active = i == active_python_sub_tab_;
            const COLORREF col = paint_tab_background(mem, tr, python_tab_visuals_[i], active,
                pressed_python_tab_ == static_cast<int>(i) || (active && keyboard_pressed),
                active && sub_focused, now);
            draw_tab_contents(mem, tr, pkgs[i]->icon, package_tab_label(*pkgs[i]), col, true);
        }
        ::SelectObject(mem, old_f);
        for (size_t i = 0; i < sub_tab_rects_.size(); ++i) {
            RECT tr = sub_tab_rects_[i];
            ::OffsetRect(&tr, 0, -scroll_y_);
            draw_tab_focus_shadow(mem, tr, python_tab_visuals_[i].focus.value(now), dpi_);
        }
    }

    // 2. Setting rows (SettingContainer + StackDivider + custom widgets)
    auto is_focused_item = [&](FocusKind fk, int row_idx) noexcept -> bool {
        if (!keyboard_focus_visible_ && fk != FocusKind::NativeControl) return false;
        if (focused_index_ < 0 || focused_index_ >= static_cast<int>(focus_order_.size())) return false;
        const auto& fe = focus_order_[static_cast<size_t>(focused_index_)];
        return fe.kind == fk && fe.row_index == row_idx;
    };

    std::optional<SwitchPaintTile> switch_tile;
    const auto switch_now = AnimationClock::now();
    auto draw_switch = [&](RowModel& row, const RECT& rect, int row_index) {
        const bool focused = row.native_ctrl ? switch_control_focused(row)
            : (!row.disabled && is_focused_item(FocusKind::RowToggle, row_index));
        // The child paints the track. The parent is clipped to the surrounding halo.
        if (row.native_ctrl && !focused
            && (!row.switch_visual || (!row.switch_visual->halo.active() && !row.switch_visual->halo.target))) return;
        RECT switch_paint = rect;
        const int pad = dp(kSwitchHaloCss, dpi_) + 1;
        ::InflateRect(&switch_paint, pad, pad);
        RECT intersect{};
        if (!::IntersectRect(&intersect, &switch_paint, &dirty)) return;
        const auto frame = sample_switch(row, focused, switch_now);
        if (!switch_tile) switch_tile.emplace(mem, dpi_);
        switch_tile->paint(mem, rect, theme_, frame.track, frame.thumb, frame.halo, row.disabled);
    };

    for (size_t i = 0; i < rows_.size(); ++i) {
        RowModel& r = rows_[i];
        const int ry0 = r.y0 - scroll_y_;
        const int ry1 = r.y1 - scroll_y_;
        if (ry1 < -dp(20, dpi_) || ry0 > vh + dp(20, dpi_)) {
            continue;
        }

        RECT divider = r.divider_rect;
        if (!::IsRectEmpty(&divider)) {
            ::OffsetRect(&divider, 0, -scroll_y_);
            fill_rect_solid(mem, divider, div_col);
        }
        RECT title = r.title_rect;
        RECT description = r.description_rect;
        ::OffsetRect(&title, 0, -scroll_y_);
        ::OffsetRect(&description, 0, -scroll_y_);
        ::SetTextColor(mem, r.disabled ? muted_col : caption_col);
        draw_setting_text(mem, label_font_, r.title_lines, title, kLabelLineCss, dpi_);
        draw_setting_text(mem, desc_font_, r.description_lines, description, kDescriptionLineCss, dpi_);

        // Control column (right)
        RECT p = r.primary_rect;
        RECT s = r.secondary_rect;
        RECT t = r.tertiary_rect;
        ::OffsetRect(&p, 0, -scroll_y_);
        ::OffsetRect(&s, 0, -scroll_y_);
        ::OffsetRect(&t, 0, -scroll_y_);

        const bool row_hov = (hover_row_ == static_cast<int>(i));

        switch (r.kind) {
            case RowKind::AppearanceAnimateChain:
            case RowKind::AppearanceShowMinimap:
            case RowKind::AppearanceSnapToGrid:
            case RowKind::AdvancedCheckUpdates:
            case RowKind::AdvancedHardwareAcceleration:
            case RowKind::AdvancedAllowMultipleInstances:
            case RowKind::PackageToggle: {
                draw_switch(r, p, static_cast<int>(i));
                break;
            }
            case RowKind::AppearanceSnapToGridAmount:
            case RowKind::AppearanceViewportExportPadding:
            case RowKind::PackageNumber: {
                const auto background = theme_.chain_editor_bg;
                const int border_width = css_border_pixels(1, dpi_);
                const int radius = dp(6, dpi_);
                const bool focused = !r.disabled && r.native_ctrl && ::GetFocus() == r.native_ctrl;
                const bool hovered = row_hov && hover_row_part_ == 1;
                const float field_opacity = r.disabled ? 0.4f : 1.0f;
                COLORREF border = theme_.is_light
                    ? blend_colorref(background, hovered ? theme_.shade_300 : theme_.shade_200, field_opacity)
                    : blend_colorref(background, kChakraWhite, (hovered ? 0.24f : 0.16f) * field_opacity);
                if (focused || r.number_out_of_range) {
                    const COLORREF invalid = theme_.is_light ? RGB(229, 62, 62) : RGB(252, 129, 129);
                    border = focused ? accent_col : invalid;
                    const int spread = dp(1, dpi_);
                    RECT shadow = p;
                    ::InflateRect(&shadow, spread, spread);
                    draw_round_box(mem, shadow, radius + spread, border, border, 0);
                }
                draw_round_box(mem, p, radius, bg_col, border, border_width);

                const bool held = spinner_row_ == static_cast<int>(i);
                const auto stepper = [&](const RECT& rect, bool up, bool enabled) {
                    const float opacity = enabled ? 1.0f : 0.4f;
                    const bool pressed = enabled && held && spinner_dir_ == (up ? +1 : -1);
                    const float active_alpha = pressed ? 0.16f : 0.0f;
                    if (pressed) {
                        // Only the outside right corners of the inset stepper group are rounded.
                        const int saved = ::SaveDC(mem);
                        if (saved) {
                            const HRGN clip = ::CreateRoundRectRgn(p.left, s.top, s.right, t.bottom,
                                radius * 2, radius * 2);
                            if (clip) {
                                ::ExtSelectClipRgn(mem, clip, RGN_AND);
                                fill_rect_solid(mem, rect, theme_.is_light
                                    ? to_colorref(theme_.shade_200)
                                    : blend_colorref(background, kChakraWhite, active_alpha));
                                ::DeleteObject(clip);
                            }
                            ::RestoreDC(mem, saved);
                        }
                    }
                    const COLORREF line = theme_.is_light
                        ? blend_colorref(background, theme_.shade_200, opacity)
                        : blend_colorref(background, kChakraWhite, active_alpha + (1.0f - active_alpha) * 0.16f * opacity);
                    fill_rect_solid(mem, {rect.left, rect.top, rect.left + border_width, rect.bottom}, line);
                    if (!up) {
                        fill_rect_solid(mem, {rect.left, rect.top, rect.right, rect.top + border_width}, line);
                    }
                    const int side = dp(12, dpi_);
                    const int left = (rect.left + border_width + rect.right - side) / 2;
                    const int top = (rect.top + (up ? 0 : border_width) + rect.bottom - side) / 2;
                    icon_painter_.paint(mem, resolve_ui_icon_mask(icon_masks_, up ? "TriangleUpIcon" : "TriangleDownIcon"),
                        {left, top, left + side, top + side},
                        theme_.is_light ? to_colorref(kChakraLightText) : RGB(255, 255, 255),
                        static_cast<BYTE>(std::lround(255.0f * (theme_.is_light ? 1.0f : 0.8f) * opacity)));
                };
                stepper(s, true, !r.disabled && r.current_number < r.max_number);
                stepper(t, false, !r.disabled && r.current_number > r.min_number);
                break;
            }
            case RowKind::EnvironmentStartupTemplate: {
                if (!::IsRectEmpty(&p)) {
                    const bool focused = r.native_ctrl && ::GetFocus() == r.native_ctrl;
                    const bool hover = row_hov && hover_row_part_ == 1;
                    COLORREF border = theme_.is_light ? to_colorref(hover ? theme_.shade_300 : theme_.shade_200)
                        : blend_colorref(theme_.chain_editor_bg, kChakraWhite, hover ? 0.24f : 0.16f);
                    if (focused) border = accent_col;
                    draw_round_box(mem, p, dp(6, dpi_), bg_col, border, css_border_pixels(1, dpi_));

                    const int icon_size = dp(16, dpi_);
                    if (p.right - p.left >= dp(kTemplateIconInsetCss, dpi_)) {
                        const int x = p.left + (dp(kTemplateIconInsetCss, dpi_) - icon_size) / 2;
                        const int y = p.top + (p.bottom - p.top - icon_size) / 2;
                        icon_painter_.paint(mem, resolve_ui_icon_mask(icon_masks_, "LinkIcon"),
                            {x, y, x + icon_size, y + icon_size}, caption_col);
                    }
                }

                if (template_clear_hwnd_ && ::GetFocus() == template_clear_hwnd_
                    && is_focused_item(FocusKind::RowTemplateClear, static_cast<int>(i))) {
                    // The button draws its own bounds. The viewport supplies the focus halo outside them.
                    draw_settings_button_background(mem, s, bg_col, theme_.chain_editor_bg, true, dpi_);
                }
                break;
            }
            case RowKind::PackageCache: {
                if (r.current_bool) {
                    const bool hover = !r.disabled && row_hov && hover_row_part_ == 2;
                    const bool focused = !r.disabled && is_focused_item(FocusKind::RowCacheClear, static_cast<int>(i));
                    const bool pressed = (focused && space_pressed_focus_ == focused_index_)
                        || (hover && pressed_row_control_ && pressed_row_control_->kind == FocusKind::RowCacheClear
                            && pressed_row_control_->row == i);
                    const size_t state = pressed ? 2u : hover ? 1u : 0u;
                    const float opacity = r.disabled ? 0.4f : 1.0f;
                    const RgbaColor surface = theme_.chain_editor_bg;
                    constexpr float dark_fill[] = {0.08f, 0.16f, 0.24f};
                    const RgbaColor light_fill[] = {theme_.shade_100, theme_.shade_200, theme_.shade_300};
                    const COLORREF fill = theme_.is_light
                        ? blend_colorref(surface, light_fill[state], opacity)
                        : blend_colorref(surface, kChakraWhite, dark_fill[state] * opacity);
                    draw_settings_button_background(mem, s, fill, surface, focused, dpi_);

                    // Chakra's default solid gray Button, with opacity applied to both fill and text.
                    const COLORREF ink = theme_.is_light
                        ? blend_colorref(surface, theme_.shade_800, opacity)
                        : blend_colorref(surface, kChakraWhite, (0.92f + 0.08f * dark_fill[state]) * opacity);
                    HGDIOBJ old_f = ::SelectObject(mem, footer_font_);
                    ::SetTextColor(mem, ink);
                    const std::wstring wclear = utf8_to_wide(tr("settings.clearCache", "Clear Cache"));
                    RECT cr{s.left + dp(16, dpi_), s.top, s.right - dp(16, dpi_), s.bottom};
                    ::DrawTextW(mem, wclear.c_str(), static_cast<int>(wclear.size()), &cr,
                        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
                    ::SelectObject(mem, old_f);
                }
                draw_switch(r, p, static_cast<int>(i));
                break;
            }
            case RowKind::InfoBanner: {
                if (!r.disabled && p.right > p.left) {
                    const bool bhov = row_hov && hover_row_part_ == 1;
                    draw_round_box(mem, p, dp(6, dpi_), bhov ? accent_hov : accent_col, bhov ? accent_hov : accent_col, 0);
                    HGDIOBJ old_f = ::SelectObject(mem, small_font_);
                    ::SetTextColor(mem, accent_fg);
                    RECT br = p;
                    ::DrawTextW(mem, L"Start Backend", -1, &br, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
                    ::SelectObject(mem, old_f);
                    if (is_focused_item(FocusKind::RowStartBackend, static_cast<int>(i))) {
                        draw_focus_outline(mem, p, dp(6, dpi_), accent_col, dpi_);
                    }
                }
                break;
            }
            case RowKind::AppearanceTheme:
            case RowKind::AppearanceLanguage:
            case RowKind::PackageDropdown:
                if (select_focus_visible(r.native_ctrl)) {
                    if (::GetWindowRect(r.native_ctrl, &p)) {
                        ::MapWindowPoints(nullptr, viewport_hwnd_, reinterpret_cast<POINT*>(&p), 2);
                    }
                    const int spread = dp(1, dpi_);
                    ::InflateRect(&p, spread, spread);
                    draw_round_box(mem, p, dp(kSelectRadiusCss, dpi_) + spread, accent_col, accent_col, 0);
                }
                break;
        }
    }

    // Focus outline when keyboard focus rests on the focusable TabPanel (stock Chakra tabIndex={0}).
    if (focus) {
        const FocusKind fk = focus->kind;
        if (fk == FocusKind::MainTabPanel) {
            const int inset = dp(4, dpi_);
            RECT panel_rc{inset, inset, std::max(inset + 2, content_right - inset), std::max(inset + 2, vh - inset)};
            HGDIOBJ old_br = ::SelectObject(mem, ::GetStockObject(NULL_BRUSH));
            HPEN pen = ::CreatePen(PS_INSIDEFRAME, std::max(1, dp(2, dpi_)), accent_col);
            HGDIOBJ old_pen = ::SelectObject(mem, pen);
            ::RoundRect(mem, panel_rc.left, panel_rc.top, panel_rc.right, panel_rc.bottom, dp(8, dpi_), dp(8, dpi_));
            ::SelectObject(mem, old_br);
            ::SelectObject(mem, old_pen);
            ::DeleteObject(pen);
        } else if (fk == FocusKind::PythonSubTabPanel && !sub_tab_rects_.empty()) {
            const int inset = dp(4, dpi_);
            const int top_y = std::clamp(static_cast<int>(sub_tab_rects_.back().bottom) - scroll_y_ + dp(4, dpi_), inset, std::max(inset, vh - dp(12, dpi_)));
            RECT sub_panel_rc{pad_x - dp(6, dpi_), top_y, std::min(content_right - inset, pad_x + content_w + dp(6, dpi_)), std::max(top_y + 2, vh - inset)};
            HGDIOBJ old_br = ::SelectObject(mem, ::GetStockObject(NULL_BRUSH));
            HPEN pen = ::CreatePen(PS_INSIDEFRAME, std::max(1, dp(2, dpi_)), accent_col);
            HGDIOBJ old_pen = ::SelectObject(mem, pen);
            ::RoundRect(mem, sub_panel_rc.left, sub_panel_rc.top, sub_panel_rc.right, sub_panel_rc.bottom, dp(8, dpi_), dp(8, dpi_));
            ::SelectObject(mem, old_br);
            ::SelectObject(mem, old_pen);
            ::DeleteObject(pen);
        }
    }

    // The viewport child clips the bottom of the modal's tab focus shadow.
    if (dirty.top < shadow_pad) {
        const auto now = AnimationClock::now();
        for (size_t i = 0; i < main_tab_visuals_.size(); ++i) {
            RECT tab = tab_rects_[i];
            ::OffsetRect(&tab, -viewport_rect_.left, -viewport_rect_.top);
            draw_tab_focus_shadow(mem, tab, main_tab_visuals_[i].focus.value(now), dpi_);
        }
    }

    const RECT thumb = scrollbar_thumb();
    if (!::IsRectEmpty(&thumb)) {
        const COLORREF ink = to_colorref(theme_.is_light ? theme_.shade_300 : theme_.shade_700);
        const int radius = std::min(dp(8, dpi_), static_cast<int>(std::min(thumb.right - thumb.left, thumb.bottom - thumb.top) / 2));
        draw_round_box(mem, thumb, radius, ink, ink, 0);
    }
    buffer.present();
}

int SettingsDialog::find_focus_index(FocusKind kind) const noexcept {
    for (int i = 0; i < static_cast<int>(focus_order_.size()); ++i) {
        const FocusEntry& fe = focus_order_[static_cast<size_t>(i)];
        if (fe.kind == kind && fe.enabled) {
            return i;
        }
    }
    return -1;
}

int SettingsDialog::find_focus_index_for_hwnd(HWND hwnd) const noexcept {
    if (!hwnd) return -1;
    for (int i = 0; i < static_cast<int>(focus_order_.size()); ++i) {
        if (focus_order_[static_cast<size_t>(i)].hwnd == hwnd) {
            return i;
        }
    }
    return -1;
}

SettingsDialog::FocusAnchor SettingsDialog::capture_focus_anchor() const {
    FocusAnchor a{};
    if (focused_index_ < 0 || focused_index_ >= static_cast<int>(focus_order_.size())) {
        return a;
    }
    const FocusEntry& fe = focus_order_[static_cast<size_t>(focused_index_)];
    a.valid = true;
    a.kind = fe.kind;
    if (fe.row_index >= 0 && fe.row_index < static_cast<int>(rows_.size())) {
        const RowModel& r = rows_[static_cast<size_t>(fe.row_index)];
        a.row_kind = r.kind;
        a.package_id = r.package_id;
        a.setting_key = r.setting_key;
    }
    return a;
}

void SettingsDialog::restore_focus_anchor(const FocusAnchor& anchor, bool fallback_to_main_tab) {
    if (!anchor.valid) {
        focused_index_ = -1;
        return;
    }
    for (int i = 0; i < static_cast<int>(focus_order_.size()); ++i) {
        const FocusEntry& fe = focus_order_[static_cast<size_t>(i)];
        if (!fe.enabled || fe.kind != anchor.kind) continue;
        if (fe.row_index >= 0 && fe.row_index < static_cast<int>(rows_.size())) {
            const RowModel& r = rows_[static_cast<size_t>(fe.row_index)];
            if (r.kind != anchor.row_kind || r.package_id != anchor.package_id || r.setting_key != anchor.setting_key) {
                continue;
            }
        }
        apply_focus_to_index(i, fe.kind != FocusKind::PythonSubTabBar);
        return;
    }
    if (fallback_to_main_tab) {
        if (const int tab_idx = find_focus_index(FocusKind::MainTabBar); tab_idx >= 0) {
            apply_focus_to_index(tab_idx);
            return;
        }
    }
    if (modal_hwnd_) {
        focused_index_ = -1;
        ::SetFocus(modal_hwnd_);
    }
}

void SettingsDialog::apply_focus_to_index(int index, bool reveal_scroll) {
    if (focused_index_ != index) {
        space_pressed_focus_ = -1;
        cancel_row_control_press();
    }
    if (index < 0 || index >= static_cast<int>(focus_order_.size())) {
        focused_index_ = -1;
        return;
    }
    focused_index_ = index;
    const FocusEntry& fe = focus_order_[static_cast<size_t>(index)];
    if (reveal_scroll && fe.content_y1 > fe.content_y0) {
        if (fe.kind == FocusKind::PythonSubTabBar) reveal_python_tab_header();
        else ensure_content_range_visible(fe.content_y0, fe.content_y1);
    }
    if (fe.hwnd && ::IsWindow(fe.hwnd)) {
        ::SetFocus(fe.hwnd);
    } else if (modal_hwnd_) {
        ::SetFocus(modal_hwnd_);
    }
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::move_focus_by(int delta) {
    const int n = static_cast<int>(focus_order_.size());
    if (n <= 0) return;

    int cur = focused_index_;
    if (cur < 0 || cur >= n) {
        cur = (delta >= 0) ? (n - 1) : 0;
    }
    for (int step = 0; step < n; ++step) {
        cur = (cur + delta + n) % n;
        if (focus_order_[static_cast<size_t>(cur)].enabled) {
            apply_focus_to_index(cur);
            return;
        }
    }
}

void SettingsDialog::activate_focused_custom_item() {
    if (closing() || focused_index_ < 0 || focused_index_ >= static_cast<int>(focus_order_.size())) return;
    const FocusEntry fe = focus_order_[static_cast<size_t>(focused_index_)];
    if (!fe.enabled) return;

    switch (fe.kind) {
        case FocusKind::HeaderClose:
        case FocusKind::FooterClose:
            close_from_user(false);
            break;
        case FocusKind::FooterRestart:
            close_from_user(true);
            break;
        case FocusKind::RowToggle:
            if (fe.row_index >= 0) toggle_row(static_cast<size_t>(fe.row_index));
            break;
        case FocusKind::RowTemplatePick:
            break;
        case FocusKind::RowTemplateClear:
            clear_startup_template();
            break;
        case FocusKind::RowCacheClear:
            if (fe.row_index >= 0) clear_cache_row(static_cast<size_t>(fe.row_index));
            break;
        case FocusKind::RowStartBackend:
            if (callbacks_.on_start_backend) {
                callbacks_.on_start_backend();
            }
            break;
        case FocusKind::MainTabBar:
        case FocusKind::MainTabPanel:
        case FocusKind::PythonSubTabBar:
        case FocusKind::PythonSubTabPanel:
        case FocusKind::NativeControl:
            break;
    }
}

const SettingsDialog::FocusEntry* SettingsDialog::visible_focus_entry() const noexcept {
    if (!keyboard_focus_visible_ || focused_index_ < 0
        || static_cast<size_t>(focused_index_) >= focus_order_.size()) return nullptr;
    return &focus_order_[static_cast<size_t>(focused_index_)];
}

void SettingsDialog::set_keyboard_focus_visible(bool visible) noexcept {
    if (keyboard_focus_visible_ == visible) return;
    keyboard_focus_visible_ = visible;
    if (const HWND focus = ::GetFocus(); focus && (::GetPropW(focus, kSettingsComboSubclassProp)
            || ::GetWindowSubclass(focus, switch_control_proc, kSwitchControlSubclass, nullptr))) {
        ::InvalidateRect(focus, nullptr, FALSE);
    }
    if (template_clear_hwnd_) ::InvalidateRect(template_clear_hwnd_, nullptr, FALSE);
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

bool SettingsDialog::handle_modal_key_down(MSG& msg) {
    if (!modal_hwnd_ || in_child_file_dialog_) return false;
    const bool owned = is_owned_modal_hwnd(msg.hwnd);
    const bool on_owner = !owned && owner_hwnd_
        && (msg.hwnd == owner_hwnd_ || ::IsChild(owner_hwnd_, msg.hwnd));
    if (!owned && !on_owner) {
        return false;
    }
    if (closing() && ((msg.message >= WM_KEYFIRST && msg.message <= WM_KEYLAST)
        || (msg.message >= WM_MOUSEFIRST && msg.message <= WM_MOUSELAST)
        || (owned && msg.message == WM_NCLBUTTONDOWN))) return true;

    if (msg.message == WM_MOUSEWHEEL) {
        if (find_dropped_combo() != nullptr) return on_owner;
        if (!wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(msg.wParam))) return true;
        RECT bounds{};
        const POINT point{GET_X_LPARAM(msg.lParam), GET_Y_LPARAM(msg.lParam)};
        if (viewport_hwnd_ && max_scroll_y_ > 0
            && ::GetWindowRect(viewport_hwnd_, &bounds) && ::PtInRect(&bounds, point)) {
            const int next = wheel_scroll_.wheel(viewport_hwnd_, kTimerWheelScroll, scroll_y_, max_scroll_y_,
                viewport_bounds().bottom, GET_WHEEL_DELTA_WPARAM(msg.wParam));
            if (next != scroll_y_) apply_scroll_y(next);
        }
        return true;
    }

    if (owned && (msg.message == WM_LBUTTONDOWN || msg.message == WM_NCLBUTTONDOWN)) {
        wheel_scroll_.cancel();
    }

    if (msg.message == WM_KEYUP && msg.wParam == VK_SPACE && space_pressed_focus_ >= 0) {
        const int pressed = std::exchange(space_pressed_focus_, -1);
        if (owned && pressed == focused_index_ && pressed < static_cast<int>(focus_order_.size())) {
            const auto& entry = focus_order_[static_cast<size_t>(pressed)];
            if ((entry.kind == FocusKind::RowCacheClear || entry.kind == FocusKind::RowTemplateClear)
                && entry.row_index >= 0) {
                invalidate_row_button({entry.kind, static_cast<size_t>(entry.row_index)});
            } else if (entry.kind == FocusKind::MainTabBar) {
                invalidate_layout_rect(modal_hwnd_, tab_bar_rect_);
            } else if (entry.kind == FocusKind::PythonSubTabBar && viewport_hwnd_) {
                ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            activate_focused_custom_item();
        }
        return true;
    }
    if (msg.message != WM_KEYDOWN) {
        if (owned && (msg.message == WM_LBUTTONDOWN || msg.message == WM_NCLBUTTONDOWN)) {
            space_pressed_focus_ = -1;
            set_keyboard_focus_visible(false);
        }
        return false;
    }
    set_keyboard_focus_visible(true);
    if (on_owner) {
        // Keep keyboard focus trapped inside the modal even when owner remains enabled for menu bar access.
        restore_focus();
    }
    if (const UINT zoom = match_editor_zoom_accelerator(msg.wParam, query_key_modifiers());
        zoom && callbacks_.on_editor_zoom) {
        callbacks_.on_editor_zoom(zoom);
        return true;
    }

    const bool ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
    const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
    const WPARAM vk = msg.wParam;

    if (vk == VK_ESCAPE) {
        if (HWND dropped = find_dropped_combo()) {
            ::SendMessageW(dropped, CB_SHOWDROPDOWN, FALSE, 0);
            return true;
        }
        close_from_user(false);
        return true;
    }

    if (vk == VK_TAB) {
        if (HWND dropped = find_dropped_combo()) {
            ::SendMessageW(dropped, CB_SHOWDROPDOWN, FALSE, 0);
        }
        if (ctrl) {
            const int cur_t = static_cast<int>(active_tab_);
            const int next_t = (cur_t + (shift ? 3 : 1)) % 4;
            switch_main_tab(static_cast<SettingsModalTab>(next_t));
            if (const int tab_idx = find_focus_index(FocusKind::MainTabBar); tab_idx >= 0) {
                apply_focus_to_index(tab_idx);
            }
            return true;
        }
        move_focus_by(shift ? -1 : +1);
        return true;
    }

    // Check if focus is on a native numeric EDIT or ComboBox control
    if (focused_index_ >= 0 && focused_index_ < static_cast<int>(focus_order_.size())) {
        const FocusEntry& fe = focus_order_[static_cast<size_t>(focused_index_)];
        if (fe.kind == FocusKind::NativeControl && fe.row_index >= 0
            && fe.row_index < static_cast<int>(rows_.size())) {
            const RowModel& r = rows_[static_cast<size_t>(fe.row_index)];
            const bool is_num = (r.kind == RowKind::AppearanceSnapToGridAmount
                || r.kind == RowKind::AppearanceViewportExportPadding
                || r.kind == RowKind::PackageNumber);
            if (is_num) {
                if (vk == VK_RETURN) {
                    commit_number_row_text(static_cast<size_t>(fe.row_index), true, true);
                    return true;
                }
                if (vk == VK_UP || vk == VK_DOWN) {
                    double step = 1.0;
                    if (shift) {
                        step = 10.0;
                    } else if (ctrl && !r.is_integer) {
                        step = 0.1;
                    }
                    step_number_row(static_cast<size_t>(fe.row_index), (vk == VK_UP) ? +step : -step, false);
                    return true;
                }
            }
            return false;
        }

        if (fe.kind == FocusKind::MainTabBar
            && (vk == VK_LEFT || vk == VK_RIGHT || vk == VK_HOME || vk == VK_END)) {
            int next_t = static_cast<int>(active_tab_);
            if (vk == VK_LEFT) next_t = (next_t + 3) % 4;
            else if (vk == VK_RIGHT) next_t = (next_t + 1) % 4;
            else if (vk == VK_HOME) next_t = 0;
            else if (vk == VK_END) next_t = 3;
            switch_main_tab(static_cast<SettingsModalTab>(next_t));
            if (const int tab_idx = find_focus_index(FocusKind::MainTabBar); tab_idx >= 0) {
                apply_focus_to_index(tab_idx);
            }
            return true;
        }

        if (fe.kind == FocusKind::PythonSubTabBar
            && (vk == VK_LEFT || vk == VK_RIGHT || vk == VK_HOME || vk == VK_END)) {
            const auto pkgs = packages_with_settings();
            if (!pkgs.empty()) {
                const size_t n = pkgs.size();
                size_t next = active_python_sub_tab_;
                if (vk == VK_LEFT) next = (active_python_sub_tab_ + n - 1u) % n;
                else if (vk == VK_RIGHT) next = (active_python_sub_tab_ + 1u) % n;
                else if (vk == VK_HOME) next = 0u;
                else if (vk == VK_END) next = n - 1u;
                if (next != active_python_sub_tab_) {
                    // DOM focus reveals the incoming tab before its onFocus selects the panel.
                    reveal_python_tab_header();
                    switch_python_sub_tab(next);
                }
                if (const int sub_idx = find_focus_index(FocusKind::PythonSubTabBar); sub_idx >= 0) {
                    apply_focus_to_index(sub_idx, false);
                }
            }
            return true;
        }

        if ((fe.kind == FocusKind::MainTabPanel || fe.kind == FocusKind::PythonSubTabPanel)
            && (vk == VK_UP || vk == VK_DOWN || vk == VK_HOME || vk == VK_END)) {
            if (max_scroll_y_ > 0) {
                const int line = dp(32, dpi_);
                if (vk == VK_UP) set_scroll_y(scroll_y_ - line);
                else if (vk == VK_DOWN) set_scroll_y(scroll_y_ + line);
                else if (vk == VK_HOME) set_scroll_y(0);
                else if (vk == VK_END) set_scroll_y(max_scroll_y_);
            }
            return true;
        }

        if (vk == VK_SPACE && (fe.kind == FocusKind::MainTabBar || fe.kind == FocusKind::PythonSubTabBar)) {
            if (!(HIWORD(msg.lParam) & KF_REPEAT)) {
                space_pressed_focus_ = focused_index_;
                if (fe.kind == FocusKind::MainTabBar) invalidate_layout_rect(modal_hwnd_, tab_bar_rect_);
                else if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            return true;
        }

        const bool push_button = fe.kind == FocusKind::HeaderClose || fe.kind == FocusKind::FooterRestart
            || fe.kind == FocusKind::FooterClose || fe.kind == FocusKind::RowCacheClear || fe.kind == FocusKind::RowTemplateClear;
        if ((push_button || fe.kind == FocusKind::RowToggle) && (vk == VK_SPACE || vk == VK_RETURN)) {
            if (fe.enabled && !(HIWORD(msg.lParam) & KF_REPEAT)) {
                if (vk == VK_SPACE) {
                    space_pressed_focus_ = focused_index_;
                    if ((fe.kind == FocusKind::RowCacheClear || fe.kind == FocusKind::RowTemplateClear)
                        && fe.row_index >= 0) {
                        invalidate_row_button({fe.kind, static_cast<size_t>(fe.row_index)});
                    }
                } else if (push_button) {
                    activate_focused_custom_item();
                }
            }
            return true;
        }
        if (vk == VK_SPACE || vk == VK_RETURN) {
            activate_focused_custom_item();
            return true;
        }
    }

    if (vk == VK_PRIOR || vk == VK_NEXT) {
        const int page = std::max(dp(48, dpi_), static_cast<int>(viewport_bounds().bottom) - dp(40, dpi_));
        set_scroll_y(scroll_y_ + (vk == VK_NEXT ? page : -page));
        return true;
    }

    return on_owner;
}

SettingsDialog::ModalPart SettingsDialog::modal_tab_part(int index) noexcept {
    return static_cast<ModalPart>(static_cast<int>(ModalPart::AppearanceTab) + index);
}

SettingsDialog::ModalPart SettingsDialog::modal_part_at(int mx, int my) const noexcept {
    // Mouse capture also delivers coordinates outside the actual modal's client area.
    RECT client{};
    ::GetClientRect(modal_hwnd_, &client);
    if (!pt_in_rect(client, mx, my)) return ModalPart::None;
    if (pt_in_rect(close_x_rect_, mx, my)) return ModalPart::HeaderClose;
    for (int i = 0; i < 4; ++i) {
        if (pt_in_rect(tab_rects_[i], mx, my)) return modal_tab_part(i);
    }
    if (pt_in_rect(restart_btn_rect_, mx, my)) return ModalPart::FooterRestart;
    if (pt_in_rect(close_btn_rect_, mx, my)) return ModalPart::FooterClose;
    return ModalPart::None;
}

void SettingsDialog::handle_modal_mouse_move(int mx, int my) {
    const ModalPart part = modal_part_at(mx, my);
    if (part != hover_modal_part_) {
        hover_modal_part_ = part;
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::handle_modal_press(int mx, int my) {
    if (closing()) return;
    cancel_modal_press();
    const ModalPart part = modal_part_at(mx, my);
    if (part != ModalPart::None) {
        const bool is_tab = part >= ModalPart::AppearanceTab && part <= ModalPart::AdvancedTab;
        if (is_tab) {
            // Chakra's automatic tabs select when the pressed tab takes focus.
            set_keyboard_focus_visible(false);
            const int tab = static_cast<int>(part) - static_cast<int>(ModalPart::AppearanceTab);
            switch_main_tab(static_cast<SettingsModalTab>(tab));
        }
        const FocusKind focus = is_tab ? FocusKind::MainTabBar
            : part == ModalPart::HeaderClose ? FocusKind::HeaderClose
            : part == ModalPart::FooterRestart ? FocusKind::FooterRestart : FocusKind::FooterClose;
        if (const int index = find_focus_index(focus); index >= 0) {
            apply_focus_to_index(index);
        }
        if (!modal_hwnd_ || closing()) return;
        ::SetCapture(modal_hwnd_);
        if (::GetCapture() == modal_hwnd_) pressed_modal_part_ = part;
        hover_modal_part_ = part;
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        return;
    }
    // Clicking empty modal surface blurs any active native EDIT/ComboBox (matching Chakra onBlur).
    commit_all_number_rows(true);
    focused_index_ = -1;
    if (modal_hwnd_) {
        ::SetFocus(modal_hwnd_);
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::handle_modal_release(int mx, int my) {
    const ModalPart pressed = pressed_modal_part_;
    cancel_modal_press();
    if (!modal_hwnd_ || closing()) return;
    handle_modal_mouse_move(mx, my);
    if (pressed == hover_modal_part_
        && (pressed == ModalPart::HeaderClose || pressed == ModalPart::FooterRestart || pressed == ModalPart::FooterClose)) {
        close_from_user(pressed == ModalPart::FooterRestart);
    }
}

void SettingsDialog::cancel_modal_press() noexcept {
    if (std::exchange(pressed_modal_part_, ModalPart::None) == ModalPart::None) return;
    if (modal_hwnd_ && ::GetCapture() == modal_hwnd_) ::ReleaseCapture();
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
}

void SettingsDialog::cancel_python_tab_press() noexcept {
    if (std::exchange(pressed_python_tab_, -1) < 0 || !viewport_hwnd_) return;
    if (::GetCapture() == viewport_hwnd_) ::ReleaseCapture();
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

bool SettingsDialog::handle_modal_set_cursor(HWND hwnd, LPARAM lparam) {
    if (LOWORD(lparam) != HTCLIENT) return false;
    POINT pt{};
    if (!::GetCursorPos(&pt) || !::ScreenToClient(hwnd, &pt)) return false;
    if (modal_part_at(pt.x, pt.y) != ModalPart::None) {
        ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
        return true;
    }
    return false;
}

bool SettingsDialog::handle_viewport_set_cursor(HWND hwnd, LPARAM lparam) {
    if (LOWORD(lparam) != HTCLIENT) return false;
    POINT pt{};
    if (!::GetCursorPos(&pt) || !::ScreenToClient(hwnd, &pt)) return false;
    if (::PtInRect(&scroll_track_, pt) || scroll_thumb_grab_ >= 0 || scroll_page_direction_ != 0) return false;
    const int cy = pt.y + scroll_y_;

    for (const RECT& rc : sub_tab_rects_) {
        if (pt_in_rect(rc, pt.x, cy)) {
            ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
            return true;
        }
    }
    for (const RowModel& r : rows_) {
        if (cy < r.y0 || cy >= r.y1) continue;
        switch (r.kind) {
            case RowKind::AppearanceTheme:
            case RowKind::AppearanceLanguage:
            case RowKind::PackageDropdown:
                if ((r.disabled || r.options.empty()) && pt_in_rect(r.primary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_NO));
                    return true;
                }
                break;
            case RowKind::AppearanceAnimateChain:
            case RowKind::AppearanceShowMinimap:
            case RowKind::AppearanceSnapToGrid:
            case RowKind::AdvancedCheckUpdates:
            case RowKind::AdvancedHardwareAcceleration:
            case RowKind::AdvancedAllowMultipleInstances:
            case RowKind::PackageToggle:
                if (pt_in_rect(r.primary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, r.disabled ? IDC_NO : IDC_HAND));
                    return true;
                }
                break;
            case RowKind::AppearanceSnapToGridAmount:
            case RowKind::AppearanceViewportExportPadding:
            case RowKind::PackageNumber: {
                const int part = control_part_at(r, pt.x, cy);
                if (part != 0) {
                    const bool disabled = r.disabled || (part == 2 && r.current_number >= r.max_number)
                        || (part == 3 && r.current_number <= r.min_number);
                    ::SetCursor(::LoadCursorW(nullptr, disabled ? IDC_NO : part == 1 ? IDC_IBEAM : IDC_HAND));
                    return true;
                }
                break;
            }
            case RowKind::EnvironmentStartupTemplate:
                if (pt_in_rect(r.primary_rect, pt.x, cy) || pt_in_rect(r.secondary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                    return true;
                }
                break;
            case RowKind::PackageCache:
                if (pt_in_rect(r.primary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, r.disabled ? IDC_NO : IDC_HAND));
                    return true;
                }
                if (r.current_bool && pt_in_rect(r.secondary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, r.disabled ? IDC_NO : IDC_HAND));
                    return true;
                }
                break;
            case RowKind::InfoBanner:
                if (!r.disabled && pt_in_rect(r.primary_rect, pt.x, cy)) {
                    ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                    return true;
                }
                break;
            default:
                break;
        }
        break;
    }
    return false;
}

void SettingsDialog::handle_viewport_mouse_move(int vx, int vy) {
    const int cy = vy + scroll_y_;
    int next_row = -1;
    int next_part = 0;
    bool template_hover = false;
    for (size_t i = 0; i < rows_.size(); ++i) {
        const RowModel& r = rows_[i];
        if (cy < r.y0 || cy >= r.y1) continue;
        // The number steppers overlay the full-width input. The other controls' parts are disjoint.
        next_part = control_part_at(r, vx, cy);
        if (next_part != 0) {
            next_row = static_cast<int>(i);
            template_hover = next_part == 1 && r.kind == RowKind::EnvironmentStartupTemplate
                && vy >= scroll_track_.top && vy < scroll_track_.bottom && vx < scroll_track_.left;
        }
        break;
    }

    if (spinner_row_ >= 0) {
        const RECT viewport = viewport_bounds();
        if (!pt_in_rect(viewport, vx, vy) || spinner_row_ != next_row || next_part != (spinner_dir_ > 0 ? 2 : 3)) {
            stop_number_spinner();
        }
    }
    set_template_hint_hover(template_hover);
    if (next_row != hover_row_ || next_part != hover_row_part_) {
        hover_row_ = next_row;
        hover_row_part_ = next_part;
        if (template_clear_hwnd_) ::InvalidateRect(template_clear_hwnd_, nullptr, FALSE);
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::clear_viewport_hover() {
    set_template_hint_hover(false);
    if (hover_row_ == -1 && hover_row_part_ == 0) return;
    hover_row_ = -1;
    hover_row_part_ = 0;
    if (template_clear_hwnd_) ::InvalidateRect(template_clear_hwnd_, nullptr, FALSE);
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::refresh_viewport_hover() {
    POINT point{};
    if (viewport_hwnd_ && ::GetCursorPos(&point)) {
        const HWND under = ::WindowFromPoint(point);
        if ((under == viewport_hwnd_ || ::IsChild(viewport_hwnd_, under))
            && ::ScreenToClient(viewport_hwnd_, &point)
            && !::PtInRect(&scroll_track_, point)) {
            handle_viewport_mouse_move(point.x, point.y);
            return;
        }
    }
    stop_number_spinner();
    clear_viewport_hover();
}

void SettingsDialog::set_template_hint_hover(bool inside) {
    if (inside == template_hint_under_pointer_) return;
    template_hint_under_pointer_ = inside;
    if (!inside) {
        cancel_template_hint();
        return;
    }
    INPUT_MESSAGE_SOURCE source{};
    if (::GetCurrentInputMessageSource(&source) && source.deviceType == IMDT_TOUCH) return;
    arm_template_hint();
}

void SettingsDialog::arm_template_hint() noexcept {
    if (template_hint_deadline_ || template_hint_shown_ || !modal_hwnd_ || closing()
        || in_child_file_dialog_ || template_text_drag_active_ || settings_.startup_template.empty()
        || !callbacks_.on_show_path_hint) return;
    const auto deadline = ::GetTickCount64() + kTemplateHintDelayMs;
    if (::SetTimer(modal_hwnd_, kTimerTemplateHint, kTemplateHintDelayMs, nullptr)) {
        template_hint_deadline_ = deadline;
    }
}

void SettingsDialog::cancel_template_hint() noexcept {
    if (std::exchange(template_hint_deadline_, 0ull) && modal_hwnd_) {
        ::KillTimer(modal_hwnd_, kTimerTemplateHint);
    }
    if (std::exchange(template_hint_shown_, false) && callbacks_.on_hide_path_hint) {
        callbacks_.on_hide_path_hint();
    }
}

std::optional<RECT> SettingsDialog::template_hint_anchor() const noexcept {
    if (closing() || in_child_file_dialog_ || settings_.startup_template.empty() || !viewport_hwnd_
        || !::IsWindowVisible(viewport_hwnd_) || ::IsIconic(owner_hwnd_)
        || rows_.empty() || rows_.front().kind != RowKind::EnvironmentStartupTemplate) return std::nullopt;

    RECT field = rows_.front().primary_rect;
    ::OffsetRect(&field, 0, -scroll_y_);
    RECT viewport{};
    ::GetClientRect(viewport_hwnd_, &viewport);
    viewport.right = std::min(viewport.right, scroll_track_.left);
    if (!::IntersectRect(&field, &field, &viewport)) return std::nullopt;
    ::MapWindowPoints(viewport_hwnd_, nullptr, reinterpret_cast<POINT*>(&field), 2);
    return field;
}

void SettingsDialog::refresh_template_hint(bool open) {
    if (!template_hint_under_pointer_ && !template_hint_deadline_ && !template_hint_shown_ && !open) return;
    const auto anchor = template_hint_anchor();
    POINT cursor{};
    if (!anchor || (template_hint_under_pointer_ && ::GetCursorPos(&cursor) && !::PtInRect(&*anchor, cursor))) {
        template_hint_under_pointer_ = false;
        cancel_template_hint();
    } else if (open || template_hint_shown_) {
        callbacks_.on_show_path_hint(*anchor, settings_.startup_template);
        template_hint_shown_ = true;
    }
}

int SettingsDialog::control_part_at(const RowModel& row, int x, int y) noexcept {
    if (pt_in_rect(row.tertiary_rect, x, y)) return 3;
    if (pt_in_rect(row.secondary_rect, x, y)) return 2;
    if (pt_in_rect(row.primary_rect, x, y)) return 1;
    return 0;
}

void SettingsDialog::handle_viewport_click(int vx, int vy, UINT message, WPARAM mouse_keys) {
    const POINT client{vx, vy};
    const int cy = vy + scroll_y_;

    for (size_t i = 0; i < sub_tab_rects_.size(); ++i) {
        if (pt_in_rect(sub_tab_rects_[i], vx, cy)) {
            set_keyboard_focus_visible(false);
            switch_python_sub_tab(i);
            if (const int sub_idx = find_focus_index(FocusKind::PythonSubTabBar); sub_idx >= 0) {
                // Chakra's pointer focus passes preventScroll.
                apply_focus_to_index(sub_idx, false);
            }
            if (viewport_hwnd_ && !closing()) {
                ::SetCapture(viewport_hwnd_);
                if (::GetCapture() == viewport_hwnd_) pressed_python_tab_ = static_cast<int>(i);
                ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            return;
        }
    }

    auto blur_to_modal = [&]() {
        commit_all_number_rows(true);
        const bool in_sub_panel = (!sub_tab_rects_.empty() && cy >= sub_tab_rects_.back().bottom);
        const int panel_idx = in_sub_panel
            ? find_focus_index(FocusKind::PythonSubTabPanel)
            : find_focus_index(FocusKind::MainTabPanel);
        if (panel_idx >= 0) {
            apply_focus_to_index(panel_idx);
            return;
        }
        focused_index_ = -1;
        if (modal_hwnd_) {
            ::SetFocus(modal_hwnd_);
            ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        }
        if (viewport_hwnd_) {
            ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
        }
    };

    for (size_t i = 0; i < rows_.size(); ++i) {
        const RowModel& r = rows_[i];
        if (cy < r.y0 || cy >= r.y1) continue;

        auto sync_focus_to = [&](FocusKind fk) {
            for (int fi = 0; fi < static_cast<int>(focus_order_.size()); ++fi) {
                if (focus_order_[static_cast<size_t>(fi)].kind == fk
                    && focus_order_[static_cast<size_t>(fi)].row_index == static_cast<int>(i)) {
                    apply_focus_to_index(fi);
                    return;
                }
            }
        };

        switch (r.kind) {
            case RowKind::AppearanceAnimateChain:
            case RowKind::AppearanceShowMinimap:
            case RowKind::AppearanceSnapToGrid:
            case RowKind::AdvancedCheckUpdates:
            case RowKind::AdvancedHardwareAcceleration:
            case RowKind::AdvancedAllowMultipleInstances:
            case RowKind::PackageToggle:
                if (!r.disabled && pt_in_rect(r.primary_rect, vx, cy)) {
                    sync_focus_to(FocusKind::RowToggle);
                    begin_row_control_press(FocusKind::RowToggle, i);
                    return;
                }
                blur_to_modal();
                return;
            case RowKind::AppearanceSnapToGridAmount:
            case RowKind::AppearanceViewportExportPadding:
            case RowKind::PackageNumber: {
                const int part = control_part_at(r, vx, cy);
                if (part != 0) {
                    if (r.disabled || !r.native_ctrl) return;
                    if (part == 1) {
                        // Clicks in the field's vertical padding belong to the actual editable value.
                        POINT point = client;
                        ::MapWindowPoints(viewport_hwnd_, r.native_ctrl, &point, 1);
                        RECT edit{};
                        ::GetClientRect(r.native_ctrl, &edit);
                        if (!::IsRectEmpty(&edit)) {
                            point.x = std::clamp(point.x, edit.left, edit.right - 1);
                            point.y = std::clamp(point.y, edit.top, edit.bottom - 1);
                            ::SendMessageW(r.native_ctrl, message, mouse_keys, MAKELPARAM(point.x, point.y));
                        }
                    } else if (part == 2 ? r.current_number < r.max_number : r.current_number > r.min_number) {
                        const HWND edit = r.native_ctrl;
                        sync_focus_to(FocusKind::NativeControl);
                        if (i < rows_.size() && rows_[i].native_ctrl == edit) {
                            start_number_spinner(i, part == 2 ? +1 : -1);
                        }
                    }
                    return;
                }
                blur_to_modal();
                return;
            }
            case RowKind::EnvironmentStartupTemplate:
                if (pt_in_rect(r.primary_rect, vx, cy)) {
                    sync_focus_to(FocusKind::NativeControl);
                    begin_row_control_press(FocusKind::RowTemplatePick, i);
                    return;
                }
                blur_to_modal();
                return;
            case RowKind::PackageCache:
                if (!r.disabled && r.current_bool && pt_in_rect(r.secondary_rect, vx, cy)) {
                    sync_focus_to(FocusKind::RowCacheClear);
                    handle_viewport_mouse_move(vx, vy);
                    begin_row_control_press(FocusKind::RowCacheClear, i);
                    return;
                }
                if (!r.disabled && pt_in_rect(r.primary_rect, vx, cy)) {
                    sync_focus_to(FocusKind::RowToggle);
                    begin_row_control_press(FocusKind::RowToggle, i);
                    return;
                }
                blur_to_modal();
                return;
            case RowKind::InfoBanner:
                if (!r.disabled && pt_in_rect(r.primary_rect, vx, cy)) {
                    sync_focus_to(FocusKind::RowStartBackend);
                    if (callbacks_.on_start_backend) {
                        callbacks_.on_start_backend();
                    }
                    return;
                }
                blur_to_modal();
                return;
            default:
                blur_to_modal();
                return;
        }
    }

    blur_to_modal();
}

void SettingsDialog::commit_dropdown_row(size_t row_idx) {
    if (row_idx >= rows_.size()) return;
    RowModel& r = rows_[row_idx];
    if (!r.native_ctrl || r.options.empty() || r.disabled) return;
    const int sel = static_cast<int>(::SendMessageW(r.native_ctrl, CB_GETCURSEL, 0, 0));
    if (sel < 0 || static_cast<size_t>(sel) >= r.options.size()) return;
    const std::string& val = r.options[static_cast<size_t>(sel)].first;
    if (val == r.current_string) return;
    r.current_string = val;

    if (r.kind == RowKind::AppearanceTheme) {
        settings_.theme = normalize_theme_id(val);
        emit_settings_change();
    } else if (r.kind == RowKind::AppearanceLanguage) {
        settings_.language = normalize_language_code(val);
        emit_settings_change();
    } else if (r.kind == RowKind::PackageDropdown) {
        set_package_setting_value(r.package_id, r.setting_key, JsonValue(val));
    }
}

void SettingsDialog::commit_all_number_rows(bool normalize_text) {
    for (size_t i = 0; i < rows_.size(); ++i) {
        const RowKind k = rows_[i].kind;
        if (k == RowKind::AppearanceSnapToGridAmount
            || k == RowKind::AppearanceViewportExportPadding
            || k == RowKind::PackageNumber) {
            commit_number_row_text(i, normalize_text, false);
        }
    }
}

void SettingsDialog::commit_number_row_text(size_t row_idx, bool normalize_text, bool keep_caret_end) {
    if (row_idx >= rows_.size()) return;
    RowModel& r = rows_[row_idx];
    if (!r.native_ctrl || r.disabled) return;

    const std::string raw = get_ctrl_utf8(r.native_ctrl);
    double parsed = 0.0;
    const bool valid = parse_decimal_number(raw, parsed);
    const bool out_of_range = !normalize_text && valid && (parsed < r.min_number || parsed > r.max_number);
    if (std::exchange(r.number_out_of_range, out_of_range) != out_of_range && viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }

    if (!valid) {
        if (normalize_text) {
            ScopedFlag guard(suppress_control_events_);
            const std::string canonical = format_number_clean(r.current_number, r.is_integer);
            if (keep_caret_end && ::GetFocus() == r.native_ctrl) {
                set_edit_utf8_caret_end(r.native_ctrl, canonical);
            } else {
                set_ctrl_utf8(r.native_ctrl, canonical);
            }
        }
        return;
    }

    double clamped = std::clamp(parsed, r.min_number, r.max_number);
    if (r.is_integer) {
        clamped = std::clamp(std::round(clamped), r.min_number, r.max_number);
    }
    if (clamped == 0.0) clamped = 0.0;

    const bool changed = (clamped != r.current_number);
    r.current_number = clamped;

    if (normalize_text) {
        const std::string canonical = format_number_clean(r.current_number, r.is_integer);
        if (canonical != raw) {
            ScopedFlag guard(suppress_control_events_);
            if (keep_caret_end && ::GetFocus() == r.native_ctrl) {
                set_edit_utf8_caret_end(r.native_ctrl, canonical);
            } else {
                set_ctrl_utf8(r.native_ctrl, canonical);
            }
        }
    }

    if (!changed) return;

    if (r.kind == RowKind::AppearanceSnapToGridAmount) {
        settings_.snap_to_grid_amount = std::clamp(static_cast<int>(std::llround(clamped)), 1, 45);
        emit_settings_change();
    } else if (r.kind == RowKind::AppearanceViewportExportPadding) {
        settings_.viewport_export_padding = std::clamp(static_cast<int>(std::llround(clamped)), 0, 100);
        emit_settings_change();
    } else if (r.kind == RowKind::PackageNumber) {
        set_package_setting_value(r.package_id, r.setting_key, JsonValue(clamped));
    }
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::step_number_row(size_t row_idx, double delta, bool focus_edit) {
    if (row_idx >= rows_.size() || rows_[row_idx].disabled) return;
    const HWND edit = rows_[row_idx].native_ctrl;
    if (!edit) return;

    if (focus_edit) {
        const int fi = find_focus_index_for_hwnd(edit);
        if (fi >= 0 && fi != focused_index_) {
            apply_focus_to_index(fi);
        }
        if (row_idx >= rows_.size() || rows_[row_idx].native_ctrl != edit) return;
    }

    commit_number_row_text(row_idx, false, false);
    if (row_idx >= rows_.size() || rows_[row_idx].native_ctrl != edit) return;
    RowModel& r = rows_[row_idx];
    double next = std::clamp(r.current_number + delta, r.min_number, r.max_number);
    if (r.is_integer) {
        next = std::clamp(std::round(next), r.min_number, r.max_number);
    }
    if (next == 0.0) next = 0.0;

    const bool changed = (next != r.current_number);
    const bool was_out_of_range = std::exchange(r.number_out_of_range, false);
    r.current_number = next;
    if (r.native_ctrl) {
        ScopedFlag guard(suppress_control_events_);
        const std::string canonical = format_number_clean(r.current_number, r.is_integer);
        if (canonical != get_ctrl_utf8(r.native_ctrl)) {
            if (::GetFocus() == r.native_ctrl) {
                set_edit_utf8_caret_end(r.native_ctrl, canonical);
            } else {
                set_ctrl_utf8(r.native_ctrl, canonical);
            }
        }
    }
    if (was_out_of_range && viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
    if (!changed) return;

    if (r.kind == RowKind::AppearanceSnapToGridAmount) {
        settings_.snap_to_grid_amount = std::clamp(static_cast<int>(std::llround(next)), 1, 45);
        emit_settings_change();
    } else if (r.kind == RowKind::AppearanceViewportExportPadding) {
        settings_.viewport_export_padding = std::clamp(static_cast<int>(std::llround(next)), 0, 100);
        emit_settings_change();
    } else if (r.kind == RowKind::PackageNumber) {
        set_package_setting_value(r.package_id, r.setting_key, JsonValue(next));
    }
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::start_number_spinner(size_t row_idx, int dir) {
    stop_number_spinner();
    if (closing() || row_idx >= rows_.size() || dir == 0 || !viewport_hwnd_) return;
    const HWND edit = rows_[row_idx].native_ctrl;
    step_number_row(row_idx, static_cast<double>(dir), false);
    if (!edit || !viewport_hwnd_ || closing()
        || row_idx >= rows_.size() || rows_[row_idx].native_ctrl != edit) return;
    const RowModel& r = rows_[row_idx];
    if (r.disabled || (dir > 0 ? (r.current_number >= r.max_number) : (r.current_number <= r.min_number))) {
        return;
    }
    spinner_row_ = static_cast<int>(row_idx);
    spinner_dir_ = dir;
    spinner_repeating_ = false;
    const HWND viewport = viewport_hwnd_;
    ::SetCapture(viewport);
    if (spinner_row_ != static_cast<int>(row_idx)) return;
    if (::GetCapture() != viewport
        || !::SetTimer(viewport, kTimerNumberSpinner, kNumberSpinnerInitialDelayMs, nullptr)) {
        stop_number_spinner();
    }
}

void SettingsDialog::stop_number_spinner() noexcept {
    if (std::exchange(spinner_row_, -1) < 0) return;
    spinner_dir_ = 0;
    spinner_repeating_ = false;
    if (viewport_hwnd_ && ::IsWindow(viewport_hwnd_)) {
        ::KillTimer(viewport_hwnd_, kTimerNumberSpinner);
        if (::GetCapture() == viewport_hwnd_) {
            ::ReleaseCapture();
        }
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void SettingsDialog::on_number_spinner_timer() {
    if (spinner_row_ < 0 || static_cast<size_t>(spinner_row_) >= rows_.size()
        || spinner_dir_ == 0 || !viewport_hwnd_ || closing()) {
        stop_number_spinner();
        return;
    }
    if ((::GetKeyState(VK_LBUTTON) & 0x8000) == 0) {
        stop_number_spinner();
        return;
    }
    const size_t idx = static_cast<size_t>(spinner_row_);
    const RowModel& r = rows_[idx];
    const HWND edit = r.native_ctrl;
    POINT pt{};
    if (::GetCursorPos(&pt) && ::ScreenToClient(viewport_hwnd_, &pt)) {
        const RECT viewport = viewport_bounds();
        if (!pt_in_rect(viewport, pt.x, pt.y)
            || control_part_at(r, pt.x, pt.y + scroll_y_) != (spinner_dir_ > 0 ? 2 : 3)) {
            stop_number_spinner();
            return;
        }
    }
    if (!spinner_repeating_) {
        spinner_repeating_ = true;
        if (!::SetTimer(viewport_hwnd_, kTimerNumberSpinner, kNumberSpinnerRepeatIntervalMs, nullptr)) {
            stop_number_spinner();
            return;
        }
    }
    step_number_row(idx, static_cast<double>(spinner_dir_), false);
    if (spinner_row_ != static_cast<int>(idx)) return;
    if (idx >= rows_.size() || rows_[idx].native_ctrl != edit) {
        stop_number_spinner();
        return;
    }
    const RowModel& after = rows_[idx];
    if (after.disabled
        || (spinner_dir_ > 0 ? (after.current_number >= after.max_number) : (after.current_number <= after.min_number))) {
        stop_number_spinner();
    }
}

float SettingsDialog::ToggleTransition::eased_progress(AnimationClock::time_point now) const noexcept {
    if (!active()) return 1.0f;
    const float elapsed_ms = std::chrono::duration<float, std::milli>(now - started).count();
    const float fraction = std::clamp(elapsed_ms / duration_ms, 0.0f, 1.0f);
    return motion::bezier_ease(fraction, 0.25f, 0.1f, 0.25f, 1.0f);
}

float SettingsDialog::ToggleTransition::value(AnimationClock::time_point now) const noexcept {
    return std::lerp(from, target ? 1.0f : 0.0f, eased_progress(now));
}

float SettingsDialog::ToggleTransition::update(
    bool next, float full_ms, AnimationClock::time_point now
) noexcept {
    if (!active() && next == target) return target ? 1.0f : 0.0f;
    const float progress = eased_progress(now);
    const float current = std::lerp(from, target ? 1.0f : 0.0f, progress);
    if (next != target) {
        // The CSS reversing shortening factor uses the old eased progress rather than elapsed time.
        shortening = std::clamp(1.0f - shortening + shortening * progress, 0.0f, 1.0f);
        from = current;
        target = next;
        started = now;
        duration_ms = full_ms * shortening;
    } else if (progress == 1.0f) {
        finish();
    }
    return current;
}

bool SettingsDialog::switch_control_focused(const RowModel& row) const noexcept {
    return !row.disabled && keyboard_focus_visible_ && ::GetFocus() == row.native_ctrl;
}

SettingsDialog::SwitchVisual::Frame SettingsDialog::sample_switch(
    RowModel& row, bool focused, AnimationClock::time_point now
) noexcept {
    auto& visual = row.switch_visual;
    if (!visual) visual.emplace(row.current_bool, focused);
    SwitchVisual::Frame frame{
        visual->track.update(row.current_bool, kSwitchTrackMs, now),
        visual->thumb.update(row.current_bool, kSwitchThumbMs, now),
        visual->halo.update(focused, kSwitchTrackMs, now),
    };
    if (visual->active() && !switch_animation_tick_.active()
        && !switch_animation_tick_.start(viewport_hwnd_, kTimerSwitchAnimation)) {
        visual->finish();
        const float check = row.current_bool ? 1.0f : 0.0f;
        return {check, check, focused ? 1.0f : 0.0f};
    }
    return frame;
}

void SettingsDialog::paint_switch_control(RowModel& row, HDC dc) {
    RECT bounds{};
    if (!::GetClientRect(row.native_ctrl, &bounds) || ::IsRectEmpty(&bounds)) return;
    if (number_bg_brush_) ::FillRect(dc, &bounds, number_bg_brush_);
    else fill_rect_solid(dc, bounds, to_colorref(theme_.chain_editor_bg));
    const auto frame = sample_switch(row, switch_control_focused(row), AnimationClock::now());
    SwitchPaintTile(dc, dpi_).paint(dc, bounds, theme_, frame.track, frame.thumb, frame.halo, row.disabled);
}

void SettingsDialog::sync_switch_check(const RowModel& row) noexcept {
    if (!row.native_ctrl) return;
    const LRESULT check = row.current_bool ? BST_CHECKED : BST_UNCHECKED;
    if (::SendMessageW(row.native_ctrl, BM_GETCHECK, 0, 0) != check) {
        ::SendMessageW(row.native_ctrl, BM_SETCHECK, static_cast<WPARAM>(check), 0);
        ::InvalidateRect(row.native_ctrl, nullptr, FALSE);
    } else if (row.switch_visual && row.switch_visual->active()) {
        ::InvalidateRect(row.native_ctrl, nullptr, FALSE);
    }
}

void SettingsDialog::on_switch_animation_tick() noexcept {
    if (!switch_animation_tick_.consume()) return;
    if (!::IsWindowVisible(viewport_hwnd_)) {
        switch_animation_tick_.stop();
        return;
    }
    const RECT client = viewport_bounds();
    bool visible_animation = false;
    const auto now = AnimationClock::now();
    for (const auto& row : rows_) {
        if (!row.switch_visual || !row.switch_visual->active()) continue;
        RECT paint = row.primary_rect;
        ::OffsetRect(&paint, 0, -scroll_y_);
        const int pad = dp(kSwitchHaloCss, dpi_) + 1;
        ::InflateRect(&paint, pad, pad);
        RECT clipped{};
        if (::IntersectRect(&clipped, &paint, &client)) {
            if (row.native_ctrl) ::InvalidateRect(row.native_ctrl, nullptr, FALSE);
            if (!row.native_ctrl || row.switch_visual->halo.active()) {
                invalidate_layout_rect(viewport_hwnd_, clipped);
            }
            visible_animation |= row.switch_visual->unfinished(now);
        }
    }
    if (!visible_animation || !switch_animation_tick_.request()) switch_animation_tick_.stop();
}

void SettingsDialog::on_tab_animation_tick() noexcept {
    if (!tab_animation_tick_.consume()) return;
    if (!::IsWindowVisible(modal_hwnd_)) {
        tab_animation_tick_.stop();
        return;
    }

    const auto now = AnimationClock::now();
    const int spread = dp(kTabFocusSpreadCss, dpi_);
    bool pending = false;
    bool main_changed = false;
    for (const auto& tab : main_tab_visuals_) {
        main_changed |= tab.active();
        pending |= tab.unfinished(now);
    }
    if (main_changed) {
        RECT dirty = tab_bar_rect_;
        ::InflateRect(&dirty, spread, spread);
        invalidate_layout_rect(modal_hwnd_, dirty);
    }
    if (viewport_hwnd_) {
        // Repaint the child portion of the main shadow, including the final frame.
        const RECT main_shadow{0, 0, viewport_rect_.right - viewport_rect_.left, spread};
        invalidate_layout_rect(viewport_hwnd_, main_shadow);
        if (!sub_tab_rects_.empty() && std::ranges::any_of(python_tab_visuals_, &TabVisual::active)) {
            RECT dirty{content_left_, sub_tab_rects_.front().top - scroll_y_,
                content_left_ + content_width_, sub_tab_rects_.back().bottom - scroll_y_};
            ::InflateRect(&dirty, spread, spread);
            const RECT client = viewport_bounds();
            if (::IntersectRect(&dirty, &dirty, &client)) {
                invalidate_layout_rect(viewport_hwnd_, dirty);
                pending |= std::ranges::any_of(python_tab_visuals_, [now](const TabVisual& tab) {
                    return tab.unfinished(now);
                });
            }
        }
    }
    if (!pending || !tab_animation_tick_.request()) tab_animation_tick_.stop();
}

const RECT* SettingsDialog::row_control_bounds(RowControlPress press) const noexcept {
    if (press.row >= rows_.size() || rows_[press.row].disabled) return nullptr;
    const auto& row = rows_[press.row];
    if (press.kind == FocusKind::RowToggle) return &row.primary_rect;
    if (press.kind == FocusKind::RowCacheClear && row.kind == RowKind::PackageCache && row.current_bool) {
        return &row.secondary_rect;
    }
    if (row.kind == RowKind::EnvironmentStartupTemplate) {
        if (press.kind == FocusKind::RowTemplatePick) return &row.primary_rect;
        if (press.kind == FocusKind::RowTemplateClear) return &row.secondary_rect;
    }
    return nullptr;
}

void SettingsDialog::invalidate_row_button(RowControlPress press) noexcept {
    if (!viewport_hwnd_ || press.kind == FocusKind::RowToggle || press.kind == FocusKind::RowTemplatePick) return;
    if (press.kind == FocusKind::RowTemplateClear && template_clear_hwnd_) {
        ::InvalidateRect(template_clear_hwnd_, nullptr, FALSE);
    }
    if (const auto* bounds = row_control_bounds(press)) {
        RECT paint = *bounds;
        ::OffsetRect(&paint, 0, -scroll_y_);
        const int spread = dp(3, dpi_);
        ::InflateRect(&paint, spread, spread);
        invalidate_layout_rect(viewport_hwnd_, paint);
    }
}

void SettingsDialog::begin_row_control_press(FocusKind kind, size_t row, HWND capture) noexcept {
    const RowControlPress press{kind, row, capture ? capture : viewport_hwnd_};
    if (!viewport_hwnd_ || closing() || !row_control_bounds(press)) return;
    if (!capture) ::SetCapture(viewport_hwnd_);
    if (::GetCapture() == press.capture) {
        pressed_row_control_ = press;
        invalidate_row_button(press);
    }
}

void SettingsDialog::cancel_row_control_press() noexcept {
    const auto press = std::exchange(pressed_row_control_, std::nullopt);
    if (template_clear_hwnd_ && ::GetCapture() == template_clear_hwnd_) {
        // Clear is a real push button. Let USER32 cancel its own tracking.
        ::SendMessageW(template_clear_hwnd_, WM_CANCELMODE, 0, 0);
    }
    if (!press) return;
    if (::GetCapture() == press->capture) ::ReleaseCapture();
    invalidate_row_button(*press);
}

bool SettingsDialog::row_control_release_inside(RowControlPress press, POINT point) const noexcept {
    const auto* bounds = row_control_bounds(press);
    if (::GetCapture() != press.capture || closing() || !bounds || !viewport_hwnd_) return false;
    RECT client{};
    ::GetClientRect(viewport_hwnd_, &client);
    if (!::PtInRect(&client, point)) return false;
    return pt_in_rect(*bounds, point.x, point.y + scroll_y_);
}

bool SettingsDialog::release_row_control_press(int x, int y) {
    if (!pressed_row_control_ || pressed_row_control_->capture != viewport_hwnd_) return false;
    const auto press = *pressed_row_control_;
    const bool inside = row_control_release_inside(press, {x, y});
    cancel_row_control_press();
    if (inside) {
        if (press.kind == FocusKind::RowCacheClear) clear_cache_row(press.row);
        else if (press.kind == FocusKind::RowToggle) toggle_row(press.row);
        else if (press.kind == FocusKind::RowTemplatePick) pick_startup_template();
    }
    return true;
}

void SettingsDialog::refresh_package_cache_row(size_t row_idx) {
    const auto& row = rows_[row_idx];
    sync_switch_check(row);
    const bool clear_enabled = !row.disabled && row.current_bool;
    int toggle_focus_idx = -1;
    bool clear_lost_focus = false;
    for (int fi = 0; fi < static_cast<int>(focus_order_.size()); ++fi) {
        auto& entry = focus_order_[static_cast<size_t>(fi)];
        if (entry.row_index != static_cast<int>(row_idx)) continue;
        if (entry.kind == FocusKind::RowCacheClear) {
            entry.enabled = clear_enabled;
            clear_lost_focus = !clear_enabled && focused_index_ == fi;
        } else if (entry.kind == FocusKind::RowToggle) {
            toggle_focus_idx = fi;
        }
    }
    if (clear_lost_focus && toggle_focus_idx >= 0) apply_focus_to_index(toggle_focus_idx);

    RECT bounds{};
    ::UnionRect(&bounds, &row.primary_rect, &row.secondary_rect);
    ::OffsetRect(&bounds, 0, -scroll_y_);
    const int padding = dp(kSwitchHaloCss, dpi_) + 2;
    ::InflateRect(&bounds, padding, padding);
    invalidate_layout_rect(viewport_hwnd_, bounds);
}

void SettingsDialog::toggle_row(size_t row_idx) {
    if (closing() || row_idx >= rows_.size()) return;
    RowModel& r = rows_[row_idx];
    if (!is_switch_kind(r.kind) || r.disabled) return;

    if (r.kind == RowKind::PackageCache) {
        if (!r.current_bool) {
            if (!callbacks_.on_cache_action
                || !callbacks_.on_cache_action(r.package_id, r.setting_key, r.cache_directory_key, false)) {
                notify_status_message("Could not schedule cache folder creation.");
            }
            return;
        }
        r.current_string.clear();
        r.current_bool = false;
        set_package_setting_value(r.package_id, r.setting_key, JsonValue(std::string{}));
        refresh_package_cache_row(row_idx);
        return;
    }

    r.current_bool = !r.current_bool;
    sync_switch_check(r);
    switch (r.kind) {
        case RowKind::AppearanceAnimateChain:
            settings_.animate_chain = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::AppearanceShowMinimap:
            settings_.show_minimap = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::AppearanceSnapToGrid:
            settings_.snap_to_grid = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::AdvancedCheckUpdates:
            settings_.check_for_updates_on_startup = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::AdvancedHardwareAcceleration:
            settings_.hardware_acceleration = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::AdvancedAllowMultipleInstances:
            settings_.allow_multiple_instances = r.current_bool;
            emit_settings_change();
            break;
        case RowKind::PackageToggle:
            set_package_setting_value(r.package_id, r.setting_key, JsonValue(r.current_bool));
            break;
        default:
            break;
    }
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::pick_startup_template() {
    if (!modal_hwnd_ || in_child_file_dialog_ || template_text_drag_active_ || closing()) return;

    OpenDialogRequest req;
    req.default_path = utf8_to_wide(settings_.startup_template.empty()
        ? std::string_view(startup_template_last_path_)
        : parent_directory_path(settings_.startup_template, 1));
    req.filters = {{utf8_to_wide(tr("settings.environment.selectChain", "Select Chain")), {L"chn"}},
        {L"All Files", {L"*"}}};

    OpenDialogResult picked;
    {
        cancel_template_hint();
        ScopedFlag guard(in_child_file_dialog_, true);
        picked = show_open_dialog_native(modal_hwnd_, req, callbacks_.open_dialog_session);
    }
    if (closing()) return;
    if (!picked.error.empty()) {
        notify_status_message(std::move(picked.error));
        return;
    }
    if (picked.path.empty()) return;

    const std::string chosen = wide_to_utf8(picked.path.native());
    if (chosen.empty()) return;
    startup_template_last_path_ = parent_directory_path(chosen, 1);
    if (chosen == settings_.startup_template) return;

    settings_.startup_template = chosen;
    update_startup_template_field();
    emit_settings_change();
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::clear_startup_template() {
    if (closing() || in_child_file_dialog_) return;
    if (settings_.startup_template.empty()) return;
    cancel_template_hint();
    settings_.startup_template.clear();
    update_startup_template_field();
    emit_settings_change();
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void SettingsDialog::update_startup_template_field() {
    if (rows_.empty() || rows_.front().kind != RowKind::EnvironmentStartupTemplate) return;
    if (pressed_row_control_ && pressed_row_control_->template_selection) cancel_row_control_press();
    auto& row = rows_.front();
    row.current_string = settings_.startup_template;
    if (row.native_ctrl) {
        const auto filename = utf8_to_wide(file_input_display_basename(row.current_string));
        ::SetWindowTextW(row.native_ctrl, filename.c_str());
        ::InvalidateRect(row.native_ctrl, nullptr, FALSE);
    }
}

void SettingsDialog::clear_cache_row(size_t row_idx) {
    if (closing() || row_idx >= rows_.size()) return;
    const RowModel& r = rows_[row_idx];
    if (r.disabled || !r.current_bool) return;
    if (callbacks_.on_cache_action
        && callbacks_.on_cache_action(r.package_id, r.setting_key, r.cache_directory_key, true)) {
        notify_status_message("Clearing " + r.title + "...");
    } else {
        notify_status_message("Could not schedule cache clear.");
    }
}

LRESULT CALLBACK SettingsDialog::modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    SettingsDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<SettingsDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<SettingsDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->modal_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT CALLBACK SettingsDialog::viewport_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    SettingsDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<SettingsDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<SettingsDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->viewport_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT SettingsDialog::modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == WM_TIMER && wparam == kTimerTemplateHint) {
        // KillTimer can leave a previous tick queued even after a new hover starts.
        if (template_hint_deadline_ && template_hint_deadline_ <= ::GetTickCount64()) {
            ::KillTimer(hwnd, kTimerTemplateHint);
            template_hint_deadline_ = 0;
            refresh_template_hint(true);
        }
        return 0;
    }
    if (msg == WM_TIMER && wparam == kTimerModalFade) {
        advance_modal_fade();
        return 0;
    }
    if (msg == WM_TIMER && wparam == kTimerTabAnimation) {
        on_tab_animation_tick();
        return 0;
    }
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case kWmSettingsRefreshLocale:
            apply_pending_locale_refresh();
            return 0;
        case WM_SETCURSOR:
            if (handle_modal_set_cursor(hwnd, lparam)) {
                return TRUE;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_ACTIVATE: {
            const WORD state = LOWORD(wparam);
            if (state == WA_INACTIVE) {
                template_hint_under_pointer_ = false;
                cancel_template_hint();
                space_pressed_focus_ = -1;
                cancel_modal_press();
                cancel_python_tab_press();
                cancel_row_control_press();
                stop_number_spinner();
            } else if (state == WA_ACTIVE && !in_child_file_dialog_ && !close_requested_) {
                HWND target = hwnd;
                if (focused_index_ >= 0 && static_cast<size_t>(focused_index_) < focus_order_.size()
                    && focus_order_[static_cast<size_t>(focused_index_)].enabled) {
                    HWND fh = focus_order_[static_cast<size_t>(focused_index_)].hwnd;
                    if (fh && ::IsWindowVisible(fh) && ::IsWindowEnabled(fh)) {
                        target = fh;
                    }
                }
                if (::GetFocus() != target) {
                    ::SetFocus(target);
                }
            }
            ::InvalidateRect(hwnd, nullptr, FALSE);
            if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            return 0;
        }
        case WM_NCHITTEST:
            return HTCLIENT;
        case WM_DPICHANGED:
            if (!applying_window_bounds_) {
                sync_owner_bounds();
            }
            return 0;
        case WM_SIZE:
            if (applying_window_bounds_) {
                return 0;
            }
            layout_modal_and_viewport();
            ::InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_MOVE:
            if (!applying_window_bounds_) {
                refresh_anchored_windows();
            }
            return 0;
        case WM_SHOWWINDOW:
            if (!wparam) {
                template_hint_under_pointer_ = false;
                cancel_template_hint();
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MOUSEMOVE: {
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = hwnd;
            ::TrackMouseEvent(&tme);
            handle_modal_mouse_move(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        }
        case WM_MOUSELEAVE:
            if (hover_modal_part_ != ModalPart::None) {
                hover_modal_part_ = ModalPart::None;
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_LBUTTONDOWN:
            handle_modal_press(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        case WM_LBUTTONUP:
            handle_modal_release(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        case WM_CAPTURECHANGED:
        case WM_CANCELMODE:
            cancel_modal_press();
            return 0;
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            paint_modal(hdc);
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE:
            close_from_user(false);
            return 0;
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

LRESULT SettingsDialog::viewport_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (const auto uia = scroll_accessibility_.message(msg, wparam, lparam)) return *uia;
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case WM_SETCURSOR:
            if (handle_viewport_set_cursor(hwnd, lparam)) {
                return TRUE;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MEASUREITEM: {
            auto* mis = reinterpret_cast<MEASUREITEMSTRUCT*>(lparam);
            if (mis && mis->CtlType == ODT_COMBOBOX) {
                mis->itemHeight = static_cast<UINT>(dp(kSelectOptionHeightCss, dpi_));
                return TRUE;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_NOTIFY: {
            const auto* header = reinterpret_cast<const NMHDR*>(lparam);
            if (header && header->code == NM_CUSTOMDRAW) {
                const auto* drawing = reinterpret_cast<const NMCUSTOMDRAW*>(lparam);
                if (drawing->dwDrawStage == CDDS_PREPAINT) {
                    const auto row = std::ranges::find_if(rows_, [&](const RowModel& item) {
                        return item.native_ctrl == header->hwndFrom && is_switch_kind(item.kind);
                    });
                    if (row != rows_.end()) {
                        paint_switch_control(*row, drawing->hdc);
                        return CDRF_SKIPDEFAULT;
                    }
                }
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_DRAWITEM: {
            const auto* dis = reinterpret_cast<const DRAWITEMSTRUCT*>(lparam);
            if (dis && dis->CtlType == ODT_BUTTON && template_clear_hwnd_ && dis->hwndItem == template_clear_hwnd_) {
                paint_template_clear(*dis);
                return TRUE;
            }
            if (dis && handle_combo_draw_item(*dis)) {
                return TRUE;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        }
        case WM_CTLCOLOREDIT:
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wparam);
            HWND ctrl = reinterpret_cast<HWND>(lparam);
            const bool enabled = (!ctrl || ::IsWindowEnabled(ctrl) != FALSE);
            if (msg == WM_CTLCOLOREDIT
                || (ctrl && (::GetWindowSubclass(ctrl, number_edit_proc, kNumberEditSubclass, nullptr)
                    || ::GetWindowSubclass(ctrl, template_control_proc, kTemplateEditSubclass, nullptr)))) {
                ::SetTextColor(hdc, number_text_color(theme_, !enabled));
                ::SetBkColor(hdc, to_colorref(theme_.chain_editor_bg));
                return reinterpret_cast<LRESULT>(
                    number_bg_brush_ ? number_bg_brush_ : ::GetStockObject(BLACK_BRUSH)
                );
            }
            ::SetTextColor(hdc, to_colorref(enabled ? theme_.fg_000 : theme_.fg_300));
            ::SetBkColor(hdc, to_colorref(theme_.input_bg));
            return reinterpret_cast<LRESULT>(input_bg_brush_ ? input_bg_brush_ : ::GetStockObject(BLACK_BRUSH));
        }
        case WM_TIMER:
            if (static_cast<UINT_PTR>(wparam) == kTimerSwitchAnimation) {
                on_switch_animation_tick();
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerWheelScroll) {
                if (in_child_file_dialog_) wheel_scroll_.cancel();
                const int next = wheel_scroll_.advance(scroll_y_, max_scroll_y_);
                if (next != scroll_y_) apply_scroll_y(next);
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerNumberSpinner) {
                on_number_spinner_timer();
                return 0;
            }
            if (static_cast<UINT_PTR>(wparam) == kTimerScrollbarPage) {
                if (!scroll_page_timer_armed_) return 0;
                ::KillTimer(hwnd, kTimerScrollbarPage);
                scroll_page_timer_armed_ = false;
                POINT point{};
                if (in_child_file_dialog_ || closing() || ::GetCapture() != hwnd) {
                    stop_scrollbar_gesture();
                } else if (::GetCursorPos(&point) && ::ScreenToClient(hwnd, &point)) {
                    if (scrollbar_page_direction(point) == scroll_page_direction_) {
                        page_scrollbar();
                        update_scrollbar_page_timer(point, kScrollbarPageRepeatDelayMs);
                    }
                }
                return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MOUSEMOVE: {
            const POINT point{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)};
            if (scroll_thumb_grab_ >= 0) {
                move_scrollbar_thumb(static_cast<int>(point.y));
                return 0;
            }
            if (scroll_page_direction_ != 0) {
                update_scrollbar_page_timer(point, kScrollbarPageRepeatDelayMs);
                return 0;
            }
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = hwnd;
            ::TrackMouseEvent(&tme);
            if (::PtInRect(&scroll_track_, point)) {
                stop_number_spinner();
                clear_viewport_hover();
            } else {
                handle_viewport_mouse_move(point.x, point.y);
            }
            return 0;
        }
        case WM_MOUSELEAVE:
            refresh_viewport_hover();
            return 0;
        case WM_LBUTTONDOWN:
        case WM_LBUTTONDBLCLK:
            if (!closing() && !begin_scrollbar_gesture(
                    POINT{GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)},
                    (wparam & MK_SHIFT) != 0)) {
                handle_viewport_click(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam), msg, wparam);
            }
            return 0;
        case WM_LBUTTONUP:
            cancel_python_tab_press();
            if (release_row_control_press(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam))) return 0;
            if (scroll_thumb_grab_ >= 0) {
                move_scrollbar_thumb(GET_Y_LPARAM(lparam));
            }
            [[fallthrough]];
        case WM_CAPTURECHANGED:
        case WM_CANCELMODE:
            cancel_python_tab_press();
            cancel_row_control_press();
            stop_scrollbar_gesture();
            stop_number_spinner();
            return 0;
        case WM_COMMAND: {
            if (suppress_control_events_ || closing()) return 0;
            const int id = LOWORD(wparam);
            const int code = HIWORD(wparam);
            HWND ctrl = reinterpret_cast<HWND>(lparam);
            if (ctrl && ctrl == template_clear_hwnd_) {
                if (code == BN_SETFOCUS) {
                    focused_index_ = find_focus_index_for_hwnd(ctrl);
                    if (!rows_.empty()) ensure_content_range_visible(rows_.front().y0, rows_.front().y1);
                } else if (code == BN_CLICKED) {
                    clear_startup_template();
                }
                if (code == BN_SETFOCUS || code == BN_KILLFOCUS) {
                    ::InvalidateRect(ctrl, nullptr, FALSE);
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                }
                return 0;
            }

            for (size_t i = 0; i < rows_.size(); ++i) {
                if (!ctrl || rows_[i].native_ctrl != ctrl) continue;
                if (is_switch_kind(rows_[i].kind)) {
                    const int focus = find_focus_index_for_hwnd(ctrl);
                    if (code == BN_SETFOCUS && focus >= 0 && focused_index_ != focus) {
                        focused_index_ = focus;
                        space_pressed_focus_ = -1;
                        set_keyboard_focus_visible(true);
                        ensure_content_range_visible(rows_[i].y0, rows_[i].y1);
                    } else if (code == BN_KILLFOCUS && space_pressed_focus_ == focus) {
                        space_pressed_focus_ = -1;
                    } else if (code == BN_CLICKED && !in_child_file_dialog_) {
                        toggle_row(i);
                    }
                    if (code == BN_SETFOCUS || code == BN_KILLFOCUS) {
                        ::InvalidateRect(ctrl, nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    }
                    return 0;
                }
                if (rows_[i].control_id != id) continue;

                const bool is_combo = (rows_[i].kind == RowKind::AppearanceTheme
                    || rows_[i].kind == RowKind::AppearanceLanguage
                    || rows_[i].kind == RowKind::PackageDropdown);
                if (is_combo) {
                    if (code == CBN_SETFOCUS) {
                        focused_index_ = find_focus_index_for_hwnd(ctrl);
                        ensure_content_range_visible(rows_[i].y0, rows_[i].y1);
                        if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    } else if (code == CBN_KILLFOCUS || code == CBN_CLOSEUP || code == CBN_DROPDOWN) {
                        if (code == CBN_DROPDOWN) wheel_scroll_.cancel();
                        ::InvalidateRect(ctrl, nullptr, FALSE);
                        if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    } else if (code == CBN_SELCHANGE) {
                        commit_dropdown_row(i);
                    }
                } else if (rows_[i].kind == RowKind::EnvironmentStartupTemplate) {
                    if (code == EN_SETFOCUS) {
                        focused_index_ = find_focus_index_for_hwnd(ctrl);
                        ensure_content_range_visible(rows_[i].y0, rows_[i].y1);
                        arm_template_hint();
                    } else if (code == EN_KILLFOCUS) {
                        cancel_template_hint();
                    }
                    if (code == EN_SETFOCUS || code == EN_KILLFOCUS) {
                        ::InvalidateRect(ctrl, nullptr, FALSE);
                        invalidate_row_button({FocusKind::RowTemplateClear, i});
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    }
                } else {
                    if (code == EN_SETFOCUS) {
                        focused_index_ = find_focus_index_for_hwnd(ctrl);
                        ensure_content_range_visible(rows_[i].y0, rows_[i].y1);
                        if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    } else if (code == EN_CHANGE) {
                        commit_number_row_text(i, false, false);
                    } else if (code == EN_KILLFOCUS) {
                        commit_number_row_text(i, true, false);
                        if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    }
                }
                return 0;
            }
            return 0;
        }
        case WM_NCDESTROY:
            scroll_accessibility_.close();
            template_hint_under_pointer_ = false;
            cancel_template_hint();
            stop_scrollbar_gesture();
            cancel_row_control_press();
            space_pressed_focus_ = -1;
            switch_animation_tick_.stop();
            wheel_scroll_.cancel();
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            paint_viewport(hdc);
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

} // namespace cn::app
