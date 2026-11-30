#include "platform/dependency_dialog.hpp"

#include "platform/editor_scale.hpp"
#include "platform/modal_paint_buffer.hpp"
#include "platform/stock_commands.hpp"
#include "render/text_shaper.hpp"

#include <commctrl.h>
#include <windowsx.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string_view>

namespace cn::app {
namespace {

constexpr wchar_t kDepsModalClassName[] = L"ChaiNNerCDependencyModalWnd";
constexpr wchar_t kDepsViewportClassName[] = L"ChaiNNerCDependencyViewportWnd";
constexpr int kCtrlIdModeCombo = 8401;
constexpr int kCtrlIdConsoleEdit = 8402;
constexpr UINT kWmDepsRefreshState = WM_APP + 25;
constexpr UINT kWmDepsRefreshLocale = WM_APP + 26;
constexpr UINT kWmDepsPlaceControls = WM_APP + 27;
constexpr UINT_PTR kTimerWheelScroll = 0x7431;
constexpr UINT_PTR kTimerModalMotion = 0x7432;
constexpr UINT_PTR kTimerDisclosure = 0x7433;
constexpr UINT_PTR kAdvancedControlSubclass = 1;

// Stock Chakra UI v2.8.2 theme + DependencyContext.tsx modal geometry (CSS px):
//   Modal isCentered, scrollBehavior="inside", ModalContent maxW="750px" (no explicit height),
//   Chakra maxH="calc(100% - 7.5rem)" (120px), ModalHeader py=4 + xl lineHeight=30 (62px),
//   ModalFooter py=4 + md Button h=10 (72px), ModalBody px=6 (24px) py=2 (8px).
constexpr int kModalMaxWidthCss = 750;
constexpr int kModalVerticalInsetCss = 120;
constexpr int kModalHeaderHeightCss = 62;
constexpr int kModalFooterHeightCss = 72;
constexpr int kModalBodyPadXCss = 24;
constexpr int kModalBodyPadYCss = 8;
constexpr int kConsoleHeightCss = 128; // Stock Textarea h="8rem".
constexpr float kDisabledButtonOpacity = 0.4f;
// Chakra's sm Button: a 1em left icon of its 14px label and a 0.5rem gap before the label.
constexpr int kButtonIconSizeCss = 14;
constexpr int kButtonIconGapCss = 8;
constexpr int kButtonIconCss = kButtonIconSizeCss + kButtonIconGapCss;
// Chakra's filled InfoIcon at 1em of the 16px accordion header text.
constexpr int kInfoIconCss = 16;

struct ScopedFlag {
    bool& flag;
    bool prev;
    explicit ScopedFlag(bool& f, bool val = true) noexcept : flag(f), prev(f) { flag = val; }
    ~ScopedFlag() { flag = prev; }
    ScopedFlag(const ScopedFlag&) = delete;
    ScopedFlag& operator=(const ScopedFlag&) = delete;
};

class ConsoleFontRegistration {
public:
    ConsoleFontRegistration() {
        const auto fonts_dir = resolve_default_fonts_dir();
        if (fonts_dir.empty()) return;
        path_ = fonts_dir / L"Roboto Mono" / L"RobotoMono-VariableFont_wght.ttf";
        if (::AddFontResourceExW(path_.c_str(), FR_PRIVATE, nullptr) == 0) path_.clear();
    }

    ~ConsoleFontRegistration() {
        if (!path_.empty()) ::RemoveFontResourceExW(path_.c_str(), FR_PRIVATE, nullptr);
    }

    ConsoleFontRegistration(const ConsoleFontRegistration&) = delete;
    ConsoleFontRegistration& operator=(const ConsoleFontRegistration&) = delete;
    bool available() const noexcept { return !path_.empty(); }

private:
    std::filesystem::path path_;
};

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::wstring utf8_to_wide_crlf(std::string_view s) {
    std::string norm;
    norm.reserve(s.size() + 32u);
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\r') {
            if (i + 1u < s.size() && s[i + 1u] == '\n') {
                norm.append("\r\n");
                ++i;
            } else {
                norm.append("\r\n");
            }
        } else if (s[i] == '\n') {
            norm.append("\r\n");
        } else {
            norm.push_back(s[i]);
        }
    }
    return utf8_to_wide(norm);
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

int css_border_px(UINT dpi) noexcept {
    return std::max(1, static_cast<int>(dpi / 96u));
}

RECT center_dependency_modal(const RECT& area, int width, int height) noexcept {
    const LONG left = area.left + (area.right - area.left - width + 1) / 2;
    const LONG top = area.top + (area.bottom - area.top - height + 1) / 2;
    return {left, top, left + width, top + height};
}

COLORREF to_colorref(RgbaColor c) noexcept {
    return RGB(c.r8(), c.g8(), c.b8());
}

COLORREF blend_rgb(COLORREF a, COLORREF b, float t) noexcept {
    const float u = 1.0f - t;
    const int r = std::clamp(static_cast<int>(std::lround(GetRValue(a) * u + GetRValue(b) * t)), 0, 255);
    const int g = std::clamp(static_cast<int>(std::lround(GetGValue(a) * u + GetGValue(b) * t)), 0, 255);
    const int bl = std::clamp(static_cast<int>(std::lround(GetBValue(a) * u + GetBValue(b) * t)), 0, 255);
    return RGB(r, g, bl);
}

bool pt_in_rect(const RECT& rc, int x, int y) noexcept {
    return rc.right > rc.left && rc.bottom > rc.top
        && x >= rc.left && x < rc.right && y >= rc.top && y < rc.bottom;
}

SIZE window_client_size(HWND window) noexcept {
    RECT client{};
    ::GetClientRect(window, &client);
    return {client.right, client.bottom};
}

HFONT create_ui_font_pixels(int pixels, int weight, const wchar_t* face, DWORD pitch_and_family) noexcept {
    return ::CreateFontW(
        -pixels, 0, 0, 0, weight, FALSE, FALSE, FALSE,
        DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY, pitch_and_family, face
    );
}

HFONT create_ui_font(UINT dpi, int css_px, int weight, const wchar_t* face) noexcept {
    return create_ui_font_pixels(dp(css_px, dpi), weight, face, DEFAULT_PITCH | FF_SWISS);
}

void sync_control_font(HWND control, HFONT& font, int pixels, const wchar_t* face, DWORD pitch) noexcept {
    if (!control) return;
    LOGFONTW current{};
    if (font && ::GetObjectW(font, sizeof(current), &current) && current.lfHeight == -pixels) return;
    const HFONT next = create_ui_font_pixels(pixels, FW_NORMAL, face, pitch);
    if (!next) return;
    ::SendMessageW(control, WM_SETFONT, reinterpret_cast<WPARAM>(next), TRUE);
    if (font) ::DeleteObject(font);
    font = next;
}

void sync_combo_height(HWND combo, LONG height) noexcept {
    RECT window{};
    const auto field = ::SendMessageW(combo, CB_GETITEMHEIGHT, static_cast<WPARAM>(-1), 0);
    if (field == CB_ERR || !::GetWindowRect(combo, &window)) return;
    const LONG border = std::max(0L, window.bottom - window.top - static_cast<LONG>(field));
    const auto item = ::SendMessageW(combo, CB_GETITEMHEIGHT, 0, 0);
    const LONG target = std::max({1L, static_cast<LONG>(item), height - border});
    if (target != field) ::SendMessageW(combo, CB_SETITEMHEIGHT, static_cast<WPARAM>(-1), target);
}

bool clip_advanced_control(HWND control, const RECT& reveal, std::optional<RECT>& applied) noexcept {
    RECT window{}, visible{};
    if (!::GetWindowRect(control, &window)) return false;
    ::MapWindowPoints(nullptr, ::GetParent(control), reinterpret_cast<POINT*>(&window), 2);
    if (!::IntersectRect(&visible, &window, &reveal)) return false;
    if (::EqualRect(&visible, &window)) {
        if (applied && !::SetWindowRgn(control, nullptr, TRUE)) return false;
        applied.reset();
        return true;
    }
    ::OffsetRect(&visible, -window.left, -window.top);
    if (applied && ::EqualRect(&visible, &*applied)) return true;
    const HRGN region = ::CreateRectRgnIndirect(&visible);
    if (!region) return false;
    if (!::SetWindowRgn(control, region, TRUE)) {
        ::DeleteObject(region);
        return false;
    }
    applied = visible;
    return true;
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
        ? ::CreatePen(PS_SOLID, border_w, border)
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

void draw_horizontal_divider(HDC hdc, int x0, int y, int x1, COLORREF col, int thickness = 1) noexcept {
    if (x1 <= x0) return;
    const RECT rc{x0, y, x1, y + std::max(1, thickness)};
    fill_rect_solid(hdc, rc, col);
}

void draw_question_circle_icon(HDC hdc, const RECT& rc, COLORREF col, UINT dpi) noexcept {
    const int cx = (rc.left + rc.right) / 2;
    const int cy = (rc.top + rc.bottom) / 2;
    const int r = std::max<LONG>(5, std::min(rc.right - rc.left, rc.bottom - rc.top) / 2 - dp(2, dpi));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(1, dpi)), col);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    HGDIOBJ old_br = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));
    ::Ellipse(hdc, cx - r, cy - r, cx + r + 1, cy + r + 1);
    ::SelectObject(hdc, old_pen);
    ::SelectObject(hdc, old_br);
    ::DeleteObject(pen);

    ::SetBkMode(hdc, TRANSPARENT);
    ::SetTextColor(hdc, col);
    RECT tr{cx - r, cy - r, cx + r + 1, cy + r + 1};
    ::DrawTextW(hdc, L"?", 1, &tr, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
}

void draw_chevron(HDC hdc, const RECT& rc, bool expanded, COLORREF col, UINT dpi) noexcept {
    const int cx = (rc.left + rc.right) / 2;
    const int cy = (rc.top + rc.bottom) / 2;
    const int dx = std::max(3, dp(4, dpi));
    const int dy = std::max(2, dp(3, dpi));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi)), col);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    if (expanded) {
        ::MoveToEx(hdc, cx - dx, cy + dy / 2, nullptr);
        ::LineTo(hdc, cx, cy - dy);
        ::LineTo(hdc, cx + dx, cy + dy / 2);
    } else {
        ::MoveToEx(hdc, cx - dx, cy - dy / 2, nullptr);
        ::LineTo(hdc, cx, cy + dy);
        ::LineTo(hdc, cx + dx, cy - dy / 2);
    }
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(pen);
}

void draw_copy_icon(HDC hdc, const RECT& rc, COLORREF col, UINT dpi) noexcept {
    const int cx = (rc.left + rc.right) / 2;
    const int cy = (rc.top + rc.bottom) / 2;
    const int w = std::max(6, dp(9, dpi));
    const int h = std::max(7, dp(11, dpi));
    const int off = std::max(2, dp(3, dpi));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(1, dpi)), col);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    HGDIOBJ old_br = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));
    ::Rectangle(hdc, cx - w / 2 - off / 2, cy - h / 2 - off / 2, cx + w / 2 - off / 2, cy + h / 2 - off / 2);
    ::Rectangle(hdc, cx - w / 2 + off / 2, cy - h / 2 + off / 2, cx + w / 2 + off / 2, cy + h / 2 + off / 2);
    ::SelectObject(hdc, old_pen);
    ::SelectObject(hdc, old_br);
    ::DeleteObject(pen);
}

int measure_text_width(HDC hdc, HFONT font, std::string_view text) noexcept {
    if (!hdc || text.empty()) return 0;
    HGDIOBJ old = font ? ::SelectObject(hdc, font) : nullptr;
    const std::wstring w = utf8_to_wide(text);
    SIZE sz{};
    int cx = 0;
    if (!w.empty() && ::GetTextExtentPoint32W(hdc, w.c_str(), static_cast<int>(w.size()), &sz)) {
        cx = static_cast<int>(sz.cx);
    }
    if (font) ::SelectObject(hdc, old);
    return cx;
}

int measure_wrapped_text_height(HDC hdc, HFONT font, std::string_view text, int max_w) noexcept {
    if (!hdc || text.empty() || max_w <= 0) return 0;
    HGDIOBJ old = font ? ::SelectObject(hdc, font) : nullptr;
    const std::wstring w = utf8_to_wide(text);
    RECT rc{0, 0, max_w, 0};
    ::DrawTextW(hdc, w.c_str(), static_cast<int>(w.size()), &rc, DT_LEFT | DT_WORDBREAK | DT_CALCRECT | DT_NOPREFIX);
    if (font) ::SelectObject(hdc, old);
    return std::max(0, static_cast<int>(rc.bottom - rc.top));
}

bool copy_utf8_to_win32_clipboard(HWND owner, std::string_view utf8) noexcept {
    if (utf8.empty()) return false;
    const std::wstring wide = utf8_to_wide(utf8);
    if (wide.empty()) return false;

    const size_t bytes = (wide.size() + 1u) * sizeof(wchar_t);
    HGLOBAL hmem = ::GlobalAlloc(GMEM_MOVEABLE, bytes);
    if (!hmem) return false;

    void* dst = ::GlobalLock(hmem);
    if (!dst) {
        ::GlobalFree(hmem);
        return false;
    }
    std::memcpy(dst, wide.c_str(), bytes);
    ::GlobalUnlock(hmem);

    if (!::OpenClipboard(owner)) {
        ::GlobalFree(hmem);
        return false;
    }
    if (!::EmptyClipboard()) {
        ::CloseClipboard();
        ::GlobalFree(hmem);
        return false;
    }
    if (!::SetClipboardData(CF_UNICODETEXT, hmem)) {
        ::CloseClipboard();
        ::GlobalFree(hmem);
        return false;
    }
    // Clipboard owns hmem on success.
    ::CloseClipboard();
    return true;
}

} // namespace

DependencyDialog::~DependencyDialog() {
    cancel_pointer_press();
    disclosure_tick_.stop();
    modal_motion_tick_.stop();
    destroy_viewport_controls();
    if (modal_hwnd_) {
        ::DestroyWindow(modal_hwnd_);
        modal_hwnd_ = nullptr;
        viewport_hwnd_ = nullptr;
    }
    destroy_theme_resources();
}

void DependencyDialog::request_close() noexcept {
    force_close_ = true;
    close_requested_ = true;
    cancel_pointer_press();
    disclosure_tick_.stop();
    advanced_disclosure_.motion.reset();
    console_disclosure_.motion.reset();
    modal_motion_tick_.stop();
    modal_motion_.reset();
    wheel_scroll_.cancel();
    if (modal_hwnd_) {
        ::PostMessageW(modal_hwnd_, WM_NULL, 0, 0);
    }
}

void DependencyDialog::close_from_user() noexcept {
    if (closing() || close_blocked()) return;
    cancel_pointer_press();
    wheel_scroll_.cancel();
    if (is_mode_combo_dropped()) {
        ::SendMessageW(mode_combo_hwnd_, CB_SHOWDROPDOWN, FALSE, 0);
    }
    if (!in_confirm_box_ && editor_modal_motion::enabled() && begin_modal_motion(true)) return;
    request_close();
}

bool DependencyDialog::begin_modal_motion(bool exiting) noexcept {
    using namespace editor_modal_motion;
    const float opacity = start_opacity(exiting, modal_opacity_);
    if (!modal_hwnd_ || (exiting && opacity == 0.0f)) return false;
    if (!set_layered(modal_hwnd_, true) || !present_modal_motion(opacity)) {
        restore_modal_presentation();
        return false;
    }
    if (!exiting) {
        present_first_frame(modal_hwnd_);
        modal_enter_clock_.paint_finished();
    }
    if (!modal_motion_tick_.start(modal_hwnd_, kTimerModalMotion)) {
        restore_modal_presentation();
        return false;
    }
    modal_motion_ = Fade{Clock::now(), opacity, exiting};
    return true;
}

bool DependencyDialog::present_modal_motion(float opacity) noexcept {
    if (!editor_modal_motion::apply_opacity(modal_hwnd_, backdrop_, opacity)) return false;
    modal_opacity_ = opacity;
    return true;
}

void DependencyDialog::advance_modal_motion() noexcept {
    using namespace editor_modal_motion;
    if (!modal_motion_ || !modal_motion_tick_.consume()) return;
    if (!modal_motion_->exiting && modal_enter_clock_.start(*modal_motion_, "Dependency Manager")) {
        if (!modal_motion_tick_.request()) restore_modal_presentation();
        return;
    }
    const Fade motion = *modal_motion_;
    if (motion.exiting && mutation_blocks_close()) {
        restore_modal_presentation();
        return;
    }
    const auto frame = sample(motion, Clock::now());
    if (!frame.finished && present_modal_motion(frame.opacity) && modal_motion_tick_.request()) return;
    if (motion.exiting) request_close();
    else restore_modal_presentation();
}

void DependencyDialog::restore_modal_presentation() noexcept {
    modal_motion_tick_.stop();
    modal_motion_.reset();
    modal_opacity_ = 1.0f;
    if (!editor_modal_motion::restore_opacity(modal_hwnd_, backdrop_)) request_close();
}

void DependencyDialog::notify_state_updated(const DependencyBackendSnapshot& next_state) {
    if (!modal_hwnd_ || close_requested_) return;
    const auto& previous = has_pending_state_ ? pending_state_ : state_;
    // dependency_snapshot also overlays execution state that can advance independently.
    if (next_state.revision == previous.revision && next_state.lifecycle == previous.lifecycle
        && next_state.owned_backend == previous.owned_backend && next_state.port == previous.port
        && next_state.backend_status_text == previous.backend_status_text
        && next_state.backend_last_error == previous.backend_last_error) return;
    pending_state_ = next_state;
    if (!has_pending_state_) {
        has_pending_state_ = ::PostMessageW(modal_hwnd_, kWmDepsRefreshState, 0, 0) != FALSE;
    }
}

void DependencyDialog::notify_theme_updated(const ThemePalette& theme) {
    if (theme_ == theme) return;
    theme_ = theme;
    rebuild_theme_resources();
    (void)backdrop_.set_shadow({theme_.is_light, dpi_});
    if (modal_hwnd_) {
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
        if (mode_combo_hwnd_) ::InvalidateRect(mode_combo_hwnd_, nullptr, TRUE);
        if (console_edit_hwnd_) ::InvalidateRect(console_edit_hwnd_, nullptr, TRUE);
    }
}

void DependencyDialog::notify_translator_updated(I18nTranslator translator) {
    translator_ = std::move(translator);
    if (!modal_hwnd_) return;
    pending_locale_refresh_ = true;
    ::PostMessageW(modal_hwnd_, kWmDepsRefreshLocale, 0, 0);
}

std::string DependencyDialog::tr(std::string_view key, std::string_view fallback) const {
    return translator_.translate(key, fallback);
}

std::string DependencyDialog::tr_format(
    std::string_view key,
    std::string_view fallback,
    std::initializer_list<std::pair<std::string_view, std::string_view>> vars
) const {
    return translator_.translate_format(key, fallback, vars);
}

void DependencyDialog::show_modal(
    HINSTANCE hinstance,
    HWND owner_hwnd,
    const DependencyBackendSnapshot& initial_state,
    const ThemePalette& initial_theme,
    I18nTranslator initial_translator,
    const DependencyDialogHostCallbacks& callbacks,
    const wchar_t* body_font_face,
    float editor_zoom,
    bool keyboard_focus_visible
) {
    const auto renderer = editor_renderer_screen_rect(owner_hwnd);
    if (modal_hwnd_ || !renderer) {
        return;
    }
    modal_enter_clock_.request();
    package_list_seen_.reset();
    installed_list_seen_.reset();
    package_rows_logged_ = false;

    hinstance_ = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    icon_masks_ = load_stock_icon_masks(hinstance_);
    owner_hwnd_ = owner_hwnd;
    body_font_face_ = body_font_face;
    state_ = initial_state;
    pending_state_ = initial_state;
    has_pending_state_ = false;
    theme_ = initial_theme;
    translator_ = std::move(initial_translator);
    callbacks_ = callbacks;

    install_mode_ = DependencyInstallMode::Normal;
    show_advanced_ = false;
    advanced_disclosure_ = {};
    console_disclosure_ = {.motion = std::nullopt, .fixed_height_css = std::nullopt, .opacity = 1.0f};
    advanced_intrinsic_height_ = 0;
    advanced_visible_height_ = 0;
    console_visible_height_ = 0;
    expanded_packages_.clear();
    expanded_features_.clear();
    last_seen_mutation_seq_ = initial_state.mutation_seq;
    last_synced_console_rev_ = 0;
    console_text_dirty_ = true;
    (void)clear_toast();

    header_rect_ = {};
    resting_bounds_ = {};
    presented_viewport_rect_ = {};
    viewport_client_size_ = {};
    close_x_rect_ = {};
    viewport_rect_ = {};
    footer_rect_ = {};
    close_btn_rect_ = {};
    content_height_ = 0;
    content_height_without_scrollbar_ = 0;
    scroll_y_ = 0;
    max_scroll_y_ = 0;
    renderer_size_ = {};
    reflowing_ = false;
    hover_modal_part_ = 0;
    hover_vp_kind_ = 0;
    hover_vp_index_ = -1;
    active_tooltip_text_.clear();
    focused_index_ = -1;
    keyboard_focus_visible_ = keyboard_focus_visible;
    pending_locale_refresh_ = false;
    close_requested_ = false;
    force_close_ = false;
    in_confirm_box_ = false;
    modal_opacity_ = 1.0f;

    WNDCLASSEXW existing{};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kDepsModalClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &DependencyDialog::modal_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = kDepsModalClassName;
        if (!::RegisterClassExW(&wc)) {
            return;
        }
    }

    existing = {};
    existing.cbSize = sizeof(existing);
    if (!::GetClassInfoExW(hinstance_, kDepsViewportClassName, &existing)) {
        WNDCLASSEXW wc{};
        wc.cbSize = sizeof(wc);
        wc.style = CS_HREDRAW | CS_VREDRAW;
        wc.lpfnWndProc = &DependencyDialog::viewport_wnd_proc_static;
        wc.hInstance = hinstance_;
        wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
        wc.hbrBackground = nullptr;
        wc.lpszClassName = kDepsViewportClassName;
        if (!::RegisterClassExW(&wc)) {
            return;
        }
    }

    editor_zoom_ = editor_zoom;
    dpi_ = editor_css_dpi(query_dpi(owner_hwnd_), editor_zoom_);
    const ConsoleFontRegistration console_font;
    const ScopedFlag use_bundled_console_font(has_bundled_console_font_, console_font.available());
    rebuild_theme_resources();

    const std::wstring wtitle = utf8_to_wide(tr("dependencyManager.title", "Dependency Manager"));
    const int initial_w = std::max(1, std::min(dp(kModalMaxWidthCss, dpi_),
        static_cast<int>(renderer->right - renderer->left)));
    const RECT initial = center_dependency_modal(*renderer, initial_w, 1);
    modal_hwnd_ = ::CreateWindowExW(
        0,
        kDepsModalClassName,
        wtitle.c_str(),
        WS_POPUP | WS_CLIPCHILDREN,
        initial.left, initial.top, initial_w, 1,
        owner_hwnd_,
        nullptr,
        hinstance_,
        this
    );
    if (!modal_hwnd_) {
        destroy_theme_resources();
        return;
    }

    viewport_hwnd_ = ::CreateWindowExW(
        0,
        kDepsViewportClassName,
        L"",
        WS_CHILD | WS_VISIBLE | WS_VSCROLL | WS_CLIPCHILDREN,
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
        return;
    }

    create_viewport_controls();
    reflow_layout_and_bounds(*renderer);
    sync_console_control_text(true);

    const BOOL owner_was_enabled = ::IsWindowEnabled(owner_hwnd_);
    const bool animate_entry = editor_modal_motion::enabled();
    const bool have_backdrop = owner_was_enabled && backdrop_.open(owner_hwnd_, modal_hwnd_, hinstance_,
        {theme_.is_light, dpi_}, animate_entry ? editor_modal_motion::kMinimumAlpha : EditorModalBackdrop::kRestingOpacity);
    const bool owner_disabled = owner_was_enabled && !have_backdrop;
    if (owner_disabled) {
        ::EnableWindow(owner_hwnd_, FALSE);
    }
    if (animate_entry && have_backdrop) begin_modal_motion(false);

    ::ShowWindow(modal_hwnd_, SW_SHOW);
    ::SetForegroundWindow(modal_hwnd_);
    move_focus_by(+1);
    if (focused_index_ < 0) ::SetFocus(modal_hwnd_);

    MSG msg{};
    bool saw_quit = false;
    WPARAM quit_code = 0;

    while (!close_requested_ && modal_hwnd_ != nullptr && ::IsWindow(modal_hwnd_)) {
        const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
        if (gm <= 0) {
            if (gm == 0) {
                saw_quit = true;
                quit_code = msg.wParam;
            }
            break;
        }
        if ((!closing() && !in_confirm_box_ && translate_editor_menu(owner_hwnd_, msg)) || handle_modal_key_down(msg)) {
            continue;
        }
        ::TranslateMessage(&msg);
        ::DispatchMessageW(&msg);
    }

    cancel_pointer_press();
    disclosure_tick_.stop();
    advanced_disclosure_.motion.reset();
    console_disclosure_.motion.reset();
    modal_motion_tick_.stop();
    modal_motion_.reset();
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
    renderer_size_ = {};
    reflowing_ = false;
    cached_all_op_ = {};
    package_rows_.clear();
    feature_rows_.clear();
    focus_order_.clear();
    destroy_theme_resources();

    if (saw_quit) {
        ::PostQuitMessage(static_cast<int>(quit_code));
    }
}

void DependencyDialog::sync_owner_bounds() {
    if (!modal_hwnd_ || reflowing_ || close_requested_) return;
    const auto renderer = editor_renderer_screen_rect(owner_hwnd_);
    if (!renderer) {
        renderer_size_ = {};
        wheel_scroll_.cancel();
        backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
        if (modal_motion_) {
            if (modal_motion_->exiting && !mutation_blocks_close()) request_close();
            else restore_modal_presentation();
        }
        return;
    }

    const SIZE size{renderer->right - renderer->left, renderer->bottom - renderer->top};
    if (size.cx == renderer_size_.cx && size.cy == renderer_size_.cy
        && editor_css_dpi(query_dpi(owner_hwnd_), editor_zoom_) == dpi_) {
        resting_bounds_ = center_dependency_modal(*renderer, resting_bounds_.right - resting_bounds_.left,
            resting_bounds_.bottom - resting_bounds_.top);
        if (place_modal_windows()) place_viewport_controls();
        backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
        return;
    }

    reflow_layout_and_bounds(*renderer);
    (void)backdrop_.set_shadow({theme_.is_light, dpi_});
    backdrop_.sync_bounds(owner_hwnd_, modal_hwnd_);
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void DependencyDialog::restore_focus() {
    if (!accepts_editor_zoom() || ::GetActiveWindow() != owner_hwnd_) return;
    const HWND focused = focused_index_ >= 0 && static_cast<size_t>(focused_index_) < focus_order_.size()
        ? focus_order_[static_cast<size_t>(focused_index_)].hwnd : nullptr;
    ::SetActiveWindow(modal_hwnd_);
    ::SetFocus(focused && ::IsWindowVisible(focused) && ::IsWindowEnabled(focused) ? focused : modal_hwnd_);
}

void DependencyDialog::update_content_dpi(UINT monitor_dpi) {
    const UINT next = editor_css_dpi(monitor_dpi, editor_zoom_);
    if (next == dpi_) return;
    wheel_scroll_.cancel();
    scroll_y_ = ::MulDiv(scroll_y_, static_cast<int>(next), static_cast<int>(dpi_));
    dpi_ = next;
    rebuild_theme_resources();
}

void DependencyDialog::notify_editor_zoom(float editor_zoom) {
    if (!modal_hwnd_ || editor_zoom == editor_zoom_) return;
    editor_zoom_ = editor_zoom;
    reflow_layout_and_bounds();
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void DependencyDialog::rebuild_theme_resources() {
    destroy_theme_resources();
    title_font_ = create_ui_font(dpi_, 20, FW_SEMIBOLD, body_font_face_);
    section_font_ = create_ui_font(dpi_, 15, FW_BOLD, body_font_face_);
    body_font_ = create_ui_font(dpi_, 14, FW_NORMAL, body_font_face_);
    bold_font_ = create_ui_font(dpi_, 14, FW_SEMIBOLD, body_font_face_);
    small_font_ = create_ui_font(dpi_, 13, FW_SEMIBOLD, body_font_face_);
    footer_button_font_ = create_ui_font(dpi_, 16, FW_SEMIBOLD, body_font_face_);
    tag_font_ = create_ui_font(dpi_, 12, FW_MEDIUM, body_font_face_);
    input_bg_brush_ = ::CreateSolidBrush(to_colorref(theme_.input_bg));
}

void DependencyDialog::destroy_theme_resources() noexcept {
    auto del = [](auto& obj) noexcept {
        if (obj) {
            ::DeleteObject(obj);
            obj = nullptr;
        }
    };
    del(title_font_);
    del(section_font_);
    del(body_font_);
    del(bold_font_);
    del(small_font_);
    del(footer_button_font_);
    del(tag_font_);
    del(input_bg_brush_);
}

void DependencyDialog::create_viewport_controls() {
    if (!viewport_hwnd_) return;
    ScopedFlag guard(suppress_control_events_);

    mode_combo_hwnd_ = ::CreateWindowExW(
        0,
        L"COMBOBOX",
        L"",
        WS_CHILD | WS_VSCROLL | CBS_DROPDOWNLIST,
        0, 0, dp(160, dpi_), dp(140, dpi_),
        viewport_hwnd_,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(kCtrlIdModeCombo)),
        hinstance_,
        nullptr
    );
    if (mode_combo_hwnd_) {
        ::SetWindowSubclass(mode_combo_hwnd_, advanced_control_proc, kAdvancedControlSubclass,
            reinterpret_cast<DWORD_PTR>(this));
        repopulate_mode_combo();
    }

    console_edit_hwnd_ = ::CreateWindowExW(
        WS_EX_CLIENTEDGE,
        L"EDIT",
        L"",
        WS_CHILD | WS_VSCROLL | ES_MULTILINE | ES_AUTOVSCROLL | ES_READONLY,
        0, 0, dp(640, dpi_), dp(128, dpi_),
        viewport_hwnd_,
        reinterpret_cast<HMENU>(static_cast<INT_PTR>(kCtrlIdConsoleEdit)),
        hinstance_,
        nullptr
    );
    if (console_edit_hwnd_) {
        ::SetWindowSubclass(console_edit_hwnd_, advanced_control_proc, kAdvancedControlSubclass,
            reinterpret_cast<DWORD_PTR>(this));
    }
}

void DependencyDialog::destroy_viewport_controls() {
    ScopedFlag guard(suppress_control_events_);
    if (mode_combo_hwnd_ && ::IsWindow(mode_combo_hwnd_)) {
        ::DestroyWindow(mode_combo_hwnd_);
    }
    mode_combo_hwnd_ = nullptr;
    if (console_edit_hwnd_ && ::IsWindow(console_edit_hwnd_)) {
        ::DestroyWindow(console_edit_hwnd_);
    }
    console_edit_hwnd_ = nullptr;
    if (mode_combo_font_) ::DeleteObject(std::exchange(mode_combo_font_, nullptr));
    if (console_edit_font_) ::DeleteObject(std::exchange(console_edit_font_, nullptr));
    mode_combo_clip_.reset();
    console_edit_clip_.reset();
    mode_combo_popup_.reset();
}

void DependencyDialog::repopulate_mode_combo() {
    if (!mode_combo_hwnd_) return;
    ScopedFlag guard(suppress_control_events_);
    ::SendMessageW(mode_combo_hwnd_, CB_RESETCONTENT, 0, 0);
    const std::wstring wnorm = utf8_to_wide(tr("dependencyManager.normal", "Normal"));
    const std::wstring wcopy = utf8_to_wide(tr("dependencyManager.manualCopy", "Manual/Copy"));
    ::SendMessageW(mode_combo_hwnd_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(wnorm.c_str()));
    ::SendMessageW(mode_combo_hwnd_, CB_ADDSTRING, 0, reinterpret_cast<LPARAM>(wcopy.c_str()));
    ::SendMessageW(
        mode_combo_hwnd_,
        CB_SETCURSEL,
        static_cast<WPARAM>(install_mode_ == DependencyInstallMode::Copy ? 1 : 0),
        0
    );
    ::EnableWindow(mode_combo_hwnd_, state_.mutation_in_progress ? FALSE : TRUE);
}

void DependencyDialog::sync_console_control_text(bool scroll_to_end) {
    if (!console_edit_hwnd_) return;
    if (!console_text_dirty_ && last_synced_console_rev_ == state_.console_revision) {
        return;
    }
    last_synced_console_rev_ = state_.console_revision;
    console_text_dirty_ = false;

    std::string full = tr("dependencyManager.consoleOutput", "Console output:") + "\n\n";
    full += state_.console_output;
    while (!full.empty() && (full.back() == '\n' || full.back() == '\r' || full.back() == ' ')) {
        full.pop_back();
    }
    const std::wstring wide = utf8_to_wide_crlf(full);
    ScopedFlag guard(suppress_control_events_);
    ::SetWindowTextW(console_edit_hwnd_, wide.c_str());
    if (scroll_to_end) {
        const int len = static_cast<int>(wide.size());
        ::SendMessageW(console_edit_hwnd_, EM_SETSEL, static_cast<WPARAM>(len), static_cast<LPARAM>(len));
        ::SendMessageW(console_edit_hwnd_, EM_SCROLLCARET, 0, 0);
    }
}

void DependencyDialog::apply_pending_state_refresh() {
    if (!has_pending_state_ || !modal_hwnd_) {
        return;
    }
    has_pending_state_ = false;
    cached_all_op_ = {};
    state_ = std::move(pending_state_);
    if (modal_motion_ && modal_motion_->exiting && state_.mutation_in_progress) {
        restore_modal_presentation();
    }

    if (state_.mutation_seq != last_seen_mutation_seq_) {
        last_seen_mutation_seq_ = state_.mutation_seq;
        if (!state_.last_mutation_error.empty()) {
            const std::string title = !state_.last_mutation_error_title.empty()
                ? state_.last_mutation_error_title
                : tr("error.error", "Error");
            show_toast(ToastKind::Error, title, state_.last_mutation_error, false);
        }
    }

    if (mode_combo_hwnd_) {
        ::EnableWindow(mode_combo_hwnd_, state_.mutation_in_progress ? FALSE : TRUE);
    }
    sync_console_control_text(true);
    reflow_layout_and_bounds();
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void DependencyDialog::apply_pending_locale_refresh() {
    if (!pending_locale_refresh_ || !modal_hwnd_) {
        return;
    }
    pending_locale_refresh_ = false;
    const std::wstring wtitle = utf8_to_wide(tr("dependencyManager.title", "Dependency Manager"));
    ::SetWindowTextW(modal_hwnd_, wtitle.c_str());
    repopulate_mode_combo();
    console_text_dirty_ = true;
    sync_console_control_text(false);
    reflow_layout_and_bounds();
    ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void DependencyDialog::show_toast(ToastKind kind, std::string title, std::string description, bool reflow) {
    toast_kind_ = kind;
    toast_title_ = std::move(title);
    toast_description_ = std::move(description);
    if (reflow && modal_hwnd_) {
        reflow_layout_and_bounds();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

bool DependencyDialog::clear_toast() {
    const bool had_toast = (toast_kind_ != ToastKind::None);
    toast_kind_ = ToastKind::None;
    toast_title_.clear();
    toast_description_.clear();
    return had_toast;
}

// Centres a button's left icon, the gap and its label together, as Chakra's Button lays them out.
void DependencyDialog::draw_icon_label(
    HDC dc, const RECT& button, std::string_view icon, const std::string& label, COLORREF color
) {
    const std::wstring text = utf8_to_wide(label);
    SIZE extent{};
    if (!::GetTextExtentPoint32W(dc, text.c_str(), static_cast<int>(text.size()), &extent)) extent = {};
    const int icon_px = dp(kButtonIconSizeCss, dpi_);
    const int content_w = icon_px + dp(kButtonIconGapCss, dpi_) + static_cast<int>(extent.cx);
    const int left = static_cast<int>(button.left) + std::max(0, static_cast<int>(button.right - button.left) - content_w) / 2;
    const int top = static_cast<int>(button.top) + (static_cast<int>(button.bottom - button.top) - icon_px) / 2;
    icon_painter_.paint(dc, resolve_ui_icon_mask(icon_masks_, icon), RECT{left, top, left + icon_px, top + icon_px}, color);
    RECT text_rc{left + icon_px + dp(kButtonIconGapCss, dpi_), button.top, button.right, button.bottom};
    ::DrawTextW(dc, text.c_str(), static_cast<int>(text.size()), &text_rc,
        DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
}

void DependencyDialog::note_package_rows(bool showable) {
    const auto now = editor_modal_motion::Clock::now();
    if (state_.packages_loaded && !package_list_seen_) package_list_seen_ = now;
    if (state_.installed_loaded && !installed_list_seen_) installed_list_seen_ = now;
    if (!showable || !package_list_seen_ || !installed_list_seen_) return;
    package_rows_logged_ = true;
    const char* last = *package_list_seen_ > *installed_list_seen_ ? "the package list"
        : *installed_list_seen_ > *package_list_seen_ ? "the installed-package list" : "both lists at once";
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - modal_enter_clock_.requested).count();
    write_app_log("Dependency Manager open: package rows showable after " + std::to_string(ms)
        + " ms, last to arrive: " + last);
}

bool DependencyDialog::initial_installed_packages_loading() const noexcept {
    return state_.lifecycle == BackendLifecycle::Ready && state_.installed_loading && !state_.installed_loaded;
}

bool DependencyDialog::mutation_blocks_close() const noexcept {
    return state_.mutation_in_progress || (has_pending_state_ && pending_state_.mutation_in_progress);
}

bool DependencyDialog::close_blocked() const noexcept {
    return mutation_blocks_close() || initial_installed_packages_loading();
}

bool DependencyDialog::packages_loading() const noexcept {
    return state_.lifecycle == BackendLifecycle::Starting
        || state_.lifecycle == BackendLifecycle::LoadingNodes
        || initial_installed_packages_loading();
}

std::string DependencyDialog::active_banner_message() const {
    if (state_.lifecycle == BackendLifecycle::Offline || state_.lifecycle == BackendLifecycle::Error) {
        if (!state_.backend_last_error.empty()) {
            return state_.backend_last_error;
        }
        return !state_.backend_status_text.empty() ? state_.backend_status_text : std::string("Backend: Offline");
    }
    if (state_.lifecycle != BackendLifecycle::Ready) {
        return {};
    }
    std::string combined;
    auto append_err = [&](std::string_view err) {
        if (err.empty()) return;
        if (!combined.empty()) combined.push_back('\n');
        combined.append(err);
    };
    append_err(state_.packages_error);
    append_err(state_.installed_error);
    append_err(state_.python_error);
    append_err(state_.features_error);
    return combined;
}

void DependencyDialog::layout_modal_frame(int cw, int ch, bool measure_footer) {
    const int header_h = dp(kModalHeaderHeightCss, dpi_);
    const int footer_h = dp(kModalFooterHeightCss, dpi_);
    header_rect_ = {0, 0, cw, std::min(ch, header_h)};

    const int x_sz = dp(32, dpi_);
    const int x_right = std::max(0, cw - dp(12, dpi_));
    const int x_top = dp(8, dpi_);
    close_x_rect_ = {
        std::max(0, x_right - x_sz),
        std::min(static_cast<int>(header_rect_.bottom), x_top),
        x_right,
        std::min(static_cast<int>(header_rect_.bottom), x_top + x_sz)
    };

    const int footer_top = std::max(static_cast<int>(header_rect_.bottom), ch - footer_h);
    footer_rect_ = {0, footer_top, cw, ch};

    const int btn_h = dp(40, dpi_);
    const int btn_y = std::min(ch, footer_top + dp(16, dpi_));
    const int btn_bottom = std::min(ch, btn_y + btn_h);
    const int btn_right = std::max(0, cw - dp(36, dpi_));
    const int avail_btn_w = std::max(0, btn_right - dp(kModalBodyPadXCss, dpi_));
    int close_w = close_btn_rect_.right - close_btn_rect_.left;
    if (measure_footer) {
        HDC mdc = ::GetDC(modal_hwnd_);
        const std::string close_lbl = tr("dependencyManager.close", "Close");
        close_w = std::min(avail_btn_w,
            std::max(btn_h, measure_text_width(mdc, footer_button_font_, close_lbl) + dp(32, dpi_)));
        if (mdc) ::ReleaseDC(modal_hwnd_, mdc);
    }
    close_btn_rect_ = {btn_right - close_w, btn_y, btn_right, btn_bottom};

    viewport_rect_ = {0, header_rect_.bottom, cw, footer_rect_.top};
}

bool DependencyDialog::layout_viewport_content(int vw) {
    const int safe_vw = std::max(1, vw);
    const int pad_x = std::min(dp(kModalBodyPadXCss, dpi_), std::max(0, (safe_vw - 1) / 2));
    const int content_w = std::max(1, safe_vw - pad_x * 2);
    const int border_px = css_border_px(dpi_);
    int y = dp(kModalBodyPadYCss, dpi_);

    HDC hdc = ::GetDC(viewport_hwnd_);

    // 1. Python top row: "Python (3.14.8) [Integrated]" + Copy path icon + Advanced button
    // Stock Flex align="center" gap={2} with size="sm" IconButton/Button (32px).
    const int py_row_h = dp(32, dpi_);
    python_row_rc_ = {pad_x, y, pad_x + content_w, y + py_row_h};
    const std::string adv_lbl = tr("dependencyManager.advanced", "Advanced");
    const int adv_w = std::min(
        content_w,
        std::clamp(measure_text_width(hdc, small_font_, adv_lbl) + dp(38 + kButtonIconCss, dpi_), dp(96, dpi_),
            dp(180, dpi_))
    );
    const int copy_sz = dp(32, dpi_);
    const int gap = dp(8, dpi_);
    advanced_btn_rc_ = {
        python_row_rc_.right - adv_w,
        y,
        python_row_rc_.right,
        y + py_row_h
    };
    copy_python_btn_rc_ = {
        advanced_btn_rc_.left - gap - copy_sz,
        y,
        advanced_btn_rc_.left - gap,
        y + py_row_h
    };
    y = python_row_rc_.bottom;

    // 2. Collapsible Advanced section: Box my={2}, Divider, Flex ml={4} my={2} (Select size="sm"),
    //    a nested console reveal, and a separate bottom Divider in Copy mode.
    const int adv_top = y + dp(8, dpi_);
    int ay = adv_top + border_px + dp(8, dpi_);
    const int mode_row_h = dp(32, dpi_);
    const int mode_lbl_w = measure_text_width(hdc, body_font_,
        tr("dependencyManager.installationMode", "Installation mode"));
    const int help_sz = dp(20, dpi_);
    const int help_left = pad_x + dp(16, dpi_) + mode_lbl_w + dp(8, dpi_);
    mode_help_icon_rc_ = {help_left, ay + (mode_row_h - help_sz) / 2,
        help_left + help_sz, ay + (mode_row_h + help_sz) / 2};
    const int option_w = std::max(
        measure_text_width(hdc, body_font_, tr("dependencyManager.normal", "Normal")),
        measure_text_width(hdc, body_font_, tr("dependencyManager.manualCopy", "Manual/Copy")));
    const int combo_w = std::min(content_w, std::max(dp(133, dpi_), option_w + dp(44, dpi_) + 2 * border_px));
    mode_combo_rc_ = {pad_x + content_w - combo_w, ay, pad_x + content_w, ay + mode_row_h};
    ay += mode_row_h + dp(8, dpi_);
    console_rc_ = {pad_x, ay, pad_x + content_w, ay + dp(kConsoleHeightCss, dpi_)};
    advanced_panel_rc_ = {pad_x, adv_top, pad_x + content_w, ay};
    advanced_visible_height_ = update_advanced_extent();
    y += advanced_visible_height_;

    // 3. Dismissible toast banner (copy success / mutation error)
    toast_rc_ = {};
    toast_close_rc_ = {};
    if (toast_kind_ != ToastKind::None) {
        y += dp(10, dpi_);
        const int inner_pad = dp(12, dpi_);
        const int close_sz = dp(22, dpi_);
        const int text_w = std::max(1, content_w - inner_pad * 2 - close_sz - dp(8, dpi_));
        const int th = measure_wrapped_text_height(hdc, bold_font_, toast_title_, text_w);
        const int dh = toast_description_.empty()
            ? 0
            : measure_wrapped_text_height(hdc, tag_font_, toast_description_, text_w);
        const int box_h = inner_pad * 2 + th + (dh > 0 ? (dp(4, dpi_) + dh) : 0);
        toast_rc_ = {pad_x, y, pad_x + content_w, y + box_h};
        toast_close_rc_ = {
            toast_rc_.right - inner_pad - close_sz,
            toast_rc_.top + inner_pad,
            toast_rc_.right - inner_pad,
            toast_rc_.top + inner_pad + close_sz
        };
        y = toast_rc_.bottom;
    }

    // 4. Connection / offline / route-error banner when backend is unavailable or any route failed
    conn_banner_rc_ = {};
    conn_action_rc_ = {};
    const std::string banner_msg = active_banner_message();
    const bool show_conn_banner = !banner_msg.empty();
    if (show_conn_banner) {
        y += dp(12, dpi_);
        const int inner_pad = dp(12, dpi_);
        const int act_w = std::min(dp(112, dpi_), std::max(1, content_w / 3));
        const int act_h = dp(30, dpi_);
        const int text_w = std::max(1, content_w - inner_pad * 2 - act_w - dp(12, dpi_));
        const int mh = std::max(dp(20, dpi_), measure_wrapped_text_height(hdc, body_font_, banner_msg, text_w));
        const int box_h = std::max(act_h, mh) + inner_pad * 2;
        conn_banner_rc_ = {pad_x, y, pad_x + content_w, y + box_h};
        conn_action_rc_ = {
            conn_banner_rc_.right - inner_pad - act_w,
            conn_banner_rc_.top + (box_h - act_h) / 2,
            conn_banner_rc_.right - inner_pad,
            conn_banner_rc_.top + (box_h + act_h) / 2
        };
        y = conn_banner_rc_.bottom;
    }

    // 5. Packages Section Header + optional Install/Update All Packages button
    // Stock VStack spacing={4} (16px) + Flex mt={2} (8px) + Text lineHeight={8} / Button size="sm" (32px) + mb={2} (8px).
    y += dp(16, dpi_) + dp(8, dpi_);
    const int sec_hdr_h = dp(32, dpi_);
    packages_header_rc_ = {pad_x, y, pad_x + content_w, y + sec_hdr_h};
    show_install_all_btn_ = false;
    install_all_btn_rc_ = {};
    install_all_label_.clear();
    cached_all_op_ = {};

    const bool ready_with_deps = ((state_.lifecycle == BackendLifecycle::Ready || state_.mutation_in_progress)
        && state_.packages_loaded && state_.packages != nullptr
        && state_.installed_loaded && state_.installed_pypi != nullptr);
    if (!package_rows_logged_) note_package_rows(ready_with_deps);
    if (ready_with_deps) {
        cached_all_op_ = compute_all_packages_operation(*state_.packages, *state_.installed_pypi);
        if (cached_all_op_.show_all()) {
            std::string ops;
            if (cached_all_op_.can_update_count > 0u) {
                ops = tr("dependencyManager.update", "Update");
            }
            if (cached_all_op_.can_install_count > 0u) {
                if (!ops.empty()) ops += "/";
                ops += tr("dependencyManager.install", "Install");
            }
            const std::string sz = format_size_estimate(cached_all_op_.dependencies);
            install_all_label_ = tr_format(
                "dependencyManager.installAllPackages",
                "{{operations}} All Packages ({{size}})",
                {{"operations", ops}, {"size", sz}}
            );
            // Match stock mr={10} (40 CSS px margin right before chevron column).
            const int mr = std::min(dp(40, dpi_), std::max(0, content_w / 3));
            const int max_all_w = std::max(dp(160, dpi_), content_w - mr - dp(96, dpi_));
            const int all_w = std::min(
                std::max(1, content_w - mr),
                std::clamp(measure_text_width(hdc, small_font_, install_all_label_) + dp(34 + kButtonIconCss, dpi_),
                    dp(160, dpi_), max_all_w)
            );
            const int all_h = dp(32, dpi_);
            install_all_btn_rc_ = {
                packages_header_rc_.right - mr - all_w,
                y + (sec_hdr_h - all_h) / 2,
                packages_header_rc_.right - mr,
                y + (sec_hdr_h + all_h) / 2
            };
            show_install_all_btn_ = true;
        }
    }
    y = packages_header_rc_.bottom + dp(8, dpi_);

    // 6. Packages Accordion Rows
    package_rows_.clear();
    packages_empty_rc_ = {};
    if (!ready_with_deps) {
        // The stock 24px inline Chakra Spinner occupies a 30px line box.
        const int eh = dp(packages_loading() ? 30 : 24, dpi_);
        packages_empty_rc_ = {pad_x, y, pad_x + content_w, y + eh};
        y += eh;
    } else {
        const std::string inst_word = tr("dependencyManager.install", "Install");
        const std::string upd_word = tr("dependencyManager.update", "Update");
        const std::string uninst_word = tr("dependencyManager.uninstall", "Uninstall");
        // Stock PackageView: AccordionItem 1px top border + HStack py={2} (16px) + Button size="sm" (32px) = 48px.
        const int row_hdr_h = dp(48, dpi_);
        const int btn_h_sm = dp(32, dpi_);
        const int chev_w = dp(28, dpi_);
        const int info_sz = dp(20, dpi_);

        for (size_t i = 0; i < state_.packages->size(); ++i) {
            const DependencyPackage& pkg = (*state_.packages)[i];
            if (pkg.dependencies.empty()) {
                continue;
            }

            PackageRowLayout row;
            row.package_index = i;
            row.package_id = pkg.id;
            row.disabled = pkg.disabled;
            row.expanded = expanded_packages_.contains(pkg.id);
            row.is_modifying = state_.mutation_in_progress
                && std::find(state_.modifying_packages.begin(), state_.modifying_packages.end(), pkg.id)
                       != state_.modifying_packages.end();
            row.update_info = compute_package_update_info(pkg, *state_.installed_pypi);

            if (row.update_info.can_install()) {
                std::vector<PyPiPackage> combined = row.update_info.missing;
                combined.insert(combined.end(), row.update_info.outdated.begin(), row.update_info.outdated.end());
                row.has_primary_btn = true;
                row.primary_is_update = false;
                row.primary_label = inst_word + " (" + format_size_estimate(combined) + ")";
            } else {
                if (row.update_info.can_update()) {
                    row.has_primary_btn = true;
                    row.primary_is_update = true;
                    row.primary_label = upd_word + " (" + format_size_estimate(row.update_info.outdated) + ")";
                }
                row.has_uninstall_btn = true;
                row.uninstall_label = uninst_word;
            }

            row.y0 = y;
            const int hdr_top = y + border_px;
            row.header_rc = {pad_x, hdr_top, pad_x + content_w, hdr_top + row_hdr_h};
            row.chevron_rc = {
                row.header_rc.right - chev_w,
                hdr_top,
                row.header_rc.right,
                hdr_top + row_hdr_h
            };

            int right_cursor = row.chevron_rc.left - dp(6, dpi_);
            if (row.has_uninstall_btn) {
                const int uw = std::clamp(
                    measure_text_width(hdc, small_font_, row.uninstall_label) + dp(32 + kButtonIconCss, dpi_),
                    dp(84, dpi_),
                    dp(160, dpi_)
                );
                row.uninstall_btn_rc = {
                    right_cursor - uw,
                    hdr_top + (row_hdr_h - btn_h_sm) / 2,
                    right_cursor,
                    hdr_top + (row_hdr_h + btn_h_sm) / 2
                };
                right_cursor = row.uninstall_btn_rc.left - dp(8, dpi_);
            }
            if (row.has_primary_btn) {
                const int pw = std::clamp(
                    measure_text_width(hdc, small_font_, row.primary_label) + dp(34 + kButtonIconCss, dpi_),
                    dp(96, dpi_),
                    dp(220, dpi_)
                );
                row.primary_btn_rc = {
                    right_cursor - pw,
                    hdr_top + (row_hdr_h - btn_h_sm) / 2,
                    right_cursor,
                    hdr_top + (row_hdr_h + btn_h_sm) / 2
                };
                right_cursor = row.primary_btn_rc.left - dp(10, dpi_);
            }

            row.info_icon_rc = {
                right_cursor - info_sz,
                hdr_top + (row_hdr_h - info_sz) / 2,
                right_cursor,
                hdr_top + (row_hdr_h + info_sz) / 2
            };

            int cur_y = row.header_rc.bottom;
            if (row.is_modifying) {
                // Stock Center h={8} (32px).
                const int prog_h = dp(32, dpi_);
                row.progress_rc = {pad_x + dp(12, dpi_), cur_y, pad_x + content_w - dp(12, dpi_), cur_y + prog_h};
                cur_y += prog_h;
            }

            if (row.expanded) {
                // Stock AccordionPanel pt={2} (8px) pb={4} (16px) + VStack default spacing={2} (8px)
                // of 24px PackageDependencyView rows.
                const int dep_h = dp(24, dpi_);
                const int dep_gap = dp(8, dpi_);
                const int dep_count = static_cast<int>(pkg.dependencies.size());
                const int deps_h = dep_count > 0 ? (dep_count * dep_h + (dep_count - 1) * dep_gap) : 0;
                const int panel_h = dp(8, dpi_) + deps_h + dp(16, dpi_);
                row.panel_rc = {pad_x, cur_y, pad_x + content_w, cur_y + panel_h};
                cur_y += panel_h;
            }

            row.y1 = cur_y;
            y = row.y1;
            package_rows_.push_back(std::move(row));
        }

        if (!package_rows_.empty()) {
            package_rows_.back().y1 += border_px;
            y += border_px;
        }
    }

    // 7. Features Section Header + Refresh button
    // Stock VStack spacing={4} (16px) + Flex mt={2} (8px) + Text lineHeight={8} / Button size="sm" (32px) + mb={2} (8px).
    y += dp(16, dpi_) + dp(8, dpi_);
    features_header_rc_ = {pad_x, y, pad_x + content_w, y + sec_hdr_h};
    const std::string ref_lbl = tr("dependencyManager.refresh", "Refresh");
    const int ref_w = std::min(
        content_w,
        std::clamp(measure_text_width(hdc, small_font_, ref_lbl) + dp(34 + kButtonIconCss, dpi_), dp(86, dpi_),
            dp(160, dpi_))
    );
    const int ref_h = dp(32, dpi_);
    features_refresh_btn_rc_ = {
        features_header_rc_.right - ref_w,
        y + (sec_hdr_h - ref_h) / 2,
        features_header_rc_.right,
        y + (sec_hdr_h + ref_h) / 2
    };
    y = features_header_rc_.bottom + dp(8, dpi_);

    // 8. Features Accordion Rows
    feature_rows_.clear();
    features_empty_rc_ = {};
    if (state_.packages_loaded && state_.packages != nullptr) {
        // Stock FeaturesAccordion: AccordionItem 1px top border + AccordionButton py={2} (16px) + Text (24px) = 40px.
        const int row_hdr_h = dp(40, dpi_);
        const int chev_w = dp(28, dpi_);
        const int info_sz = dp(20, dpi_);
        for (const auto& pkg : *state_.packages) {
            for (const auto& feat : pkg.features) {
                FeatureRowLayout fr;
                fr.feature_id = feat.id;
                fr.name = feat.name;
                fr.description_plain = strip_simple_markdown(feat.description);
                fr.expanded = expanded_features_.contains(feat.id);

                if (state_.feature_states) {
                    if (const auto it = state_.feature_states->find(feat.id); it != state_.feature_states->end()) {
                        fr.has_state = true;
                        fr.enabled = it->second.enabled;
                        fr.details = it->second.details;
                    }
                }

                std::string st_lbl = !fr.has_state
                    ? tr("dependencyManager.unavailable", "Unavailable")
                    : (fr.enabled ? tr("dependencyManager.enabled", "Enabled") : tr("dependencyManager.disabled", "Disabled"));
                const int st_w = std::max(dp(72, dpi_), measure_text_width(hdc, body_font_, st_lbl) + dp(8, dpi_));

                fr.y0 = y;
                const int hdr_top = y + border_px;
                fr.header_rc = {pad_x, hdr_top, pad_x + content_w, hdr_top + row_hdr_h};
                fr.chevron_rc = {fr.header_rc.right - chev_w, hdr_top, fr.header_rc.right, hdr_top + row_hdr_h};
                fr.state_rc = {fr.chevron_rc.left - dp(6, dpi_) - st_w, hdr_top, fr.chevron_rc.left - dp(6, dpi_), hdr_top + row_hdr_h};
                fr.info_icon_rc = {
                    fr.state_rc.left - dp(12, dpi_) - info_sz,
                    hdr_top + (row_hdr_h - info_sz) / 2,
                    fr.state_rc.left - dp(12, dpi_),
                    hdr_top + (row_hdr_h + info_sz) / 2
                };

                int cur_y = fr.header_rc.bottom;
                if (fr.expanded) {
                    // Stock AccordionPanel pt={2} (8px), px={4} (16px), pb={4} (16px).
                    const int desc_w = std::max(1, content_w - dp(32, dpi_));
                    const int desc_h = std::max(
                        dp(20, dpi_),
                        measure_wrapped_text_height(hdc, body_font_, fr.description_plain, desc_w)
                    );
                    const int panel_h = dp(8, dpi_) + desc_h + dp(16, dpi_);
                    fr.panel_rc = {pad_x, cur_y, pad_x + content_w, cur_y + panel_h};
                    cur_y += panel_h;
                }
                fr.y1 = cur_y;
                y = fr.y1;
                feature_rows_.push_back(std::move(fr));
            }
        }
    }
    if (!feature_rows_.empty()) {
        feature_rows_.back().y1 += border_px;
        y += border_px;
    } else if (!state_.packages_loaded || !state_.features_error.empty()) {
        const int eh = dp(24, dpi_);
        features_empty_rc_ = {pad_x, y, pad_x + content_w, y + eh};
        y += eh;
    }

    if (hdc) {
        ::ReleaseDC(viewport_hwnd_, hdc);
    }

    content_height_ = y + dp(kModalBodyPadYCss, dpi_);

    if ((hover_vp_kind_ >= 7 && hover_vp_kind_ <= 10
            && (hover_vp_index_ < 0 || hover_vp_index_ >= static_cast<int>(package_rows_.size())))
        || ((hover_vp_kind_ == 12 || hover_vp_kind_ == 13)
            && (hover_vp_index_ < 0 || hover_vp_index_ >= static_cast<int>(feature_rows_.size())))) {
        hover_vp_kind_ = 0;
        hover_vp_index_ = -1;
        active_tooltip_text_.clear();
    }

    return show_conn_banner;
}

void DependencyDialog::rebuild_focus_order(bool show_conn_banner) {
    bool had_focus = false;
    FocusKind prev_kind = FocusKind::FooterClose;
    std::string prev_item_id;
    if (focused_index_ >= 0 && focused_index_ < static_cast<int>(focus_order_.size())) {
        const auto& prev = focus_order_[static_cast<size_t>(focused_index_)];
        had_focus = true;
        prev_kind = prev.kind;
        prev_item_id = prev.item_id;
    }

    // Build deterministic modal focus trap order.
    focus_order_.clear();
    const bool mutating = state_.mutation_in_progress;
    const bool close_disabled = close_blocked();
    focus_order_.push_back({FocusKind::HeaderClose, -1, {}, nullptr, 0, 0,
        !close_disabled && !::IsRectEmpty(&close_x_rect_), close_x_rect_});
    focus_order_.push_back({
        FocusKind::CopyPythonPath, -1, {}, nullptr, python_row_rc_.top, python_row_rc_.bottom,
        !state_.python_info.python.empty(), copy_python_btn_rc_
    });
    focus_order_.push_back({
        FocusKind::AdvancedToggle, -1, {}, nullptr, python_row_rc_.top, python_row_rc_.bottom, true, advanced_btn_rc_
    });
    if (mode_combo_hwnd_) {
        focus_order_.push_back({
            FocusKind::ModeCombo, -1, {}, mode_combo_hwnd_, mode_combo_rc_.top, mode_combo_rc_.bottom, false
        });
    }
    if (console_edit_hwnd_) {
        focus_order_.push_back({
            FocusKind::ConsoleEdit, -1, {}, console_edit_hwnd_, console_rc_.top, console_rc_.bottom, false
        });
    }
    if (toast_kind_ != ToastKind::None) {
        focus_order_.push_back({FocusKind::ToastDismiss, -1, {}, nullptr, toast_rc_.top, toast_rc_.bottom, true,
            toast_close_rc_});
    }
    if (show_conn_banner) {
        const auto kind = state_.lifecycle == BackendLifecycle::Ready ? FocusKind::ConnRefresh : FocusKind::ConnStart;
        focus_order_.push_back({kind, -1, {}, nullptr, conn_banner_rc_.top, conn_banner_rc_.bottom, !mutating,
            conn_action_rc_});
    }
    if (show_install_all_btn_) {
        focus_order_.push_back({
            FocusKind::InstallAll, -1, {}, nullptr, packages_header_rc_.top, packages_header_rc_.bottom, !mutating,
            install_all_btn_rc_
        });
    }
    // An accordion header is two buttons: the name (with its text and info icon) and the chevron. Each is a
    // 40 CSS px high button centred in the header row; the row's gaps and the strips around the action buttons
    // are neither, so a click there does nothing and the arrow shows.
    const auto accordion_button = [this](const RECT& row, int left, int right) {
        const LONG inset = std::max(0L, (row.bottom - row.top - dp(40, dpi_)) / 2);
        return RECT{left, row.top + inset, right, row.bottom - inset};
    };
    // The chevron button is `w={4}` (16 px) with the accordion button's 16 px side padding, which a border box
    // cannot shrink: it is 32 px wide, ending at the row's right edge, wider than the drawn chevron column.
    const auto chevron_button = [&](const RECT& chevron) {
        return accordion_button(chevron, chevron.right - dp(32, dpi_), chevron.right);
    };
    for (int i = 0; i < static_cast<int>(package_rows_.size()); ++i) {
        const auto& r = package_rows_[static_cast<size_t>(i)];
        // The name button fills the row up to the action buttons, 8 CSS px of row spacing before them.
        const int actions_left = r.has_primary_btn ? r.primary_btn_rc.left
            : r.has_uninstall_btn ? r.uninstall_btn_rc.left : r.chevron_rc.left;
        FocusEntry header{FocusKind::PackageHeader, i, r.package_id, nullptr, r.y0, r.y1, true,
            accordion_button(r.header_rc, r.header_rc.left, actions_left - dp(8, dpi_))};
        header.chevron_pointer_bounds = chevron_button(r.chevron_rc);
        focus_order_.push_back(std::move(header));
        if (r.has_primary_btn) {
            const auto kind = r.primary_is_update ? FocusKind::PackageUpdateBtn : FocusKind::PackageInstallBtn;
            focus_order_.push_back({kind, i, r.package_id, nullptr, r.y0, r.y1, !mutating && !r.disabled,
                r.primary_btn_rc});
        }
        if (r.has_uninstall_btn) {
            focus_order_.push_back({FocusKind::PackageUninstallBtn, i, r.package_id, nullptr, r.y0, r.y1, !mutating,
                r.uninstall_btn_rc});
        }
    }
    focus_order_.push_back({
        FocusKind::FeaturesRefresh,
        -1,
        {},
        nullptr,
        features_header_rc_.top,
        features_header_rc_.bottom,
        state_.lifecycle == BackendLifecycle::Ready && !mutating && !state_.features_refreshing,
        features_refresh_btn_rc_
    });
    for (int i = 0; i < static_cast<int>(feature_rows_.size()); ++i) {
        const auto& f = feature_rows_[static_cast<size_t>(i)];
        // The name button ends with its state label (no right padding); the chevron button follows after a gap.
        FocusEntry header{FocusKind::FeatureHeader, i, f.feature_id, nullptr, f.y0, f.y1, true,
            accordion_button(f.header_rc, f.header_rc.left, f.state_rc.right)};
        header.chevron_pointer_bounds = chevron_button(f.chevron_rc);
        focus_order_.push_back(std::move(header));
    }
    focus_order_.push_back({FocusKind::FooterClose, -1, {}, nullptr, 0, 0,
        !close_disabled && !::IsRectEmpty(&close_btn_rect_), close_btn_rect_});
    if (::IsRectEmpty(&viewport_rect_)) {
        for (auto& entry : focus_order_) {
            if (entry.content_y0 < entry.content_y1) entry.enabled = false;
        }
    }

    if (pointer_press_) {
        const int index = find_focus_index(pointer_press_->kind, pointer_press_->item_id);
        if (index < 0 || !matches_pointer_press(*pointer_press_, focus_order_[static_cast<size_t>(index)]))
            cancel_pointer_press();
    }

    if (had_focus) {
        focused_index_ = find_focus_index(prev_kind, prev_item_id);
        // The first package lookup may start after a dismiss control has taken focus.
        if (close_disabled && (prev_kind == FocusKind::HeaderClose || prev_kind == FocusKind::FooterClose)
            && ::GetFocus() == modal_hwnd_) {
            focused_index_ = -1;
            move_focus_by(+1);
        }
    } else if (focused_index_ >= static_cast<int>(focus_order_.size())) {
        focused_index_ = -1;
    }
}

void DependencyDialog::reflow_layout_and_bounds() {
    if (const auto renderer = editor_renderer_screen_rect(owner_hwnd_)) {
        reflow_layout_and_bounds(*renderer);
    } else {
        renderer_size_ = {};
        wheel_scroll_.cancel();
    }
}

RECT DependencyDialog::advanced_clip() const noexcept {
    return {0, python_row_rc_.bottom, viewport_client_size_.cx, python_row_rc_.bottom + advanced_visible_height_};
}

RECT DependencyDialog::console_clip() const noexcept {
    RECT clip = advanced_clip();
    clip.bottom = std::min(clip.bottom, console_rc_.top + console_visible_height_);
    return clip;
}

int DependencyDialog::update_advanced_extent() noexcept {
    const auto to_px = [this](float css) { return static_cast<int>(std::lround(css * dpi_ / 96.0f)); };
    console_visible_height_ = to_px(console_disclosure_.fixed_height_css.value_or(kConsoleHeightCss));
    const int divider = install_mode_ == DependencyInstallMode::Copy ? css_border_px(dpi_) : 0;
    advanced_panel_rc_.bottom = console_rc_.top + console_visible_height_ + divider;
    advanced_intrinsic_height_ = advanced_panel_rc_.bottom + dp(8, dpi_) - python_row_rc_.bottom;
    return advanced_disclosure_.fixed_height_css ? to_px(*advanced_disclosure_.fixed_height_css)
                                                : advanced_intrinsic_height_;
}

void DependencyDialog::toggle_advanced() {
    show_advanced_ = !show_advanced_;
    start_disclosure(advanced_disclosure_, show_advanced_, advanced_intrinsic_height_ * 96.0f / dpi_);
}

void DependencyDialog::start_disclosure(Disclosure& disclosure, bool opening, float intrinsic_height_css) {
    const float height = disclosure.fixed_height_css.value_or(intrinsic_height_css);
    disclosure.fixed_height_css = height;
    disclosure.motion = Disclosure::Motion{
        editor_modal_motion::Clock::now(), height, opening ? intrinsic_height_css : 0.0f, disclosure.opacity, opening
    };
    if (!editor_modal_motion::enabled()
        || (!disclosure_tick_.active() && !disclosure_tick_.start(modal_hwnd_, kTimerDisclosure))) {
        disclosure_tick_.stop();
        advanced_disclosure_.finish();
        console_disclosure_.finish();
    }
    present_disclosures();
}

void DependencyDialog::Disclosure::advance(editor_modal_motion::Clock::time_point now) noexcept {
    if (!motion) return;
    const float elapsed = std::chrono::duration<float, std::milli>(now - motion->started).count();
    const float opacity_ms = motion->opening ? 400.0f : 300.0f;
    if (elapsed >= opacity_ms) {
        finish();
        return;
    }
    const auto progress = [elapsed](float duration) {
        const float t = std::clamp(elapsed / duration, 0.0f, 1.0f);
        return editor_modal_motion::bezier_ease(t, 0.25f, 0.1f, 0.25f, 1.0f);
    };
    const float height_ms = motion->opening ? 300.0f : 200.0f;
    fixed_height_css = std::lerp(motion->initial_height, motion->target_height, progress(height_ms));
    opacity = std::lerp(motion->initial_opacity, motion->opening ? 1.0f : 0.0f, progress(opacity_ms));
}

void DependencyDialog::Disclosure::finish() noexcept {
    if (!motion) return;
    if (motion->opening) {
        fixed_height_css.reset(); // Framer Motion restores height: auto after both tracks settle.
        opacity = 1.0f;
    } else {
        fixed_height_css = 0.0f;
        opacity = 0.0f;
    }
    motion.reset();
}

void DependencyDialog::advance_disclosures() {
    if (!disclosure_tick_.consume()) return;
    const auto now = editor_modal_motion::Clock::now();
    advanced_disclosure_.advance(now);
    console_disclosure_.advance(now);
    if ((!advanced_disclosure_.motion && !console_disclosure_.motion) || !disclosure_tick_.request()) {
        disclosure_tick_.stop();
        advanced_disclosure_.finish();
        console_disclosure_.finish();
    }
    present_disclosures();
}

void DependencyDialog::present_disclosures() {
    const LONG console_bottom = console_clip().bottom;
    const int visible = update_advanced_extent();
    const int delta = visible - advanced_visible_height_;
    if (delta != 0) {
        const int tail_start = python_row_rc_.bottom + advanced_visible_height_;
        const auto offset = [delta](RECT& rect) {
            if (!::IsRectEmpty(&rect)) ::OffsetRect(&rect, 0, delta);
        };
        for (auto* rect : {&toast_rc_, &toast_close_rc_, &conn_banner_rc_, &conn_action_rc_,
                &packages_header_rc_, &install_all_btn_rc_, &packages_empty_rc_, &features_header_rc_,
                &features_refresh_btn_rc_, &features_empty_rc_}) {
            offset(*rect);
        }
        for (auto& row : package_rows_) {
            row.y0 += delta;
            row.y1 += delta;
            for (auto* rect : {&row.header_rc, &row.info_icon_rc, &row.primary_btn_rc, &row.uninstall_btn_rc,
                    &row.chevron_rc, &row.progress_rc, &row.panel_rc}) offset(*rect);
        }
        for (auto& row : feature_rows_) {
            row.y0 += delta;
            row.y1 += delta;
            for (auto* rect : {&row.header_rc, &row.info_icon_rc, &row.state_rc, &row.chevron_rc, &row.panel_rc}) offset(*rect);
        }
        for (auto& entry : focus_order_) {
            if (entry.hwnd || entry.content_y0 < tail_start) continue;
            entry.content_y0 += delta;
            entry.content_y1 += delta;
            offset(entry.pointer_bounds);
            offset(entry.chevron_pointer_bounds);
        }
        advanced_visible_height_ = visible;
        content_height_ += delta;
        content_height_without_scrollbar_ += delta;

        if (const auto renderer = editor_renderer_screen_rect(owner_hwnd_)) {
            const bool pin_bottom = max_scroll_y_ > 0 && scroll_y_ == max_scroll_y_;
            const int old_scroll = scroll_y_;
            const int body_room = renderer->bottom - renderer->top
                - dp(kModalVerticalInsetCss, dpi_) - dp(kModalHeaderHeightCss, dpi_) - dp(kModalFooterHeightCss, dpi_);
            const bool scrollbar = body_room > 0 && content_height_without_scrollbar_ > body_room;
            const bool had_scrollbar = (::GetWindowLongW(viewport_hwnd_, GWL_STYLE) & WS_VSCROLL) != 0;
            if (scrollbar != had_scrollbar || renderer_size_.cx != renderer->right - renderer->left
                || renderer_size_.cy != renderer->bottom - renderer->top
                || dpi_ != editor_css_dpi(query_dpi(owner_hwnd_), editor_zoom_)) {
                // A different native gutter changes line wrapping and needs a new intrinsic layout.
                reflow_layout_and_bounds(*renderer, pin_bottom);
            } else if (place_content_bounds(*renderer, resting_bounds_.right - resting_bounds_.left, false)) {
                update_scrollbar(pin_bottom);
                if (old_scroll != scroll_y_) cancel_pointer_press(viewport_hwnd_);
                apply_scroll_y(scroll_y_);
            }
            ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        }
        if (hover_vp_kind_ == 3 && tooltip_anchor_vp_.y + scroll_y_ >= advanced_clip().bottom) {
            hover_vp_kind_ = 0;
            active_tooltip_text_.clear();
        }
    } else if (console_bottom != console_clip().bottom && viewport_hwnd_) {
        place_viewport_controls();
    }
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    if (mode_combo_hwnd_) ::InvalidateRect(mode_combo_hwnd_, nullptr, FALSE);
    if (console_edit_hwnd_) ::InvalidateRect(console_edit_hwnd_, nullptr, FALSE);
}

bool DependencyDialog::place_modal_windows(bool refresh_clip) noexcept {
    ScopedFlag applying_bounds(reflowing_);
    remember_mode_combo_popup();
    const RECT target = resting_bounds_;
    RECT current{};
    const bool have_current = ::GetWindowRect(modal_hwnd_, &current) != FALSE;
    const int width = target.right - target.left;
    const int height = target.bottom - target.top;
    const bool resize = !have_current || current.right - current.left != width || current.bottom - current.top != height;
    if (!have_current || !::EqualRect(&current, &target)) {
        if (!::SetWindowPos(modal_hwnd_, nullptr, target.left, target.top, width, height,
                SWP_NOZORDER | SWP_NOACTIVATE | (resize ? 0 : SWP_NOSIZE))) return false;
    }
    if (resize || refresh_clip) {
        round_editor_modal_window(modal_hwnd_, dpi_);
    }

    const RECT viewport = viewport_rect_;
    const bool viewport_visible = (::GetWindowLongW(viewport_hwnd_, GWL_STYLE) & WS_VISIBLE) != 0;
    if (::IsRectEmpty(&viewport)) {
        if (viewport_visible) ::ShowWindow(viewport_hwnd_, SW_HIDE);
    } else if (!viewport_visible || !::EqualRect(&presented_viewport_rect_, &viewport)) {
        if (!::SetWindowPos(viewport_hwnd_, nullptr, viewport.left, viewport.top,
                viewport.right - viewport.left, viewport.bottom - viewport.top,
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_SHOWWINDOW)) return false;
    }
    presented_viewport_rect_ = viewport;
    return true;
}

bool DependencyDialog::place_content_bounds(const RECT& renderer, int width, bool measure_footer, bool refresh_clip) {
    const int max_modal_h = std::max(1, static_cast<int>(renderer.bottom - renderer.top) - dp(kModalVerticalInsetCss, dpi_));
    const int desired_h = dp(kModalHeaderHeightCss, dpi_) + content_height_ + dp(kModalFooterHeightCss, dpi_);
    const int height = std::max(1, std::min(desired_h, max_modal_h));
    resting_bounds_ = center_dependency_modal(renderer, width, height);
    layout_modal_frame(width, height, measure_footer);
    viewport_client_size_.cy = std::max(0L, viewport_rect_.bottom - viewport_rect_.top);
    return place_modal_windows(refresh_clip);
}

void DependencyDialog::reflow_layout_and_bounds(const RECT& renderer, bool pin_bottom) {
    if (!modal_hwnd_ || !viewport_hwnd_ || reflowing_ || close_requested_) return;
    ScopedFlag guard(reflowing_, true);

    pin_bottom |= (advanced_disclosure_.motion || console_disclosure_.motion)
        && max_scroll_y_ > 0 && scroll_y_ == max_scroll_y_;
    const bool first_layout = renderer_size_.cx == 0;
    const UINT previous_dpi = dpi_;
    update_content_dpi(query_dpi(owner_hwnd_));
    const RECT prev_viewport_rect = viewport_rect_;
    const int prev_content_height = content_height_;
    const int prev_max_scroll_y = max_scroll_y_;
    const int prev_scroll_y = scroll_y_;

    const int renderer_w = renderer.right - renderer.left;
    const int renderer_h = renderer.bottom - renderer.top;

    const int modal_w = std::max(1, std::min(dp(kModalMaxWidthCss, dpi_), renderer_w));
    // Pass 1: measure intrinsic content height at unclipped modal width.
    bool show_conn_banner = layout_viewport_content(modal_w);
    content_height_without_scrollbar_ = content_height_;
    if (!place_content_bounds(renderer, modal_w, true, first_layout || previous_dpi != dpi_)) return;
    renderer_size_ = {renderer_w, renderer_h};

    const int vp_w = std::max(0, static_cast<int>(viewport_rect_.right - viewport_rect_.left));
    const int vp_h = std::max(0, static_cast<int>(viewport_rect_.bottom - viewport_rect_.top));
    viewport_client_size_ = {vp_w, vp_h};
    if (vp_w > 0 && vp_h > 0) {
        // Choose the native scrollbar at full content width. Clamp and publish
        // scroll position only after measuring the resulting viewport width.
        const bool needs_scrollbar = content_height_ > vp_h;
        const bool has_scrollbar = (::GetWindowLongW(viewport_hwnd_, GWL_STYLE) & WS_VSCROLL) != 0;
        if (needs_scrollbar != has_scrollbar) {
            ::ShowScrollBar(viewport_hwnd_, SB_VERT, needs_scrollbar ? TRUE : FALSE);
        }

        // USER32 keeps its nonclient scrollbar at the monitor's native width.
        const SIZE client = window_client_size(viewport_hwnd_);
        const LONG gutter = presented_viewport_rect_.right - presented_viewport_rect_.left - client.cx;
        viewport_client_size_.cx = std::max(1L, vp_w - std::max(0L, gutter));
        if (viewport_client_size_.cx != modal_w) {
            show_conn_banner = layout_viewport_content(viewport_client_size_.cx);
        }
        update_scrollbar(pin_bottom);
    } else {
        max_scroll_y_ = 0;
        scroll_y_ = 0;
    }

    rebuild_focus_order(show_conn_banner);

    const bool layout_changed = !::EqualRect(&prev_viewport_rect, &viewport_rect_)
        || prev_content_height != content_height_
        || prev_max_scroll_y != max_scroll_y_
        || prev_scroll_y != scroll_y_;
    if (prev_scroll_y != scroll_y_) cancel_pointer_press(viewport_hwnd_);
    if (layout_changed) {
        wheel_scroll_.cancel();
    }

    apply_scroll_y(scroll_y_);
}

void DependencyDialog::update_scrollbar(bool pin_bottom) {
    if (!viewport_hwnd_) return;
    const int vh = std::max(1L, viewport_client_size_.cy);
    max_scroll_y_ = std::max(0, content_height_ - vh);
    scroll_y_ = pin_bottom ? max_scroll_y_ : std::clamp(scroll_y_, 0, max_scroll_y_);

    SCROLLINFO si{};
    si.cbSize = sizeof(si);
    si.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
    si.nMin = 0;
    si.nMax = std::max(vh, content_height_) - 1;
    si.nPage = static_cast<UINT>(vh);
    si.nPos = scroll_y_;
    ::SetScrollInfo(viewport_hwnd_, SB_VERT, &si, TRUE);
}

void DependencyDialog::apply_scroll_y(int next_y) {
    next_y = std::clamp(next_y, 0, max_scroll_y_);
    if (next_y != scroll_y_) cancel_pointer_press(viewport_hwnd_);
    scroll_y_ = next_y;
    if (!viewport_hwnd_) return;

    if (max_scroll_y_ > 0) {
        SCROLLINFO si{};
        si.cbSize = sizeof(si);
        si.fMask = SIF_POS;
        si.nPos = scroll_y_;
        ::SetScrollInfo(viewport_hwnd_, SB_VERT, &si, TRUE);
    }

    place_viewport_controls();
    ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void DependencyDialog::place_viewport_controls() noexcept {
    const RECT clip = advanced_clip();
    const RECT console_reveal = console_clip();
    const HWND before_focus = ::GetFocus();
    const auto place = [&](HWND control, RECT bounds, RECT reveal, std::optional<RECT>& applied_clip,
                           bool move_only, LONG height_override = 0L) {
        if (!control) return false;
        const bool was_visible = (::GetWindowLongW(control, GWL_STYLE) & WS_VISIBLE) != 0;
        RECT visible{};
        if (viewport_client_size_.cy <= 0 || !::IntersectRect(&visible, &bounds, &reveal)) {
            if (move_only) ::SendMessageW(control, CB_SHOWDROPDOWN, FALSE, 0);
            if (was_visible) ::ShowWindow(control, SW_HIDE);
            return false;
        }
        ::OffsetRect(&bounds, 0, -scroll_y_);
        ::OffsetRect(&reveal, 0, -scroll_y_);
        ::SetWindowPos(control, nullptr, bounds.left, bounds.top,
            std::max(1L, bounds.right - bounds.left), std::max({1L, height_override, bounds.bottom - bounds.top}),
            SWP_NOZORDER | SWP_NOACTIVATE | (move_only ? SWP_NOSIZE : 0));
        if (!clip_advanced_control(control, reveal, applied_clip)) {
            if (was_visible) ::ShowWindow(control, SW_HIDE);
            return false;
        }
        if (!was_visible) ::ShowWindow(control, SW_SHOWNA);
        return true;
    };
    const int font_px = std::max(1, dp(14, dpi_));
    const bool combo_dropped = is_mode_combo_dropped();
    if (mode_combo_hwnd_ && mode_combo_rc_.top < clip.bottom && !combo_dropped) {
        sync_control_font(mode_combo_hwnd_, mode_combo_font_, font_px, body_font_face_, DEFAULT_PITCH | FF_SWISS);
        RECT combo = mode_combo_rc_;
        ::OffsetRect(&combo, 0, -scroll_y_);
        sync_combo_height(mode_combo_hwnd_, combo.bottom - combo.top);
    }
    if (console_rc_.top < console_reveal.bottom) {
        sync_control_font(console_edit_hwnd_, console_edit_font_, font_px,
            has_bundled_console_font_ ? L"Roboto Mono" : L"Consolas", FIXED_PITCH | FF_MODERN);
    }

    // Resizing the combo or changing its font can disturb the native list while tracking.
    if (combo_dropped) remember_mode_combo_popup();
    const LONG list_height = dp(140, dpi_);
    const bool combo_visible = place(
        mode_combo_hwnd_, mode_combo_rc_, clip, mode_combo_clip_, combo_dropped, list_height);
    if (combo_visible && combo_dropped) sync_mode_combo_popup();
    const bool console_visible = place(console_edit_hwnd_, console_rc_, console_reveal, console_edit_clip_, false);

    const auto update_focus = [&](HWND control, LONG bottom, bool enabled) {
        if (!control) return;
        if (const int index = find_focus_index_for_hwnd(control); index >= 0) {
            auto& entry = focus_order_[static_cast<size_t>(index)];
            entry.enabled = enabled;
            entry.content_y1 = bottom;
        }
    };
    update_focus(mode_combo_hwnd_, std::min(mode_combo_rc_.bottom, clip.bottom),
        combo_visible && !state_.mutation_in_progress);
    update_focus(console_edit_hwnd_, console_reveal.bottom, console_visible);
    if (before_focus && ((before_focus == mode_combo_hwnd_ && !combo_visible)
            || (before_focus == console_edit_hwnd_ && !console_visible))) {
        apply_focus_to_index(find_focus_index(FocusKind::AdvancedToggle, {}), false);
    }
}

void DependencyDialog::remember_mode_combo_popup() noexcept {
    if (mode_combo_popup_ && ::IsWindowVisible(mode_combo_popup_->window)) return;
    mode_combo_popup_.reset();
    if (!is_mode_combo_dropped()) return;
    COMBOBOXINFO combo{};
    combo.cbSize = sizeof(combo);
    RECT trigger{}, list{};
    if (::GetComboBoxInfo(mode_combo_hwnd_, &combo) && ::IsWindowVisible(combo.hwndList)
        && ::GetWindowRect(mode_combo_hwnd_, &trigger) && ::GetWindowRect(combo.hwndList, &list)) {
        mode_combo_popup_ = ModeComboPopup{combo.hwndList, {list.left - trigger.left, list.top - trigger.top}};
    }
}

void DependencyDialog::sync_mode_combo_popup() noexcept {
    if (!mode_combo_popup_ || !::IsWindowVisible(mode_combo_popup_->window)) return;
    const auto& popup = *mode_combo_popup_;
    RECT trigger{}, list{};
    if (!::GetWindowRect(mode_combo_hwnd_, &trigger) || !::GetWindowRect(popup.window, &list)) return;
    LONG x = trigger.left + popup.trigger_offset.x;
    LONG y = trigger.top + popup.trigger_offset.y;
    MONITORINFO monitor{};
    monitor.cbSize = sizeof(monitor);
    if (::GetMonitorInfoW(::MonitorFromRect(&trigger, MONITOR_DEFAULTTONEAREST), &monitor)) {
        const auto& work = monitor.rcWork;
        x = std::clamp(x, work.left, std::max(work.left, work.right - (list.right - list.left)));
        y = std::clamp(y, work.top, std::max(work.top, work.bottom - (list.bottom - list.top)));
    }
    if (x != list.left || y != list.top) {
        ::SetWindowPos(popup.window, nullptr, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
    }
}

void DependencyDialog::set_scroll_y(int next_y) {
    wheel_scroll_.cancel();
    apply_scroll_y(next_y);
}

bool DependencyDialog::is_mode_combo_dropped() const noexcept {
    return mode_combo_hwnd_ != nullptr
        && ::IsWindow(mode_combo_hwnd_)
        && ::SendMessageW(mode_combo_hwnd_, CB_GETDROPPEDSTATE, 0, 0) != 0;
}

void DependencyDialog::ensure_content_range_visible(int y0, int y1) {
    if (!viewport_hwnd_ || y1 <= y0) return;
    const int vh = std::max(1L, viewport_client_size_.cy);
    const int pad = dp(12, dpi_);
    if (y0 - pad < scroll_y_) {
        set_scroll_y(y0 - pad);
    } else if (y1 + pad > scroll_y_ + vh) {
        set_scroll_y(y1 + pad - vh);
    }
}

LRESULT CALLBACK DependencyDialog::advanced_control_proc(
    HWND hwnd, UINT message, WPARAM wparam, LPARAM lparam, UINT_PTR subclass_id, DWORD_PTR reference
) {
    if (message == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, advanced_control_proc, subclass_id);
    if (message == WM_PAINT && wparam == 0) {
        const auto& dialog = *reinterpret_cast<const DependencyDialog*>(reference);
        const float opacity = dialog.advanced_disclosure_.opacity
            * (hwnd == dialog.console_edit_hwnd_ ? dialog.console_disclosure_.opacity : 1.0f);
        if (opacity < 1.0f && dialog.paint_advanced_control(hwnd, opacity)) return 0;
    }
    return ::DefSubclassProc(hwnd, message, wparam, lparam);
}

bool DependencyDialog::paint_advanced_control(HWND control, float opacity) const noexcept {
    RECT client{};
    if (!::GetClientRect(control, &client) || ::IsRectEmpty(&client)) return false;
    const HDC compatible = ::GetDC(control);
    if (!compatible) return false;
    const HDC image = ::CreateCompatibleDC(compatible);
    const HBITMAP pixels = image ? ::CreateCompatibleBitmap(compatible, client.right, client.bottom) : nullptr;
    ::ReleaseDC(control, compatible);
    const HGDIOBJ previous = pixels ? ::SelectObject(image, pixels) : nullptr;
    if (!previous || previous == HGDI_ERROR) {
        if (pixels) ::DeleteObject(pixels);
        if (image) ::DeleteDC(image);
        return false;
    }

    const auto background = to_colorref(theme_.chain_editor_bg);
    fill_rect_solid(image, client, background);
    // Paint with the native control procedure. Its keyboard, caret and popup remain live.
    ::SendMessageW(control, WM_PRINTCLIENT, reinterpret_cast<WPARAM>(image), PRF_CLIENT | PRF_ERASEBKGND);
    PAINTSTRUCT ps{};
    const HDC target = ::BeginPaint(control, &ps);
    if (target) {
        fill_rect_solid(target, ps.rcPaint, background);
        const BLENDFUNCTION blend{AC_SRC_OVER, 0, static_cast<BYTE>(std::lround(255.0f * opacity)), 0};
        if (!::AlphaBlend(target, 0, 0, client.right, client.bottom, image, 0, 0, client.right, client.bottom, blend))
            ::BitBlt(target, 0, 0, client.right, client.bottom, image, 0, 0, SRCCOPY);
        ::EndPaint(control, &ps);
    }
    ::SelectObject(image, previous);
    ::DeleteObject(pixels);
    ::DeleteDC(image);
    return target != nullptr;
}

void DependencyDialog::paint_modal(HDC hdc) {
    const SIZE client = window_client_size(modal_hwnd_);
    ModalPaintBuffer buffer(hdc, RECT{0, 0, client.cx, client.cy});
    const HDC mem_dc = buffer.dc();
    if (!mem_dc) return;

    const COLORREF bg = to_colorref(theme_.chain_editor_bg);
    const COLORREF fg = to_colorref(theme_.fg_000);
    const COLORREF fg_muted = to_colorref(theme_.fg_300);
    const COLORREF accent = to_colorref(theme_.accent);
    const COLORREF accent_hover = to_colorref(theme_.accent_hover);
    const COLORREF accent_fg = to_colorref(theme_.accent_fg);
    const COLORREF btn_bg = to_colorref(theme_.bg_700);

    fill_rect_solid(mem_dc, buffer.dirty(), bg);

    // Header title
    ::SetBkMode(mem_dc, TRANSPARENT);
    ::SetTextColor(mem_dc, fg);
    HGDIOBJ old_font = ::SelectObject(mem_dc, title_font_);
    RECT title_rc{dp(24, dpi_), header_rect_.top, close_x_rect_.left - dp(12, dpi_), header_rect_.bottom};
    const std::wstring wtitle = utf8_to_wide(tr("dependencyManager.title", "Dependency Manager"));
    ::DrawTextW(mem_dc, wtitle.c_str(), static_cast<int>(wtitle.size()), &title_rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

    // Header close X button
    const bool close_disabled = close_blocked();
    const bool x_hovered = !close_disabled && hover_modal_part_ == 1;
    if (x_hovered) {
        draw_round_box(mem_dc, close_x_rect_, dp(6, dpi_), btn_bg, btn_bg, 0);
    }
    const COLORREF x_col = close_disabled ? blend_rgb(bg, fg, kDisabledButtonOpacity) : (x_hovered ? fg : fg_muted);
    const int xcx = (close_x_rect_.left + close_x_rect_.right) / 2;
    const int xcy = (close_x_rect_.top + close_x_rect_.bottom) / 2;
    const int xr = dp(5, dpi_);
    HPEN xpen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi_)), x_col);
    HGDIOBJ old_xp = ::SelectObject(mem_dc, xpen);
    ::MoveToEx(mem_dc, xcx - xr, xcy - xr, nullptr);
    ::LineTo(mem_dc, xcx + xr + 1, xcy + xr + 1);
    ::MoveToEx(mem_dc, xcx + xr, xcy - xr, nullptr);
    ::LineTo(mem_dc, xcx - xr - 1, xcy + xr + 1);
    ::SelectObject(mem_dc, old_xp);
    ::DeleteObject(xpen);

    if (keyboard_focus_visible_ && !close_disabled
        && focused_index_ >= 0 && focused_index_ < static_cast<int>(focus_order_.size())
        && focus_order_[static_cast<size_t>(focused_index_)].kind == FocusKind::HeaderClose) {
        draw_focus_outline(mem_dc, close_x_rect_, dp(6, dpi_), accent, dpi_);
    }

    // Preserve status for an active install or uninstall.
    if (state_.mutation_in_progress) {
        const int pct = static_cast<int>(std::lround(state_.computed_progress_percent()));
        const std::string status = !state_.last_status_message.empty()
            ? state_.last_status_message
            : tr("setup.loading", "Loading...");
        const std::string footer_msg = (pct > 0)
            ? (std::to_string(pct) + "% — " + status)
            : status;
        ::SelectObject(mem_dc, tag_font_);
        ::SetTextColor(mem_dc, fg_muted);
        RECT st_rc{dp(kModalBodyPadXCss, dpi_), footer_rect_.top,
            close_btn_rect_.left - dp(12, dpi_), footer_rect_.bottom};
        const std::wstring wst = utf8_to_wide(footer_msg);
        ::DrawTextW(mem_dc, wst.c_str(), static_cast<int>(wst.size()), &st_rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    }

    // Stock blue button switches to a disabled ghost while processing dependencies.
    ::SelectObject(mem_dc, footer_button_font_);
    if (close_disabled) {
        ::SetTextColor(mem_dc, blend_rgb(bg, accent_hover, kDisabledButtonOpacity));
    } else {
        const COLORREF close_bg = theme_.is_light ? accent : accent_hover;
        const COLORREF close_hover_bg = theme_.is_light ? accent_hover : accent;
        const COLORREF fill = hover_modal_part_ == 2 ? close_hover_bg : close_bg;
        draw_round_box(mem_dc, close_btn_rect_, dp(6, dpi_), fill, fill, 0);
        ::SetTextColor(mem_dc, accent_fg);
    }
    const std::wstring wclose = utf8_to_wide(tr("dependencyManager.close", "Close"));
    ::DrawTextW(mem_dc, wclose.c_str(), static_cast<int>(wclose.size()), &close_btn_rect_,
        DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

    if (keyboard_focus_visible_ && !close_disabled
        && focused_index_ >= 0 && focused_index_ < static_cast<int>(focus_order_.size())
        && focus_order_[static_cast<size_t>(focused_index_)].kind == FocusKind::FooterClose) {
        draw_focus_outline(mem_dc, close_btn_rect_, dp(6, dpi_), accent, dpi_);
    }

    ::SelectObject(mem_dc, old_font);
    buffer.present();
}

void DependencyDialog::paint_viewport(HDC hdc) {
    const SIZE client = window_client_size(viewport_hwnd_);
    ModalPaintBuffer buffer(hdc, RECT{0, 0, client.cx, client.cy});
    const HDC mem_dc = buffer.dc();
    if (!mem_dc) return;
    const int vw = viewport_client_size_.cx;
    const int vh = viewport_client_size_.cy;

    const COLORREF bg = to_colorref(theme_.chain_editor_bg);
    const COLORREF fg = to_colorref(theme_.fg_000);
    const COLORREF fg_muted = to_colorref(theme_.fg_300);
    const COLORREF div = to_colorref(theme_.divider);
    const COLORREF accent = to_colorref(theme_.accent);
    const COLORREF accent_hover = to_colorref(theme_.accent_hover);
    const COLORREF accent_fg = to_colorref(theme_.accent_fg);
    const COLORREF btn_bg = to_colorref(theme_.bg_700);
    const COLORREF btn_hover = to_colorref(theme_.bg_600);
    const COLORREF tag_bg = to_colorref(theme_.bg_700);
    const COLORREF red_col = theme_.is_light ? RGB(229, 62, 62) : RGB(245, 101, 101);
    // Chakra's solid red Button: red.500 / red.600 on white text when light, red.200 / red.300 on gray.800 when
    // dark; the app's gray ramp is the theme's own.
    const COLORREF red_btn_bg = theme_.is_light ? RGB(229, 62, 62) : RGB(254, 178, 178);
    const COLORREF red_btn_hov = theme_.is_light ? RGB(197, 48, 48) : RGB(252, 129, 129);
    const COLORREF red_btn_fg = theme_.is_light ? RGB(255, 255, 255) : to_colorref(theme_.shade_800);
    const COLORREF yellow_col = theme_.is_light ? RGB(183, 121, 31) : RGB(236, 201, 75);
    const COLORREF green_col = theme_.is_light ? RGB(56, 161, 105) : RGB(72, 187, 120);
    const int border_px = css_border_px(dpi_);

    fill_rect_solid(mem_dc, buffer.dirty(), bg);
    ::SetBkMode(mem_dc, TRANSPARENT);

    auto to_vp = [&](const RECT& r) noexcept -> RECT {
        return {r.left, r.top - scroll_y_, r.right, r.bottom - scroll_y_};
    };
    auto is_focused = [&](FocusKind k, int idx = -1) noexcept -> bool {
        if (!keyboard_focus_visible_ || focused_index_ < 0
            || focused_index_ >= static_cast<int>(focus_order_.size())) return false;
        const auto& fe = focus_order_[static_cast<size_t>(focused_index_)];
        return fe.kind == k && fe.item_index == idx;
    };

    HGDIOBJ old_font = ::SelectObject(mem_dc, body_font_);
    const bool mutating = state_.mutation_in_progress;

    // 1. Python Top Row
    {
        RECT pr = to_vp(python_row_rc_);
        std::string py_text;
        if (state_.python_info.loaded) {
            py_text = tr("dependencyManager.python", "Python")
                + " (" + state_.python_info.version + ") "
                + tr("dependencyManager.brackets.open", "[")
                + tr("dependencyManager.integrated", "Integrated")
                + tr("dependencyManager.brackets.close", "]");
        } else if (state_.lifecycle == BackendLifecycle::Starting || state_.lifecycle == BackendLifecycle::LoadingNodes) {
            py_text = tr("dependencyManager.python", "Python") + " — " + tr("setup.loading", "Loading...");
        } else if (state_.lifecycle == BackendLifecycle::Ready) {
            py_text = tr("dependencyManager.python", "Python") + " "
                + tr("dependencyManager.brackets.open", "[")
                + tr("dependencyManager.integrated", "Integrated")
                + tr("dependencyManager.brackets.close", "]");
        } else {
            py_text = tr("dependencyManager.python", "Python") + " — Offline";
        }
        RECT text_rc{pr.left, pr.top, copy_python_btn_rc_.left - dp(8, dpi_), pr.bottom};
        ::SelectObject(mem_dc, body_font_);
        ::SetTextColor(mem_dc, fg);
        const std::wstring wpy = utf8_to_wide(py_text);
        ::DrawTextW(mem_dc, wpy.c_str(), static_cast<int>(wpy.size()), &text_rc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

        // Copy Python path ghost icon button
        const RECT cpy = to_vp(copy_python_btn_rc_);
        const bool can_copy = !state_.python_info.python.empty();
        const bool cpy_hov = (can_copy && hover_vp_kind_ == 1);
        if (cpy_hov) {
            draw_round_box(mem_dc, cpy, dp(6, dpi_), btn_bg, btn_bg, 0);
        }
        draw_copy_icon(mem_dc, cpy, can_copy ? (cpy_hov ? fg : fg_muted) : blend_rgb(fg_muted, bg, 0.55f), dpi_);
        if (is_focused(FocusKind::CopyPythonPath)) {
            draw_focus_outline(mem_dc, cpy, dp(6, dpi_), accent, dpi_);
        }

        // Advanced button
        RECT adv = to_vp(advanced_btn_rc_);
        const bool adv_hov = (hover_vp_kind_ == 2);
        draw_round_box(mem_dc, adv, dp(6, dpi_), (adv_hov || show_advanced_) ? btn_hover : btn_bg, div, 1);
        ::SelectObject(mem_dc, small_font_);
        ::SetTextColor(mem_dc, fg);
        draw_icon_label(mem_dc, adv, "MdSettings", tr("dependencyManager.advanced", "Advanced"), fg);
        if (is_focused(FocusKind::AdvancedToggle)) {
            draw_focus_outline(mem_dc, adv, dp(6, dpi_), accent, dpi_);
        }
    }

    // 2. Collapsible Advanced Panel
    if (advanced_visible_height_ > 0 && advanced_disclosure_.opacity > 0.0f) {
        const RECT reveal = to_vp(advanced_clip());
        if (const int saved = ::SaveDC(mem_dc)) {
            ::IntersectClipRect(mem_dc, reveal.left, reveal.top, reveal.right, reveal.bottom);
            const COLORREF panel_fg = blend_rgb(bg, fg, advanced_disclosure_.opacity);
            const COLORREF panel_muted = blend_rgb(bg, fg_muted, advanced_disclosure_.opacity);
            const COLORREF panel_div = blend_rgb(bg, div, advanced_disclosure_.opacity);
            const RECT ap = to_vp(advanced_panel_rc_);
            draw_horizontal_divider(mem_dc, ap.left, ap.top, ap.right, panel_div, border_px);

            const RECT mh = to_vp(mode_help_icon_rc_);
            const RECT mc = to_vp(mode_combo_rc_);
            RECT lbl_rc{ap.left + dp(16, dpi_), mc.top, mh.left - dp(6, dpi_), mc.bottom};
            ::SelectObject(mem_dc, body_font_);
            ::SetTextColor(mem_dc, panel_fg);
            const std::wstring wml = utf8_to_wide(tr("dependencyManager.installationMode", "Installation mode"));
            ::DrawTextW(mem_dc, wml.c_str(), static_cast<int>(wml.size()), &lbl_rc,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

            draw_question_circle_icon(mem_dc, mh, hover_vp_kind_ == 3 ? panel_fg : panel_muted, dpi_);
            if (install_mode_ == DependencyInstallMode::Copy) {
                draw_horizontal_divider(mem_dc, ap.left, ap.bottom - border_px, ap.right, panel_div, border_px);
            }
            ::RestoreDC(mem_dc, saved);
        }
    }

    // 3. Toast Banner (copy success / error)
    if (toast_kind_ != ToastKind::None) {
        const RECT trc = to_vp(toast_rc_);
        RECT tc = to_vp(toast_close_rc_);
        COLORREF base_tint = (toast_kind_ == ToastKind::Error)
            ? red_col
            : ((toast_kind_ == ToastKind::Success) ? green_col : accent);
        const COLORREF fill = blend_rgb(bg, base_tint, theme_.is_light ? 0.14f : 0.20f);
        const COLORREF border = blend_rgb(div, base_tint, 0.55f);
        draw_round_box(mem_dc, trc, dp(8, dpi_), fill, border, 1);

        const int pad = dp(12, dpi_);
        const int text_w = std::max(1, static_cast<int>(tc.left - trc.left - pad - dp(8, dpi_)));
        int ty = trc.top + pad;
        ::SelectObject(mem_dc, bold_font_);
        ::SetTextColor(mem_dc, fg);
        RECT t1{trc.left + pad, ty, trc.left + pad + text_w, trc.bottom};
        const std::wstring wt = utf8_to_wide(toast_title_);
        const int h1 = ::DrawTextW(mem_dc, wt.c_str(), static_cast<int>(wt.size()), &t1, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
        ty += h1 + dp(4, dpi_);
        if (!toast_description_.empty()) {
            ::SelectObject(mem_dc, tag_font_);
            ::SetTextColor(mem_dc, fg_muted);
            RECT t2{trc.left + pad, ty, trc.left + pad + text_w, trc.bottom - pad};
            const std::wstring wd = utf8_to_wide(toast_description_);
            ::DrawTextW(mem_dc, wd.c_str(), static_cast<int>(wd.size()), &t2, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
        }

        if (hover_vp_kind_ == 4) {
            draw_round_box(mem_dc, tc, dp(4, dpi_), btn_bg, btn_bg, 0);
        }
        ::SelectObject(mem_dc, small_font_);
        ::SetTextColor(mem_dc, fg);
        ::DrawTextW(mem_dc, L"\u00D7", 1, &tc, DT_CENTER | DT_VCENTER | DT_SINGLELINE);
        if (is_focused(FocusKind::ToastDismiss)) {
            draw_focus_outline(mem_dc, tc, dp(4, dpi_), accent, dpi_);
        }
    }

    // 4. Connection / Offline / Route Error Banner
    if (conn_banner_rc_.bottom > conn_banner_rc_.top) {
        const RECT cb = to_vp(conn_banner_rc_);
        RECT ca = to_vp(conn_action_rc_);
        const std::string msg = active_banner_message();
        const bool is_err = (state_.lifecycle == BackendLifecycle::Error
            || !state_.packages_error.empty()
            || !state_.installed_error.empty()
            || !state_.python_error.empty()
            || !state_.features_error.empty());
        const COLORREF tint = is_err ? red_col : yellow_col;
        draw_round_box(mem_dc, cb, dp(8, dpi_), blend_rgb(bg, tint, theme_.is_light ? 0.12f : 0.16f), blend_rgb(div, tint, 0.45f), 1);

        const int pad = dp(12, dpi_);
        RECT mrc{cb.left + pad, cb.top + pad, ca.left - dp(12, dpi_), cb.bottom - pad};
        ::SelectObject(mem_dc, body_font_);
        ::SetTextColor(mem_dc, fg);
        const std::wstring wmsg = utf8_to_wide(msg);
        ::DrawTextW(mem_dc, wmsg.c_str(), static_cast<int>(wmsg.size()), &mrc, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);

        const bool act_hov = (!mutating && hover_vp_kind_ == 5);
        draw_round_box(mem_dc, ca, dp(6, dpi_), act_hov ? btn_hover : btn_bg, div, 1);
        ::SelectObject(mem_dc, small_font_);
        ::SetTextColor(mem_dc, fg);
        const std::wstring wact = (state_.lifecycle == BackendLifecycle::Ready)
            ? utf8_to_wide(tr("dependencyManager.refresh", "Refresh"))
            : std::wstring(L"Start Backend");
        ::DrawTextW(mem_dc, wact.c_str(), static_cast<int>(wact.size()), &ca, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        if (is_focused(state_.lifecycle == BackendLifecycle::Ready ? FocusKind::ConnRefresh : FocusKind::ConnStart)) {
            draw_focus_outline(mem_dc, ca, dp(6, dpi_), accent, dpi_);
        }
    }

    // 5. Packages Section Header
    {
        RECT ph = to_vp(packages_header_rc_);
        ::SelectObject(mem_dc, section_font_);
        ::SetTextColor(mem_dc, fg);
        const std::wstring wp = utf8_to_wide(tr("dependencyManager.packages", "Packages"));
        ::DrawTextW(mem_dc, wp.c_str(), static_cast<int>(wp.size()), &ph, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        if (show_install_all_btn_) {
            RECT ab = to_vp(install_all_btn_rc_);
            const bool hov = (!mutating && hover_vp_kind_ == 6);
            const COLORREF fill = mutating ? blend_rgb(accent, bg, 0.55f) : (hov ? accent_hover : accent);
            draw_round_box(mem_dc, ab, dp(6, dpi_), fill, fill, 0);
            ::SelectObject(mem_dc, small_font_);
            ::SetTextColor(mem_dc, accent_fg);
            draw_icon_label(mem_dc, ab, "DownloadIcon", install_all_label_, accent_fg);
            if (is_focused(FocusKind::InstallAll)) {
                draw_focus_outline(mem_dc, ab, dp(6, dpi_), accent, dpi_);
            }
        }
    }

    // 6. Packages Accordion Body
    if (packages_empty_rc_.bottom > packages_empty_rc_.top) {
        RECT er = to_vp(packages_empty_rc_);
        ::SelectObject(mem_dc, body_font_);
        ::SetTextColor(mem_dc, fg_muted);
        const std::string txt = packages_loading() ? tr("setup.loading", "Loading...")
            : tr("dependencyManager.unavailable", "Unavailable");
        const std::wstring wt = utf8_to_wide(txt);
        ::DrawTextW(mem_dc, wt.c_str(), static_cast<int>(wt.size()), &er, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
    } else if (state_.packages != nullptr && state_.installed_pypi != nullptr) {
        const std::string pkg_one = tr("dependencyManager.package_one", "package");
        const std::string pkg_other = tr("dependencyManager.package_other", "packages");
        const std::string miss_lbl = tr("dependencyManager.missing", "Missing");
        const std::string outd_lbl = tr("dependencyManager.outdated", "Outdated");

        for (size_t i = 0; i < package_rows_.size(); ++i) {
            const auto& r = package_rows_[i];
            const DependencyPackage& pkg = (*state_.packages)[r.package_index];
            const RECT hr = to_vp(r.header_rc);
            if (r.y1 - scroll_y_ < 0 || r.y0 - scroll_y_ > vh) {
                continue;
            }

            // Top divider of accordion item
            draw_horizontal_divider(mem_dc, hr.left, r.y0 - scroll_y_, hr.right, div, border_px);

            const bool hdr_hov = (hover_vp_kind_ == 7 && hover_vp_index_ == static_cast<int>(i));
            if (hdr_hov) {
                fill_rect_solid(mem_dc, hr, blend_rgb(bg, btn_bg, 0.45f));
            }

            const COLORREF row_fg = r.disabled ? blend_rgb(fg, bg, 0.50f) : fg;
            const COLORREF row_muted = r.disabled ? blend_rgb(fg_muted, bg, 0.50f) : fg_muted;

            const size_t dep_count = pkg.dependencies.size();
            const std::string title = pkg.name + " (" + std::to_string(dep_count) + " "
                + (dep_count == 1u ? pkg_one : pkg_other) + ")";
            const RECT ir = to_vp(r.info_icon_rc);
            RECT trc{hr.left + dp(12, dpi_), hr.top, ir.left - dp(8, dpi_), hr.bottom};
            ::SelectObject(mem_dc, body_font_);
            ::SetTextColor(mem_dc, row_fg);
            const std::wstring wtitle = utf8_to_wide(title);
            ::DrawTextW(mem_dc, wtitle.c_str(), static_cast<int>(wtitle.size()), &trc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

            // Info icon: the filled InfoIcon in the header's text color, centred in its hit rect.
            const int info_px = dp(kInfoIconCss, dpi_);
            const int info_x = (static_cast<int>(ir.left + ir.right) - info_px) / 2;
            const int info_y = (static_cast<int>(ir.top + ir.bottom) - info_px) / 2;
            icon_painter_.paint(mem_dc, resolve_ui_icon_mask(icon_masks_, "InfoIcon"),
                RECT{info_x, info_y, info_x + info_px, info_y + info_px}, row_fg);

            // Primary button (Install / Update)
            if (r.has_primary_btn) {
                RECT pb = to_vp(r.primary_btn_rc);
                const bool dis = mutating || r.disabled;
                const bool hov = (!dis && hover_vp_kind_ == 9 && hover_vp_index_ == static_cast<int>(i));
                const COLORREF fill = dis ? blend_rgb(accent, bg, 0.58f) : (hov ? accent_hover : accent);
                draw_round_box(mem_dc, pb, dp(6, dpi_), fill, fill, 0);
                ::SelectObject(mem_dc, small_font_);
                const COLORREF label_col = dis ? blend_rgb(accent_fg, bg, 0.30f) : accent_fg;
                ::SetTextColor(mem_dc, label_col);
                draw_icon_label(mem_dc, pb, "DownloadIcon", r.primary_label, label_col);
                const auto kind = r.primary_is_update ? FocusKind::PackageUpdateBtn : FocusKind::PackageInstallBtn;
                if (is_focused(kind, static_cast<int>(i))) {
                    draw_focus_outline(mem_dc, pb, dp(6, dpi_), accent, dpi_);
                }
            }

            // Uninstall button (red; enabled even for disabled packages, disabled only while mutating)
            if (r.has_uninstall_btn) {
                RECT ub = to_vp(r.uninstall_btn_rc);
                const bool dis = mutating;
                const bool hov = (!dis && hover_vp_kind_ == 10 && hover_vp_index_ == static_cast<int>(i));
                const COLORREF fill = dis ? blend_rgb(red_btn_bg, bg, 0.58f) : (hov ? red_btn_hov : red_btn_bg);
                draw_round_box(mem_dc, ub, dp(6, dpi_), fill, fill, 0);
                ::SelectObject(mem_dc, small_font_);
                ::SetTextColor(mem_dc, red_btn_fg);
                draw_icon_label(mem_dc, ub, "DeleteIcon", r.uninstall_label, red_btn_fg);
                if (is_focused(FocusKind::PackageUninstallBtn, static_cast<int>(i))) {
                    draw_focus_outline(mem_dc, ub, dp(6, dpi_), accent, dpi_);
                }
            }

            // Chevron
            draw_chevron(mem_dc, to_vp(r.chevron_rc), r.expanded, row_muted, dpi_);

            if (is_focused(FocusKind::PackageHeader, static_cast<int>(i))) {
                RECT foc_rc{hr.left + 2, hr.top + 2, hr.right - 2, hr.bottom - 2};
                draw_focus_outline(mem_dc, foc_rc, dp(4, dpi_), accent, dpi_);
            }

            // Progress bar during active install/uninstall
            if (r.is_modifying) {
                const RECT prg = to_vp(r.progress_rc);
                const double pct = state_.computed_progress_percent();
                const int pct_int = static_cast<int>(std::lround(pct));
                const std::string pct_lbl = std::to_string(pct_int) + "%";
                const int pct_w = dp(42, dpi_);
                const int bar_h = dp(10, dpi_);
                RECT track{
                    prg.left,
                    prg.top + (prg.bottom - prg.top - bar_h) / 2,
                    std::max(prg.left + dp(24, dpi_), prg.right - pct_w),
                    prg.top + (prg.bottom - prg.top + bar_h) / 2
                };
                draw_round_box(mem_dc, track, bar_h / 2, btn_bg, div, 1);
                const int fill_w = std::clamp(
                    static_cast<int>(std::lround((track.right - track.left) * (pct / 100.0))),
                    0,
                    static_cast<int>(track.right - track.left)
                );
                if (fill_w > dp(4, dpi_)) {
                    RECT filled{track.left, track.top, track.left + fill_w, track.bottom};
                    draw_round_box(mem_dc, filled, bar_h / 2, accent, accent, 0);
                }
                RECT pct_rc{track.right + dp(6, dpi_), prg.top, prg.right, prg.bottom};
                ::SelectObject(mem_dc, tag_font_);
                ::SetTextColor(mem_dc, fg_muted);
                const std::wstring wpct = utf8_to_wide(pct_lbl);
                ::DrawTextW(mem_dc, wpct.c_str(), static_cast<int>(wpct.size()), &pct_rc, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            }

            // Expanded accordion panel: individual PyPiPackage dependency status rows
            if (r.expanded) {
                const RECT pnl = to_vp(r.panel_rc);
                int dy = pnl.top + dp(8, dpi_);
                const int dep_h = dp(24, dpi_);
                const int dep_gap = dp(8, dpi_);
                for (const auto& dep : pkg.dependencies) {
                    const auto it = state_.installed_pypi->find(dep.pypi_name);
                    const bool installed = (it != state_.installed_pypi->end() && !it->second.empty());
                    const bool outdated = installed && is_dependency_outdated(dep.version, it->second);

                    COLORREF name_col = fg;
                    std::string tag_text;
                    std::string ver_text = dep.version;
                    if (!installed) {
                        name_col = red_col;
                        tag_text = miss_lbl;
                    } else if (outdated) {
                        name_col = yellow_col;
                        tag_text = outd_lbl;
                        ver_text = it->second + " \xE2\x86\x92 " + dep.version;
                    }

                    int x = pnl.left + dp(20, dpi_);
                    ::SelectObject(mem_dc, body_font_);
                    ::SetTextColor(mem_dc, name_col);
                    const int nw = measure_text_width(mem_dc, body_font_, dep.display_name);
                    RECT nrc{x, dy, std::min<LONG>(pnl.right - dp(12, dpi_), x + nw + dp(4, dpi_)), dy + dep_h};
                    const std::wstring wdn = utf8_to_wide(dep.display_name);
                    ::DrawTextW(mem_dc, wdn.c_str(), static_cast<int>(wdn.size()), &nrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
                    x = nrc.right + dp(8, dpi_);

                    const int pill_h = dp(22, dpi_);
                    const int pill_y = dy + (dep_h - pill_h) / 2;
                    if (!tag_text.empty() && x < pnl.right - dp(16, dpi_)) {
                        const int tw = measure_text_width(mem_dc, tag_font_, tag_text) + dp(14, dpi_);
                        RECT tr_pill{x, pill_y, std::min<LONG>(pnl.right - dp(8, dpi_), x + tw), pill_y + pill_h};
                        draw_round_box(mem_dc, tr_pill, dp(4, dpi_), tag_bg, tag_bg, 0);
                        ::SelectObject(mem_dc, tag_font_);
                        ::SetTextColor(mem_dc, name_col);
                        const std::wstring wt = utf8_to_wide(tag_text);
                        ::DrawTextW(mem_dc, wt.c_str(), static_cast<int>(wt.size()), &tr_pill, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
                        x = tr_pill.right + dp(6, dpi_);
                    }

                    if (!ver_text.empty() && x < pnl.right - dp(16, dpi_)) {
                        const int vw_pill = measure_text_width(mem_dc, tag_font_, ver_text) + dp(14, dpi_);
                        RECT vr_pill{x, pill_y, std::min<LONG>(pnl.right - dp(8, dpi_), x + vw_pill), pill_y + pill_h};
                        draw_round_box(mem_dc, vr_pill, dp(4, dpi_), tag_bg, tag_bg, 0);
                        ::SelectObject(mem_dc, tag_font_);
                        ::SetTextColor(mem_dc, fg);
                        const std::wstring wv = utf8_to_wide(ver_text);
                        ::DrawTextW(mem_dc, wv.c_str(), static_cast<int>(wv.size()), &vr_pill, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
                    }

                    dy += dep_h + dep_gap;
                }
            }

            if (i + 1u == package_rows_.size()) {
                draw_horizontal_divider(mem_dc, hr.left, r.y1 - scroll_y_ - border_px, hr.right, div, border_px);
            }
        }
    }

    // 7. Features Section Header + Refresh button
    {
        RECT fh = to_vp(features_header_rc_);
        ::SelectObject(mem_dc, section_font_);
        ::SetTextColor(mem_dc, fg);
        const std::wstring wf = utf8_to_wide(tr("dependencyManager.features", "Features"));
        ::DrawTextW(mem_dc, wf.c_str(), static_cast<int>(wf.size()), &fh, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

        RECT rb = to_vp(features_refresh_btn_rc_);
        const bool dis = (state_.lifecycle != BackendLifecycle::Ready || mutating || state_.features_refreshing);
        const bool hov = (!dis && hover_vp_kind_ == 11);
        draw_round_box(mem_dc, rb, dp(6, dpi_), dis ? bg : (hov ? btn_hover : btn_bg), div, 1);
        ::SelectObject(mem_dc, small_font_);
        const COLORREF refresh_col = dis ? blend_rgb(fg_muted, bg, 0.45f) : fg;
        ::SetTextColor(mem_dc, refresh_col);
        if (state_.features_refreshing) {
            const std::wstring wr = utf8_to_wide(tr("setup.loading", "Loading..."));
            ::DrawTextW(mem_dc, wr.c_str(), static_cast<int>(wr.size()), &rb, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
        } else {
            draw_icon_label(mem_dc, rb, "HiOutlineRefresh", tr("dependencyManager.refresh", "Refresh"), refresh_col);
        }
        if (is_focused(FocusKind::FeaturesRefresh)) {
            draw_focus_outline(mem_dc, rb, dp(6, dpi_), accent, dpi_);
        }
    }

    // 8. Features Accordion Body
    if (features_empty_rc_.bottom > features_empty_rc_.top) {
        RECT er = to_vp(features_empty_rc_);
        ::SelectObject(mem_dc, body_font_);
        ::SetTextColor(mem_dc, !state_.features_error.empty() ? red_col : fg_muted);
        std::string txt;
        if (state_.lifecycle == BackendLifecycle::Starting || state_.lifecycle == BackendLifecycle::LoadingNodes) {
            txt = tr("setup.loading", "Loading...");
        } else if (!state_.features_error.empty()) {
            txt = tr("dependencyManager.unavailable", "Unavailable") + " — " + state_.features_error;
        } else {
            txt = tr("dependencyManager.unavailable", "Unavailable");
        }
        const std::wstring wt = utf8_to_wide(txt);
        ::DrawTextW(mem_dc, wt.c_str(), static_cast<int>(wt.size()), &er, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
    } else {
        const std::string unavail_lbl = tr("dependencyManager.unavailable", "Unavailable");
        const std::string en_lbl = tr("dependencyManager.enabled", "Enabled");
        const std::string dis_lbl = tr("dependencyManager.disabled", "Disabled");

        for (size_t i = 0; i < feature_rows_.size(); ++i) {
            const auto& f = feature_rows_[i];
            if (f.y1 - scroll_y_ < 0 || f.y0 - scroll_y_ > vh) {
                continue;
            }
            const RECT hr = to_vp(f.header_rc);
            draw_horizontal_divider(mem_dc, hr.left, f.y0 - scroll_y_, hr.right, div, border_px);

            const bool hdr_hov = (hover_vp_kind_ == 12 && hover_vp_index_ == static_cast<int>(i));
            if (hdr_hov) {
                fill_rect_solid(mem_dc, hr, blend_rgb(bg, btn_bg, 0.45f));
            }

            const RECT ir = to_vp(f.info_icon_rc);
            RECT nrc{hr.left + dp(12, dpi_), hr.top, ir.left - dp(8, dpi_), hr.bottom};
            ::SelectObject(mem_dc, body_font_);
            ::SetTextColor(mem_dc, fg);
            const std::wstring wn = utf8_to_wide(f.name);
            ::DrawTextW(mem_dc, wn.c_str(), static_cast<int>(wn.size()), &nrc, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);

            const int info_px = dp(kInfoIconCss, dpi_);
            const int info_x = (static_cast<int>(ir.left + ir.right) - info_px) / 2;
            const int info_y = (static_cast<int>(ir.top + ir.bottom) - info_px) / 2;
            icon_painter_.paint(mem_dc, resolve_ui_icon_mask(icon_masks_, "InfoIcon"),
                RECT{info_x, info_y, info_x + info_px, info_y + info_px}, fg);

            RECT sr = to_vp(f.state_rc);
            const std::string& st_txt = !f.has_state ? unavail_lbl : (f.enabled ? en_lbl : dis_lbl);
            // The stock state label is gray.500 (the theme's ramp) or green.500 in both color modes.
            const COLORREF st_col = (!f.has_state || !f.enabled) ? to_colorref(theme_.shade_500) : RGB(56, 161, 105);
            ::SelectObject(mem_dc, body_font_);
            ::SetTextColor(mem_dc, st_col);
            const std::wstring ws = utf8_to_wide(st_txt);
            ::DrawTextW(mem_dc, ws.c_str(), static_cast<int>(ws.size()), &sr, DT_RIGHT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);

            draw_chevron(mem_dc, to_vp(f.chevron_rc), f.expanded, fg_muted, dpi_);

            if (is_focused(FocusKind::FeatureHeader, static_cast<int>(i))) {
                RECT foc_rc{hr.left + 2, hr.top + 2, hr.right - 2, hr.bottom - 2};
                draw_focus_outline(mem_dc, foc_rc, dp(4, dpi_), accent, dpi_);
            }

            if (f.expanded) {
                const RECT pnl = to_vp(f.panel_rc);
                RECT drc{pnl.left + dp(16, dpi_), pnl.top + dp(8, dpi_), pnl.right - dp(16, dpi_), pnl.bottom - dp(16, dpi_)};
                ::SelectObject(mem_dc, body_font_);
                ::SetTextColor(mem_dc, fg_muted);
                const std::wstring wd = utf8_to_wide(f.description_plain);
                ::DrawTextW(mem_dc, wd.c_str(), static_cast<int>(wd.size()), &drc, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
            }

            if (i + 1u == feature_rows_.size()) {
                draw_horizontal_divider(mem_dc, hr.left, f.y1 - scroll_y_ - border_px, hr.right, div, border_px);
            }
        }
    }

    // Floating hover tooltip overlay (painted on top so descriptions & disabled reasons are never clipped)
    paint_tooltip_overlay(mem_dc, vw, vh);

    ::SelectObject(mem_dc, old_font);
    buffer.present();
}

void DependencyDialog::paint_tooltip_overlay(HDC hdc, int vw, int vh) {
    if (active_tooltip_text_.empty()) return;

    const int pad = dp(10, dpi_);
    const int max_w = std::min(dp(380, dpi_), std::max(dp(180, dpi_), vw - dp(32, dpi_)));
    const std::wstring wtip = utf8_to_wide(active_tooltip_text_);
    if (wtip.empty()) return;

    HGDIOBJ old = ::SelectObject(hdc, tag_font_);
    RECT meas{0, 0, max_w - pad * 2, 0};
    ::DrawTextW(hdc, wtip.c_str(), static_cast<int>(wtip.size()), &meas, DT_LEFT | DT_WORDBREAK | DT_CALCRECT | DT_NOPREFIX);
    const int tw = std::min(max_w, static_cast<int>(meas.right - meas.left) + pad * 2);
    const int th = static_cast<int>(meas.bottom - meas.top) + pad * 2;

    int x = tooltip_anchor_vp_.x - tw / 2;
    int y = tooltip_anchor_vp_.y + dp(18, dpi_);
    if (y + th > vh - dp(8, dpi_)) {
        y = tooltip_anchor_vp_.y - th - dp(12, dpi_);
    }
    x = std::clamp(x, dp(8, dpi_), std::max(dp(8, dpi_), vw - tw - dp(8, dpi_)));
    y = std::clamp(y, dp(8, dpi_), std::max(dp(8, dpi_), vh - th - dp(8, dpi_)));

    RECT box{x, y, x + tw, y + th};
    const COLORREF tip_bg = theme_.is_light ? RGB(45, 55, 72) : RGB(23, 25, 35);
    const COLORREF tip_fg = RGB(247, 250, 252);
    const COLORREF tip_bd = to_colorref(theme_.divider);
    draw_round_box(hdc, box, dp(8, dpi_), tip_bg, tip_bd, 1);

    RECT trc{box.left + pad, box.top + pad, box.right - pad, box.bottom - pad};
    ::SetTextColor(hdc, tip_fg);
    ::DrawTextW(hdc, wtip.c_str(), static_cast<int>(wtip.size()), &trc, DT_LEFT | DT_WORDBREAK | DT_NOPREFIX);
    ::SelectObject(hdc, old);
}

bool DependencyDialog::handle_modal_key_down(MSG& msg) {
    if (!modal_hwnd_ || in_confirm_box_) return false;
    const bool in_modal = (msg.hwnd == modal_hwnd_ || ::IsChild(modal_hwnd_, msg.hwnd));
    const bool in_owner = !in_modal && owner_hwnd_
        && (msg.hwnd == owner_hwnd_ || ::IsChild(owner_hwnd_, msg.hwnd));

    if (closing() && (in_modal || in_owner)
        && ((msg.message >= WM_KEYFIRST && msg.message <= WM_KEYLAST)
            || (msg.message >= WM_MOUSEFIRST && msg.message <= WM_MOUSELAST)
            || msg.message == WM_NCLBUTTONDOWN)) return true;

    if (in_modal && (msg.message == WM_LBUTTONDOWN || msg.message == WM_LBUTTONDBLCLK)) {
        set_keyboard_focus_visible(false);
    }
    if (msg.message == WM_MOUSEWHEEL) {
        if (!in_modal && !in_owner) {
            return false;
        }
        if (is_mode_combo_dropped()) {
            return in_owner;
        }
        const POINT pt{GET_X_LPARAM(msg.lParam), GET_Y_LPARAM(msg.lParam)};
        RECT vrc{};
        if (viewport_hwnd_ && ::GetWindowRect(viewport_hwnd_, &vrc) && ::PtInRect(&vrc, pt)) {
            RECT erc{};
            if (console_edit_hwnd_ && ::IsWindowVisible(console_edit_hwnd_)
                && ::GetWindowRect(console_edit_hwnd_, &erc) && ::PtInRect(&erc, pt)
                && (!console_edit_clip_ || ::PtInRect(&*console_edit_clip_, {pt.x - erc.left, pt.y - erc.top}))) {
                msg.hwnd = console_edit_hwnd_;
                return false;
            }
            const int delta = GET_WHEEL_DELTA_WPARAM(msg.wParam);
            if (delta != 0 && wheel_scrolls_vertical_pane(GET_KEYSTATE_WPARAM(msg.wParam))) {
                cancel_pointer_press(viewport_hwnd_);
                const int page_px = std::max(1L, viewport_client_size_.cy);
                const int next_y = wheel_scroll_.wheel(
                    viewport_hwnd_, kTimerWheelScroll, scroll_y_, max_scroll_y_, page_px, delta
                );
                if (next_y != scroll_y_) {
                    apply_scroll_y(next_y);
                }
            }
            return true;
        }
        return true;
    }

    if (!in_modal || msg.message != WM_KEYDOWN) {
        return false;
    }
    if (const UINT zoom = match_editor_zoom_accelerator(msg.wParam, query_key_modifiers());
        zoom && callbacks_.on_editor_zoom) {
        callbacks_.on_editor_zoom(zoom);
        return true;
    }

    const bool shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
    const WPARAM vk = msg.wParam;

    if (vk == VK_ESCAPE) {
        cancel_pointer_press();
        if (mode_combo_hwnd_ && ::GetFocus() == mode_combo_hwnd_
            && ::SendMessageW(mode_combo_hwnd_, CB_GETDROPPEDSTATE, 0, 0) != 0) {
            ::SendMessageW(mode_combo_hwnd_, CB_SHOWDROPDOWN, FALSE, 0);
            return true;
        }
        close_from_user();
        return true;
    }

    if (vk == VK_TAB) {
        cancel_pointer_press();
        set_keyboard_focus_visible(true);
        move_focus_by(shift ? -1 : +1);
        return true;
    }

    if (vk == VK_PRIOR || vk == VK_NEXT) {
        if (::GetFocus() == console_edit_hwnd_) {
            return false;
        }
        const int page = std::max(dp(48, dpi_), static_cast<int>(viewport_client_size_.cy) - dp(40, dpi_));
        set_keyboard_focus_visible(true);
        set_scroll_y(scroll_y_ + (vk == VK_NEXT ? page : -page));
        return true;
    }

    if (focused_index_ >= 0 && focused_index_ < static_cast<int>(focus_order_.size())) {
        const auto& fe = focus_order_[static_cast<size_t>(focused_index_)];
        if (fe.kind == FocusKind::ModeCombo || fe.kind == FocusKind::ConsoleEdit) {
            return false;
        }
        if (vk == VK_SPACE || vk == VK_RETURN) {
            cancel_pointer_press();
            set_keyboard_focus_visible(true);
            activate_custom_item(focused_index_);
            return true;
        }
    }

    return false;
}

void DependencyDialog::set_keyboard_focus_visible(bool visible) {
    if (keyboard_focus_visible_ == visible) return;
    keyboard_focus_visible_ = visible;
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

void DependencyDialog::move_focus_by(int delta) {
    if (focus_order_.empty()) return;
    const int n = static_cast<int>(focus_order_.size());
    int idx = (focused_index_ < 0) ? (delta > 0 ? -1 : 0) : focused_index_;
    for (int step = 0; step < n; ++step) {
        idx = (idx + delta + n) % n;
        if (focus_order_[static_cast<size_t>(idx)].enabled) {
            apply_focus_to_index(idx);
            return;
        }
    }
}

void DependencyDialog::apply_focus_to_index(int index, bool reveal) {
    if (index < 0 || index >= static_cast<int>(focus_order_.size())) return;
    focused_index_ = index;
    const auto& fe = focus_order_[static_cast<size_t>(index)];
    if (reveal && fe.content_y1 > fe.content_y0) {
        ensure_content_range_visible(fe.content_y0, fe.content_y1);
    }
    if (fe.hwnd && ::IsWindow(fe.hwnd) && ::IsWindowVisible(fe.hwnd)) {
        ::SetFocus(fe.hwnd);
    } else if (modal_hwnd_) {
        ::SetFocus(modal_hwnd_);
    }
    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
}

int DependencyDialog::find_focus_index(FocusKind kind, std::string_view item_id) const noexcept {
    for (int i = 0; i < static_cast<int>(focus_order_.size()); ++i) {
        const auto& entry = focus_order_[static_cast<size_t>(i)];
        if (entry.kind == kind && entry.item_id == item_id) return i;
    }
    return -1;
}

int DependencyDialog::find_focus_index_for_hwnd(HWND hwnd) const noexcept {
    for (int i = 0; i < static_cast<int>(focus_order_.size()); ++i) {
        if (focus_order_[static_cast<size_t>(i)].hwnd == hwnd) {
            return i;
        }
    }
    return -1;
}

void DependencyDialog::activate_custom_item(int index) {
    if (closing() || index < 0 || index >= static_cast<int>(focus_order_.size())) return;
    const FocusEntry fe = focus_order_[static_cast<size_t>(index)];
    if (!fe.enabled) return;

    switch (fe.kind) {
        case FocusKind::HeaderClose:
        case FocusKind::FooterClose:
            close_from_user();
            break;
        case FocusKind::CopyPythonPath:
            trigger_copy_python_path();
            break;
        case FocusKind::AdvancedToggle:
            toggle_advanced();
            break;
        case FocusKind::ToastDismiss:
            if (clear_toast()) {
                reflow_layout_and_bounds();
                if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            break;
        case FocusKind::ConnStart:
        case FocusKind::ConnRefresh:
            trigger_banner_action();
            break;
        case FocusKind::InstallAll:
            trigger_install_all();
            break;
        case FocusKind::PackageHeader:
            if (fe.item_index >= 0 && fe.item_index < static_cast<int>(package_rows_.size())) {
                const std::string id = package_rows_[static_cast<size_t>(fe.item_index)].package_id;
                if (!expanded_packages_.erase(id)) expanded_packages_.insert(id);
                reflow_layout_and_bounds();
                if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            break;
        case FocusKind::PackageInstallBtn:
        case FocusKind::PackageUpdateBtn:
            if (fe.item_index >= 0 && fe.item_index < static_cast<int>(package_rows_.size()) && state_.packages) {
                const auto& row = package_rows_[static_cast<size_t>(fe.item_index)];
                if (!row.disabled && row.package_index < state_.packages->size()) {
                    trigger_install_packages({&(*state_.packages)[row.package_index]});
                }
            }
            break;
        case FocusKind::PackageUninstallBtn:
            if (fe.item_index >= 0 && fe.item_index < static_cast<int>(package_rows_.size()) && state_.packages) {
                const auto& row = package_rows_[static_cast<size_t>(fe.item_index)];
                if (row.package_index < state_.packages->size()) {
                    trigger_uninstall_packages({&(*state_.packages)[row.package_index]});
                }
            }
            break;
        case FocusKind::FeaturesRefresh:
            trigger_refresh_features();
            break;
        case FocusKind::FeatureHeader:
            if (fe.item_index >= 0 && fe.item_index < static_cast<int>(feature_rows_.size())) {
                const std::string fid = feature_rows_[static_cast<size_t>(fe.item_index)].feature_id;
                if (!expanded_features_.erase(fid)) expanded_features_.insert(fid);
                reflow_layout_and_bounds();
                if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
            }
            break;
        case FocusKind::ModeCombo:
        case FocusKind::ConsoleEdit:
            break;
    }
}

int DependencyDialog::pointer_target_at(HWND surface, POINT point) const noexcept {
    const bool in_viewport = surface == viewport_hwnd_;
    const SIZE size = window_client_size(in_viewport ? viewport_hwnd_ : modal_hwnd_);
    const RECT client{0, 0, size.cx, size.cy};
    if (!::PtInRect(&client, point)) return -1;
    if (in_viewport) point.y += scroll_y_;

    for (int i = static_cast<int>(focus_order_.size()) - 1; i >= 0; --i) {
        const auto& entry = focus_order_[static_cast<size_t>(i)];
        const bool body = entry.kind != FocusKind::HeaderClose && entry.kind != FocusKind::FooterClose;
        if (body == in_viewport && (pt_in_rect(entry.pointer_bounds, point.x, point.y)
                || pt_in_rect(entry.chevron_pointer_bounds, point.x, point.y))) {
            return i;
        }
    }
    return -1;
}

bool DependencyDialog::handle_set_cursor(HWND surface, LPARAM lparam) const noexcept {
    if (LOWORD(lparam) != HTCLIENT || closing()) return false;
    POINT screen{};
    if (!::GetCursorPos(&screen)) return false;
    // A disabled combo is skipped by the window hit test, so its parent answers for it.
    if (surface == viewport_hwnd_ && mode_combo_hwnd_ && ::IsWindowVisible(mode_combo_hwnd_)
        && !::IsWindowEnabled(mode_combo_hwnd_)) {
        RECT combo{};
        if (::GetWindowRect(mode_combo_hwnd_, &combo) && ::PtInRect(&combo, screen)) {
            ::SetCursor(::LoadCursorW(nullptr, IDC_NO));
            return true;
        }
    }
    POINT point = screen;
    if (!::ScreenToClient(surface, &point)) return false;
    const int index = pointer_target_at(surface, point);
    if (index < 0) return false;
    ::SetCursor(::LoadCursorW(nullptr, focus_order_[static_cast<size_t>(index)].enabled ? IDC_HAND : IDC_NO));
    return true;
}

bool DependencyDialog::matches_pointer_press(const PointerPress& press, const FocusEntry& entry) const noexcept {
    if (!entry.enabled || entry.kind != press.kind || entry.item_id != press.item_id) return false;
    const auto& backend = has_pending_state_ ? pending_state_ : state_;
    switch (entry.kind) {
        case FocusKind::ConnStart:
            return !mutation_blocks_close()
                && (backend.lifecycle == BackendLifecycle::Offline || backend.lifecycle == BackendLifecycle::Error);
        case FocusKind::ConnRefresh:
            return !mutation_blocks_close() && backend.lifecycle == BackendLifecycle::Ready;
        case FocusKind::InstallAll:
        case FocusKind::PackageInstallBtn:
        case FocusKind::PackageUpdateBtn:
        case FocusKind::PackageUninstallBtn:
            return !mutation_blocks_close()
                && backend.session_id == press.session_id && install_mode_ == press.install_mode;
        default:
            return true;
    }
}

void DependencyDialog::begin_pointer_press(HWND surface, POINT point) {
    cancel_pointer_press();
    if (closing() || ::GetCapture()) return;
    const int index = pointer_target_at(surface, point);
    if (index < 0) return;
    const auto& entry = focus_order_[static_cast<size_t>(index)];
    if (!entry.enabled) return;

    PointerPress press{surface, entry.kind, entry.item_id, state_.session_id, install_mode_};
    set_keyboard_focus_visible(false);
    // The pointer is already inside the control. Keyboard-style reveal can scroll it away.
    apply_focus_to_index(index, false);
    if (closing() || !::IsWindow(surface)) return;
    ::SetCapture(surface);
    if (::GetCapture() == surface) pointer_press_ = std::move(press);
}

void DependencyDialog::release_pointer_press(HWND surface, POINT point) {
    if (!pointer_press_ || pointer_press_->capture != surface) return;
    POINT screen = point;
    const bool located = ::ClientToScreen(surface, &screen) != FALSE;
    if (has_pending_state_) {
        // A queued backend update can change the command or move it under the pointer.
        apply_pending_state_refresh();
        if (!pointer_press_ || pointer_press_->capture != surface) return;
    }
    const bool captured = ::GetCapture() == surface;
    const auto press = std::move(*pointer_press_);
    cancel_pointer_press();
    if (!located || !captured || closing() || ::WindowFromPoint(screen) != surface) return;
    if (!::ScreenToClient(surface, &screen)) return;
    const int index = pointer_target_at(surface, screen);
    if (index >= 0 && matches_pointer_press(press, focus_order_[static_cast<size_t>(index)]))
        activate_custom_item(index);
}

void DependencyDialog::cancel_pointer_press(HWND surface) noexcept {
    if (!pointer_press_ || (surface && pointer_press_->capture != surface)) return;
    const HWND captured = pointer_press_->capture;
    pointer_press_.reset();
    if (::GetCapture() == captured) ::ReleaseCapture();
}

void DependencyDialog::handle_modal_mouse_move(int mx, int my) {
    int next = 0;
    if (pt_in_rect(close_x_rect_, mx, my)) next = 1;
    else if (pt_in_rect(close_btn_rect_, mx, my)) next = 2;
    if (next != hover_modal_part_) {
        hover_modal_part_ = next;
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
    }
}

void DependencyDialog::update_hover_tooltip(int vx, int vy) {
    std::string tip;
    if (hover_vp_kind_ == 1 && !state_.python_info.python.empty()) {
        tip = tr("dependencyManager.copyPythonPath", "Copy Python path to clipboard")
            + "\n\n"
            + tr("dependencyManager.pythonPath", "Python path is:")
            + "\n"
            + state_.python_info.python;
    } else if (hover_vp_kind_ == 3) {
        tip = "ChaiNNer supports 2 ways of installing packages:\n\n"
              "- Normal: This is the default installation mode. This mode will automatically handle the dependency install for you and will report progress along the way.\n"
              "- Manual/Copy: Copy the pip install command to your clipboard for you to run in your own terminal. You will have to manually restart chaiNNer afterwards.";
    } else if (hover_vp_kind_ == 8 && hover_vp_index_ >= 0 && hover_vp_index_ < static_cast<int>(package_rows_.size()) && state_.packages) {
        const size_t pidx = package_rows_[static_cast<size_t>(hover_vp_index_)].package_index;
        if (pidx < state_.packages->size()) {
            tip = (*state_.packages)[pidx].description;
        }
    } else if (hover_vp_kind_ == 9 && hover_vp_index_ >= 0 && hover_vp_index_ < static_cast<int>(package_rows_.size()) && state_.packages) {
        const auto& r = package_rows_[static_cast<size_t>(hover_vp_index_)];
        if (r.disabled && r.package_index < state_.packages->size()) {
            tip = (*state_.packages)[r.package_index].disabled_reason;
        }
    } else if (hover_vp_kind_ == 13 && hover_vp_index_ >= 0 && hover_vp_index_ < static_cast<int>(feature_rows_.size())) {
        const auto& f = feature_rows_[static_cast<size_t>(hover_vp_index_)];
        tip = (!f.has_state || f.details.empty()) ? std::string("NO DETAILS") : f.details;
    }

    if (tip != active_tooltip_text_ || (!tip.empty() && (tooltip_anchor_vp_.x != vx || tooltip_anchor_vp_.y != vy))) {
        active_tooltip_text_ = std::move(tip);
        tooltip_anchor_vp_ = {vx, vy};
        if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void DependencyDialog::handle_viewport_mouse_move(int vx, int vy) {
    const int cy = vy + scroll_y_;
    int next_kind = 0;
    int next_idx = -1;

    if (pt_in_rect(copy_python_btn_rc_, vx, cy)) {
        next_kind = 1;
    } else if (pt_in_rect(advanced_btn_rc_, vx, cy)) {
        next_kind = 2;
    } else if (cy < advanced_clip().bottom && pt_in_rect(mode_help_icon_rc_, vx, cy)) {
        next_kind = 3;
    } else if (toast_kind_ != ToastKind::None && pt_in_rect(toast_close_rc_, vx, cy)) {
        next_kind = 4;
    } else if (pt_in_rect(conn_action_rc_, vx, cy)) {
        next_kind = 5;
    } else if (show_install_all_btn_ && pt_in_rect(install_all_btn_rc_, vx, cy)) {
        next_kind = 6;
    } else if (pt_in_rect(features_refresh_btn_rc_, vx, cy)) {
        next_kind = 11;
    } else {
        for (size_t i = 0; i < package_rows_.size(); ++i) {
            const auto& r = package_rows_[i];
            if (cy < r.header_rc.top || cy >= r.header_rc.bottom) continue;
            next_idx = static_cast<int>(i);
            if (r.has_primary_btn && pt_in_rect(r.primary_btn_rc, vx, cy)) next_kind = 9;
            else if (r.has_uninstall_btn && pt_in_rect(r.uninstall_btn_rc, vx, cy)) next_kind = 10;
            else if (pt_in_rect(r.info_icon_rc, vx, cy)) next_kind = 8;
            else if (pt_in_rect(r.header_rc, vx, cy)) next_kind = 7;
            break;
        }
        if (next_kind == 0) {
            for (size_t i = 0; i < feature_rows_.size(); ++i) {
                const auto& f = feature_rows_[i];
                if (cy < f.header_rc.top || cy >= f.header_rc.bottom) continue;
                next_idx = static_cast<int>(i);
                if (pt_in_rect(f.info_icon_rc, vx, cy)) next_kind = 13;
                else if (pt_in_rect(f.header_rc, vx, cy)) next_kind = 12;
                break;
            }
        }
    }

    const bool hover_changed = (next_kind != hover_vp_kind_ || next_idx != hover_vp_index_);
    hover_vp_kind_ = next_kind;
    hover_vp_index_ = next_idx;
    update_hover_tooltip(vx, vy);
    if (hover_changed && viewport_hwnd_) {
        ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
}

void DependencyDialog::copy_text_with_feedback(
    std::string_view text,
    std::string toast_title,
    std::string toast_desc
) {
    if (copy_utf8_to_win32_clipboard(modal_hwnd_, text)) {
        show_toast(ToastKind::Success, std::move(toast_title), std::move(toast_desc));
    } else {
        show_toast(ToastKind::Error, tr("error.error", "Error"), "Could not write text to the system clipboard.");
    }
}

void DependencyDialog::trigger_copy_python_path() {
    if (state_.python_info.python.empty()) {
        return;
    }
    copy_text_with_feedback(
        state_.python_info.python,
        tr("dependencyManager.copyPythonPath", "Copy Python path to clipboard"),
        state_.python_info.python
    );
}

void DependencyDialog::trigger_install_packages(const std::vector<const DependencyPackage*>& pkgs) {
    if (pkgs.empty() || state_.mutation_in_progress) {
        return;
    }

    if (install_mode_ == DependencyInstallMode::Copy) {
        const std::string cmd = build_pip_install_command(pkgs, state_.python_info.python);
        copy_text_with_feedback(
            cmd,
            tr("dependencyManager.commandCopied", "Command copied to clipboard"),
            tr(
                "dependencyManager.commandCopiedDescription",
                "Open up an external terminal, paste the command, and run it. When it is done running, manually restart chaiNNer."
            )
        );
        return;
    }

    if (state_.lifecycle != BackendLifecycle::Ready || !state_.owned_backend || state_.session_id == 0u) {
        show_toast(ToastKind::Error, tr("error.error", "Error"), "Owned backend session is not ready.");
        return;
    }
    const uint64_t confirmed_session_id = state_.session_id;

    std::vector<std::string> names;
    std::vector<std::string> ids;
    names.reserve(pkgs.size());
    ids.reserve(pkgs.size());
    for (const DependencyPackage* p : pkgs) {
        if (!p) continue;
        names.push_back(p->name);
        ids.push_back(p->id);
    }
    if (ids.empty()) return;

    const std::string joined = join_english(names);

    if (clear_toast() && modal_hwnd_) {
        reflow_layout_and_bounds();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
    const std::string start_line = tr_format(
        "dependencyManager.installing",
        "Installing {{name}}...",
        {{"name", joined}}
    );
    const std::string fail_title = tr_format(
        "dependencyManager.failedToInstall",
        "Failed to install {{name}}",
        {{"name", joined}}
    );
    if (callbacks_.on_install_packages) {
        (void)callbacks_.on_install_packages(confirmed_session_id, std::move(ids), start_line, fail_title);
    }
}

void DependencyDialog::trigger_uninstall_packages(const std::vector<const DependencyPackage*>& pkgs) {
    if (pkgs.empty() || state_.mutation_in_progress) {
        return;
    }

    if (install_mode_ == DependencyInstallMode::Copy) {
        const std::string cmd = build_pip_uninstall_command(pkgs, state_.python_info.python);
        copy_text_with_feedback(
            cmd,
            tr("dependencyManager.commandCopied", "Command copied to clipboard"),
            tr(
                "dependencyManager.commandCopiedDescription",
                "Open up an external terminal, paste the command, and run it. When it is done running, manually restart chaiNNer."
            )
        );
        return;
    }

    if (state_.lifecycle != BackendLifecycle::Ready || !state_.owned_backend || state_.session_id == 0u) {
        show_toast(ToastKind::Error, tr("error.error", "Error"), "Owned backend session is not ready.");
        return;
    }
    const uint64_t confirmed_session_id = state_.session_id;

    std::vector<std::string> names;
    std::vector<std::string> ids;
    names.reserve(pkgs.size());
    ids.reserve(pkgs.size());
    for (const DependencyPackage* p : pkgs) {
        if (!p) continue;
        names.push_back(p->name);
        ids.push_back(p->id);
    }
    if (ids.empty()) return;

    const std::string joined = join_english(names);

    // Stock Confirmation #1 (DependencyContext.tsx:922-936), Cancel as default button.
    wheel_scroll_.cancel();
    {
        const std::wstring wtitle = utf8_to_wide(tr("dependencyManager.uninstallTitle", "Uninstall"));
        const std::wstring wmsg = utf8_to_wide(tr_format(
            "dependencyManager.uninstallMessage",
            "Are you sure you want to uninstall {{name}}?",
            {{"name", joined}}
        ));
        int choice = IDCANCEL;
        {
            ScopedFlag guard(in_confirm_box_, true);
            choice = ::MessageBoxW(
                modal_hwnd_,
                wmsg.c_str(),
                wtitle.c_str(),
                MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2
            );
        }
        if (choice != IDOK || close_requested_) {
            return;
        }
    }

    // Stock Confirmation #2 when current chain has unsaved changes (DependencyContext.tsx:938-954).
    if (callbacks_.has_unsaved_changes && callbacks_.has_unsaved_changes()) {
        const std::wstring wtitle = utf8_to_wide(tr("dependencyManager.unsavedChanges", "Unsaved Changes"));
        const std::wstring wmsg = utf8_to_wide(tr_format(
            "dependencyManager.unsavedChangesMessage",
            "You might lose your unsaved changes by uninstalling {{name}}.\n\nAre you sure you want to uninstall {{name}}?",
            {{"name", joined}}
        ));
        int choice = IDCANCEL;
        {
            ScopedFlag guard(in_confirm_box_, true);
            choice = ::MessageBoxW(
                modal_hwnd_,
                wmsg.c_str(),
                wtitle.c_str(),
                MB_OKCANCEL | MB_ICONWARNING | MB_DEFBUTTON2
            );
        }
        if (choice != IDOK || close_requested_) {
            return;
        }
    }

    if (clear_toast() && modal_hwnd_) {
        reflow_layout_and_bounds();
        ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
        if (viewport_hwnd_) ::InvalidateRect(viewport_hwnd_, nullptr, FALSE);
    }
    const std::string start_line = tr_format(
        "dependencyManager.uninstalling",
        "Uninstalling {{name}}...",
        {{"name", joined}}
    );
    const std::string fail_title = tr_format(
        "dependencyManager.failedToUninstall",
        "Failed to uninstall {{name}}",
        {{"name", joined}}
    );
    if (callbacks_.on_uninstall_packages) {
        (void)callbacks_.on_uninstall_packages(confirmed_session_id, std::move(ids), start_line, fail_title);
    }
}

void DependencyDialog::trigger_install_all() {
    if (!show_install_all_btn_ || cached_all_op_.packages.empty() || state_.mutation_in_progress) {
        return;
    }
    trigger_install_packages(cached_all_op_.packages);
}

void DependencyDialog::trigger_refresh_features() {
    if (state_.lifecycle != BackendLifecycle::Ready || state_.mutation_in_progress || state_.features_refreshing) {
        return;
    }
    if (callbacks_.on_refresh_features) {
        callbacks_.on_refresh_features();
    }
}

void DependencyDialog::trigger_banner_action() {
    if (state_.mutation_in_progress) {
        return;
    }
    if (state_.lifecycle == BackendLifecycle::Offline || state_.lifecycle == BackendLifecycle::Error) {
        if (callbacks_.on_reload_backend) {
            callbacks_.on_reload_backend();
        }
    } else if (callbacks_.on_refresh_all) {
        callbacks_.on_refresh_all();
    }
}

LRESULT CALLBACK DependencyDialog::modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    DependencyDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<DependencyDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<DependencyDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->modal_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT CALLBACK DependencyDialog::viewport_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    DependencyDialog* self = nullptr;
    if (msg == WM_NCCREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
        self = reinterpret_cast<DependencyDialog*>(cs->lpCreateParams);
        ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
    } else {
        self = reinterpret_cast<DependencyDialog*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
    }
    if (self) {
        return self->viewport_wnd_proc(hwnd, msg, wparam, lparam);
    }
    return ::DefWindowProcW(hwnd, msg, wparam, lparam);
}

LRESULT DependencyDialog::modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    if (msg == WM_TIMER && wparam == kTimerModalMotion) {
        advance_modal_motion();
        return 0;
    }
    if (msg == WM_TIMER && wparam == kTimerDisclosure) {
        advance_disclosures();
        return 0;
    }
    switch (msg) {
        case WM_ERASEBKGND:
            return 1;
        case kWmDepsRefreshState:
            apply_pending_state_refresh();
            return 0;
        case kWmDepsRefreshLocale:
            apply_pending_locale_refresh();
            return 0;
        case WM_NCHITTEST:
            return HTCLIENT;
        case WM_ACTIVATE:
            if (LOWORD(wparam) == WA_INACTIVE) cancel_pointer_press();
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_DPICHANGED:
            // The renderer owner owns the CSS pixel scale and modal bounds.
            sync_owner_bounds();
            return 0;
        case WM_SIZE: {
            const RECT& shown = resting_bounds_;
            if (!reflowing_ && viewport_hwnd_ && wparam != SIZE_MINIMIZED
                && (renderer_size_.cx == 0 || shown.right - shown.left != LOWORD(lparam)
                    || shown.bottom - shown.top != HIWORD(lparam))) {
                reflow_layout_and_bounds();
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        }
        case WM_MOUSEMOVE: {
            if (closing()) return 0;
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = hwnd;
            ::TrackMouseEvent(&tme);
            handle_modal_mouse_move(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        }
        case WM_SETCURSOR:
            if (handle_set_cursor(hwnd, lparam)) return TRUE;
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MOUSELEAVE:
            if (hover_modal_part_ != 0) {
                hover_modal_part_ = 0;
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_LBUTTONDOWN:
            begin_pointer_press(hwnd, {GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)});
            return 0;
        case WM_LBUTTONUP:
            release_pointer_press(hwnd, {GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)});
            return 0;
        case WM_CAPTURECHANGED:
            cancel_pointer_press(hwnd);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_CANCELMODE:
            cancel_pointer_press();
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_PAINT: {
            PAINTSTRUCT ps{};
            HDC hdc = ::BeginPaint(hwnd, &ps);
            paint_modal(hdc);
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        case WM_CLOSE:
            if (force_close_) request_close();
            else close_from_user();
            return 0;
        default:
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }
}

LRESULT DependencyDialog::viewport_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
    switch (msg) {
        case kWmDepsPlaceControls:
            if (!closing()) place_viewport_controls();
            return 0;
        case WM_DESTROY:
            cancel_pointer_press(hwnd);
            wheel_scroll_.cancel();
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_TIMER:
            if (static_cast<UINT_PTR>(wparam) == kTimerWheelScroll) {
                if (is_mode_combo_dropped()) {
                    wheel_scroll_.cancel();
                } else if (const int next_y = wheel_scroll_.advance(scroll_y_, max_scroll_y_);
                           next_y != scroll_y_) {
                    apply_scroll_y(next_y);
                }
                return 0;
            }
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_CTLCOLOREDIT:
        case WM_CTLCOLORLISTBOX:
        case WM_CTLCOLORSTATIC: {
            HDC hdc = reinterpret_cast<HDC>(wparam);
            ::SetTextColor(hdc, to_colorref(theme_.fg_000));
            ::SetBkColor(hdc, to_colorref(theme_.input_bg));
            return reinterpret_cast<LRESULT>(input_bg_brush_ ? input_bg_brush_ : ::GetStockObject(BLACK_BRUSH));
        }
        case WM_VSCROLL: {
            if (closing()) return 0;
            SCROLLINFO si{};
            si.cbSize = sizeof(si);
            si.fMask = SIF_ALL;
            if (!::GetScrollInfo(hwnd, SB_VERT, &si)) return 0;

            int y = si.nPos;
            const int line = dp(32, dpi_);
            switch (LOWORD(wparam)) {
                case SB_TOP:        y = si.nMin; break;
                case SB_BOTTOM:     y = si.nMax; break;
                case SB_LINEUP:     y -= line; break;
                case SB_LINEDOWN:   y += line; break;
                case SB_PAGEUP:     y -= static_cast<int>(si.nPage); break;
                case SB_PAGEDOWN:   y += static_cast<int>(si.nPage); break;
                case SB_THUMBTRACK:
                case SB_THUMBPOSITION:
                    y = si.nTrackPos;
                    break;
                default:
                    return 0;
            }
            set_scroll_y(y);
            return 0;
        }
        case WM_MOUSEMOVE: {
            if (closing()) return 0;
            TRACKMOUSEEVENT tme{};
            tme.cbSize = sizeof(tme);
            tme.dwFlags = TME_LEAVE;
            tme.hwndTrack = hwnd;
            ::TrackMouseEvent(&tme);
            handle_viewport_mouse_move(GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam));
            return 0;
        }
        case WM_SETCURSOR:
            if (handle_set_cursor(hwnd, lparam)) return TRUE;
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_MOUSELEAVE:
            if (hover_vp_kind_ != 0 || hover_vp_index_ != -1 || !active_tooltip_text_.empty()) {
                hover_vp_kind_ = 0;
                hover_vp_index_ = -1;
                active_tooltip_text_.clear();
                ::InvalidateRect(hwnd, nullptr, FALSE);
            }
            return 0;
        case WM_LBUTTONDOWN:
            begin_pointer_press(hwnd, {GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)});
            return 0;
        case WM_LBUTTONUP:
            release_pointer_press(hwnd, {GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam)});
            return 0;
        case WM_CAPTURECHANGED:
        case WM_CANCELMODE:
            cancel_pointer_press(hwnd);
            return ::DefWindowProcW(hwnd, msg, wparam, lparam);
        case WM_COMMAND: {
            if (suppress_control_events_ || closing()) return 0;
            const int id = LOWORD(wparam);
            const int code = HIWORD(wparam);
            HWND ctrl = reinterpret_cast<HWND>(lparam);

            if (id == kCtrlIdModeCombo && ctrl == mode_combo_hwnd_) {
                if (code == CBN_DROPDOWN || code == CBN_CLOSEUP) {
                    mode_combo_popup_.reset();
                    // Wait for the native combo to finish changing its dropped state.
                    ::PostMessageW(hwnd, kWmDepsPlaceControls, 0, 0);
                } else if (code == CBN_SETFOCUS) {
                    focused_index_ = find_focus_index_for_hwnd(ctrl);
                    ensure_content_range_visible(mode_combo_rc_.top, std::min(mode_combo_rc_.bottom, advanced_clip().bottom));
                    if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                } else if (code == CBN_SELCHANGE) {
                    const int sel = static_cast<int>(::SendMessageW(ctrl, CB_GETCURSEL, 0, 0));
                    const DependencyInstallMode next_mode = (sel == 1)
                        ? DependencyInstallMode::Copy
                        : DependencyInstallMode::Normal;
                    if (next_mode != install_mode_) {
                        install_mode_ = next_mode;
                        start_disclosure(console_disclosure_, next_mode == DependencyInstallMode::Normal, kConsoleHeightCss);
                    }
                }
                return 0;
            }
            if (id == kCtrlIdConsoleEdit && ctrl == console_edit_hwnd_ && code == EN_SETFOCUS) {
                focused_index_ = find_focus_index_for_hwnd(ctrl);
                ensure_content_range_visible(console_rc_.top, console_clip().bottom);
                if (modal_hwnd_) ::InvalidateRect(modal_hwnd_, nullptr, FALSE);
                ::InvalidateRect(hwnd, nullptr, FALSE);
                return 0;
            }
            return 0;
        }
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
