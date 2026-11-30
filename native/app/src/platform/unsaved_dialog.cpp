#include "platform/unsaved_dialog.hpp"

#include "platform/clipboard_text.hpp"
#include "platform/editor_modal_layout.hpp"
#include "platform/editor_scale.hpp"
#include "platform/pane_wheel_scroll.hpp"
#include "platform/stock_commands.hpp"
#include "platform/stock_icon_painter.hpp"
#include "render/text_shaper.hpp"

#include <commctrl.h>
#include <dwmapi.h>
#include <richedit.h>
#include <windowsx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>

namespace cn::app {
namespace {

constexpr int kTaskBtnSave = 1001;
constexpr int kTaskBtnDontSave = 1002;
constexpr int kTaskBtnCancel = IDCANCEL;
constexpr int kTaskBtnRetryPython = 1003;
constexpr int kTaskBtnOpenLogs = 1004;
constexpr int kTaskBtnExitApplication = 1005;

constexpr wchar_t kAlertCardClassName[] = L"ChaiNNerCUnsavedAlertWnd";
constexpr int kAlertButtonId = 1100;
constexpr int kAlertBodyId = 1110;
constexpr UINT_PTR kTimerErrorWheel = 1;

constexpr wchar_t kUnsavedTitleW[] = L"Unsaved changes";
constexpr wchar_t kUnsavedCopyTextW[] = L"Unsaved changes\n\nThe current chain has unsaved changes.";

UINT query_dpi(HWND hwnd) noexcept {
    if (hwnd) {
        const UINT d = ::GetDpiForWindow(hwnd);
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

COLORREF to_colorref(RgbaColor c) noexcept {
    return RGB(c.r8(), c.g8(), c.b8());
}

COLORREF blend_colorref(COLORREF a, COLORREF b, float t) noexcept {
    const float u = 1.0f - t;
    const auto r = static_cast<BYTE>(std::clamp(
        std::lround(static_cast<float>(GetRValue(a)) * u + static_cast<float>(GetRValue(b)) * t), 0l, 255l
    ));
    const auto g = static_cast<BYTE>(std::clamp(
        std::lround(static_cast<float>(GetGValue(a)) * u + static_cast<float>(GetGValue(b)) * t), 0l, 255l
    ));
    const auto bl = static_cast<BYTE>(std::clamp(
        std::lround(static_cast<float>(GetBValue(a)) * u + static_cast<float>(GetBValue(b)) * t), 0l, 255l
    ));
    return RGB(r, g, bl);
}

void fill_rect_solid(HDC hdc, const RECT& rc, COLORREF col) noexcept {
    HBRUSH br = ::CreateSolidBrush(col);
    ::FillRect(hdc, &rc, br);
    ::DeleteObject(br);
}

void fill_round_box(HDC hdc, const RECT& rc, int radius, COLORREF fill) noexcept {
    HBRUSH br = ::CreateSolidBrush(fill);
    HGDIOBJ old_br = ::SelectObject(hdc, br);
    HGDIOBJ old_pen = ::SelectObject(hdc, ::GetStockObject(NULL_PEN));
    ::RoundRect(hdc, rc.left, rc.top, rc.right, rc.bottom, radius * 2, radius * 2);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(br);
}

void draw_focus_outline(HDC hdc, const RECT& rc, int radius, COLORREF accent, UINT dpi) noexcept {
    const int pad = std::max(1, dp(2, dpi));
    RECT fr{rc.left + pad, rc.top + pad, rc.right - pad, rc.bottom - pad};
    HGDIOBJ old_br = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));
    HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(2, dpi)), accent);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    ::RoundRect(hdc, fr.left, fr.top, fr.right, fr.bottom, radius * 2, radius * 2);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(pen);
}

// Draws Chakra WarningTwoIcon (yellow filled triangle with '!' cutout).
void draw_warning_two_icon(HDC hdc, int cx, int cy, int size, COLORREF cutout_col) noexcept {
    constexpr COLORREF kChakraYellow500 = RGB(214, 158, 46); // #D69E2E
    const int half = std::max(1, size / 2);
    const int top = cy - half;
    const int bot = cy + half;

    const POINT tri[3] = {
        {static_cast<LONG>(cx), static_cast<LONG>(top)},
        {static_cast<LONG>(cx + half), static_cast<LONG>(bot)},
        {static_cast<LONG>(cx - half), static_cast<LONG>(bot)},
    };
    HBRUSH fill_br = ::CreateSolidBrush(kChakraYellow500);
    HPEN fill_pen = ::CreatePen(PS_SOLID, 1, kChakraYellow500);
    HGDIOBJ old_br = ::SelectObject(hdc, fill_br);
    HGDIOBJ old_pen = ::SelectObject(hdc, fill_pen);
    ::Polygon(hdc, tri, 3);
    ::SelectObject(hdc, old_br);
    ::SelectObject(hdc, old_pen);
    ::DeleteObject(fill_br);
    ::DeleteObject(fill_pen);

    // Exclamation bar and dot centered inside the triangle.
    const int stroke_w = std::max(2, size / 8);
    const int bar_top = top + (size * 38) / 100;
    const int bar_bot = top + (size * 69) / 100;
    const int dot_top = top + (size * 77) / 100;
    const int dot_bot = std::min(bot - 1, dot_top + stroke_w);

    RECT bar_rc{
        static_cast<LONG>(cx - stroke_w / 2),
        static_cast<LONG>(bar_top),
        static_cast<LONG>(cx - stroke_w / 2 + stroke_w),
        static_cast<LONG>(std::max(bar_top + 2, bar_bot))
    };
    RECT dot_rc{
        static_cast<LONG>(cx - stroke_w / 2),
        static_cast<LONG>(dot_top),
        static_cast<LONG>(cx - stroke_w / 2 + stroke_w),
        static_cast<LONG>(std::max(dot_top + 1, dot_bot))
    };
    fill_rect_solid(hdc, bar_rc, cutout_col);
    fill_rect_solid(hdc, dot_rc, cutout_col);
}

// Draws Chakra CopyIcon as two overlapping document sheets.
void draw_copy_icon(HDC hdc, const RECT& btn_rc, COLORREF fg, UINT dpi) noexcept {
    const int cx = (btn_rc.left + btn_rc.right) / 2;
    const int cy = (btn_rc.top + btn_rc.bottom) / 2;
    const int pen_w = std::max(1, dp(1, dpi));

    HPEN pen = ::CreatePen(PS_SOLID, pen_w, fg);
    HGDIOBJ old_pen = ::SelectObject(hdc, pen);
    HGDIOBJ old_br = ::SelectObject(hdc, ::GetStockObject(NULL_BRUSH));

    const int doc_w = dp(9, dpi);
    const int doc_h = dp(11, dpi);
    const int off = dp(3, dpi);
    const int rad = std::max(2, dp(2, dpi));

    // Back sheet (top-left, open bottom/right behind front sheet)
    const int bx0 = cx - (doc_w + off) / 2;
    const int by0 = cy - (doc_h + off) / 2;
    ::MoveToEx(hdc, bx0, by0 + doc_h - off, nullptr);
    ::LineTo(hdc, bx0, by0 + 1);
    ::LineTo(hdc, bx0 + doc_w - off, by0 + 1);

    // Front sheet (bottom-right)
    const int fx0 = bx0 + off;
    const int fy0 = by0 + off;
    ::RoundRect(hdc, fx0, fy0, fx0 + doc_w, fy0 + doc_h, rad, rad);

    ::SelectObject(hdc, old_pen);
    ::SelectObject(hdc, old_br);
    ::DeleteObject(pen);
}

std::wstring edit_line_breaks(std::wstring_view text) {
    std::wstring result;
    result.reserve(text.size());
    wchar_t previous = 0;
    for (wchar_t ch : text) {
        if (ch == L'\n' && previous != L'\r') result += L'\r';
        result += ch;
        previous = ch;
    }
    return result;
}

std::wstring displayed_trace(std::wstring text) {
    constexpr std::wstring_view prefix = L"File \"";
    size_t file = 0;
    while ((file = text.find(prefix, file)) != std::wstring::npos) {
        file += prefix.size();
        const size_t end = text.find_first_of(L"\"\r\n", file);
        const auto path = std::wstring_view(text).substr(file, end == std::wstring::npos ? end : end - file);
        size_t backend = path.find(L"backend/src/");
        if (backend == std::wstring_view::npos) backend = path.find(L"backend\\src\\");
        if (backend != std::wstring_view::npos) {
            text.erase(file, backend + std::wstring_view(L"backend/src/").size());
        }
    }
    return text;
}

HFONT create_alert_font(UINT dpi, int css_px, int weight, bool open_sans) noexcept {
    return ::CreateFontW(
        -std::max(1, dp(css_px, dpi)),
        0, 0, 0,
        weight,
        FALSE, FALSE, FALSE,
        DEFAULT_CHARSET,
        OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS,
        CLEARTYPE_QUALITY,
        DEFAULT_PITCH | FF_SWISS,
        open_sans ? L"Open Sans" : L"Segoe UI"
    );
}

enum class AlertType { Unsaved, Error, Warning, Information };

class ChakraAlertModal {
public:
    enum FocusItem : int {
        ItemCloseX = 0,
        ItemCopy = 1,
        ItemSave = 2,
        ItemDontSave = 3,
        ItemCancel = 4,
        ItemTrace = 5,
        ItemCount = 6,
    };

    ChakraAlertModal(HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
        std::wstring_view error_text = {}, std::wstring_view trace = {},
        const std::function<ChakraAlertProgress()>& query_progress = {}, std::wstring_view trace_label = {},
        std::wstring_view ok_label = L"OK", std::wstring_view copy_label = L"Copy to Clipboard")
        : owner_(owner),
          hinstance_(hinstance ? hinstance : ::GetModuleHandleW(nullptr)),
          theme_(theme),
          editor_zoom_(editor_zoom),
          type_(error_text.empty() ? AlertType::Unsaved : AlertType::Error),
          error_message_(error_text),
          original_trace_(trace),
          trace_label_(trace_label),
          icon_masks_(type_ == AlertType::Error ? load_stock_icon_masks(hinstance_) : std::span<const uint8_t>{}),
          ok_label_(ok_label),
          copy_label_(copy_label),
          query_progress_(query_progress) {
        refresh_progress_caption(/*notify=*/false);
    }

    ChakraAlertModal(HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
        std::span<const ChakraAlertPage> pages, std::wstring_view ok_label, std::wstring_view copy_label,
        const std::function<bool()>& keep_open, AlertType type = AlertType::Warning)
        : owner_(owner),
          hinstance_(hinstance ? hinstance : ::GetModuleHandleW(nullptr)),
          theme_(theme),
          editor_zoom_(editor_zoom),
          type_(type),
          pages_(pages),
          icon_masks_(load_stock_icon_masks(hinstance_)),
          ok_label_(ok_label),
          copy_label_(copy_label),
          keep_open_(keep_open),
          keyboard_focus_visible_(true) {
        update_page_caption();
    }

    ~ChakraAlertModal() {
        cleanup_resources();
    }

    bool presented() const noexcept { return presented_; }
    // The queue's " (i/n)" after the title of a message alert; the copied text keeps the bare title.
    void set_title_counter(std::wstring_view counter) {
        counter_caption_ = counter.empty() ? std::wstring{} : title() + std::wstring(counter);
    }

    static ChakraAlertModal* from_window(HWND alert) noexcept {
        return alert ? reinterpret_cast<ChakraAlertModal*>(::GetWindowLongPtrW(alert, GWLP_USERDATA)) : nullptr;
    }

    UnsavedChangesChoice run(const ChakraAlertWindowChanged& window_changed) {
        if (!register_class()) {
            return UnsavedChangesChoice::Cancel;
        }

        const HWND previous_focus = ::GetFocus();
        load_fonts();

        modal_hwnd_ = ::CreateWindowExW(
            WS_EX_TOOLWINDOW,
            kAlertCardClassName,
            display_title(),
            WS_POPUP | WS_CLIPCHILDREN,
            0, 0, 0, 0,
            owner_,
            nullptr,
            hinstance_,
            this
        );
        if (!modal_hwnd_ || !create_controls()) {
            destroy_windows();
            return UnsavedChangesChoice::Cancel;
        }

        // Request Windows 11 native rounded corners (no-op on Windows 10).
        constexpr DWORD kDwmwaCornerPreference = 33u;
        constexpr DWORD kDwmwcpRound = 2u;
        ::DwmSetWindowAttribute(modal_hwnd_, kDwmwaCornerPreference, &kDwmwcpRound, sizeof(kDwmwcpRound));

        layout_and_position(query_dpi(owner_));

        const BOOL owner_was_enabled = (owner_ && ::IsWindow(owner_)) ? ::IsWindowEnabled(owner_) : FALSE;
        const bool owner_disabled = owner_was_enabled && !backdrop_.open(owner_, modal_hwnd_, hinstance_, {theme_.is_light, dpi_});
        if (owner_disabled) ::EnableWindow(owner_, FALSE);
        window_changed(modal_hwnd_);
        ::ShowWindow(modal_hwnd_, SW_SHOW);
        ::SetForegroundWindow(modal_hwnd_);
        ::SetFocus(buttons_[ItemSave]);
        presented_ = true;
        if (message_alert()) ::NotifyWinEvent(EVENT_SYSTEM_ALERT, modal_hwnd_, OBJID_WINDOW, CHILDID_SELF);
        ::UpdateWindow(modal_hwnd_);

        MSG msg{};
        bool saw_quit = false;
        WPARAM quit_code = 0;

        while (!done_ && modal_hwnd_ && ::IsWindow(modal_hwnd_) && (!keep_open_ || keep_open_())) {
            const BOOL gm = ::GetMessageW(&msg, nullptr, 0, 0);
            if (gm <= 0) {
                if (gm == 0) {
                    saw_quit = true;
                    quit_code = msg.wParam;
                }
                break;
            }
            if (handle_modal_message(msg)) {
                continue;
            }
            ::TranslateMessage(&msg);
            ::DispatchMessageW(&msg);
            if (!done_) {
                const bool moving_caret = msg.message == WM_KEYDOWN
                    || (msg.message == WM_MOUSEMOVE && (msg.wParam & MK_LBUTTON) != 0);
                if (error_viewport_ && moving_caret && (msg.hwnd == body_ || msg.hwnd == trace_)
                    && ::GetFocus() == msg.hwnd) {
                    POINT caret{};
                    if (::GetCaretPos(&caret)) {
                        reveal_error_content(msg.hwnd, {caret.x, caret.y, caret.x + 1, caret.y + dp(24, dpi_)});
                    }
                }
                refresh_progress_caption(/*notify=*/true);
            }
        }

        const bool restore_owner = editor_has_focus() && !::IsIconic(owner_);
        window_changed(nullptr);
        backdrop_.close();
        if (owner_ && ::IsWindow(owner_) && owner_was_enabled) {
            if (owner_disabled) ::EnableWindow(owner_, TRUE);
            if (restore_owner) {
                const HWND focus_root = previous_focus ? ::GetAncestor(previous_focus, GA_ROOT) : nullptr;
                const bool restore_previous = focus_root && ::IsWindowEnabled(focus_root)
                    && ::IsWindowEnabled(previous_focus) && ::IsWindowVisible(previous_focus)
                    && (focus_root == owner_ || ::GetWindow(focus_root, GW_OWNER) == owner_);
                ::SetActiveWindow(restore_previous ? focus_root : owner_);
                ::SetFocus(restore_previous ? previous_focus : owner_);
            }
        }

        destroy_windows();
        cleanup_resources();

        if (saw_quit) {
            ::PostQuitMessage(static_cast<int>(quit_code));
        }

        return result_;
    }

    void sync_owner_bounds() {
        if (::IsWindowVisible(owner_) && !::IsIconic(owner_)) {
            layout_and_position(query_dpi(owner_));
        } else {
            backdrop_.sync_bounds(owner_, modal_hwnd_);
        }
    }

    void restore_focus() {
        if (done_ || !editor_has_focus() || !::IsWindowVisible(modal_hwnd_) || !::IsWindowEnabled(modal_hwnd_)) return;
        if (::IsChild(modal_hwnd_, ::GetFocus())) return;
        ::SetActiveWindow(modal_hwnd_);
        ::SetFocus(last_focus_ && ::IsWindowVisible(last_focus_) && ::IsWindowEnabled(last_focus_)
            ? last_focus_ : buttons_[ItemSave]);
    }

    void cancel() noexcept { finish(UnsavedChangesChoice::Cancel); }

private:
    static constexpr std::array<const wchar_t*, ItemCount> kButtonNames = {
        L"Close", L"Copy to Clipboard", L"Save", L"Don't Save", L"Cancel", L"Stack Trace"
    };
    bool is_paged_alert() const noexcept { return !pages_.empty(); }
    bool message_alert() const noexcept { return type_ != AlertType::Unsaved; }
    bool editor_has_focus() const noexcept {
        const HWND active = ::GetActiveWindow();
        const HWND foreground = ::GetForegroundWindow();
        return (active == owner_ || active == modal_hwnd_)
            && (!foreground || foreground == owner_ || foreground == modal_hwnd_);
    }
    const wchar_t* title() const noexcept {
        return is_paged_alert() ? pages_[page_index_].title.c_str()
            : type_ == AlertType::Error ? L"Error" : kUnsavedTitleW;
    }
    const wchar_t* display_title() const noexcept {
        if (is_paged_alert()) return page_caption_.c_str();
        if (!counter_caption_.empty()) return counter_caption_.c_str();
        if (!message_alert() && !unsaved_caption_.empty()) return unsaved_caption_.c_str();
        return title();
    }
    const wchar_t* message() const noexcept {
        return is_paged_alert() ? pages_[page_index_].message.c_str()
            : type_ == AlertType::Error ? error_message_.c_str() : kUnsavedMessageW;
    }
    const wchar_t* button_name(int item) const noexcept {
        if (message_alert() && item == ItemSave) return ok_label_.c_str();
        if (item == ItemCopy) return copy_label_.c_str();
        if (item == ItemTrace && !trace_label_.empty()) return trace_label_.c_str();
        return kButtonNames[item];
    }

    void update_page_caption() {
        page_caption_ = title();
        if (pages_.size() > 1u) {
            page_caption_ += L" (" + std::to_wstring(page_index_ + 1u)
                + L"/" + std::to_wstring(pages_.size()) + L")";
        }
    }

    void refresh_progress_caption(bool notify) {
        if (message_alert() || !query_progress_) return;
        const ChakraAlertProgress next = query_progress_();
        if (notify && next == progress_) return;
        progress_ = next;
        unsaved_caption_ = kUnsavedTitleW;
        if (progress_.total > 1u) {
            const std::size_t current = std::clamp<std::size_t>(progress_.current, 1u, progress_.total);
            unsaved_caption_ += L" (" + std::to_wstring(current)
                + L"/" + std::to_wstring(progress_.total) + L")";
        }
        if (notify && modal_hwnd_ && ::IsWindow(modal_hwnd_)) {
            ::SetWindowTextW(modal_hwnd_, display_title());
            ::InvalidateRect(modal_hwnd_, &header_rect_, FALSE);
            ::UpdateWindow(modal_hwnd_);
            ::NotifyWinEvent(EVENT_OBJECT_NAMECHANGE, modal_hwnd_, OBJID_WINDOW, CHILDID_SELF);
        }
    }

    bool register_class() {
        WNDCLASSEXW existing{};
        existing.cbSize = sizeof(existing);
        if (!::GetClassInfoExW(hinstance_, kAlertCardClassName, &existing)) {
            WNDCLASSEXW wc{};
            wc.cbSize = sizeof(wc);
            wc.style = CS_HREDRAW | CS_VREDRAW;
            wc.lpfnWndProc = &ChakraAlertModal::modal_wnd_proc_static;
            wc.hInstance = hinstance_;
            wc.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
            wc.hbrBackground = nullptr;
            wc.lpszClassName = kAlertCardClassName;
            if (!::RegisterClassExW(&wc)) {
                return false;
            }
        }
        return true;
    }

    void load_fonts() {
        const std::filesystem::path fonts_dir = resolve_default_fonts_dir();
        if (!fonts_dir.empty()) {
            const std::filesystem::path open_sans_path = fonts_dir / "Open Sans" / "OpenSans-VariableFont_wdth,wght.ttf";
            std::error_code ec;
            if (std::filesystem::is_regular_file(open_sans_path, ec) && !ec) {
                const std::wstring wpath = open_sans_path.native();
                if (::AddFontResourceExW(wpath.c_str(), FR_PRIVATE, nullptr) > 0) {
                    registered_font_path_ = wpath;
                    use_open_sans_ = true;
                }
            }
        }
    }

    void destroy_fonts() noexcept {
        for (HFONT* font : {&title_font_, &body_font_, &button_font_, &trace_font_}) {
            if (*font) ::DeleteObject(std::exchange(*font, nullptr));
        }
    }

    void cleanup_resources() noexcept {
        destroy_fonts();
        if (rich_edit_) ::FreeLibrary(std::exchange(rich_edit_, nullptr));
        if (!registered_font_path_.empty()) {
            ::RemoveFontResourceExW(registered_font_path_.c_str(), FR_PRIVATE, nullptr);
            registered_font_path_.clear();
        }
    }

    void destroy_windows() noexcept {
        if (modal_hwnd_ && ::IsWindow(modal_hwnd_)) {
            ::DestroyWindow(modal_hwnd_);
        }
        modal_hwnd_ = nullptr;
    }

    bool create_controls() {
        if (type_ == AlertType::Error) {
            error_viewport_ = ::CreateWindowExW(0, L"STATIC", nullptr,
                WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                0, 0, 0, 0, modal_hwnd_, nullptr, hinstance_, nullptr);
            if (!error_viewport_
                || !::SetWindowSubclass(error_viewport_, error_viewport_proc, 0, reinterpret_cast<DWORD_PTR>(this))) {
                return false;
            }
            error_scrollbar_ = ::CreateWindowExW(0, L"SCROLLBAR", nullptr, WS_CHILD | SBS_VERT,
                0, 0, 0, 0, error_viewport_, nullptr, hinstance_, nullptr);
            if (!error_scrollbar_
                || !::SetWindowSubclass(error_scrollbar_, error_scrollbar_proc, 0, reinterpret_cast<DWORD_PTR>(this))) {
                return false;
            }
        }
        const HWND body_parent = error_viewport_ ? error_viewport_ : modal_hwnd_;
        for (int item = 0; item < ItemCount; ++item) {
            if ((message_alert() && (item == ItemDontSave || item == ItemCancel))
                || (item == ItemTrace && original_trace_.empty())) continue;
            HWND button = ::CreateWindowExW(0, L"BUTTON", button_name(item),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | BS_OWNERDRAW, 0, 0, 0, 0,
                item == ItemTrace ? body_parent : modal_hwnd_,
                reinterpret_cast<HMENU>(static_cast<INT_PTR>(kAlertButtonId + item)), hinstance_, nullptr);
            if (!button) return false;
            buttons_[item] = button;
            ::SetWindowPos(button, HWND_BOTTOM, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE);
            ::SetWindowSubclass(button, button_wnd_proc, 0, reinterpret_cast<DWORD_PTR>(this));
        }
        const DWORD body_style = message_alert()
            ? (WS_TABSTOP | ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | (is_paged_alert() ? WS_VSCROLL : 0))
            : SS_OWNERDRAW;
        const auto body_text = edit_line_breaks(message());
        const auto body_id = reinterpret_cast<HMENU>(static_cast<INT_PTR>(kAlertBodyId));
        if (error_viewport_) {
            rich_edit_ = ::LoadLibraryExW(L"Msftedit.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (rich_edit_) {
                body_ = ::CreateWindowExW(0, MSFTEDIT_CLASS, body_text.c_str(),
                    WS_CHILD | WS_VISIBLE | body_style, 0, 0, 0, 0, body_parent, body_id, hinstance_, nullptr);
                if (!body_) ::FreeLibrary(std::exchange(rich_edit_, nullptr));
            }
        }
        if (!body_) {
            body_ = ::CreateWindowExW(0, message_alert() ? L"EDIT" : L"STATIC", body_text.c_str(),
                WS_CHILD | WS_VISIBLE | body_style, 0, 0, 0, 0, body_parent, body_id, hinstance_, nullptr);
        }
        if (body_ && message_alert()) ::SetWindowSubclass(body_, body_proc, 0, 0);
        if (is_paged_alert()) {
            const HWND tooltip = ::CreateWindowExW(WS_EX_TOPMOST, TOOLTIPS_CLASSW, nullptr,
                WS_POPUP | TTS_ALWAYSTIP | TTS_NOPREFIX, CW_USEDEFAULT, CW_USEDEFAULT, CW_USEDEFAULT,
                CW_USEDEFAULT, modal_hwnd_, nullptr, hinstance_, nullptr);
            if (tooltip) {
                TTTOOLINFOW tool{};
                tool.cbSize = sizeof(tool);
                tool.uFlags = TTF_IDISHWND | TTF_SUBCLASS;
                tool.hwnd = modal_hwnd_;
                tool.uId = reinterpret_cast<UINT_PTR>(buttons_[ItemCopy]);
                tool.lpszText = const_cast<wchar_t*>(copy_label_.c_str());
                ::SendMessageW(tooltip, TTM_ADDTOOLW, 0, reinterpret_cast<LPARAM>(&tool));
            }
        }
        if (!body_ || type_ != AlertType::Error || original_trace_.empty()) return body_ != nullptr;
        trace_text_ = edit_line_breaks(displayed_trace(original_trace_));
        // A terminal newline does not add a blank displayed line to a CSS preformatted block.
        if (trace_text_.ends_with(L"\r\n")) trace_text_.resize(trace_text_.size() - 2);
        trace_ = ::CreateWindowExW(0, L"EDIT", trace_text_.c_str(),
            WS_CHILD | WS_TABSTOP | ES_MULTILINE | ES_READONLY | ES_AUTOHSCROLL,
            0, 0, 0, 0, body_parent, nullptr, hinstance_, nullptr);
        if (trace_) ::SetWindowSubclass(trace_, trace_proc, 0, reinterpret_cast<DWORD_PTR>(this));
        return trace_ != nullptr;
    }

    int measure_message_height(int width) const noexcept {
        const int row = dp(24, dpi_);
        if (HDC dc = ::GetDC(modal_hwnd_)) {
            const HGDIOBJ old = ::SelectObject(dc, body_font_);
            RECT measured{0, 0, width, 0};
            ::DrawTextW(dc, message(), -1, &measured,
                DT_CALCRECT | DT_WORDBREAK | DT_EDITCONTROL | DT_NOPREFIX);
            TEXTMETRICW metrics{};
            ::GetTextMetricsW(dc, &metrics);
            const LONG line = std::max(1L, metrics.tmHeight);
            ::SelectObject(dc, old);
            ::ReleaseDC(modal_hwnd_, dc);
            return row * static_cast<int>(std::max(1L, (measured.bottom + line - 1) / line));
        }
        return row;
    }

    void format_error_message(UINT monitor_dpi) {
        const auto to_twips = [&](int css) { return ::MulDiv(dp(css, dpi_), 1440, static_cast<int>(monitor_dpi)); };
        const COLORREF background = to_colorref(theme_.chain_editor_bg);
        ::SendMessageW(body_, EM_SETBKGNDCOLOR, 0, background);
        CHARFORMAT2W text{};
        text.cbSize = sizeof(text);
        text.dwMask = CFM_FACE | CFM_SIZE | CFM_COLOR;
        text.yHeight = to_twips(16);
        text.crTextColor = text_color(background);
        ::lstrcpynW(text.szFaceName, use_open_sans_ ? L"Open Sans" : L"Segoe UI", LF_FACESIZE);
        ::SendMessageW(body_, EM_SETCHARFORMAT, SCF_ALL, reinterpret_cast<LPARAM>(&text));

        CHARRANGE selection{};
        ::SendMessageW(body_, EM_EXGETSEL, 0, reinterpret_cast<LPARAM>(&selection));
        CHARRANGE all{0, -1};
        ::SendMessageW(body_, EM_EXSETSEL, 0, reinterpret_cast<LPARAM>(&all));
        PARAFORMAT2 paragraph{};
        paragraph.cbSize = sizeof(paragraph);
        paragraph.dwMask = PFM_LINESPACING | PFM_SPACEBEFORE | PFM_SPACEAFTER;
        paragraph.bLineSpacingRule = 4; // Exact spacing in twips.
        paragraph.dyLineSpacing = to_twips(24);
        ::SendMessageW(body_, EM_SETPARAFORMAT, 0, reinterpret_cast<LPARAM>(&paragraph));
        ::SendMessageW(body_, EM_EXSETSEL, 0, reinterpret_cast<LPARAM>(&selection));
    }

    int measure_error_message_height(int width) {
        const int estimate = measure_message_height(width);
        if (!rich_edit_) return estimate;
        // Measure the Rich Edit's visual line breaks at its eventual width.
        ::SetWindowPos(body_, nullptr, 0, 0, width, estimate,
            SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_NOREDRAW);
        RECT text_rect{0, 0, width, estimate};
        ::SendMessageW(body_, EM_SETRECTNP, 0, reinterpret_cast<LPARAM>(&text_rect));
        const int lines = static_cast<int>(::SendMessageW(body_, EM_GETLINECOUNT, 0, 0));
        return lines > 0 ? lines * dp(24, dpi_) : estimate;
    }

    int measure_trace_height(int width, UINT monitor_dpi) {
        if (!trace_expanded_) return 0;
        int native_line_height = 0;
        bool horizontal_overflow = false;
        if (HDC dc = ::GetDC(modal_hwnd_)) {
            const HGDIOBJ old = ::SelectObject(dc, trace_font_);
            RECT measured{};
            ::DrawTextW(dc, trace_text_.c_str(), -1, &measured, DT_CALCRECT | DT_EDITCONTROL | DT_NOPREFIX);
            TEXTMETRICW metrics{};
            ::GetTextMetricsW(dc, &metrics);
            native_line_height = metrics.tmHeight;
            trace_char_width_ = std::max(1L, metrics.tmAveCharWidth);
            horizontal_overflow = measured.right > width - 2 * dp(16, dpi_);
            ::SelectObject(dc, old);
            ::ReleaseDC(modal_hwnd_, dc);
        }
        ::ShowScrollBar(trace_, SB_HORZ, horizontal_overflow);
        const auto lines = static_cast<int>(std::ranges::count(trace_text_, L'\n')) + 1;
        const int text_h = std::max(dp(21 * lines, dpi_), native_line_height * lines);
        const int scrollbar_h = horizontal_overflow ? ::GetSystemMetricsForDpi(SM_CYHSCROLL, monitor_dpi) : 0;
        return text_h + 2 * dp(8, dpi_) + scrollbar_h;
    }

    void place_error_controls(UINT flags = 0) {
        const int x = dp(24, dpi_);
        const int top = dp(8, dpi_) - error_scroll_y_;
        flags |= SWP_NOZORDER | SWP_NOACTIVATE;
        ::SetWindowPos(body_, nullptr, x, top, error_width_, error_message_h_, flags);
        if (trace_) {
            const int summary_y = top + error_message_h_ + dp(16, dpi_);
            ::SetWindowPos(buttons_[ItemTrace], nullptr, x, summary_y, error_width_, dp(24, dpi_), flags);
            ::SetWindowPos(trace_, nullptr, x, summary_y + dp(24, dpi_), error_width_, error_trace_h_, flags);
        }
    }

    int layout_error_body(int card_width, int available_height, UINT monitor_dpi) {
        error_wheel_.cancel();
        const int scrollbar_width = std::max(1, 9 * static_cast<int>(dpi_) / 96);
        const auto measure = [&](int width) {
            error_width_ = std::max(1, width - 2 * dp(24, dpi_));
            error_message_h_ = measure_error_message_height(error_width_);
            error_trace_h_ = measure_trace_height(error_width_, monitor_dpi);
            return error_message_h_ + (trace_ ? dp(16, dpi_) + dp(24, dpi_) + error_trace_h_ : 0);
        };
        int content_h = measure(card_width);
        const bool scrollable = content_h > available_height;
        if (scrollable) content_h = measure(card_width - scrollbar_width);

        const int visible_h = std::min(content_h, available_height);
        error_page_h_ = visible_h + 2 * dp(8, dpi_);
        error_scroll_limit_ = content_h - visible_h;
        error_scroll_y_ = std::clamp(error_scroll_y_, 0, error_scroll_limit_);
        constexpr UINT position_flags = SWP_NOZORDER | SWP_NOACTIVATE;
        ::SetWindowPos(error_viewport_, nullptr, 0, dp(62, dpi_), card_width, error_page_h_, position_flags);
        ::SetWindowPos(error_scrollbar_, nullptr, card_width - scrollbar_width, 0,
            scrollbar_width, error_page_h_, position_flags);
        if (scrollable) {
            SCROLLINFO info{};
            info.cbSize = sizeof(info);
            info.fMask = SIF_RANGE | SIF_PAGE | SIF_POS;
            info.nMax = error_scroll_limit_ + error_page_h_ - 1;
            info.nPage = static_cast<UINT>(error_page_h_);
            info.nPos = error_scroll_y_;
            ::SetScrollInfo(error_scrollbar_, SB_CTL, &info, FALSE);
            ::InvalidateRect(error_scrollbar_, nullptr, FALSE);
        }
        ::ShowWindow(error_scrollbar_, scrollable ? SW_SHOWNA : SW_HIDE);
        place_error_controls();
        if (rich_edit_) {
            RECT text_rect{};
            ::GetClientRect(body_, &text_rect);
            ::SendMessageW(body_, EM_SETRECTNP, 0, reinterpret_cast<LPARAM>(&text_rect));
            ::InvalidateRect(body_, nullptr, FALSE);
        }
        if (trace_) {
            if (trace_expanded_) {
                RECT text_rect{};
                ::GetClientRect(trace_, &text_rect);
                ::InflateRect(&text_rect, -dp(16, dpi_), -dp(8, dpi_));
                text_rect.right = std::max(text_rect.left + 1, text_rect.right);
                text_rect.bottom = std::max(text_rect.top + 1, text_rect.bottom);
                ::SendMessageW(trace_, EM_SETRECTNP, 0, reinterpret_cast<LPARAM>(&text_rect));
            }
            ::ShowWindow(trace_, trace_expanded_ ? SW_SHOWNA : SW_HIDE);
        }
        return dp(62, dpi_) + error_page_h_ + dp(16, dpi_);
    }

    void set_error_scroll(int position) {
        const int next = std::clamp(position, 0, error_scroll_limit_);
        if (error_scroll_y_ == next) return;
        error_scroll_y_ = next;
        ::SetScrollPos(error_scrollbar_, SB_CTL, next, FALSE);
        ::InvalidateRect(error_scrollbar_, nullptr, FALSE);
        place_error_controls(SWP_NOSIZE);
        ::InvalidateRect(error_viewport_, nullptr, FALSE);
    }

    void reveal_error_content(HWND child, RECT rect) {
        if (!error_scroll_limit_ || !::IsChild(error_viewport_, child)) return;
        ::MapWindowPoints(child, error_viewport_, reinterpret_cast<POINT*>(&rect), 2);
        const int pad = dp(8, dpi_);
        const int offset = rect.top < pad ? static_cast<int>(rect.top) - pad
            : std::max(0, static_cast<int>(rect.bottom) + pad - error_page_h_);
        if (offset) {
            error_wheel_.cancel();
            set_error_scroll(error_scroll_y_ + offset);
        }
    }

    void scroll_trace(double css_pixels) const noexcept {
        const auto characters = std::lround(css_pixels * dpi_ / (96.0 * trace_char_width_));
        ::SendMessageW(trace_, EM_LINESCROLL, static_cast<WPARAM>(characters), 0);
    }

    bool handle_error_wheel(const MSG& msg) {
        if (!error_viewport_ || (msg.message != WM_MOUSEWHEEL && msg.message != WM_MOUSEHWHEEL)) return false;
        const POINT point{GET_X_LPARAM(msg.lParam), GET_Y_LPARAM(msg.lParam)};
        RECT bounds{};
        if (!::GetWindowRect(error_viewport_, &bounds) || !::PtInRect(&bounds, point)) return false;
        const int delta = GET_WHEEL_DELTA_WPARAM(msg.wParam);
        const UINT keys = GET_KEYSTATE_WPARAM(msg.wParam);
        if (msg.message == WM_MOUSEWHEEL && wheel_scrolls_vertical_pane(keys)) {
            set_error_scroll(error_wheel_.wheel(error_viewport_, kTimerErrorWheel,
                error_scroll_y_, error_scroll_limit_, error_page_h_, delta));
            return true;
        }
        if ((keys & MK_CONTROL) == 0 && trace_expanded_ && ::GetWindowRect(trace_, &bounds)
            && ::PtInRect(&bounds, point)) {
            const auto movement = windows_wheel_delta(msg.message == WM_MOUSEHWHEEL ? delta : -delta, true);
            scroll_trace(movement.amount);
            return true;
        }
        return false;
    }

    void on_error_scrollbar(UINT action) {
        int next = error_scroll_y_;
        const int line = dp(24, dpi_);
        const int page = error_page_h_ * 7 / 8;
        switch (action) {
            case SB_LINEUP: next -= line; break;
            case SB_LINEDOWN: next += line; break;
            case SB_PAGEUP: next -= page; break;
            case SB_PAGEDOWN: next += page; break;
            case SB_TOP: next = 0; break;
            case SB_BOTTOM: next = error_scroll_limit_; break;
            case SB_THUMBTRACK:
            case SB_THUMBPOSITION: {
                SCROLLINFO info{};
                info.cbSize = sizeof(info);
                info.fMask = SIF_TRACKPOS;
                if (!::GetScrollInfo(error_scrollbar_, SB_CTL, &info)) return;
                next = info.nTrackPos;
                break;
            }
            default: return;
        }
        error_wheel_.cancel();
        set_error_scroll(next);
    }

    static LRESULT CALLBACK error_viewport_proc(
        HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
    ) {
        auto& dialog = *reinterpret_cast<ChakraAlertModal*>(data);
        switch (msg) {
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                const HDC dc = ::BeginPaint(hwnd, &ps);
                fill_rect_solid(dc, ps.rcPaint, to_colorref(dialog.theme_.chain_editor_bg));
                ::EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_COMMAND:
            case WM_DRAWITEM:
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLOREDIT:
                return ::SendMessageW(dialog.modal_hwnd_, msg, wparam, lparam);
            case WM_VSCROLL:
                if (reinterpret_cast<HWND>(lparam) == dialog.error_scrollbar_) {
                    dialog.on_error_scrollbar(LOWORD(wparam));
                    return 0;
                }
                break;
            case WM_TIMER:
                if (wparam == kTimerErrorWheel) {
                    dialog.set_error_scroll(dialog.error_wheel_.advance(dialog.error_scroll_y_, dialog.error_scroll_limit_));
                    return 0;
                }
                break;
            case WM_NCDESTROY:
                dialog.error_wheel_.cancel();
                ::RemoveWindowSubclass(hwnd, error_viewport_proc, id);
                break;
            default: break;
        }
        return ::DefSubclassProc(hwnd, msg, wparam, lparam);
    }

    static LRESULT CALLBACK error_scrollbar_proc(
        HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR data
    ) {
        if (msg == WM_ERASEBKGND) return 1;
        if (msg == WM_PAINT) {
            const auto& dialog = *reinterpret_cast<const ChakraAlertModal*>(data);
            PAINTSTRUCT ps{};
            const HDC dc = ::BeginPaint(hwnd, &ps);
            RECT track{};
            ::GetClientRect(hwnd, &track);
            fill_rect_solid(dc, track, to_colorref(dialog.theme_.chain_editor_bg));
            SCROLLBARINFO info{};
            info.cbSize = sizeof(info);
            if (::GetScrollBarInfo(hwnd, OBJID_CLIENT, &info)) {
                const RECT thumb{track.left, info.xyThumbTop, track.right, info.xyThumbBottom};
                const auto& color = dialog.theme_.is_light ? dialog.theme_.shade_300 : dialog.theme_.shade_700;
                fill_round_box(dc, thumb, dp(8, dialog.dpi_), to_colorref(color));
            }
            ::EndPaint(hwnd, &ps);
            return 0;
        }
        if (msg == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, error_scrollbar_proc, id);
        return ::DefSubclassProc(hwnd, msg, wparam, lparam);
    }

    COLORREF trace_background() const noexcept {
        if (theme_.is_light) return to_colorref(theme_.shade_100);
        const COLORREF bg = to_colorref(theme_.chain_editor_bg);
        // Chakra's subtle Code variant composites 16% black over the dialog in dark mode.
        const auto channel = [](BYTE value) { return static_cast<BYTE>((value * (256 - 41)) >> 8); };
        return RGB(channel(GetRValue(bg)), channel(GetGValue(bg)), channel(GetBValue(bg)));
    }

    bool paint_trace_scrollbar(HWND hwnd, HDC print_dc = nullptr) const noexcept {
        SCROLLBARINFO info{};
        info.cbSize = sizeof(info);
        RECT window{}, viewport{}, visible{};
        if (!(::GetWindowLongPtrW(hwnd, GWL_STYLE) & WS_HSCROLL)
            || !::GetScrollBarInfo(hwnd, OBJID_HSCROLL, &info)
            || !::GetWindowRect(hwnd, &window) || !::GetWindowRect(error_viewport_, &viewport)
            || !::IntersectRect(&visible, &info.rcScrollBar, &viewport)) return false;

        const HDC dc = print_dc ? print_dc : ::GetWindowDC(hwnd);
        if (!dc) return false;
        const int context = ::SaveDC(dc);
        if (context) {
            ::OffsetRect(&visible, -window.left, -window.top);
            ::IntersectClipRect(dc, visible.left, visible.top, visible.right, visible.bottom);
            RECT bar = info.rcScrollBar;
            ::OffsetRect(&bar, -window.left, -window.top);
            fill_rect_solid(dc, bar, trace_background());
            const RECT thumb{bar.left + info.xyThumbTop, bar.top, bar.left + info.xyThumbBottom, bar.bottom};
            fill_round_box(dc, thumb, dp(8, dpi_), to_colorref(theme_.is_light ? theme_.shade_300 : theme_.shade_700));

            // Preserve the native arrow hit areas beside the thumb.
            const LONG center_y = (bar.top + bar.bottom) / 2;
            const LONG half = std::max(1, dp(3, dpi_));
            const HBRUSH brush = ::CreateSolidBrush(to_colorref(theme_.is_light ? theme_.shade_600 : theme_.shade_400));
            ::SelectObject(dc, brush);
            ::SelectObject(dc, ::GetStockObject(NULL_PEN));
            for (LONG direction : {-1L, 1L}) {
                const LONG center_x = direction < 0 ? bar.left + info.dxyLineButton / 2
                                                   : bar.right - info.dxyLineButton / 2;
                const POINT arrow[]{{center_x + direction * half, center_y},
                    {center_x - direction * half, center_y - half}, {center_x - direction * half, center_y + half}};
                ::Polygon(dc, arrow, static_cast<int>(std::size(arrow)));
            }
            ::RestoreDC(dc, context);
            ::DeleteObject(brush);
        }
        if (!print_dc) ::ReleaseDC(hwnd, dc);
        return context != 0;
    }

    // The read-only message of an alert is selectable text that keeps the arrow, not the edit's I-beam.
    static LRESULT CALLBACK body_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id, DWORD_PTR) {
        if (msg == WM_NCDESTROY) ::RemoveWindowSubclass(hwnd, body_proc, id);
        if (msg == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT) {
            ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
            return TRUE;
        }
        return ::DefSubclassProc(hwnd, msg, wparam, lparam);
    }

    static LRESULT CALLBACK trace_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam, UINT_PTR id,
                                       DWORD_PTR data) {
        const auto& dialog = *reinterpret_cast<const ChakraAlertModal*>(data);
        if (msg == WM_NCDESTROY) {
            ::RemoveWindowSubclass(hwnd, trace_proc, id);
            return ::DefSubclassProc(hwnd, msg, wparam, lparam);
        }
        if (msg == WM_NCPAINT && dialog.paint_trace_scrollbar(hwnd)) return 0;
        // The stack trace is selectable but keeps the arrow, as the message does (body_proc).
        if (msg == WM_SETCURSOR && LOWORD(lparam) == HTCLIENT) {
            ::SetCursor(::LoadCursorW(nullptr, IDC_ARROW));
            return TRUE;
        }
        const auto result = ::DefSubclassProc(hwnd, msg, wparam, lparam);
        if (msg == WM_PRINT && (lparam & PRF_NONCLIENT)) {
            dialog.paint_trace_scrollbar(hwnd, reinterpret_cast<HDC>(wparam));
        } else if (msg == WM_HSCROLL || msg == EM_LINESCROLL || msg == WM_KEYDOWN
                   || msg == WM_NCMOUSEMOVE || msg == WM_NCMOUSELEAVE
                   || msg == WM_NCLBUTTONDOWN || msg == WM_NCLBUTTONUP
                   || (msg == WM_MOUSEMOVE && (wparam & MK_LBUTTON))) {
            dialog.paint_trace_scrollbar(hwnd);
        }
        return result;
    }

    void layout_and_position(UINT monitor_dpi) {
        if (!modal_hwnd_ || std::exchange(laying_out_, true)) return;
        const HMONITOR monitor = owner_ ? ::MonitorFromWindow(owner_, MONITOR_DEFAULTTONEAREST)
            : ::MonitorFromPoint(POINT{0, 0}, MONITOR_DEFAULTTOPRIMARY);
        MONITORINFO monitor_info{};
        monitor_info.cbSize = sizeof(monitor_info);
        RECT area{0, 0, 1280, 720};
        const bool has_monitor = ::GetMonitorInfoW(monitor, &monitor_info) != FALSE;
        if (has_monitor) area = monitor_info.rcWork;

        RECT client = editor_content_client_rect(owner_);
        if (owner_ && !::IsIconic(owner_) && !::IsRectEmpty(&client)) {
            ::MapWindowPoints(owner_, nullptr, reinterpret_cast<POINT*>(&client), 2);
            // Borderless fullscreen uses the whole monitor, including the taskbar area.
            RECT visible{};
            if (has_monitor && ::EqualRect(&client, &monitor_info.rcMonitor)) area = client;
            else if (::IntersectRect(&visible, &client, &area)) area = visible;
        }

        const int width = std::max(1L, area.right - area.left);
        const int height = std::max(1L, area.bottom - area.top);
        // At very high page zoom a small window can have less room than the
        // action row needs. Keep every action visible within that window.
        const int min_width = message_alert() ? 240 : 384;
        const int min_height = message_alert() ? 220 : 174;
        const auto fit_dpi = static_cast<UINT>(std::max(1, std::min(width * 96 / min_width, height * 96 / min_height)));
        const UINT target_dpi = std::min(editor_css_dpi(monitor_dpi, editor_zoom_), fit_dpi);
        if (dpi_ != target_dpi || monitor_dpi_ != monitor_dpi || !title_font_) {
            error_scroll_y_ = ::MulDiv(error_scroll_y_, static_cast<int>(target_dpi), static_cast<int>(dpi_));
            dpi_ = target_dpi;
            monitor_dpi_ = monitor_dpi;
            destroy_fonts();
            title_font_ = create_alert_font(dpi_, 20, FW_SEMIBOLD, use_open_sans_);
            body_font_ = create_alert_font(dpi_, 16, FW_NORMAL, use_open_sans_);
            button_font_ = create_alert_font(dpi_, 16, FW_SEMIBOLD, use_open_sans_);
            if (trace_) {
                trace_font_ = ::CreateFontW(-std::max(1, dp(14, dpi_)), 0, 0, 0, FW_NORMAL,
                    FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                    CLEARTYPE_QUALITY, FIXED_PITCH | FF_MODERN, L"Consolas");
                ::SendMessageW(trace_, WM_SETFONT, reinterpret_cast<WPARAM>(trace_font_), TRUE);
            }
            if (rich_edit_) {
                format_error_message(monitor_dpi);
            } else if (message_alert()) {
                ::SendMessageW(body_, WM_SETFONT, reinterpret_cast<WPARAM>(body_font_), TRUE);
                ::SendMessageW(body_, EM_SETMARGINS, EC_LEFTMARGIN | EC_RIGHTMARGIN, 0);
            }
        }

        const int card_w = std::min(width, dp(576, dpi_));
        const int pad = dp(24, dpi_);
        const int body_w = std::max(1, card_w - 2 * pad);
        int body_h = dp(24, dpi_);
        int footer_y = dp(118, dpi_);
        if (error_viewport_) {
            const int fixed_height = dp(62, dpi_) + 2 * dp(8, dpi_) + dp(16, dpi_) + dp(56, dpi_);
            const int available = std::max(dp(24, dpi_), height - fixed_height - dp(120, dpi_));
            footer_y = layout_error_body(card_w, available, monitor_dpi);
        } else if (message_alert()) {
            body_h = measure_message_height(body_w);
            const int budget = std::max(dp(24, dpi_), height - dp(150, dpi_) - dp(120, dpi_));
            body_scrollable_ = body_h > budget;
            ::ShowScrollBar(body_, SB_VERT, body_scrollable_ ? TRUE : FALSE);
            body_h = std::min(body_h, budget);
            footer_y = dp(94, dpi_) + body_h;
        }
        const int card_h = message_alert() ? std::min(height, footer_y + dp(56, dpi_)) : std::min(height, dp(174, dpi_));
        const int close_right = card_w - dp(12, dpi_);
        const int close_sz = dp(32, dpi_);
        header_rect_ = {pad, 0, close_right - close_sz - dp(8, dpi_), dp(62, dpi_)};

        const LONG x = area.left + (width - card_w + 1) / 2;
        const LONG y = area.top + (height - card_h + 1) / 2;
        ::SetWindowPos(modal_hwnd_, nullptr, x, y, card_w, card_h, SWP_NOZORDER | SWP_NOACTIVATE);
        (void)backdrop_.set_shadow({theme_.is_light, dpi_});
        backdrop_.sync_bounds(owner_, modal_hwnd_);
        if (const HRGN corners = ::CreateRoundRectRgn(0, 0, card_w, card_h, dp(12, dpi_), dp(12, dpi_))) {
            if (!::SetWindowRgn(modal_hwnd_, corners, TRUE)) ::DeleteObject(corners);
        }

        const auto position = [](HWND handle, int left, int top, int w, int h) {
            ::SetWindowPos(handle, nullptr, left, top, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        };
        if (type_ == AlertType::Information) {
            // The inside scrollbar spans the whole body. Keep the text inset within it.
            position(body_, 0, dp(62, dpi_), card_w, body_h + dp(16, dpi_));
            RECT text_rect{};
            ::GetClientRect(body_, &text_rect);
            ::InflateRect(&text_rect, -pad, -dp(8, dpi_));
            ::SendMessageW(body_, EM_SETRECTNP, 0, reinterpret_cast<LPARAM>(&text_rect));
        } else if (!error_viewport_) {
            position(body_, pad, dp(70, dpi_), body_w, body_h);
        }
        position(buttons_[ItemCloseX], close_right - close_sz, dp(8, dpi_), close_sz, close_sz);
        const int button_h = dp(40, dpi_);
        position(buttons_[ItemCopy], pad, footer_y, button_h, button_h);

        // Measured widths of the stock Open Sans 16px semibold labels plus 32px padding.
        static constexpr float label_widths[] = {67.84f, 113.88f, 83.22f};
        float right_dip = static_cast<float>(card_w - pad) * 96.0f / static_cast<float>(dpi_);
        const auto px = [this](float size) {
            return static_cast<int>(std::lround(size * static_cast<float>(dpi_) / 96.0f));
        };
        if (message_alert()) {
            int ok_width = px(right_dip) - px(right_dip - 54.81f);
            if (ok_label_ != L"OK") {
                if (HDC dc = ::GetDC(modal_hwnd_)) {
                    const HGDIOBJ old = ::SelectObject(dc, button_font_);
                    SIZE label{};
                    if (::GetTextExtentPoint32W(dc, ok_label_.data(), static_cast<int>(ok_label_.size()), &label)) {
                        ok_width = std::clamp(static_cast<int>(label.cx) + dp(32, dpi_), dp(40, dpi_), body_w);
                    }
                    ::SelectObject(dc, old);
                    ::ReleaseDC(modal_hwnd_, dc);
                }
            }
            position(buttons_[ItemSave], card_w - pad - ok_width, footer_y, ok_width, button_h);
        } else {
            for (int item = ItemCancel; item >= ItemSave; --item) {
                const float left_dip = right_dip - label_widths[item - ItemSave];
                position(buttons_[item], px(left_dip), footer_y, px(right_dip) - px(left_dip), button_h);
                right_dip = left_dip - 8.0f;
            }
        }
        ::RedrawWindow(modal_hwnd_, nullptr, nullptr, RDW_INVALIDATE | RDW_ALLCHILDREN);
        laying_out_ = false;
    }

    void finish(UnsavedChangesChoice choice) noexcept {
        result_ = choice;
        done_ = true;
        if (modal_hwnd_) {
            ::PostMessageW(modal_hwnd_, WM_NULL, 0, 0);
        }
    }

    void dismiss(UnsavedChangesChoice choice) {
        if (is_paged_alert() && page_index_ + 1u < pages_.size()) {
            ++page_index_;
            update_page_caption();
            ::SetWindowTextW(modal_hwnd_, display_title());
            ::SetWindowTextW(body_, edit_line_breaks(message()).c_str());
            layout_and_position(query_dpi(owner_));
            ::NotifyWinEvent(EVENT_SYSTEM_ALERT, modal_hwnd_, OBJID_WINDOW, CHILDID_SELF);
        } else {
            finish(choice);
        }
    }

    void activate_item(int item) {
        switch (item) {
            case ItemSave:
                dismiss(UnsavedChangesChoice::Save);
                break;
            case ItemDontSave:
                finish(UnsavedChangesChoice::DontSave);
                break;
            case ItemCancel:
            case ItemCloseX:
                dismiss(UnsavedChangesChoice::Cancel);
                break;
            case ItemCopy:
                if (message_alert()) {
                    std::wstring text = std::wstring(title()) + L"\n\n" + message();
                    if (!original_trace_.empty()) text += L"\n\nStack Trace:\n" + original_trace_;
                    (void)write_clipboard_text(modal_hwnd_, text);
                } else {
                    (void)write_clipboard_text(modal_hwnd_, kUnsavedCopyTextW);
                }
                break;
            case ItemTrace:
                trace_expanded_ = !trace_expanded_;
                layout_and_position(query_dpi(owner_));
                break;
            default:
                break;
        }
    }

    bool open_owner_menu(WPARAM mnemonic) {
        ::SetActiveWindow(owner_);
        ::SendMessageW(owner_, WM_SYSCOMMAND, SC_KEYMENU, static_cast<LPARAM>(mnemonic));
        restore_focus();
        return true;
    }

    bool handle_owner_menu_key(const MSG& msg) {
        if (!::IsWindowEnabled(owner_)) return false;
        const auto mods = query_key_modifiers();
        if (msg.message == WM_SYSKEYDOWN && msg.wParam == VK_F4 && mods.alt && !mods.ctrl && !mods.altgr) {
            ::SendMessageW(owner_, WM_CLOSE, 0, 0);
            return true;
        }
        if (translate_editor_menu(owner_, msg)) return true;
        if (!::GetMenu(owner_)) return false;
        if ((msg.message == WM_KEYDOWN || msg.message == WM_SYSKEYDOWN) && msg.wParam == VK_F10
            && !mods.ctrl && !mods.shift && !mods.alt) return open_owner_menu(0);
        if (msg.message == WM_SYSKEYDOWN) {
            bare_alt_ = msg.wParam == VK_MENU && !mods.ctrl && !mods.altgr;
            return bare_alt_;
        }
        if (msg.message == WM_SYSKEYUP && msg.wParam == VK_MENU && std::exchange(bare_alt_, false)) {
            return open_owner_menu(0);
        }
        if (msg.message == WM_SYSCHAR && (msg.lParam & 0x20000000L) != 0 && !mods.ctrl && !mods.altgr) {
            return open_owner_menu(msg.wParam);
        }
        return false;
    }

    bool handle_modal_message(const MSG& msg) {
        const bool on_alert = msg.hwnd == modal_hwnd_ || ::IsChild(modal_hwnd_, msg.hwnd);
        const bool on_owner = msg.hwnd == owner_ || ::IsChild(owner_, msg.hwnd);
        if (!on_alert && !on_owner) return false;
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_F11
            && match_stock_accelerator(owner_, msg.hwnd, msg.wParam, query_key_modifiers(), 0u).command_id
                == kStockCmdViewFullscreen) {
            ::SendMessageW(owner_, WM_COMMAND, kStockCmdViewFullscreen, 0);
            return true;
        }
        if (handle_error_wheel(msg)) return true;
        if (on_owner) {
            if (msg.message == WM_KEYDOWN || msg.message == WM_CHAR || msg.message == WM_MOUSEWHEEL) {
                restore_focus();
                return true;
            }
            return false;
        }
        if (handle_owner_menu_key(msg)) return true;
        if (type_ == AlertType::Information && msg.message == WM_MOUSEWHEEL && msg.hwnd != body_) {
            RECT bounds{};
            if (::GetWindowRect(body_, &bounds)
                && ::PtInRect(&bounds, POINT{GET_X_LPARAM(msg.lParam), GET_Y_LPARAM(msg.lParam)})) {
                ::SendMessageW(body_, msg.message, msg.wParam, msg.lParam);
                return true;
            }
        }
        if (msg.message != WM_KEYDOWN) return false;
        if (msg.wParam == VK_ESCAPE) {
            dismiss(UnsavedChangesChoice::Cancel);
            return true;
        }
        if ((::GetKeyState(VK_CONTROL) & 0x8000) != 0) {
            const HWND focused = ::GetFocus();
            if (message_alert() && msg.wParam == 'A' && (focused == body_ || focused == trace_)) {
                ::SendMessageW(focused, EM_SETSEL, 0, -1);
                return true;
            }
            return false;
        }
        if (error_viewport_ && ::GetFocus() == buttons_[ItemTrace]) {
            switch (msg.wParam) {
                case VK_UP: on_error_scrollbar(SB_LINEUP); return true;
                case VK_DOWN: on_error_scrollbar(SB_LINEDOWN); return true;
                case VK_PRIOR: on_error_scrollbar(SB_PAGEUP); return true;
                case VK_NEXT: on_error_scrollbar(SB_PAGEDOWN); return true;
                case VK_HOME: on_error_scrollbar(SB_TOP); return true;
                case VK_END: on_error_scrollbar(SB_BOTTOM); return true;
                default: break;
            }
        }
        if (trace_expanded_ && ::GetFocus() == trace_ && (msg.wParam == VK_LEFT || msg.wParam == VK_RIGHT)
            && !(::GetKeyState(VK_SHIFT) & 0x8000) && (::GetWindowLongPtrW(trace_, GWL_STYLE) & WS_HSCROLL)) {
            DWORD start = 0;
            DWORD end = 0;
            ::SendMessageW(trace_, EM_GETSEL, reinterpret_cast<WPARAM>(&start), reinterpret_cast<LPARAM>(&end));
            if (start == end) {
                scroll_trace(msg.wParam == VK_LEFT ? -40.0 : 40.0);
                return true;
            }
        }
        if (msg.wParam == VK_TAB) {
            keyboard_focus_visible_ = true;
            const BOOL backwards = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
            const HWND focus = ::GetFocus();
            const HWND current = ::IsChild(modal_hwnd_, focus) ? focus : nullptr;
            if (message_alert()) {
                const bool body_tab_stop = error_viewport_ ? trace_ == nullptr
                    : !is_paged_alert() || (type_ == AlertType::Information && body_scrollable_);
                const std::array order{buttons_[ItemCloseX], body_, buttons_[ItemTrace], trace_,
                    buttons_[ItemCopy], buttons_[ItemSave]};
                const auto found = std::ranges::find(order, current);
                size_t step = found == order.end() ? 0u : static_cast<size_t>(found - order.begin());
                for (size_t i = 0; i < order.size(); ++i) {
                    step = backwards ? (step + order.size() - 1u) % order.size() : (step + 1u) % order.size();
                    if (order[step] && (order[step] != body_ || body_tab_stop) && ::IsWindowVisible(order[step])) {
                        const HWND next = order[step];
                        ::SetFocus(next);
                        if (error_viewport_ && ::IsChild(error_viewport_, next)) {
                            RECT bounds{};
                            ::GetClientRect(next, &bounds);
                            if (bounds.bottom > error_page_h_ - 2 * dp(8, dpi_)) bounds.bottom = dp(24, dpi_);
                            reveal_error_content(next, bounds);
                        }
                        break;
                    }
                }
            } else if (const HWND next = ::GetNextDlgTabItem(modal_hwnd_, current, backwards)) {
                ::SetFocus(next);
            }
            return true;
        }
        if (msg.wParam == VK_RETURN) {
            const HWND focused = ::GetFocus();
            if (std::ranges::find(buttons_, focused) != buttons_.end()) {
                ::SendMessageW(focused, BM_CLICK, 0, 0);
                return true;
            }
        }
        // Space uses the native focused button's pressed and clicked states.
        return false;
    }

    COLORREF text_color(COLORREF background) const noexcept {
        return blend_colorref(background, to_colorref(theme_.fg_000), theme_.fg_000.a);
    }

    void paint_card(HDC hdc) {
        RECT client{};
        ::GetClientRect(modal_hwnd_, &client);
        const COLORREF bg = to_colorref(theme_.chain_editor_bg);
        fill_rect_solid(hdc, client, bg);
        ::SetBkMode(hdc, TRANSPARENT);

        if (is_paged_alert() && keyboard_focus_visible_) {
            const HWND focus = ::GetFocus();
            RECT box{};
            if (focus && std::ranges::find(buttons_, focus) != buttons_.end() && ::GetWindowRect(focus, &box)) {
                ::MapWindowPoints(nullptr, modal_hwnd_, reinterpret_cast<POINT*>(&box), 2);
                ::InflateRect(&box, dp(3, dpi_), dp(3, dpi_));
                fill_round_box(hdc, box, dp(9, dpi_), blend_colorref(bg, RGB(66, 153, 225), 0.6f));
            }
        }
        const int icon_sz = dp(16, dpi_);
        const int cy = (header_rect_.top + header_rect_.bottom) / 2;
        if (type_ == AlertType::Error || type_ == AlertType::Information) {
            const bool information = type_ == AlertType::Information;
            icon_painter_.paint(hdc, resolve_ui_icon_mask(icon_masks_, information ? "InfoIcon" : "WarningIcon"),
                {header_rect_.left, cy - icon_sz / 2, header_rect_.left + icon_sz, cy - icon_sz / 2 + icon_sz},
                information ? to_colorref(theme_.shade_500) : RGB(229, 62, 62));
        } else {
            draw_warning_two_icon(hdc, header_rect_.left + icon_sz / 2, cy, icon_sz, bg);
        }
        RECT title = header_rect_;
        title.left += icon_sz + dp(8, dpi_);
        const HGDIOBJ old_font = ::SelectObject(hdc, title_font_);
        ::SetTextColor(hdc, text_color(bg));
        ::DrawTextW(hdc, display_title(), -1, &title, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
        ::SelectObject(hdc, old_font);
    }

    void paint_control(const DRAWITEMSTRUCT& item) {
        HDC dc = item.hDC;
        RECT box = item.rcItem;
        const COLORREF bg = to_colorref(theme_.chain_editor_bg);
        fill_rect_solid(dc, box, bg);
        ::SetBkMode(dc, TRANSPARENT);
        if (item.CtlID == kAlertBodyId) {
            const HGDIOBJ old_font = ::SelectObject(dc, body_font_);
            ::SetTextColor(dc, text_color(bg));
            ::DrawTextW(dc, kUnsavedMessageW, -1, &box, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            ::SelectObject(dc, old_font);
            return;
        }
        const int button = static_cast<int>(item.CtlID) - kAlertButtonId;
        if (button < ItemCloseX || button >= ItemCount) return;
        const bool hovered = hovered_item_ == button;
        const bool pressed = (item.itemState & ODS_SELECTED) != 0;
        const COLORREF fill = theme_.is_light
            ? pressed ? RGB(203, 213, 224) : hovered ? RGB(226, 232, 240) : RGB(237, 242, 247)
            : blend_colorref(bg, RGB(255, 255, 255), pressed ? 0.24f : hovered ? 0.16f : 0.08f);
        const int radius = dp(6, dpi_);
        const bool has_fill = button != ItemTrace && (button >= ItemSave || hovered || pressed);
        if (has_fill) fill_round_box(dc, box, radius, fill);

        const COLORREF fg = text_color(has_fill ? fill : bg);
        if (message_alert() && (button == ItemCopy || button == ItemCloseX)) {
            const int size = dp(button == ItemCopy ? 16 : 12, dpi_);
            const int x = (box.left + box.right - size) / 2;
            const int y = (box.top + box.bottom - size) / 2;
            icon_painter_.paint(dc, resolve_ui_icon_mask(icon_masks_, button == ItemCopy ? "CopyIcon" : "CloseIcon"),
                {x, y, x + size, y + size}, fg);
        } else if (button == ItemCopy) {
            draw_copy_icon(dc, box, fg, dpi_);
        } else if (button == ItemCloseX) {
            const HPEN pen = ::CreatePen(PS_SOLID, std::max(1, dp(1, dpi_)), fg);
            const HGDIOBJ old_pen = ::SelectObject(dc, pen);
            const int pad = dp(10, dpi_);
            ::MoveToEx(dc, box.left + pad, box.top + pad, nullptr);
            ::LineTo(dc, box.right - pad, box.bottom - pad);
            ::MoveToEx(dc, box.right - pad, box.top + pad, nullptr);
            ::LineTo(dc, box.left + pad, box.bottom - pad);
            ::SelectObject(dc, old_pen);
            ::DeleteObject(pen);
        } else if (button == ItemTrace) {
            const HGDIOBJ old_font = ::SelectObject(dc, body_font_);
            ::SetTextColor(dc, fg);
            std::wstring label = trace_expanded_ ? L"\x25be  " : L"\x25b8  ";
            label += button_name(ItemTrace);
            ::DrawTextW(dc, label.c_str(), -1, &box,
                DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS | DT_NOPREFIX);
            ::SelectObject(dc, old_font);
        } else {
            const HGDIOBJ old_font = ::SelectObject(dc, button_font_);
            ::SetTextColor(dc, fg);
            ::DrawTextW(dc, button_name(button), -1, &box, DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_NOPREFIX);
            ::SelectObject(dc, old_font);
        }
        if (!is_paged_alert() && keyboard_focus_visible_ && (item.itemState & ODS_FOCUS) != 0) {
            draw_focus_outline(dc, box, radius, to_colorref(theme_.accent), dpi_);
        }
    }

    static LRESULT CALLBACK button_wnd_proc(
        HWND hwnd, UINT message, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR data
    ) {
        auto& dialog = *reinterpret_cast<ChakraAlertModal*>(data);
        const int button = ::GetDlgCtrlID(hwnd) - kAlertButtonId;
        switch (message) {
            case WM_SETCURSOR:
                ::SetCursor(::LoadCursorW(nullptr, IDC_HAND));
                return TRUE;
            case WM_MOUSEMOVE:
                if (dialog.hovered_item_ != button) {
                    TRACKMOUSEEVENT track{sizeof(track), TME_LEAVE, hwnd, 0};
                    if (::TrackMouseEvent(&track)) {
                        const int prior = std::exchange(dialog.hovered_item_, button);
                        if (prior >= 0) ::InvalidateRect(dialog.buttons_[prior], nullptr, FALSE);
                        ::InvalidateRect(hwnd, nullptr, FALSE);
                    }
                }
                break;
            case WM_MOUSELEAVE:
                if (dialog.hovered_item_ == button) {
                    dialog.hovered_item_ = -1;
                    ::InvalidateRect(hwnd, nullptr, FALSE);
                }
                break;
            case WM_LBUTTONDOWN:
                dialog.keyboard_focus_visible_ = false;
                if (dialog.is_paged_alert()) ::InvalidateRect(dialog.modal_hwnd_, nullptr, FALSE);
                ::InvalidateRect(hwnd, nullptr, FALSE);
                break;
            case WM_SETFOCUS:
            case WM_KILLFOCUS:
                if (dialog.is_paged_alert()) ::InvalidateRect(dialog.modal_hwnd_, nullptr, FALSE);
                break;
            case WM_NCDESTROY:
                ::RemoveWindowSubclass(hwnd, button_wnd_proc, id);
                break;
            default:
                break;
        }
        return ::DefSubclassProc(hwnd, message, wp, lp);
    }

    static LRESULT CALLBACK modal_wnd_proc_static(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        ChakraAlertModal* self = nullptr;
        if (msg == WM_NCCREATE) {
            const auto* cs = reinterpret_cast<const CREATESTRUCTW*>(lparam);
            self = reinterpret_cast<ChakraAlertModal*>(cs->lpCreateParams);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        } else {
            self = reinterpret_cast<ChakraAlertModal*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        }
        if (self) {
            return self->modal_wnd_proc(hwnd, msg, wparam, lparam);
        }
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    LRESULT modal_wnd_proc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam) {
        switch (msg) {
            case WM_ERASEBKGND:
                return 1;
            case WM_PAINT: {
                PAINTSTRUCT ps{};
                const HDC dc = ::BeginPaint(hwnd, &ps);
                paint_card(dc);
                ::EndPaint(hwnd, &ps);
                return 0;
            }
            case WM_DRAWITEM:
                if (lparam) {
                    paint_control(*reinterpret_cast<const DRAWITEMSTRUCT*>(lparam));
                    return TRUE;
                }
                break;
            case WM_CTLCOLORSTATIC:
            case WM_CTLCOLOREDIT:
                if (message_alert() && (reinterpret_cast<HWND>(lparam) == body_ || reinterpret_cast<HWND>(lparam) == trace_)) {
                    const auto dc = reinterpret_cast<HDC>(wparam);
                    const bool trace = reinterpret_cast<HWND>(lparam) == trace_;
                    const COLORREF bg = trace ? trace_background() : to_colorref(theme_.chain_editor_bg);
                    ::SetDCBrushColor(dc, bg);
                    ::SetBkColor(dc, bg);
                    ::SetTextColor(dc, trace ? to_colorref(theme_.is_light ? theme_.shade_800 : theme_.shade_200)
                                             : text_color(bg));
                    return reinterpret_cast<LRESULT>(::GetStockObject(DC_BRUSH));
                }
                break;
            case WM_COMMAND: {
                if (!::IsWindowEnabled(hwnd)) return 0;
                const int button = LOWORD(wparam) - kAlertButtonId;
                if (HIWORD(wparam) == BN_CLICKED && button >= ItemCloseX && button < ItemCount
                    && reinterpret_cast<HWND>(lparam) == buttons_[button]) {
                    activate_item(button);
                    return 0;
                }
                break;
            }
            case WM_DPICHANGED:
                if (::IsWindowVisible(hwnd)) layout_and_position(HIWORD(wparam));
                return 0;
            case WM_ACTIVATE:
                if (LOWORD(wparam) == WA_INACTIVE) {
                    bare_alt_ = false;
                    const HWND focus = ::GetFocus();
                    if (::IsChild(hwnd, focus)) last_focus_ = focus;
                } else if (last_focus_ || buttons_[ItemSave]) {
                    ::SetFocus(last_focus_ ? last_focus_ : buttons_[ItemSave]);
                }
                return 0;
            case WM_CLOSE:
                if (::IsWindowEnabled(hwnd)) dismiss(UnsavedChangesChoice::Cancel);
                return 0;
            case WM_NCDESTROY:
                ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                return ::DefWindowProcW(hwnd, msg, wparam, lparam);
            default:
                break;
        }
        return ::DefWindowProcW(hwnd, msg, wparam, lparam);
    }

    HWND owner_ = nullptr;
    HINSTANCE hinstance_ = nullptr;
    ThemePalette theme_;
    const float editor_zoom_;
    const AlertType type_;
    const std::wstring error_message_;
    const std::wstring original_trace_;
    const std::wstring trace_label_;
    const std::span<const ChakraAlertPage> pages_;
    const std::span<const uint8_t> icon_masks_;
    const std::wstring ok_label_ = L"OK";
    const std::wstring copy_label_ = L"Copy to Clipboard";
    const std::function<bool()> keep_open_;
    const std::function<ChakraAlertProgress()> query_progress_;
    std::size_t page_index_ = 0;
    std::wstring page_caption_;
    std::wstring counter_caption_;
    ChakraAlertProgress progress_{};
    std::wstring unsaved_caption_;
    StockIconPainter icon_painter_;
    UINT dpi_ = 96u;
    UINT monitor_dpi_ = 96u;

    EditorModalBackdrop backdrop_;
    HWND modal_hwnd_ = nullptr;
    HWND body_ = nullptr;
    HWND trace_ = nullptr;
    HWND error_viewport_ = nullptr;
    HWND error_scrollbar_ = nullptr;
    std::array<HWND, ItemCount> buttons_{};
    HWND last_focus_ = nullptr;

    std::wstring registered_font_path_;
    bool use_open_sans_ = false;
    HFONT title_font_ = nullptr;
    HFONT body_font_ = nullptr;
    HFONT button_font_ = nullptr;
    HFONT trace_font_ = nullptr;
    HMODULE rich_edit_ = nullptr;

    std::wstring trace_text_;
    PaneWheelScroll error_wheel_;
    int error_width_ = 0;
    int error_message_h_ = 0;
    int error_trace_h_ = 0;
    int error_page_h_ = 0;
    int error_scroll_y_ = 0;
    int error_scroll_limit_ = 0;
    int trace_char_width_ = 1;

    RECT header_rect_{};
    int hovered_item_ = -1;
    bool keyboard_focus_visible_ = false;
    bool bare_alt_ = false;
    bool laying_out_ = false;

    bool done_ = false;
    bool presented_ = false;
    bool trace_expanded_ = false;
    bool body_scrollable_ = false;
    UnsavedChangesChoice result_ = UnsavedChangesChoice::Cancel;
};

void show_native_startup_message_box(
    HWND owner,
    std::wstring_view title_view,
    std::wstring_view message_view,
    PCWSTR task_icon,
    UINT fallback_icon_flag,
    const wchar_t* default_title
) {
    static const bool comctl_ready = []() noexcept {
        INITCOMMONCONTROLSEX icc{};
        icc.dwSize = sizeof(icc);
        icc.dwICC = ICC_STANDARD_CLASSES;
        return ::InitCommonControlsEx(&icc) != FALSE;
    }();
    (void)comctl_ready;

    const HWND parent = (owner && ::IsWindow(owner)) ? owner : nullptr;
    const std::wstring title = title_view.empty() ? std::wstring(default_title) : std::wstring(title_view);
    const std::wstring message(message_view);

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = parent;
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION;
    if (parent != nullptr) {
        config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    }
    config.dwCommonButtons = TDCBF_OK_BUTTON;
    config.nDefaultButton = IDOK;
    config.pszMainIcon = task_icon;
    config.pszWindowTitle = title.c_str();
    config.pszContent = message.c_str();

    int pressed = IDOK;
    const HRESULT hr = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (FAILED(hr)) {
        (void)::MessageBoxW(parent, message.c_str(), title.c_str(), MB_OK | fallback_icon_flag);
    }
}

} // namespace

void sync_chakra_alert_owner_bounds(HWND alert) {
    if (auto* modal = ChakraAlertModal::from_window(alert)) modal->sync_owner_bounds();
}

void restore_chakra_alert_focus(HWND alert) {
    if (auto* modal = ChakraAlertModal::from_window(alert)) modal->restore_focus();
}

void cancel_chakra_alert(HWND alert) {
    if (auto* modal = ChakraAlertModal::from_window(alert)) modal->cancel();
}

UnsavedChangesChoice prompt_unsaved_changes_task_dialog(HWND owner) {
    static const bool comctl_ready = []() noexcept {
        INITCOMMONCONTROLSEX icc{};
        icc.dwSize = sizeof(icc);
        icc.dwICC = ICC_STANDARD_CLASSES;
        return ::InitCommonControlsEx(&icc) != FALSE;
    }();
    (void)comctl_ready;

    // Exact stock src/main/gui/main-window.ts handleUnsavedChanges mapping:
    //   type: 'question', title: 'Unsaved changes',
    //   message: 'The current chain has unsaved changes.',
    //   buttons: ['&Save', "Do&n't Save", 'Cancel'], defaultId: 0, cancelId: 2, noLink: true
    const TASKDIALOG_BUTTON buttons[] = {
        {kTaskBtnSave, L"&Save"},
        {kTaskBtnDontSave, L"Do&n't Save"},
        {kTaskBtnCancel, L"Cancel"},
    };

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = owner;
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW;
    // Electron's Windows task dialog displays the information icon for this question.
    config.pszMainIcon = TD_INFORMATION_ICON;
    config.pszWindowTitle = kUnsavedTitleW;
    config.pszContent = kUnsavedMessageW;
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kTaskBtnSave;

    int pressed = kTaskBtnCancel;
    const HRESULT hr = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (SUCCEEDED(hr)) {
        if (pressed == kTaskBtnSave) return UnsavedChangesChoice::Save;
        if (pressed == kTaskBtnDontSave) return UnsavedChangesChoice::DontSave;
        return UnsavedChangesChoice::Cancel;
    }

    // Defensive fallback if ComCtl32 v6 TaskDialogIndirect is unavailable.
    const int fallback = ::MessageBoxW(
        owner,
        kUnsavedMessageW,
        kUnsavedTitleW,
        MB_YESNOCANCEL | MB_ICONINFORMATION
    );
    if (fallback == IDYES) return UnsavedChangesChoice::Save;
    if (fallback == IDNO) return UnsavedChangesChoice::DontSave;
    return UnsavedChangesChoice::Cancel;
}

UnsavedChangesChoice prompt_unsaved_changes_chakra_alert(
    HWND owner,
    HINSTANCE hinstance,
    const ThemePalette& theme,
    float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    const std::function<ChakraAlertProgress()>& query_progress
) {
    ChakraAlertModal modal(owner, hinstance, theme, editor_zoom, {}, {}, query_progress);
    return modal.run(window_changed);
}

bool prompt_error_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    std::wstring_view message, std::wstring_view trace, std::wstring_view trace_label,
    std::wstring_view ok_label, std::wstring_view copy_label, std::wstring_view title_counter
) {
    ChakraAlertModal modal(owner, hinstance, theme, editor_zoom, message, trace, {}, trace_label, ok_label, copy_label);
    modal.set_title_counter(title_counter);
    (void)modal.run(window_changed);
    return modal.presented();
}

bool prompt_document_warnings_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    std::span<const ChakraAlertPage> pages, std::wstring_view ok_label, std::wstring_view copy_label,
    const std::function<bool()>& keep_open
) {
    if (pages.empty() || (keep_open && !keep_open())) return false;
    ChakraAlertModal modal(owner, hinstance, theme, editor_zoom, pages, ok_label, copy_label, keep_open);
    (void)modal.run(window_changed);
    return modal.presented();
}

bool prompt_message_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    const ChakraAlertPage& page, ChakraAlertKind kind, std::wstring_view ok_label, std::wstring_view copy_label,
    const std::function<bool()>& keep_open
) {
    if (keep_open && !keep_open()) return false;
    const AlertType type = kind == ChakraAlertKind::Information ? AlertType::Information : AlertType::Warning;
    ChakraAlertModal modal(owner, hinstance, theme, editor_zoom, std::span(&page, 1u), ok_label, copy_label,
        keep_open, type);
    (void)modal.run(window_changed);
    return modal.presented();
}

void show_startup_backend_failure_box(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message
) {
    show_native_startup_message_box(
        owner,
        title,
        message,
        TD_ERROR_ICON,
        MB_ICONERROR,
        L"Unable to start the backend"
    );
}

bool prompt_python_setup_retry(
    HWND owner,
    std::wstring_view title_view,
    std::wstring_view message_view
) {
    static const bool comctl_ready = []() noexcept {
        INITCOMMONCONTROLSEX icc{};
        icc.dwSize = sizeof(icc);
        icc.dwICC = ICC_STANDARD_CLASSES;
        return ::InitCommonControlsEx(&icc) != FALSE;
    }();
    (void)comctl_ready;

    const HWND parent = (owner && ::IsWindow(owner)) ? owner : nullptr;
    const std::wstring title(title_view);
    const std::wstring message(message_view);
    // Exact src/main/backend/setup.ts interrupt options: 'Retry to install integrated Python', 'Exit'
    const TASKDIALOG_BUTTON buttons[] = {
        {kTaskBtnRetryPython, L"Retry to install integrated Python"},
        {kTaskBtnCancel, L"Exit"},
    };

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = parent;
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION;
    if (parent != nullptr) {
        config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    }
    config.pszMainIcon = TD_WARNING_ICON;
    config.pszWindowTitle = title.c_str();
    config.pszContent = message.c_str();
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kTaskBtnRetryPython;

    int pressed = kTaskBtnCancel;
    const HRESULT hr = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (SUCCEEDED(hr)) {
        return pressed == kTaskBtnRetryPython;
    }

    // Defensive fallback if ComCtl32 v6 TaskDialogIndirect is unavailable.
    return ::MessageBoxW(parent, message.c_str(), title.c_str(), MB_RETRYCANCEL | MB_ICONWARNING) == IDRETRY;
}

bool prompt_critical_error_exit(
    HWND owner,
    std::wstring_view title_view,
    std::wstring_view message_view,
    std::wstring_view open_logs_label,
    std::wstring_view exit_label,
    const std::function<void()>& open_logs
) {
    static const bool comctl_ready = []() noexcept {
        INITCOMMONCONTROLSEX icc{};
        icc.dwSize = sizeof(icc);
        icc.dwICC = ICC_STANDARD_CLASSES;
        return ::InitCommonControlsEx(&icc) != FALSE;
    }();
    (void)comctl_ready;

    const HWND parent = (owner && ::IsWindow(owner)) ? owner : nullptr;
    const std::wstring title(title_view);
    const std::wstring message(message_view);
    const std::wstring open_logs_text(open_logs_label);
    const std::wstring exit_text(exit_label);
    // Stock AlertBoxContext.tsx AlertType.CRIT_ERROR buttons: "Open Logs Folder" (the alert stays) and
    // "Exit Application"; Esc and the close button dismiss it.
    const TASKDIALOG_BUTTON buttons[] = {
        {kTaskBtnOpenLogs, open_logs_text.c_str()},
        {kTaskBtnExitApplication, exit_text.c_str()},
    };

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = parent;
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION;
    if (parent != nullptr) {
        config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    }
    config.pszMainIcon = TD_ERROR_ICON;
    config.pszWindowTitle = title.c_str();
    config.pszMainInstruction = title.c_str();
    config.pszContent = message.c_str();
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kTaskBtnOpenLogs;
    config.pfCallback = [](HWND, UINT notification, WPARAM wparam, LPARAM, LONG_PTR data) -> HRESULT {
        if (notification != TDN_BUTTON_CLICKED || static_cast<int>(wparam) != kTaskBtnOpenLogs) return S_OK;
        (*reinterpret_cast<const std::function<void()>*>(data))();
        return S_FALSE;
    };
    config.lpCallbackData = reinterpret_cast<LONG_PTR>(&open_logs);

    int pressed = kTaskBtnCancel;
    const HRESULT hr = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (SUCCEEDED(hr)) {
        return pressed == kTaskBtnExitApplication;
    }

    // Defensive fallback if ComCtl32 v6 TaskDialogIndirect is unavailable: Yes exits, No dismisses.
    const std::wstring fallback = message + L"\n\n" + exit_text + L"?";
    return ::MessageBoxW(parent, fallback.c_str(), title.c_str(), MB_YESNO | MB_ICONERROR | MB_DEFBUTTON2) == IDYES;
}

void show_startup_install_warning_box(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message
) {
    show_native_startup_message_box(
        owner,
        title,
        message,
        TD_WARNING_ICON,
        MB_ICONWARNING,
        L"A package could not be updated"
    );
}

} // namespace cn::app
