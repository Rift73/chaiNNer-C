#include "platform/editor_menu_bar.hpp"

#include "platform/editor_automation.hpp"
#include "platform/stock_commands.hpp"

#include <windowsx.h>

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace cn::app {
namespace {

constexpr wchar_t kMenuClass[] = L"ChaiNNerCEditorMenuBar";
constexpr wchar_t kMenuProperty[] = L"ChaiNNerCEditorMenuBar";
constexpr UINT kOpenMenu = WM_APP + 1;
constexpr wchar_t kInitialSelectionChar = L'\xfdd0';
constexpr int kHorizontalInset = 6;
constexpr int kVerticalInset = 5;

enum class PopupOpening { Pointer, First, Last };

HFONT make_message_font(UINT dpi) noexcept {
    NONCLIENTMETRICSW metrics{};
    metrics.cbSize = sizeof(metrics);
    if (::SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, metrics.cbSize, &metrics, 0, dpi)) {
        metrics.lfMessageFont.lfQuality = CLEARTYPE_QUALITY;
        if (const HFONT font = ::CreateFontIndirectW(&metrics.lfMessageFont)) return font;
    }
    return ::CreateFontW(-::MulDiv(12, static_cast<int>(dpi), USER_DEFAULT_SCREEN_DPI),
        0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS,
        CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, L"Segoe UI");
}

EditorMenuBar* attached_bar(HWND owner) noexcept {
    return reinterpret_cast<EditorMenuBar*>(::GetPropW(owner, kMenuProperty));
}

bool belongs_to(HWND window, HWND owner) noexcept {
    for (HWND root = ::GetAncestor(window, GA_ROOT); root; root = ::GetWindow(root, GW_OWNER)) {
        if (root == owner) return true;
    }
    return false;
}

bool is_menu_key_message(UINT kind) noexcept {
    return kind == WM_KEYDOWN || kind == WM_SYSKEYDOWN || kind == WM_KEYUP || kind == WM_SYSKEYUP;
}

bool is_pointer_press(UINT kind) noexcept {
    return kind == WM_LBUTTONDOWN || kind == WM_LBUTTONDBLCLK
        || kind == WM_RBUTTONDOWN || kind == WM_MBUTTONDOWN || kind == WM_NCLBUTTONDOWN;
}

} // namespace

struct EditorMenuBar::State {
    struct Button {
        std::wstring title;
        std::wstring name;
        wchar_t mnemonic = 0;
        RECT bounds{};
    };

    static thread_local State* tracking;
    HWND owner = nullptr;
    HWND window = nullptr;
    HWND return_focus = nullptr;
    HMENU model = nullptr;
    HMENU popup = nullptr;
    HMENU selected_menu = nullptr;
    HFONT font = nullptr;
    UINT dpi = 0;
    int preferred_height = 0;
    unsigned visible_width = 0;
    unsigned visible_height = 0;
    int hover = -1;
    int focused = -1;
    int open = -1;
    int next_menu = -1;
    PopupOpening next_opening = PopupOpening::Pointer;
    PopupOpening initial_opening = PopupOpening::Pointer;
    UINT_PTR initial_selection_serial = 0;
    int initial_position = -1;
    int open_submenus = 0;
    bool initial_char_seen = false;
    bool escape_to_bar = false;
    bool selected_submenu = false;
    bool bare_alt = false;
    bool alt_mnemonic = false;
    bool retaining_edit_focus = false;
    bool show_mnemonics = false;
    bool keyboard_popup = false;
    POINT opened_at{};
    EditorMenuBarColors colors{RGB(31, 31, 31), RGB(248, 249, 250), RGB(60, 60, 60),
                              RGB(248, 249, 250), RGB(156, 156, 156)};
    std::vector<Button> buttons;
    accessibility::Window automation;

    bool visible() const noexcept { return window && visible_height != 0; }
    bool available() const noexcept { return visible() && ::IsWindowEnabled(owner); }
    int px(int value) const noexcept { return ::MulDiv(value, static_cast<int>(dpi), USER_DEFAULT_SCREEN_DPI); }
    bool valid(int i) const noexcept { return i >= 0 && static_cast<size_t>(i) < buttons.size(); }
    bool enabled(int i) const noexcept {
        return valid(i) && (::GetMenuState(model, static_cast<UINT>(i), MF_BYPOSITION) & (MF_GRAYED | MF_DISABLED)) == 0;
    }
    bool has_keyboard_focus() const noexcept {
        const HWND actual = ::GetFocus();
        return window && (actual == window || (retaining_edit_focus && actual && actual == return_focus));
    }
    int hit(POINT point) const noexcept {
        for (size_t i = 0; i < buttons.size(); ++i) {
            if (::PtInRect(&buttons[i].bounds, point)) return static_cast<int>(i);
        }
        return -1;
    }
    int adjacent(int from, int direction) const noexcept {
        const int count = static_cast<int>(buttons.size());
        for (int i = 1; i <= count; ++i) {
            const int next = (from + direction * i + count) % count;
            if (enabled(next)) return next;
        }
        return -1;
    }
    static accessibility::Key button_key(int index) { return {.kind = 1u, .part = index}; }
    void invalidate() const noexcept { if (window) ::InvalidateRect(window, nullptr, FALSE); }

    void read_buttons() {
        const int count = ::GetMenuItemCount(model);
        for (int i = 0; i < count; ++i) {
            wchar_t text[128]{};
            ::GetMenuStringW(model, static_cast<UINT>(i), text, static_cast<int>(std::size(text)), MF_BYPOSITION);
            Button button{};
            button.title = text;
            for (size_t pos = 0; pos < button.title.size(); ++pos) {
                wchar_t ch = button.title[pos];
                if (ch == L'&' && pos + 1 < button.title.size()) {
                    ch = button.title[++pos];
                    if (ch != L'&' && button.mnemonic == 0) button.mnemonic = ch;
                }
                button.name.push_back(ch);
            }
            buttons.push_back(std::move(button));
        }
    }

    void update_metrics() {
        const UINT monitor_dpi = ::GetDpiForWindow(owner);
        const UINT next_dpi = monitor_dpi ? monitor_dpi : USER_DEFAULT_SCREEN_DPI;
        if (dpi == next_dpi && font) return;
        dpi = next_dpi;
        if (HFONT next = make_message_font(dpi)) {
            if (const HFONT old = std::exchange(font, next)) ::DeleteObject(old);
        }
        const HFONT measure_font = dpi == USER_DEFAULT_SCREEN_DPI ? font : make_message_font(USER_DEFAULT_SCREEN_DPI);
        const HDC dc = ::GetDC(window);
        const HGDIOBJ prior = dc && measure_font ? ::SelectObject(dc, measure_font) : nullptr;
        TEXTMETRICW metrics{};
        const int label_height = dc && ::GetTextMetricsW(dc, &metrics) ? static_cast<int>(metrics.tmHeight) : 16;
        preferred_height = px(label_height + 2 * kVerticalInset);
        int x = 0;
        for (auto& button : buttons) {
            SIZE text{};
            if (dc) ::GetTextExtentPoint32W(dc, button.name.c_str(), static_cast<int>(button.name.size()), &text);
            const int end = x + static_cast<int>(text.cx) + 2 * kHorizontalInset;
            button.bounds = {px(x), 0, px(end), preferred_height};
            x = end;
        }
        if (prior) ::SelectObject(dc, prior);
        if (dc) ::ReleaseDC(window, dc);
        if (measure_font && measure_font != font) ::DeleteObject(measure_font);
        invalidate();
    }

    void bind_accessibility() {
        accessibility::Callbacks cb{};
        cb.describe = [this](const accessibility::Key& key) -> std::optional<accessibility::Element> {
            accessibility::Element item{};
            item.offscreen = !visible() || !::IsWindowVisible(window);
            item.enabled = available();
            if (key.kind == 0u) {
                item.type = UIA_MenuBarControlTypeId;
                item.automation_id = L"EditorMenuBar";
                ::GetClientRect(window, &item.bounds);
                return item;
            }
            if (key.kind != 1u || !valid(key.part)) return std::nullopt;
            const auto& button = buttons[static_cast<size_t>(key.part)];
            item.type = UIA_ButtonControlTypeId;
            item.name = button.name;
            RECT client{};
            ::GetClientRect(window, &client);
            if (!::IntersectRect(&item.bounds, &button.bounds, &client)) item.offscreen = true;
            item.enabled = item.enabled && enabled(key.part);
            item.focusable = item.enabled;
            item.focused = has_keyboard_focus() && focused == key.part;
            item.expanded = open == key.part;
            item.patterns = accessibility::Invoke | accessibility::ExpandCollapse;
            if (button.mnemonic) item.accelerator = L"Alt+" + std::wstring(1, button.mnemonic);
            return item;
        };
        cb.children = [this](const accessibility::Key& key) {
            std::vector<accessibility::Key> result;
            if (key.kind == 0u) {
                for (size_t i = 0; i < buttons.size(); ++i) result.push_back(button_key(static_cast<int>(i)));
            }
            return result;
        };
        cb.hit = [this](POINT p) -> std::optional<accessibility::Key> {
            if (const int index = hit(p); index >= 0) return button_key(index);
            return accessibility::Key{};
        };
        cb.focus = [this]() -> std::optional<accessibility::Key> {
            if (has_keyboard_focus() && valid(focused)) return button_key(focused);
            return std::nullopt;
        };
        cb.act = [this](const accessibility::Key& key, const accessibility::Action& action) {
            if (key.kind != 1u || !available() || !enabled(key.part)) return;
            switch (action.command) {
                case accessibility::Command::Focus: focus(key.part, true); break;
                case accessibility::Command::Invoke:
                case accessibility::Command::Expand: queue_popup(key.part, PopupOpening::First); break;
                case accessibility::Command::Collapse:
                    if (open == key.part) ::EndMenu();
                    break;
                default: break;
            }
        };
        automation.bind(window, std::move(cb));
    }

    void focus(int index, bool automation_request = false) {
        if (!enabled(index)) return;
        const HWND actual = ::GetFocus();
        if (actual != window) return_focus = actual;
        // Losing the actual EDIT focus would commit and destroy an inline draft before Edit > Copy.
        retaining_edit_focus = !automation_request
            && classify_window_focus_kind(owner, actual) == FocusTargetKind::TextEdit;
        focused = index;
        if (!retaining_edit_focus) ::SetFocus(window);
        show_mnemonics = true;
        invalidate();
        automation.focus_changed(button_key(index));
    }

    void finish_focus(bool restore = true) {
        const HWND previous = std::exchange(return_focus, nullptr);
        // Losing the foreground to another app must not bring the editor forward again.
        if (restore && belongs_to(::GetForegroundWindow(), owner)) {
            if (previous && previous != ::GetFocus() && ::IsWindowVisible(previous) && ::IsWindowEnabled(previous))
                ::SetFocus(previous);
            else if (::GetFocus() == window) ::SetFocus(owner);
        }
        focused = -1;
        retaining_edit_focus = false;
        bare_alt = false;
        show_mnemonics = false;
        invalidate();
    }

    bool queue_popup(int index, PopupOpening opening) const noexcept {
        return available() && enabled(index) && open < 0
            && ::PostMessageW(window, kOpenMenu, static_cast<WPARAM>(index), static_cast<LPARAM>(opening)) != FALSE;
    }

    int find_mnemonic(wchar_t key) const noexcept {
        for (size_t i = 0; i < buttons.size(); ++i) {
            const auto mnemonic = buttons[i].mnemonic;
            if (mnemonic && ::CompareStringOrdinal(&key, 1, &mnemonic, 1, TRUE) == CSTR_EQUAL)
                return static_cast<int>(i);
        }
        return -1;
    }

    bool activate_mnemonic(wchar_t key) {
        if (!available() || accessibility::native_text_composing(::GetFocus())) return false;
        if (key == L'\0') {
            if (has_keyboard_focus()) finish_focus();
            else focus(adjacent(-1, 1));
            return true;
        }
        return queue_popup(find_mnemonic(key), PopupOpening::First);
    }

    bool translate(const MSG& message, bool suppress_alt) {
        if (retaining_edit_focus && is_pointer_press(message.message) && message.hwnd != window && open < 0)
            finish_focus(false);
        if (!is_menu_key_message(message.message) || !available() || open >= 0 || !belongs_to(message.hwnd, owner))
            return false;
        if (suppress_alt) {
            if (bare_alt || show_mnemonics) {
                bare_alt = show_mnemonics = alt_mnemonic = false;
                invalidate();
            }
            return false;
        }
        const auto modifiers = query_key_modifiers();
        const bool down = message.message == WM_KEYDOWN || message.message == WM_SYSKEYDOWN;
        const bool bar_focused = has_keyboard_focus();
        if (retaining_edit_focus && !bar_focused) finish_focus(false);
        if (accessibility::native_text_composing(::GetFocus())) return false;
        const WPARAM key = message.wParam;
        if (key == VK_MENU && !modifiers.ctrl && !modifiers.altgr) {
            if (down) {
                if ((message.lParam & 0x40000000L) == 0) {
                    bare_alt = true;
                    alt_mnemonic = false;
                }
                show_mnemonics = true;
                invalidate();
            } else {
                if (std::exchange(bare_alt, false)) return activate_mnemonic(L'\0');
                show_mnemonics = bar_focused;
                invalidate();
                return std::exchange(alt_mnemonic, false);
            }
            return false;
        }
        if (!down) return false;
        bare_alt = false;
        if (modifiers.alt && !modifiers.ctrl && !modifiers.altgr && key >= 'A' && key <= 'Z') {
            if (!activate_mnemonic(static_cast<wchar_t>(key))) return false;
            alt_mnemonic = true;
            return true;
        }
        if (!modifiers.unmodified_or_shift()) return false;
        if (key == VK_F10 && !modifiers.shift) return activate_mnemonic(L'\0');
        if (!bar_focused) return false;
        switch (key) {
            case VK_ESCAPE: finish_focus(); return true;
            case VK_HOME: focus(adjacent(-1, 1)); return true;
            case VK_END: focus(adjacent(static_cast<int>(buttons.size()), -1)); return true;
            case VK_TAB: focus(adjacent(focused, modifiers.shift ? -1 : 1)); return true;
            case VK_LEFT: focus(adjacent(focused, -1)); return true;
            case VK_RIGHT: focus(adjacent(focused, 1)); return true;
            case VK_RETURN:
            case VK_SPACE:
            case VK_DOWN: return queue_popup(focused, PopupOpening::First);
            case VK_UP: return queue_popup(focused, PopupOpening::Last);
            default:
                if (key >= 'A' && key <= 'Z' && activate_mnemonic(static_cast<wchar_t>(key))) return true;
                return retaining_edit_focus;
        }
    }

    void popup_changed(HMENU menu, bool showing) {
        if (open < 0 || !menu) return;
        if (menu != popup) {
            if (showing) ++open_submenus;
            else if (open_submenus > 0) --open_submenus;
            return;
        }
        if (!showing) return;
        const PopupOpening opening = std::exchange(initial_opening, PopupOpening::Pointer);
        if (opening == PopupOpening::Pointer) return;
        const int count = ::GetMenuItemCount(menu);
        MENUITEMINFOW item{};
        item.cbSize = sizeof(item);
        item.fMask = MIIM_FTYPE | MIIM_STATE;
        for (int offset = 0; offset < count; ++offset) {
            const int position = opening == PopupOpening::First ? offset : count - 1 - offset;
            if (!::GetMenuItemInfoW(menu, static_cast<UINT>(position), TRUE, &item) || (item.fType & MFT_SEPARATOR) != 0
                || (item.fState & MFS_DISABLED) != 0)
                continue;
            initial_position = position;
            // Queue the mnemonic only after the menu's enabled states have been updated.
            // The private bar also consumes it if USER32 stops tracking before reading it.
            if (!::PostMessageW(window, WM_CHAR, kInitialSelectionChar, static_cast<LPARAM>(++initial_selection_serial)))
                initial_position = -1;
            return;
        }
    }

    bool is_initial_char(const MSG& message) const noexcept {
        return message.hwnd == window && message.message == WM_CHAR && message.wParam == kInitialSelectionChar;
    }

    bool filter_initial_char(const MSG& message) {
        if (initial_position < 0 || selected_menu != popup
            || static_cast<UINT_PTR>(message.lParam) != initial_selection_serial)
            return true;
        GUITHREADINFO info{};
        info.cbSize = sizeof(info);
        if (!::GetGUIThreadInfo(::GetCurrentThreadId(), &info)
            || (info.flags & GUI_POPUPMENUMODE) == 0 || info.hwndMenuOwner != owner)
            return true;
        initial_char_seen = true;
        return false;
    }

    std::optional<LRESULT> popup_char(HMENU menu, wchar_t key) {
        if (key != kInitialSelectionChar || menu != popup || initial_position < 0
            || !std::exchange(initial_char_seen, false))
            return std::nullopt;
        return MAKELRESULT(static_cast<WORD>(std::exchange(initial_position, -1)), MNC_SELECT);
    }

    bool switch_popup(const MSG& message) {
        int index = -1;
        PopupOpening opening = PopupOpening::Pointer;
        const bool pointer_press = message.message == WM_LBUTTONDOWN;
        if (message.message == WM_KEYDOWN) escape_to_bar = message.wParam == VK_ESCAPE && open_submenus == 0;
        if (is_pointer_press(message.message)) escape_to_bar = false;
        if (message.message == WM_MOUSEMOVE || message.message == WM_NCMOUSEMOVE
            || pointer_press) {
            POINT p = message.pt;
            if ((!pointer_press && keyboard_popup && p.x == opened_at.x && p.y == opened_at.y)
                || !::ScreenToClient(window, &p))
                return false;
            keyboard_popup = false;
            index = hit(p);
        } else if (message.message == WM_KEYDOWN && selected_menu == popup
            && (message.wParam == VK_LEFT || (message.wParam == VK_RIGHT && !selected_submenu))) {
            opening = PopupOpening::First;
            index = adjacent(open, message.wParam == VK_LEFT ? -1 : 1);
        } else if (message.message == WM_SYSKEYDOWN && message.wParam >= 'A' && message.wParam <= 'Z') {
            const auto modifiers = query_key_modifiers();
            if (modifiers.alt && !modifiers.ctrl && !modifiers.altgr) {
                index = find_mnemonic(static_cast<wchar_t>(message.wParam));
                opening = PopupOpening::First;
            }
        }
        if (!enabled(index) || (index == open && !pointer_press)) return false;
        next_menu = index == open ? -1 : index;
        next_opening = opening;
        ::EndMenu();
        return true;
    }

    static LRESULT CALLBACK menu_filter(int code, WPARAM wp, LPARAM lp) {
        if (code == MSGF_MENU && tracking && lp) {
            const auto& message = *reinterpret_cast<const MSG*>(lp);
            const bool handled = tracking->is_initial_char(message) ? tracking->filter_initial_char(message)
                                                                   : tracking->switch_popup(message);
            if (handled) return 1;
        }
        return ::CallNextHookEx(nullptr, code, wp, lp);
    }

    void show_popup(int index, PopupOpening opening) {
        if (!available() || !enabled(index) || tracking) return;
        const bool had_bar_focus = has_keyboard_focus();
        if (::GetFocus() != window) return_focus = ::GetFocus();
        tracking = this;
        const HHOOK hook = ::SetWindowsHookExW(WH_MSGFILTER, menu_filter, nullptr, ::GetCurrentThreadId());
        UINT command = 0;
        int restore_bar_button = -1;
        while (available() && enabled(index)) {
            popup = ::GetSubMenu(model, index);
            if (!popup) break;
            open = index;
            next_menu = -1;
            next_opening = PopupOpening::Pointer;
            initial_opening = hook ? opening : PopupOpening::Pointer;
            open_submenus = 0;
            escape_to_bar = false;
            keyboard_popup = opening != PopupOpening::Pointer;
            selected_menu = popup;
            selected_submenu = false;
            ::GetCursorPos(&opened_at);
            RECT button = buttons[static_cast<size_t>(index)].bounds;
            ::MapWindowPoints(window, nullptr, reinterpret_cast<POINT*>(&button), 2);
            invalidate();
            automation.expand_collapse_changed(button_key(index), true);
            command = static_cast<UINT>(::TrackPopupMenuEx(popup, TPM_LEFTALIGN | TPM_TOPALIGN | TPM_RETURNCMD,
                button.left, button.bottom - px(1), owner, nullptr));
            initial_position = -1;
            initial_char_seen = false;
            restore_bar_button = escape_to_bar ? index : -1;
            open = -1;
            automation.expand_collapse_changed(button_key(index), false);
            index = next_menu;
            opening = next_opening;
            if (command != 0u) break;
        }
        if (hook) ::UnhookWindowsHookEx(hook);
        tracking = nullptr;
        popup = selected_menu = nullptr;
        hover = -1;
        if (command == 0u && had_bar_focus && enabled(restore_bar_button) && available()
            && focused >= 0 && belongs_to(::GetForegroundWindow(), owner)) {
            const HWND previous = return_focus;
            focus(restore_bar_button);
            // A native menu can move HWND focus during tracking. Keep the pane's original return target.
            return_focus = previous;
        } else {
            finish_focus();
        }
        if (command && owner && ::IsWindow(owner)) ::SendMessageW(owner, WM_COMMAND, command, 0);
    }

    void paint(HWND hwnd) const {
        PAINTSTRUCT ps{};
        const HDC dc = ::BeginPaint(hwnd, &ps);
        if (dc) {
            RECT client{};
            ::GetClientRect(hwnd, &client);
            ::SetDCBrushColor(dc, colors.background);
            const auto brush = static_cast<HBRUSH>(::GetStockObject(DC_BRUSH));
            ::FillRect(dc, &client, brush);
            const int selected = open >= 0 ? open : (has_keyboard_focus() ? focused : hover);
            const HGDIOBJ old = font ? ::SelectObject(dc, font) : nullptr;
            ::SetBkMode(dc, TRANSPARENT);
            for (size_t i = 0; i < buttons.size(); ++i) {
                const auto& button = buttons[i];
                RECT bounds = button.bounds;
                const bool active = selected == static_cast<int>(i);
                if (active) {
                    ::SetDCBrushColor(dc, colors.highlight);
                    ::FillRect(dc, &bounds, brush);
                }
                ::SetTextColor(dc, !enabled(static_cast<int>(i)) ? colors.disabled_text
                    : active ? colors.highlighted_text : colors.foreground);
                ::DrawTextW(dc, button.title.c_str(), -1, &bounds,
                    DT_CENTER | DT_VCENTER | DT_SINGLELINE | (show_mnemonics ? 0u : DT_HIDEPREFIX));
            }
            if (old) ::SelectObject(dc, old);
        }
        ::EndPaint(hwnd, &ps);
    }

    static LRESULT CALLBACK wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
        auto* self = reinterpret_cast<State*>(::GetWindowLongPtrW(hwnd, GWLP_USERDATA));
        if (msg == WM_NCCREATE) {
            self = static_cast<State*>(reinterpret_cast<const CREATESTRUCTW*>(lp)->lpCreateParams);
            ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
        }
        if (!self) return ::DefWindowProcW(hwnd, msg, wp, lp);
        if (auto handled = self->automation.message(msg, wp, lp)) return *handled;
        switch (msg) {
            case WM_ERASEBKGND: return 1;
            case WM_PAINT: self->paint(hwnd); return 0;
            case WM_MOUSEACTIVATE:
                if (belongs_to(::GetForegroundWindow(), self->owner)) return MA_NOACTIVATE;
                break;
            case WM_LBUTTONDOWN:
                self->queue_popup(self->hit({GET_X_LPARAM(lp), GET_Y_LPARAM(lp)}), PopupOpening::Pointer);
                return 0;
            case kOpenMenu: self->show_popup(static_cast<int>(wp), static_cast<PopupOpening>(lp)); return 0;
            case WM_CHAR:
                if (wp == kInitialSelectionChar) return 0;
                break;
            case WM_MOUSEMOVE: {
                const int hit = self->hit({GET_X_LPARAM(lp), GET_Y_LPARAM(lp)});
                if (std::exchange(self->hover, hit) != hit) self->invalidate();
                TRACKMOUSEEVENT leave{sizeof(leave), TME_LEAVE, hwnd, 0};
                ::TrackMouseEvent(&leave);
                return 0;
            }
            case WM_MOUSELEAVE:
                self->hover = -1;
                self->invalidate();
                return 0;
            case WM_KILLFOCUS:
                if (self->open < 0) {
                    self->focused = -1;
                    self->bare_alt = self->show_mnemonics = false;
                    self->invalidate();
                }
                break;
            case WM_NCDESTROY:
                self->window = nullptr;
                self->visible_height = 0;
                ::SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
                break;
            default: break;
        }
        return ::DefWindowProcW(hwnd, msg, wp, lp);
    }
};

thread_local EditorMenuBar::State* EditorMenuBar::State::tracking = nullptr;

EditorMenuBar::EditorMenuBar() : state_(std::make_unique<State>()) {}
EditorMenuBar::~EditorMenuBar() { destroy(); }

bool EditorMenuBar::create(HWND owner, HINSTANCE instance, HMENU model) {
    if (!owner || !model || active()) return false;
    WNDCLASSW cls{};
    cls.hInstance = instance;
    cls.lpszClassName = kMenuClass;
    cls.lpfnWndProc = State::wnd_proc;
    cls.hCursor = ::LoadCursorW(nullptr, IDC_ARROW);
    if (!::RegisterClassW(&cls) && ::GetLastError() != ERROR_CLASS_ALREADY_EXISTS) return false;
    state_->owner = owner;
    state_->model = model;
    state_->read_buttons();
    state_->window = ::CreateWindowExW(0, kMenuClass, L"", WS_CHILD | WS_CLIPSIBLINGS,
        0, 0, 0, 0, owner, nullptr, instance, state_.get());
    if (!state_->window || !::SetPropW(owner, kMenuProperty, this)) {
        destroy();
        return false;
    }
    state_->bind_accessibility();
    return true;
}

void EditorMenuBar::destroy() noexcept {
    if (state_->popup) ::EndMenu();
    if (state_->owner && attached_bar(state_->owner) == this) ::RemovePropW(state_->owner, kMenuProperty);
    state_->automation.close();
    if (state_->window) ::DestroyWindow(state_->window);
    if (const HFONT font = std::exchange(state_->font, nullptr)) ::DeleteObject(font);
    state_->owner = nullptr;
    state_->model = nullptr;
    state_->visible_height = 0;
    state_->buttons.clear();
}

bool EditorMenuBar::active() const noexcept { return state_->window != nullptr; }
unsigned EditorMenuBar::height() const noexcept { return state_->visible_height; }
void EditorMenuBar::set_colors(EditorMenuBarColors colors) {
    state_->colors = colors;
    state_->dpi = 0;
    state_->invalidate();
}

void EditorMenuBar::arrange(unsigned width, unsigned height, bool visible) {
    if (!active()) return;
    state_->update_metrics();
    const unsigned next_height = visible ? std::min(height, static_cast<unsigned>(state_->preferred_height)) : 0u;
    if (width == state_->visible_width && next_height == state_->visible_height) return;
    const bool was_visible = state_->visible();
    state_->visible_width = width;
    state_->visible_height = next_height;
    if (next_height != 0) {
        ::SetWindowPos(state_->window, HWND_TOP, 0, 0, static_cast<int>(width), static_cast<int>(next_height),
            SWP_NOACTIVATE | SWP_SHOWWINDOW);
    } else if (was_visible) {
        if (state_->open >= 0) ::EndMenu();
        state_->finish_focus();
        ::ShowWindow(state_->window, SW_HIDE);
    }
    if (was_visible != (next_height != 0)) state_->automation.structure_changed();
}

bool EditorMenuBar::translate(const MSG& message, bool suppress_alt) {
    return state_->translate(message, suppress_alt);
}

bool EditorMenuBar::activate_mnemonic(wchar_t key) { return state_->activate_mnemonic(key); }

void EditorMenuBar::reset_keyboard() noexcept {
    if (!active()) return;
    state_->alt_mnemonic = false;
    state_->finish_focus(false);
}

void EditorMenuBar::reload_labels() {
    if (!active()) return;
    state_->buttons.clear();
    state_->read_buttons();
    state_->dpi = 0;
    state_->update_metrics();
    state_->automation.structure_changed();
}

void EditorMenuBar::popup_changed(HMENU menu, bool showing) { state_->popup_changed(menu, showing); }

void EditorMenuBar::popup_selection(HMENU menu, UINT flags) {
    if (state_->open < 0 || !menu) return;
    state_->selected_menu = menu;
    state_->selected_submenu = (flags & MF_POPUP) != 0 && (flags & (MF_GRAYED | MF_DISABLED)) == 0;
}

std::optional<LRESULT> EditorMenuBar::popup_char(HMENU menu, wchar_t key) {
    return state_->popup_char(menu, key);
}

RECT editor_content_client_rect(HWND owner) noexcept {
    RECT rect{};
    if (::GetClientRect(owner, &rect)) {
        if (const auto* bar = attached_bar(owner)) rect.top = std::min(rect.bottom, static_cast<LONG>(bar->height()));
    }
    return rect;
}

bool translate_editor_menu(HWND owner, const MSG& message) {
    if (!is_menu_key_message(message.message) && !is_pointer_press(message.message)) return false;
    auto* bar = attached_bar(owner);
    return bar && bar->translate(message);
}

} // namespace cn::app
