#include "platform/edit_cue.hpp"

#include "platform/editor_automation.hpp"

#include <commctrl.h>

#include <utility>

namespace cn::app {
namespace {

constexpr UINT_PTR kEditCueSubclass = 0x43554531u;

struct EditCue {
    std::wstring text;
    COLORREF ink = 0;
    bool visible = false;
};

bool cue_shown(HWND edit) {
    return ::GetWindowTextLengthW(edit) == 0 && !accessibility::native_text_composing(edit);
}

void refresh(HWND edit, EditCue& cue) {
    // The EDIT can repaint only the changed glyphs; clear or restore the whole cue.
    const bool shown = cue_shown(edit);
    if (std::exchange(cue.visible, shown) != shown) ::InvalidateRect(edit, nullptr, TRUE);
}

bool changes_text(UINT msg) noexcept {
    switch (msg) {
        case WM_CHAR: case WM_KEYDOWN: case WM_SETTEXT: case WM_PASTE: case WM_CUT: case WM_CLEAR: case WM_UNDO:
        case EM_REPLACESEL: case EM_UNDO: case WM_IME_CHAR: case WM_IME_ENDCOMPOSITION:
            return true;
        default:
            return false;
    }
}

void paint_cue(HWND edit, HDC dc, const EditCue& cue) {
    const int saved = ::SaveDC(dc);
    if (!saved) return;
    RECT rect{};
    ::SendMessageW(edit, EM_GETRECT, 0, reinterpret_cast<LPARAM>(&rect));
    if (const HFONT font = reinterpret_cast<HFONT>(::SendMessageW(edit, WM_GETFONT, 0, 0))) ::SelectObject(dc, font);
    ::SetBkMode(dc, TRANSPARENT);
    ::SetTextColor(dc, cue.ink);
    const bool multiline = (::GetWindowLongPtrW(edit, GWL_STYLE) & ES_MULTILINE) != 0;
    ::DrawTextW(dc, cue.text.c_str(), static_cast<int>(cue.text.size()), &rect,
        multiline ? DT_EDITCONTROL | DT_WORDBREAK | DT_NOPREFIX : DT_SINGLELINE | DT_NOPREFIX);
    ::RestoreDC(dc, saved);
}

LRESULT CALLBACK edit_cue_proc(HWND edit, UINT msg, WPARAM wp, LPARAM lp, UINT_PTR id, DWORD_PTR data) {
    auto* cue = reinterpret_cast<EditCue*>(data);
    if (msg == WM_NCDESTROY) {
        ::RemoveWindowSubclass(edit, edit_cue_proc, id);
        delete cue;
        return ::DefSubclassProc(edit, msg, wp, lp);
    }
    if (msg == WM_IME_STARTCOMPOSITION && std::exchange(cue->visible, false)) ::InvalidateRect(edit, nullptr, TRUE);
    if (msg == WM_PAINT && cue->visible && cue_shown(edit)) {
        // An empty EDIT paints only its background: paint it and the cue in one pass with the caret hidden,
        // so no caret pixels are drawn over or left behind.
        const bool hide_caret = ::HideCaret(edit);
        PAINTSTRUCT ps{};
        if (const HDC dc = ::BeginPaint(edit, &ps)) {
            auto brush = reinterpret_cast<HBRUSH>(::SendMessageW(::GetParent(edit), WM_CTLCOLOREDIT,
                reinterpret_cast<WPARAM>(dc), reinterpret_cast<LPARAM>(edit)));
            if (!brush) brush = ::GetSysColorBrush(COLOR_WINDOW);
            RECT client{};
            ::GetClientRect(edit, &client);
            ::FillRect(dc, &client, brush);
            paint_cue(edit, dc, *cue);
            ::EndPaint(edit, &ps);
        }
        if (hide_caret) ::ShowCaret(edit);
        return 0;
    }
    const LRESULT result = ::DefSubclassProc(edit, msg, wp, lp);
    if (changes_text(msg)) refresh(edit, *cue);
    if (msg == WM_PRINTCLIENT && cue->visible && cue_shown(edit)) paint_cue(edit, reinterpret_cast<HDC>(wp), *cue);
    return result;
}

} // namespace

bool attach_edit_cue(HWND edit, std::wstring text, COLORREF ink) {
    if (!edit) return true;
    if (DWORD_PTR data = 0; ::GetWindowSubclass(edit, edit_cue_proc, kEditCueSubclass, &data)) {
        auto& cue = *reinterpret_cast<EditCue*>(data);
        cue.text = std::move(text);
        cue.ink = ink;
        cue.visible = false;
        ::InvalidateRect(edit, nullptr, TRUE);
        refresh(edit, cue);
        return true;
    }
    if (text.empty()) return true;
    auto* cue = new EditCue{std::move(text), ink, false};
    if (!::SetWindowSubclass(edit, edit_cue_proc, kEditCueSubclass, reinterpret_cast<DWORD_PTR>(cue))) {
        delete cue;
        return false;
    }
    refresh(edit, *cue);
    return true;
}

void set_edit_cue_ink(HWND edit, COLORREF ink) {
    DWORD_PTR data = 0;
    if (!edit || !::GetWindowSubclass(edit, edit_cue_proc, kEditCueSubclass, &data)) return;
    auto& cue = *reinterpret_cast<EditCue*>(data);
    if (std::exchange(cue.ink, ink) != ink && cue.visible) ::InvalidateRect(edit, nullptr, TRUE);
}

} // namespace cn::app
