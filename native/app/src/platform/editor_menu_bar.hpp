#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <memory>
#include <optional>

namespace cn::app {

struct EditorMenuBarColors {
    COLORREF background;
    COLORREF foreground;
    COLORREF highlight;
    COLORREF highlighted_text;
    COLORREF disabled_text;
};

class EditorMenuBar {
public:
    EditorMenuBar();
    ~EditorMenuBar();
    EditorMenuBar(const EditorMenuBar&) = delete;
    EditorMenuBar& operator=(const EditorMenuBar&) = delete;

    bool create(HWND owner, HINSTANCE instance, HMENU model);
    void destroy() noexcept;
    bool active() const noexcept;
    unsigned height() const noexcept;
    void set_colors(EditorMenuBarColors colors);
    void arrange(unsigned client_width, unsigned client_height, bool visible);
    bool translate(const MSG& message, bool suppress_alt = false);
    bool activate_mnemonic(wchar_t key);
    void reset_keyboard() noexcept;
    // Reads the button labels from the menu model again (after a language change).
    void reload_labels();
    void popup_changed(HMENU menu, bool showing);
    void popup_selection(HMENU menu, UINT flags);
    std::optional<LRESULT> popup_char(HMENU menu, wchar_t key);

private:
    struct State;
    std::unique_ptr<State> state_;
};

// Child layouts and owned dialogs use the same measured menu inset as pointer hit testing.
RECT editor_content_client_rect(HWND owner) noexcept;
bool translate_editor_menu(HWND owner, const MSG& message);

} // namespace cn::app
