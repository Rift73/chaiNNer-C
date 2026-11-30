#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <string>

namespace cn::app {

// Paints `cue` in `ink` inside a native EDIT while it is empty and not composing, where its text would start:
// the old interface's placeholder, which keeps the resting field's colour (the system cue banner uses the
// system grey). A second call replaces the cue. Returns false when the EDIT could not be subclassed.
bool attach_edit_cue(HWND edit, std::wstring cue, COLORREF ink);
void set_edit_cue_ink(HWND edit, COLORREF ink);

} // namespace cn::app
