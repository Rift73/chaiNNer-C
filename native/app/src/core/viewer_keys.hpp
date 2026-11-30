#pragma once

namespace cn::app {

// Whether a key pressed while the embedded preview viewer has keyboard focus stays with the app: the global
// accelerators of match_stock_accelerator (platform/stock_commands.cpp), which also work in a text field: F5, F6
// and F7 (run, pause, stop), Ctrl+N, Ctrl+O, Ctrl+S, Ctrl+R and Ctrl+1 to Ctrl+9, Ctrl+Shift+S, Ctrl+Shift+E and
// Ctrl+Shift+R, and the zoom keys Ctrl+plus, Ctrl+minus and Ctrl+0. Every other key goes to the viewer, as a text
// field keeps the focus-aware Edit shortcuts (Ctrl+Z, Ctrl+C, ...); the viewer itself answers Escape and F11.
// `vk` is a Win32 virtual-key code.
bool is_app_shortcut_over_viewer(unsigned vk, bool ctrl, bool shift, bool alt) noexcept;

} // namespace cn::app
