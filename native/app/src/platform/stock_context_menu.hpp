#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "platform/editor_shell.hpp"

#include <windows.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

enum class StockContextSubmenuStyle { Standard, HoverAttached };

// Shared Chakra-styled renderer context menu item descriptor.
// Default command == 0 with empty label (and no children) represents a MenuDivider.
struct StockContextMenuItem {
    UINT command = 0;
    std::wstring label;
    std::wstring shortcut;
    std::string icon;
    bool enabled = true;
    bool checked = false;
    std::vector<StockContextMenuItem> children;
    StockContextSubmenuStyle submenu_style = StockContextSubmenuStyle::Standard;
};

// Synchronously tracks a Chakra-styled renderer context menu anchored at `screen`,
// clamped to the host viewport / monitor work area and scaled by `ui_scale`.
// Returns the chosen item's command ID, or 0 if dismissed/cancelled.
UINT track_stock_context_menu(
    HWND owner,
    HINSTANCE instance,
    POINT screen,
    float ui_scale,
    const EditorShellTheme& theme,
    std::span<const StockContextMenuItem> items,
    bool opened_by_keyboard = false
);

// Reusable modeless controller backed by the exact same popup renderer, keyboard/submenu engine,
// clamping, scaling, theming, and UIA accessibility tree (shared with sidebar discovery).
class StockContextMenu {
public:
    struct Callbacks {
        std::function<void(UINT command)> on_command;
        std::function<void(bool restore_focus)> on_dismissed;
    };

    StockContextMenu();
    ~StockContextMenu();
    StockContextMenu(const StockContextMenu&) = delete;
    StockContextMenu& operator=(const StockContextMenu&) = delete;

    bool create(HWND owner, HINSTANCE instance, std::span<const uint8_t> icon_masks,
                bool has_open_sans, Callbacks callbacks);
    void destroy() noexcept;

    void set_theme(const EditorShellTheme& theme);
    void set_scale(float scale);

    bool show(POINT anchor_screen, std::span<const StockContextMenuItem> items,
              bool opened_by_keyboard = false, std::wstring_view accessible_name = L"Context menu",
              bool highlight_first_on_pointer_open = false);
    void dismiss(bool restore_focus = false);
    bool visible() const noexcept;
    bool anchor_valid() const noexcept;
    bool owns_window(HWND hwnd) const noexcept;
    bool translate_message(const MSG& message);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace cn::app
