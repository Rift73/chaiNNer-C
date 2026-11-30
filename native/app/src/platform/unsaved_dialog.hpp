#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/settings.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>

namespace cn::app {

enum class UnsavedChangesChoice : uint8_t {
    Save,
    DontSave,
    Cancel,
};

// Body of every unsaved-changes prompt (stock main-window.ts and GlobalNodeState.tsx use the same text).
inline constexpr wchar_t kUnsavedMessageW[] = L"The current chain has unsaved changes.";

// Native Windows TaskDialogIndirect confirmation for OS window close / relaunch,
// matching src/main/gui/main-window.ts handleUnsavedChanges:
//   title:   "Unsaved changes"
//   message: "The current chain has unsaved changes."
//   buttons: "&Save" (default), "Do&n't Save", "Cancel" (cancel / Esc / X)
UnsavedChangesChoice prompt_unsaved_changes_task_dialog(HWND owner);

struct ChakraAlertProgress {
    std::size_t current = 1;
    std::size_t total = 1;

    bool operator==(const ChakraAlertProgress&) const noexcept = default;
};

// Reports the alert window before its message loop, then null before returning focus to the editor.
using ChakraAlertWindowChanged = std::function<void(HWND)>;

void sync_chakra_alert_owner_bounds(HWND alert);
void restore_chakra_alert_focus(HWND alert);
void cancel_chakra_alert(HWND alert);

// Centered Chakra-style modal alert confirmation for in-document document replacement
// (File > New / Open / Open Recent / Open Example / Drop .chn / second-instance open), matching
// src/renderer/contexts/GlobalNodeState.tsx saveUnsavedChanges + AlertBoxContext.tsx:
//   dimmed backdrop, --chain-editor-bg rounded modal card, yellow warning icon +
//   "Unsaved changes" title (with live " (current/total)" queue suffix when total > 1) + close X,
//   "The current chain has unsaved changes." body, Copy to Clipboard button on left, and
//   "Save" (auto-focused), "Don't Save", "Cancel" buttons on right.
UnsavedChangesChoice prompt_unsaved_changes_chakra_alert(
    HWND owner,
    HINSTANCE hinstance,
    const ThemePalette& theme,
    float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    const std::function<ChakraAlertProgress()>& query_progress = {}
);

// Shares the in-editor alert surface. True if the alert could be presented.
bool prompt_error_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    std::wstring_view message, std::wstring_view trace, std::wstring_view trace_label,
    std::wstring_view ok_label, std::wstring_view copy_label, std::wstring_view title_counter = {}
);

struct ChakraAlertPage {
    std::wstring title;
    std::wstring message;
};

// Presents an ordered set of warnings in one modal surface, retaining focus
// between pages. keep_open is evaluated after dispatching nested UI messages.
bool prompt_document_warnings_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    std::span<const ChakraAlertPage> pages, std::wstring_view ok_label, std::wstring_view copy_label,
    const std::function<bool()>& keep_open
);

enum class ChakraAlertKind : uint8_t { Information, Warning };

bool prompt_message_chakra_alert(
    HWND owner, HINSTANCE hinstance, const ThemePalette& theme, float editor_zoom,
    const ChakraAlertWindowChanged& window_changed,
    const ChakraAlertPage& page, ChakraAlertKind kind, std::wstring_view ok_label, std::wstring_view copy_label,
    const std::function<bool()>& keep_open
);

// Native Windows single-OK error/warning message boxes matching Electron
// dialog.showMessageBoxSync({ type: 'error' | 'warning', title, message })
// in src/main/gui/backendFailure.ts and src/main/gui/main-window.ts.
void show_startup_backend_failure_box(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message
);

// Native Windows task dialog for the integrated Python's failed install, matching the
// src/main/backend/setup.ts interrupt: true for 'Retry to install integrated Python', false for 'Exit'.
bool prompt_python_setup_retry(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message
);

// Native Windows task dialog of a stock critical error (AlertBoxContext.tsx AlertType.CRIT_ERROR):
// the open-logs button calls `open_logs` and keeps the dialog open; true when the exit button was
// pressed, false when the dialog was dismissed (Esc or the close button).
bool prompt_critical_error_exit(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message,
    std::wstring_view open_logs_label,
    std::wstring_view exit_label,
    const std::function<void()>& open_logs
);

void show_startup_install_warning_box(
    HWND owner,
    std::wstring_view title,
    std::wstring_view message
);

} // namespace cn::app
