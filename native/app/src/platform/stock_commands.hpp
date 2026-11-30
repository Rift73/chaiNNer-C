#pragma once

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "core/graph_store.hpp"
#include "core/json.hpp"
#include "core/save_file.hpp"
#include "core/schema_catalog.hpp"
#include "core/settings.hpp"
#include "core/viewport.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cn::app {

class I18nTranslator;
struct ChakraAlertPage;

inline constexpr const char* kStockUpstreamVersion = "0.25.0";
inline constexpr size_t kMaxRecentAccelerators = 9u;

// Stock Help URLs matching src/main/gui/menu.ts and src/common/links.ts.
inline constexpr const wchar_t* kStockUrlHomepage = L"https://chainner.app";
inline constexpr const wchar_t* kStockUrlGitHub =
    L"https://github.com/chaiNNer-org/chaiNNer/blob/main/README.md";
inline constexpr const wchar_t* kStockUrlDiscord = L"https://discord.com/invite/pzvAKPKyHM";
inline constexpr const wchar_t* kStockUrlReleaseNotes =
    L"https://github.com/Rift73/chaiNNer-C/releases";
inline constexpr const wchar_t* kStockUrlReportIssue =
    L"https://github.com/Rift73/chaiNNer-C/issues/new/choose";
inline constexpr const wchar_t* kStockUrlKoFi = L"https://ko-fi.com/T6T46KTTW";

// Disjoint WM_COMMAND IDs for the Windows File / Edit / View / Help menu model and shortcuts.
// Preserves WM_COMMAND 7202 (kStockCmdSettings) for the Settings modal owned by another worker,
// and stays disjoint from Win32App context menu IDs (7001..7199) and AuthoringPanel IDs (5001..6099
// on separate owned tool windows).
enum StockCommandId : UINT {
    // File
    kStockCmdFileNew = 1000u,
    kStockCmdFileOpen = 1001u,
    kStockCmdFileExample = 1002u,
    kStockCmdFileSave = 1003u,
    kStockCmdFileSaveAs = 1004u,
    kStockCmdFileExit = 1005u,
    kStockCmdFileExportForSharing = 1006u,
    kStockCmdFileExportViewportPng = 1007u,
    kStockCmdFileExportViewportClipboard = 1008u,

    kStockCmdFileOpenRecentBase = 1100u, // [1100 .. 1119] (20 entries max, most recent first)
    kStockCmdFileOpenRecentEnd = 1120u,  // exclusive upper bound
    kStockCmdFileOpenRecentEmpty = 1120u,
    kStockCmdFileClearRecent = 1121u,

    // Edit
    kStockCmdEditAddNode = 2000u,
    kStockCmdEditInspector = 2001u,
    kStockCmdEditUndo = 2002u,
    kStockCmdEditRedo = 2003u,
    kStockCmdEditDelete = 2004u,
    kStockCmdEditToggleLock = 2005u,
    kStockCmdEditToggleDisable = 2006u,
    kStockCmdEditCut = 2007u,
    kStockCmdEditCopy = 2008u,
    kStockCmdEditPaste = 2009u,
    kStockCmdEditDuplicate = 2010u,
    kStockCmdEditDuplicateWithConnections = 2011u,
    kStockCmdEditSelectAll = 2012u,
    kStockCmdEditFormatChain = 2013u,

    // Execution (global F5/F6/F7 shortcuts + shell header controls)
    kStockCmdChainRun = 3001u,
    kStockCmdChainPause = 3002u,
    kStockCmdChainStop = 3003u,
    kStockCmdChainStartBackend = 3004u,
    kStockCmdChainPauseResume = 3005u,

    // View (stock menu commands plus internal canvas/preview-context commands)
    kStockCmdViewFit = 4001u,
    kStockCmdViewResetZoom = 4002u,
    kStockCmdViewZoomIn = 4003u,
    kStockCmdViewZoomOut = 4004u,
    kStockCmdViewFullscreen = 4005u,
    kStockCmdViewReload = 4006u,
    kStockCmdViewForceReload = 4007u,
    kStockCmdViewTogglePreview = 4010u,
    kStockCmdViewPreviewFit = 4011u,
    kStockCmdViewPreviewActual = 4012u,
    kStockCmdViewPreviewNextOutput = 4013u,
    kStockCmdViewPreviewPrevOutput = 4014u,
    kStockCmdViewPreviewBackdrop = 4015u,
    kStockCmdViewPreviewAutoFollow = 4016u,
    kStockCmdViewPreviewClear = 4017u,

    // Help
    kStockCmdHelpHomepage = 5001u,
    kStockCmdHelpGitHub = 5002u,
    kStockCmdHelpDiscord = 5003u,
    kStockCmdHelpAbout = 5004u,
    kStockCmdHelpReleaseNotes = 5005u,
    kStockCmdHelpCollectSystemInfo = 5006u,
    kStockCmdHelpOpenLogsFolder = 5007u,
    kStockCmdHelpReportIssue = 5008u,
    kStockCmdHelpCheckForUpdates = 5009u,

    // Reserved Settings modal trigger coordinated with the Settings worker.
    kStockCmdSettings = 7202u,
    kStockCmdFilterLibrary = 7206u,  // kEditorShellFilterLibraryCommand
};

// Native menu view of the stock settings.storage.recent list, newest first.
class RecentFilesStore {
public:
    void sync_from_settings(const std::vector<std::string>& oldest_first);
    const std::vector<std::filesystem::path>& entries_most_recent_first() const noexcept {
        return entries_mru_;
    }
    bool empty() const noexcept { return entries_mru_.empty(); }
    size_t size() const noexcept { return entries_mru_.size(); }
    uint64_t revision() const noexcept { return revision_; }

    std::optional<std::filesystem::path> entry_at(size_t most_recent_index) const;
    std::optional<std::filesystem::path> most_recent_directory() const;

private:
    std::vector<std::filesystem::path> entries_mru_;
    uint64_t revision_ = 0;
};

// Keyboard modifier state with explicit Windows AltGr (Right Alt / Ctrl+Alt) protection.
struct KeyModifiers {
    bool ctrl = false;
    bool shift = false;
    bool alt = false;
    bool altgr = false;

    bool command_ctrl() const noexcept { return ctrl && !alt && !altgr; }
    bool unmodified_or_shift() const noexcept { return !ctrl && !alt && !altgr; }
};

KeyModifiers query_key_modifiers() noexcept;
bool is_altgr_active() noexcept;

enum class FocusTargetKind : uint8_t {
    Canvas,
    TextEdit,
    OtherControl,
};

struct FocusTargetState {
    FocusTargetKind kind = FocusTargetKind::Canvas;
    HWND hwnd = nullptr;
    bool text_read_only = false;
    bool text_has_selection = false;
    bool text_can_undo = false;
    bool text_can_paste = false;

    bool is_text_edit() const noexcept {
        return kind == FocusTargetKind::TextEdit && hwnd != nullptr;
    }
};

// Inspects the focused Win32 control for command-time text editing.
FocusTargetState inspect_focus_target(HWND main_hwnd) noexcept;
FocusTargetKind classify_window_focus_kind(HWND main_hwnd, HWND target_hwnd) noexcept;

// Routes text-aware Edit menu commands (Undo / Cut / Copy / Paste / Select All / Delete) to a
// focused Win32 text edit control. Returns true if the command was handled as a text edit action.
bool dispatch_text_edit_command(const FocusTargetState& focus, UINT cmd_id) noexcept;

struct StockAcceleratorMatch {
    enum class Kind : uint8_t {
        None,
        Command,
        TextSelectAll,
    };

    Kind kind = Kind::None;
    UINT command_id = 0u;
    bool commit_inline_edit = false;
};

// Central focus- and AltGr-aware accelerator resolver matching stock src/main/gui/menu.ts
// (global menu accelerators + ExecutionContext F5/F6/F7 vs focus-aware registerAccelerator:false
// Edit shortcuts).
UINT match_editor_zoom_accelerator(WPARAM vk, KeyModifiers mods) noexcept;
StockAcceleratorMatch match_stock_accelerator(
    HWND main_hwnd,
    HWND msg_hwnd,
    WPARAM vk,
    const KeyModifiers& mods,
    size_t recent_count
) noexcept;

struct StockMenuHandles {
    HMENU bar = nullptr;
    HMENU file_menu = nullptr;
    HMENU open_recent_menu = nullptr;
    HMENU edit_menu = nullptr;
    HMENU view_menu = nullptr;
    HMENU help_menu = nullptr;
};

// Builds the stock Windows File / Edit / View / Help HMENU hierarchy with translated labels
// (`translate_menu_label`); shortcut texts stay as written ("Ctrl+N"), as in the old menu.
StockMenuHandles build_stock_menu_bar(
    const RecentFilesStore& recent,
    bool renderer_commands_enabled,
    const I18nTranslator& translator
);

// Sets every label of the menu bar again after the language changed (Open Recent's own items excepted,
// which `rebuild_open_recent_submenu` labels).
void relabel_stock_menu_bar(const StockMenuHandles& handles, const I18nTranslator& translator);

// Dynamically rebuilds File > Open Recent in place (up to 20 escaped paths, Ctrl+1..9,
// separator + Clear Recently Opened, or disabled "No entries" when empty).
void rebuild_open_recent_submenu(
    HMENU open_recent_menu,
    const RecentFilesStore& recent,
    bool enabled,
    const I18nTranslator& translator
);

// Apply the stock renderer readiness flag to one popup, or to all menus when popup is null.
void update_stock_menu_states(const StockMenuHandles& handles, HMENU popup, bool renderer_commands_enabled);

// Win32 borderless fullscreen toggle (F11) preserving WINDOWPLACEMENT, styles, and HMENU ownership.
struct WindowFullscreenState {
    bool active = false;
    DWORD saved_style = 0u;
    DWORD saved_ex_style = 0u;
    WINDOWPLACEMENT saved_placement{};
    HMENU detached_menu = nullptr;
};

bool toggle_window_fullscreen(HWND hwnd, HMENU menu_bar, WindowFullscreenState& state) noexcept;
void cleanup_fullscreen_detached_menu(WindowFullscreenState& state) noexcept;

// Stock File > Export for Sharing: captures a save snapshot and strips all schema inputs whose
// kind is "file" or "directory" without mutating the live GraphStore.
ChnSnapshotCaptureResult capture_export_for_sharing_snapshot(
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const SaveSelectionState* selection = nullptr
);

struct SystemInfoContext {
    std::filesystem::path exe_dir;
    std::optional<std::filesystem::path> explicit_storage_dir;
    std::string backend_status;
    std::string catalog_source;
    size_t catalog_node_count = 0u;
    size_t graph_node_count = 0u;
    size_t graph_edge_count = 0u;
    JsonValue isolated_package_settings = JsonValue::make_object();
};

bool open_external_url(HWND owner, const wchar_t* url, std::string& out_error);
bool open_isolated_logs_folder(
    HWND owner,
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir,
    std::filesystem::path& out_dir,
    std::string& out_error
);

std::string collect_system_information_json(const SystemInfoContext& ctx);
void show_about_chainner_dialog(HWND owner, HINSTANCE hinstance, std::string& out_error);
ChakraAlertPage stock_update_check_failure_page(const I18nTranslator& translator, std::string_view detail);

// Stock viewport PNG export filename matching GlobalNodeState.tsx:
//   chaiNNer-<chainName-or-Untitled>-YYYY-M-D_HH-MM.png
std::wstring make_default_viewport_export_filename(std::string_view source_path_utf8);

// Writes encoded PNG bytes ("PNG" registered format) and optional 32bpp CF_DIB payload
// atomically to the Win32 clipboard (pre-allocates before OpenClipboard so failure never clears it).
bool write_png_and_dib_to_win32_clipboard(
    HWND owner,
    const std::vector<uint8_t>& png_bytes,
    const std::vector<uint8_t>& dib_bytes
) noexcept;

} // namespace cn::app
