#include "platform/stock_commands.hpp"

#include "core/app_version.hpp"
#include "platform/unsaved_dialog.hpp"

#include "core/app_log.hpp"
#include "core/file_worker.hpp"
#include "core/i18n.hpp"

#include <commctrl.h>
#include <shellapi.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <span>
#include <sstream>
#include <utility>

namespace cn::app {
namespace {

constexpr int kIdAboutKoFi = 9101;

std::wstring utf8_to_wide(std::string_view s) {
    if (s.empty()) return {};
    const int n = ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_utf8(std::wstring_view ws) {
    if (ws.empty()) return {};
    const int n = ::WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), nullptr, 0, nullptr, nullptr
    );
    if (n <= 0) return {};
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(
        CP_UTF8, 0, ws.data(), static_cast<int>(ws.size()), out.data(), n, nullptr, nullptr
    );
    return out;
}

std::string path_to_utf8(const std::filesystem::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path utf8_to_path(std::string_view s) {
    std::u8string u8(reinterpret_cast<const char8_t*>(s.data()), s.size());
    return std::filesystem::path(std::move(u8));
}


std::wstring escape_menu_text(std::wstring_view raw) {
    std::wstring out;
    out.reserve(raw.size() + 8u);
    for (wchar_t ch : raw) {
        if (ch == L'&') {
            out.push_back(L'&');
            out.push_back(L'&');
        } else if (ch == L'\t' || ch == L'\r' || ch == L'\n') {
            out.push_back(L' ');
        } else {
            out.push_back(ch);
        }
    }
    return out;
}

bool is_text_edit_window_class(HWND hwnd) noexcept {
    if (!hwnd || !::IsWindow(hwnd)) return false;
    wchar_t cls[64]{};
    const int len = ::GetClassNameW(hwnd, cls, static_cast<int>(std::size(cls)));
    if (len <= 0) return false;
    const std::wstring_view name(cls, static_cast<size_t>(len));
    auto eq_ci = [](std::wstring_view a, std::wstring_view b) noexcept {
        return ::CompareStringOrdinal(
            a.data(), static_cast<int>(a.size()),
            b.data(), static_cast<int>(b.size()),
            TRUE
        ) == CSTR_EQUAL;
    };
    if (eq_ci(name, L"EDIT") || eq_ci(name, L"RICHEDIT") || eq_ci(name, L"RichEdit20W")
        || eq_ci(name, L"RICHEDIT50W") || eq_ci(name, L"RichEditD2DPT")) {
        return true;
    }
    if (eq_ci(name, L"COMBOBOX")) {
        const LONG_PTR style = ::GetWindowLongPtrW(hwnd, GWL_STYLE);
        const LONG_PTR cb_type = style & 0x3L;
        return cb_type == CBS_DROPDOWN || cb_type == CBS_SIMPLE;
    }
    return false;
}

void append_json_pretty(const JsonValue& val, int indent, std::string& out) {
    auto append_indent = [&](int spaces) {
        out.append(static_cast<size_t>(std::max(0, spaces)), ' ');
    };
    switch (val.kind()) {
        case JsonValue::Kind::Null:
        case JsonValue::Kind::Bool:
        case JsonValue::Kind::Number:
        case JsonValue::Kind::String:
            val.append_js_to(out);
            break;
        case JsonValue::Kind::Array: {
            const auto& arr = val.as_array();
            if (arr.empty()) {
                out += "[]";
                break;
            }
            out += "[\n";
            for (size_t i = 0; i < arr.size(); ++i) {
                append_indent(indent + 2);
                append_json_pretty(arr[i], indent + 2, out);
                if (i + 1u < arr.size()) out.push_back(',');
                out.push_back('\n');
            }
            append_indent(indent);
            out.push_back(']');
            break;
        }
        case JsonValue::Kind::Object: {
            const auto& obj = val.as_object();
            if (obj.empty()) {
                out += "{}";
                break;
            }
            out += "{\n";
            for (size_t i = 0; i < obj.size(); ++i) {
                append_indent(indent + 2);
                JsonValue(obj[i].first).append_js_to(out);
                out += ": ";
                append_json_pretty(obj[i].second, indent + 2, out);
                if (i + 1u < obj.size()) out.push_back(',');
                out.push_back('\n');
            }
            append_indent(indent);
            out.push_back('}');
            break;
        }
    }
}

std::string query_windows_version_string() {
    struct RtlOsVersionInfoExW {
        ULONG dwOSVersionInfoSize;
        ULONG dwMajorVersion;
        ULONG dwMinorVersion;
        ULONG dwBuildNumber;
        ULONG dwPlatformId;
        WCHAR szCSDVersion[128];
        USHORT wServicePackMajor;
        USHORT wServicePackMinor;
        USHORT wSuiteMask;
        BYTE wProductType;
        BYTE wReserved;
    };
    using RtlGetVersionFn = LONG(WINAPI*)(RtlOsVersionInfoExW*);
    if (HMODULE ntdll = ::GetModuleHandleW(L"ntdll.dll")) {
        auto fn = reinterpret_cast<RtlGetVersionFn>(::GetProcAddress(ntdll, "RtlGetVersion"));
        if (fn) {
            RtlOsVersionInfoExW info{};
            info.dwOSVersionInfoSize = sizeof(info);
            if (fn(&info) == 0) {
                std::ostringstream ss;
                ss << "Windows " << info.dwMajorVersion << "." << info.dwMinorVersion
                   << " (Build " << info.dwBuildNumber << ")";
                return ss.str();
            }
        }
    }
    return "Windows";
}

std::string query_cpu_brand_string() {
#if defined(_M_X64) || defined(_M_IX86)
    int regs[4]{};
    __cpuid(regs, static_cast<int>(0x80000000u));
    const unsigned int max_ext = static_cast<unsigned int>(regs[0]);
    if (max_ext >= 0x80000004u) {
        char brand[49]{};
        for (unsigned int i = 0; i < 3u; ++i) {
            __cpuid(regs, static_cast<int>(0x80000002u + i));
            std::memcpy(brand + i * 16u, regs, 16u);
        }
        std::string s(brand);
        const size_t first = s.find_first_not_of(" \t");
        if (first == std::string::npos) return {};
        const size_t last = s.find_last_not_of(" \t");
        return s.substr(first, last - first + 1u);
    }
#endif
    return {};
}

std::string query_arch_string(WORD processor_arch) {
    switch (processor_arch) {
        case PROCESSOR_ARCHITECTURE_AMD64: return "x64";
        case PROCESSOR_ARCHITECTURE_ARM64: return "arm64";
        case PROCESSOR_ARCHITECTURE_INTEL: return "x86";
        case PROCESSOR_ARCHITECTURE_ARM: return "arm";
        default: return "unknown";
    }
}

std::vector<std::string> query_display_adapters() {
    std::vector<std::string> adapters;
    DISPLAY_DEVICEW dd{};
    dd.cb = sizeof(dd);
    for (DWORD idx = 0; ::EnumDisplayDevicesW(nullptr, idx, &dd, 0) != FALSE; ++idx) {
        if ((dd.StateFlags & DISPLAY_DEVICE_MIRRORING_DRIVER) != 0) {
            dd = {};
            dd.cb = sizeof(dd);
            continue;
        }
        std::string name = wide_to_utf8(dd.DeviceString);
        if (!name.empty() && std::find(adapters.begin(), adapters.end(), name) == adapters.end()) {
            adapters.push_back(std::move(name));
        }
        dd = {};
        dd.cb = sizeof(dd);
    }
    return adapters;
}

// One menu entry: a command, the Open Recent submenu (`submenu`), or a separator (no key).
struct StockMenuEntry {
    UINT id;
    const char* key;
    const char* english;
    const wchar_t* shortcut;
    bool submenu = false;
};

// The stock Windows structure of src/main/gui/menu.ts (File 112-193, Edit 313-392, View 393-408, Help 410-496).
constexpr StockMenuEntry kFileEntries[] = {
    {kStockCmdFileNew, "menu.new", "&New", L"Ctrl+N"},
    {kStockCmdFileOpen, "menu.open", "&Open...", L"Ctrl+O"},
    {0u, "menu.openRecent", "Open &Recent", nullptr, true},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdFileSave, "menu.save", "&Save", L"Ctrl+S"},
    {kStockCmdFileSaveAs, "menu.saveAs", "Save &As...", L"Ctrl+Shift+S"},
    {kStockCmdFileExportForSharing, "menu.exportForSharing", "&Export for Sharing", L"Ctrl+Shift+E"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdFileExportViewportPng, "menu.exportViewportPng", "Export viewport as &PNG", L"Ctrl+P"},
    {kStockCmdFileExportViewportClipboard, "menu.exportViewportClipboard", "Export viewport to &clipboard",
        L"Ctrl+Shift+P"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdFilterLibrary, "menu.filterLibrary", "Filter &Library...", nullptr},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdFileExit, "menu.exit", "E&xit", nullptr},
};
constexpr StockMenuEntry kEditEntries[] = {
    {kStockCmdEditUndo, "menu.undo", "&Undo", L"Ctrl+Z"},
    {kStockCmdEditRedo, "menu.redo", "&Redo", L"Ctrl+Y"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdEditCut, "menu.cut", "Cu&t", L"Ctrl+X"},
    {kStockCmdEditCopy, "nodesMenu.copy", "&Copy", L"Ctrl+C"},
    {kStockCmdEditPaste, "inputs.text.paste", "&Paste", L"Ctrl+V"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdEditDuplicate, "nodesMenu.duplicate", "D&uplicate", L"Ctrl+D"},
    {kStockCmdEditDuplicateWithConnections, "menu.duplicateWithConnections", "Duplicate with &Connections",
        L"Ctrl+Shift+D"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdEditFormatChain, "menu.formatChain", "&Format Chain", L"Ctrl+Shift+F"},
};
constexpr StockMenuEntry kViewEntries[] = {
    {kStockCmdViewReload, "menu.reload", "&Reload", L"Ctrl+R"},
    {kStockCmdViewForceReload, "menu.forceReload", "&Force Reload", L"Ctrl+Shift+R"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdViewResetZoom, "menu.actualSize", "Actual &Size", L"Ctrl+0"},
    {kStockCmdViewZoomIn, "menu.zoomIn", "Zoom &In", L"Ctrl++"},
    {kStockCmdViewZoomOut, "menu.zoomOut", "Zoom &Out", L"Ctrl+-"},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdViewFullscreen, "menu.toggleFullScreen", "Toggle &Full Screen", L"F11"},
};
constexpr StockMenuEntry kHelpEntries[] = {
    {kStockCmdHelpHomepage, "menu.openHomepage", "Open chaiNNer's &Homepage", nullptr},
    {kStockCmdHelpGitHub, "menu.openGitHub", "Open chaiNNer's &GitHub page", nullptr},
    {kStockCmdHelpDiscord, "menu.joinDiscord", "Join chaiNNer's &Discord server", nullptr},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdHelpAbout, "menu.about", "&About chaiNNer", nullptr},
    {kStockCmdHelpReleaseNotes, "menu.releaseNotes", "&Release Notes", nullptr},
    {kStockCmdHelpCheckForUpdates, "menu.checkForUpdates", "Check for &Updates...", nullptr},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdHelpCollectSystemInfo, "menu.collectSystemInformation", "Collect &system information", nullptr},
    {kStockCmdHelpOpenLogsFolder, "alert.button.openLogsFolder", "Open &Logs Folder", nullptr},
    {0u, nullptr, nullptr, nullptr},
    {kStockCmdHelpReportIssue, "menu.reportIssue", "Report a &Bug or Feature Request", nullptr},
};
constexpr StockMenuEntry kBarEntries[] = {
    {0u, "menu.file", "&File", nullptr, true},
    {0u, "menu.edit", "&Edit", nullptr, true},
    {0u, "menu.view", "&View", nullptr, true},
    {0u, "menu.help", "&Help", nullptr, true},
};

std::wstring stock_menu_text(const I18nTranslator& translator, const StockMenuEntry& entry, std::string& taken) {
    std::wstring text = utf8_to_wide(translate_menu_label(translator, entry.key, entry.english, taken));
    if (entry.shortcut) {
        text.push_back(L'\t');
        text += entry.shortcut;
    }
    return text;
}

void append_stock_entries(
    HMENU menu,
    std::span<const StockMenuEntry> entries,
    std::initializer_list<HMENU> submenus,
    const I18nTranslator& translator
) {
    std::string taken;
    auto submenu = submenus.begin();
    for (const StockMenuEntry& entry : entries) {
        if (!entry.key) {
            ::AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            continue;
        }
        const std::wstring text = stock_menu_text(translator, entry, taken);
        if (entry.submenu) {
            ::AppendMenuW(menu, MF_POPUP, reinterpret_cast<UINT_PTR>(*submenu++), text.c_str());
        } else {
            ::AppendMenuW(menu, MF_STRING, entry.id, text.c_str());
        }
    }
}

// Sets the label of each entry by position. A styled (owner-drawn) item goes back to a plain string so that
// EditorShell::style_menu takes the new text.
void relabel_stock_entries(HMENU menu, std::span<const StockMenuEntry> entries, const I18nTranslator& translator) {
    if (!menu) return;
    std::string taken;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (!entries[i].key) continue;
        std::wstring text = stock_menu_text(translator, entries[i], taken);
        MENUITEMINFOW info{};
        info.cbSize = sizeof(info);
        info.fMask = MIIM_FTYPE | MIIM_STRING;
        info.fType = MFT_STRING;
        info.dwTypeData = text.data();
        ::SetMenuItemInfoW(menu, static_cast<UINT>(i), TRUE, &info);
    }
}

constexpr wchar_t kAboutDialogTitleW[] = L"About chaiNNer";
constexpr wchar_t kAboutDetailTextW[] =
    L"chaiNNer is an open source (GPLv3 licensed) tool created by @joeyballentine, "
    L"with support from other community members. Support the project by donating to my "
    L"Ko-Fi via the button below. Also, many thanks to these members specifically: "
    L"@RunDevelopment and @theflyingzamboni for ongoing development, and @Kim2091 for testing.";

} // namespace

// ---------------------------------------------------------------------------
// Pure In-Memory Isolated RecentFilesStore (Zero UI-Thread Disk I/O)
// ---------------------------------------------------------------------------

std::optional<std::filesystem::path> RecentFilesStore::entry_at(size_t most_recent_index) const {
    if (most_recent_index >= entries_mru_.size()) return std::nullopt;
    return entries_mru_[most_recent_index];
}

std::optional<std::filesystem::path> RecentFilesStore::most_recent_directory() const {
    if (entries_mru_.empty()) return std::nullopt;
    const std::filesystem::path dir = entries_mru_.front().parent_path();
    if (dir.empty()) return std::nullopt;
    return dir;
}

void RecentFilesStore::sync_from_settings(const std::vector<std::string>& oldest_first) {
    std::vector<std::filesystem::path> next;
    next.reserve(std::min(oldest_first.size(), kMaxRecentFiles));
    for (auto it = oldest_first.rbegin(); it != oldest_first.rend() && next.size() < kMaxRecentFiles; ++it) {
        if (!it->empty()) next.push_back(utf8_to_path(*it));
    }
    if (next != entries_mru_) {
        entries_mru_ = std::move(next);
        ++revision_;
    }
}

// ---------------------------------------------------------------------------
// Focus, AltGr & Accelerator Routing
// ---------------------------------------------------------------------------

KeyModifiers query_key_modifiers() noexcept {
    KeyModifiers m;
    m.ctrl = (::GetKeyState(VK_CONTROL) & 0x8000) != 0;
    m.shift = (::GetKeyState(VK_SHIFT) & 0x8000) != 0;
    m.alt = (::GetKeyState(VK_MENU) & 0x8000) != 0;
    m.altgr = ((::GetKeyState(VK_RMENU) & 0x8000) != 0) || (m.ctrl && m.alt);
    return m;
}

bool is_altgr_active() noexcept {
    return query_key_modifiers().altgr;
}

FocusTargetKind classify_window_focus_kind(HWND main_hwnd, HWND target_hwnd) noexcept {
    if (!target_hwnd || target_hwnd == main_hwnd) {
        return FocusTargetKind::Canvas;
    }
    if (is_text_edit_window_class(target_hwnd)) {
        return FocusTargetKind::TextEdit;
    }
    return FocusTargetKind::OtherControl;
}

FocusTargetState inspect_focus_target(HWND main_hwnd) noexcept {
    FocusTargetState state;
    const HWND focused = ::GetFocus();
    state.hwnd = focused;
    state.kind = classify_window_focus_kind(main_hwnd, focused);
    if (state.kind == FocusTargetKind::TextEdit && focused) {
        const LONG_PTR style = ::GetWindowLongPtrW(focused, GWL_STYLE);
        state.text_read_only = (style & ES_READONLY) != 0;

        DWORD sel_start = 0u;
        DWORD sel_end = 0u;
        ::SendMessageW(
            focused,
            EM_GETSEL,
            reinterpret_cast<WPARAM>(&sel_start),
            reinterpret_cast<LPARAM>(&sel_end)
        );
        state.text_has_selection = (sel_start != sel_end);
        state.text_can_undo = !state.text_read_only && (::SendMessageW(focused, EM_CANUNDO, 0, 0) != 0);
        state.text_can_paste = !state.text_read_only
            && (::IsClipboardFormatAvailable(CF_UNICODETEXT) != FALSE
                || ::IsClipboardFormatAvailable(CF_TEXT) != FALSE);
    }
    return state;
}

bool dispatch_text_edit_command(const FocusTargetState& focus, UINT cmd_id) noexcept {
    if (!focus.is_text_edit()) return false;
    switch (cmd_id) {
        case kStockCmdEditUndo:
            if (focus.text_can_undo) {
                ::SendMessageW(focus.hwnd, WM_UNDO, 0, 0);
            }
            return true;
        case kStockCmdEditRedo:
            // Standard Win32 EDIT does not maintain a redo stack; swallow cleanly so it never
            // mutates the graph behind an active text control.
            return true;
        case kStockCmdEditCut:
            if (!focus.text_read_only && focus.text_has_selection) {
                ::SendMessageW(focus.hwnd, WM_CUT, 0, 0);
            }
            return true;
        case kStockCmdEditCopy:
            if (focus.text_has_selection) {
                ::SendMessageW(focus.hwnd, WM_COPY, 0, 0);
            }
            return true;
        case kStockCmdEditPaste:
            if (focus.text_can_paste) {
                ::SendMessageW(focus.hwnd, WM_PASTE, 0, 0);
            }
            return true;
        case kStockCmdEditSelectAll:
            ::SendMessageW(focus.hwnd, EM_SETSEL, 0, static_cast<LPARAM>(-1));
            return true;
        case kStockCmdEditDelete:
            if (!focus.text_read_only) {
                ::SendMessageW(focus.hwnd, WM_CLEAR, 0, 0);
            }
            return true;
        default:
            return false;
    }
}

UINT match_editor_zoom_accelerator(WPARAM vk, KeyModifiers mods) noexcept {
    if (!mods.command_ctrl()) return 0;
    if (vk == VK_OEM_PLUS || vk == VK_ADD) return kStockCmdViewZoomIn;
    if (mods.shift) return 0;
    if (vk == '0' || vk == VK_NUMPAD0) return kStockCmdViewResetZoom;
    if (vk == VK_OEM_MINUS || vk == VK_SUBTRACT) return kStockCmdViewZoomOut;
    return 0;
}

StockAcceleratorMatch match_stock_accelerator(
    HWND main_hwnd,
    HWND msg_hwnd,
    WPARAM vk,
    const KeyModifiers& mods,
    size_t recent_count
) noexcept {
    StockAcceleratorMatch none{};
    if (!main_hwnd || !msg_hwnd || mods.alt || mods.altgr) {
        return none;
    }
    if (!::IsWindowEnabled(main_hwnd)) {
        return none;
    }

    // Only intercept messages targeting main_hwnd, its children, or its owned tool windows.
    const HWND root = ::GetAncestor(msg_hwnd, GA_ROOT);
    const bool belongs_to_app = (root == main_hwnd) || (root != nullptr && ::GetWindow(root, GW_OWNER) == main_hwnd);
    if (!belongs_to_app) {
        return none;
    }

    const FocusTargetKind focus_kind = classify_window_focus_kind(main_hwnd, msg_hwnd);
    const bool in_text = (focus_kind == FocusTargetKind::TextEdit);

    // 1. Global execution & fullscreen function keys (work even when text inputs have focus,
    //    matching stock ExecutionContext.tsx F5/F6/F7 and menu.ts F11).
    if (!mods.ctrl && !mods.shift) {
        if (vk == VK_F5) {
            // Run flushes at the snapshot after checking whether it will start or resume.
            return {StockAcceleratorMatch::Kind::Command, kStockCmdChainRun, false};
        }
        if (vk == VK_F6) {
            return {StockAcceleratorMatch::Kind::Command, kStockCmdChainPause, false};
        }
        if (vk == VK_F7) {
            return {StockAcceleratorMatch::Kind::Command, kStockCmdChainStop, false};
        }
        if (vk == VK_F11) {
            return {StockAcceleratorMatch::Kind::Command, kStockCmdViewFullscreen, false};
        }
    }

    if (!mods.command_ctrl()) {
        return none;
    }
    if (const UINT zoom = match_editor_zoom_accelerator(vk, mods)) {
        return {StockAcceleratorMatch::Kind::Command, zoom, false};
    }

    // 2. Global File & View menu accelerators (matching stock src/main/gui/menu.ts).
    if (!mods.shift) {
        if (vk == 'N') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileNew, true};
        if (vk == 'O') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileOpen, true};
        if (vk == 'S') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileSave, false};
        if (vk == 'R') return {StockAcceleratorMatch::Kind::Command, kStockCmdViewReload, true};
        if (vk >= '1' && vk <= '9') {
            const size_t idx = static_cast<size_t>(vk - '1');
            if (idx < recent_count && idx < kMaxRecentAccelerators) {
                return {
                    StockAcceleratorMatch::Kind::Command,
                    static_cast<UINT>(kStockCmdFileOpenRecentBase + idx),
                    true,
                };
            }
            return none;
        }
    } else {
        if (vk == 'S') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileSaveAs, false};
        if (vk == 'E') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileExportForSharing, false};
        if (vk == 'R') return {StockAcceleratorMatch::Kind::Command, kStockCmdViewForceReload, true};
    }

    // 3. Focus-aware Edit & viewport export shortcuts (stock menu.ts registerAccelerator:false + useHotkeys).
    if (in_text) {
        // Ensure standard single-line Win32 EDIT controls consistently support Ctrl+A.
        if (!mods.shift && vk == 'A') {
            return {StockAcceleratorMatch::Kind::TextSelectAll, 0u, false};
        }
        // Leave Ctrl+Z/Y/X/C/V to native Win32 EDIT and suppress graph-only Ctrl+D/Shift+D/Shift+F/P/Shift+P.
        return none;
    }

    if (!mods.shift) {
        if (vk == 'Z') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditUndo, false};
        if (vk == 'Y') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditRedo, false};
        if (vk == 'X') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditCut, false};
        if (vk == 'C') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditCopy, false};
        if (vk == 'V') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditPaste, false};
        if (vk == 'D') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditDuplicate, false};
        if (vk == 'A') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditSelectAll, false};
        if (vk == 'P') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileExportViewportPng, true};
    } else {
        if (vk == 'Z') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditRedo, false};
        if (vk == 'D') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditDuplicateWithConnections, false};
        if (vk == 'F') return {StockAcceleratorMatch::Kind::Command, kStockCmdEditFormatChain, false};
        if (vk == 'P') return {StockAcceleratorMatch::Kind::Command, kStockCmdFileExportViewportClipboard, true};
    }

    return none;
}

// ---------------------------------------------------------------------------
// Stock Windows Menu Bar Construction & State Updates
// ---------------------------------------------------------------------------

void rebuild_open_recent_submenu(
    HMENU open_recent_menu,
    const RecentFilesStore& recent,
    bool enabled,
    const I18nTranslator& translator
) {
    if (!open_recent_menu) return;
    while (::GetMenuItemCount(open_recent_menu) > 0) {
        ::DeleteMenu(open_recent_menu, 0, MF_BYPOSITION);
    }

    std::string taken;
    const auto& entries = recent.entries_most_recent_first();
    if (entries.empty()) {
        const std::wstring none = utf8_to_wide(
            translate_menu_label(translator, "menu.noRecentEntries", "No entries", taken));
        ::AppendMenuW(open_recent_menu, MF_STRING | MF_GRAYED, kStockCmdFileOpenRecentEmpty, none.c_str());
        return;
    }

    const UINT item_flag = MF_STRING | (enabled ? MF_ENABLED : MF_GRAYED);
    const size_t count = std::min(entries.size(), kMaxRecentFiles);
    for (size_t i = 0; i < count; ++i) {
        std::wstring label = escape_menu_text(entries[i].native());
        if (i < kMaxRecentAccelerators) {
            label += L"\tCtrl+";
            label.push_back(static_cast<wchar_t>(L'1' + i));
        }
        ::AppendMenuW(
            open_recent_menu,
            item_flag,
            static_cast<UINT_PTR>(kStockCmdFileOpenRecentBase + i),
            label.c_str()
        );
    }

    ::AppendMenuW(open_recent_menu, MF_SEPARATOR, 0, nullptr);
    const std::wstring clear = utf8_to_wide(
        translate_menu_label(translator, "menu.clearRecent", "Clear Recently Opened", taken));
    ::AppendMenuW(open_recent_menu, item_flag, kStockCmdFileClearRecent, clear.c_str());
}

StockMenuHandles build_stock_menu_bar(
    const RecentFilesStore& recent,
    bool renderer_commands_enabled,
    const I18nTranslator& translator
) {
    StockMenuHandles h{};
    h.bar = ::CreateMenu();
    if (!h.bar) return h;

    h.file_menu = ::CreatePopupMenu();
    h.open_recent_menu = ::CreatePopupMenu();
    rebuild_open_recent_submenu(h.open_recent_menu, recent, renderer_commands_enabled, translator);
    append_stock_entries(h.file_menu, kFileEntries, {h.open_recent_menu}, translator);
    h.edit_menu = ::CreatePopupMenu();
    append_stock_entries(h.edit_menu, kEditEntries, {}, translator);
    h.view_menu = ::CreatePopupMenu();
    append_stock_entries(h.view_menu, kViewEntries, {}, translator);
    h.help_menu = ::CreatePopupMenu();
    append_stock_entries(h.help_menu, kHelpEntries, {}, translator);
    append_stock_entries(h.bar, kBarEntries, {h.file_menu, h.edit_menu, h.view_menu, h.help_menu}, translator);

    update_stock_menu_states(h, nullptr, renderer_commands_enabled);
    return h;
}

void relabel_stock_menu_bar(const StockMenuHandles& handles, const I18nTranslator& translator) {
    relabel_stock_entries(handles.bar, kBarEntries, translator);
    relabel_stock_entries(handles.file_menu, kFileEntries, translator);
    relabel_stock_entries(handles.edit_menu, kEditEntries, translator);
    relabel_stock_entries(handles.view_menu, kViewEntries, translator);
    relabel_stock_entries(handles.help_menu, kHelpEntries, translator);
}

void update_stock_menu_states(const StockMenuHandles& handles, HMENU popup, bool renderer_commands_enabled) {
    const UINT flag = renderer_commands_enabled ? MF_ENABLED : MF_GRAYED;
    const auto matches = [popup](HMENU menu) { return menu && (!popup || popup == menu); };
    const auto set_group = [&](HMENU menu, std::initializer_list<UINT> ids) {
        if (!matches(menu)) return;
        for (const UINT id : ids) ::EnableMenuItem(menu, id, MF_BYCOMMAND | flag);
    };
    set_group(handles.file_menu, {
        kStockCmdFileNew, kStockCmdFileOpen, kStockCmdFileSave, kStockCmdFileSaveAs,
        kStockCmdFileExportForSharing, kStockCmdFileExportViewportPng, kStockCmdFileExportViewportClipboard,
        kStockCmdFileExit,
    });
    if (matches(handles.file_menu)) {
        // Open Recent is a submenu rather than a command.
        ::EnableMenuItem(handles.file_menu, 2u, MF_BYPOSITION | flag);
    }
    if (matches(handles.open_recent_menu)) {
        const HMENU recent = handles.open_recent_menu;
        const int count = ::GetMenuItemCount(recent);
        for (int i = 0; i < count; ++i) {
            const UINT id = ::GetMenuItemID(recent, i);
            if ((id >= kStockCmdFileOpenRecentBase && id < kStockCmdFileOpenRecentEnd)
                || id == kStockCmdFileClearRecent) {
                ::EnableMenuItem(recent, id, MF_BYCOMMAND | flag);
            }
        }
    }

    // These are explicit stock commands. Selection, clipboard and edit history
    // belong to command execution, not the menu's renderer readiness state.
    set_group(handles.edit_menu, {
        kStockCmdEditUndo, kStockCmdEditRedo, kStockCmdEditCut, kStockCmdEditCopy, kStockCmdEditPaste,
        kStockCmdEditDuplicate, kStockCmdEditDuplicateWithConnections, kStockCmdEditFormatChain,
    });
    set_group(handles.view_menu, {
        kStockCmdViewReload, kStockCmdViewForceReload, kStockCmdViewResetZoom,
        kStockCmdViewZoomIn, kStockCmdViewZoomOut,
    });
    // Full Screen and the main-owned Help actions keep their default enabled state.
    set_group(handles.help_menu, {kStockCmdHelpCheckForUpdates, kStockCmdHelpCollectSystemInfo});
}

// ---------------------------------------------------------------------------
// Win32 Borderless Fullscreen Toggle (F11)
// ---------------------------------------------------------------------------

bool toggle_window_fullscreen(HWND hwnd, HMENU menu_bar, WindowFullscreenState& state) noexcept {
    if (!hwnd || !::IsWindow(hwnd)) return false;

    if (!state.active) {
        const DWORD style = static_cast<DWORD>(::GetWindowLongPtrW(hwnd, GWL_STYLE));
        const DWORD ex_style = static_cast<DWORD>(::GetWindowLongPtrW(hwnd, GWL_EXSTYLE));
        WINDOWPLACEMENT wp{};
        wp.length = sizeof(wp);
        MONITORINFO mi{};
        mi.cbSize = sizeof(mi);

        if (!::GetWindowPlacement(hwnd, &wp)
            || !::GetMonitorInfoW(::MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &mi)) {
            return false;
        }

        state.saved_style = style;
        state.saved_ex_style = ex_style;
        state.saved_placement = wp;

        HMENU current_menu = ::GetMenu(hwnd);
        if (current_menu != nullptr) {
            state.detached_menu = current_menu;
            ::SetMenu(hwnd, nullptr);
        } else if (menu_bar != nullptr) {
            state.detached_menu = menu_bar;
        }

        const DWORD fs_style = (style & ~static_cast<DWORD>(WS_OVERLAPPEDWINDOW)) | WS_POPUP | WS_VISIBLE;
        const DWORD fs_ex_style = ex_style & ~static_cast<DWORD>(WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE);
        ::SetWindowLongPtrW(hwnd, GWL_STYLE, static_cast<LONG_PTR>(fs_style));
        ::SetWindowLongPtrW(hwnd, GWL_EXSTYLE, static_cast<LONG_PTR>(fs_ex_style));
        ::SetWindowPos(
            hwnd,
            HWND_TOP,
            mi.rcMonitor.left,
            mi.rcMonitor.top,
            mi.rcMonitor.right - mi.rcMonitor.left,
            mi.rcMonitor.bottom - mi.rcMonitor.top,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED
        );
        state.active = true;
        return true;
    }

    ::SetWindowLongPtrW(hwnd, GWL_STYLE, static_cast<LONG_PTR>(state.saved_style));
    ::SetWindowLongPtrW(hwnd, GWL_EXSTYLE, static_cast<LONG_PTR>(state.saved_ex_style));
    if (state.detached_menu != nullptr) {
        ::SetMenu(hwnd, state.detached_menu);
        state.detached_menu = nullptr;
    } else if (menu_bar != nullptr && ::GetMenu(hwnd) == nullptr) {
        ::SetMenu(hwnd, menu_bar);
    }
    ::SetWindowPlacement(hwnd, &state.saved_placement);
    ::SetWindowPos(
        hwnd,
        nullptr,
        0,
        0,
        0,
        0,
        SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED
    );
    ::DrawMenuBar(hwnd);
    state.active = false;
    return true;
}

void cleanup_fullscreen_detached_menu(WindowFullscreenState& state) noexcept {
    if (state.detached_menu != nullptr) {
        ::DestroyMenu(state.detached_menu);
        state.detached_menu = nullptr;
    }
    state.active = false;
}

// ---------------------------------------------------------------------------
// Stock File > Export for Sharing (strips file & directory inputData values)
// ---------------------------------------------------------------------------

ChnSnapshotCaptureResult capture_export_for_sharing_snapshot(
    const GraphStore& store,
    const Viewport& viewport,
    const SchemaCatalog& catalog,
    const SaveSelectionState* selection
) {
    ChnSnapshotCaptureResult cap = capture_chn_save_snapshot(store, viewport, selection);
    if (!cap.ok) {
        return cap;
    }

    const auto& nodes = store.nodes();
    const size_t count = std::min(nodes.size(), cap.snapshot.nodes.size());
    for (size_t i = 0; i < count; ++i) {
        const NodeSchema* schema = catalog.find(nodes[i].schema_id);
        if (!schema) continue;

        NodeSaveRecord& rec = cap.snapshot.nodes[i];
        for (const InputSchema& input : schema->inputs) {
            if (input.kind != "file" && input.kind != "directory") {
                continue;
            }
            const std::string key = std::to_string(input.id);
            if (rec.has_raw) {
                if (JsonValue* data = rec.raw_json.find("data"); data && data->is_object()) {
                    if (JsonValue* input_data = data->find("inputData"); input_data && input_data->is_object()) {
                        (void)input_data->erase(key);
                    }
                }
            } else if (rec.input_data.is_object()) {
                (void)rec.input_data.erase(key);
            }
        }
    }

    return cap;
}

// ---------------------------------------------------------------------------
// Help Operations (External Links, Isolated Logs Folder, About & System Info)
// ---------------------------------------------------------------------------

bool open_external_url(HWND owner, const wchar_t* url, std::string& out_error) {
    out_error.clear();
    if (!url || *url == L'\0') {
        out_error = "URL is empty.";
        return false;
    }
    const std::wstring_view wurl(url);
    if (wurl.size() > 2048u) {
        out_error = "URL exceeds maximum allowed length.";
        return false;
    }
    const auto starts_icase = [&](std::wstring_view prefix) noexcept {
        if (wurl.size() < prefix.size()) return false;
        for (size_t i = 0u; i < prefix.size(); ++i) {
            const wchar_t a = (wurl[i] >= L'A' && wurl[i] <= L'Z') ? static_cast<wchar_t>(wurl[i] - L'A' + L'a') : wurl[i];
            if (a != prefix[i]) return false;
        }
        return true;
    };
    const size_t scheme_len = starts_icase(L"https://") ? 8u : (starts_icase(L"http://") ? 7u : 0u);
    if (scheme_len == 0u || wurl.size() <= scheme_len) {
        out_error = "Blocked URL: only http:// and https:// URLs are allowed.";
        return false;
    }
    for (wchar_t ch : wurl.substr(scheme_len)) {
        if (ch <= 0x20 || ch == 0x7F || ch == L'\\' || ch == L'"' || ch == L'\''
            || ch == L'<' || ch == L'>' || ch == L'`' || ch == L'|' || ch == L'^'
            || ch == L'{' || ch == L'}') {
            out_error = "Blocked URL: contains disallowed characters.";
            return false;
        }
    }
    const HINSTANCE res = ::ShellExecuteW(owner, L"open", url, nullptr, nullptr, SW_SHOWNORMAL);
    const INT_PTR code = reinterpret_cast<INT_PTR>(res);
    if (code <= 32) {
        out_error = "Could not open URL in default browser (ShellExecute error "
            + std::to_string(code) + ").";
        return false;
    }
    return true;
}

bool open_isolated_logs_folder(
    HWND owner,
    const std::filesystem::path& exe_dir,
    const std::optional<std::filesystem::path>& explicit_storage_dir,
    std::filesystem::path& out_dir,
    std::string& out_error
) {
    out_error.clear();
    out_dir = resolve_isolated_logs_dir(exe_dir, explicit_storage_dir);
    if (out_dir.empty()) {
        out_error = "Isolated logs folder is not configured.";
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);
    if (ec) {
        out_error = "Could not create logs folder '" + path_to_utf8(out_dir) + "': " + ec.message();
        return false;
    }
    const std::wstring wdir = out_dir.native();
    const HINSTANCE res = ::ShellExecuteW(owner, L"open", wdir.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    const INT_PTR code = reinterpret_cast<INT_PTR>(res);
    if (code <= 32) {
        out_error = "Could not open logs folder '" + path_to_utf8(out_dir)
            + "' (ShellExecute error " + std::to_string(code) + ").";
        return false;
    }
    return true;
}

std::string collect_system_information_json(const SystemInfoContext& ctx) {
    JsonValue root = JsonValue::make_object();

    wchar_t exe_buf[4096]{};
    const DWORD exe_len = ::GetModuleFileNameW(nullptr, exe_buf, static_cast<DWORD>(std::size(exe_buf)));
    const std::string exe_path = (exe_len > 0u && exe_len < std::size(exe_buf))
        ? wide_to_utf8(std::wstring_view(exe_buf, exe_len))
        : std::string{};

    wchar_t cwd_buf[4096]{};
    const DWORD cwd_len = ::GetCurrentDirectoryW(static_cast<DWORD>(std::size(cwd_buf)), cwd_buf);
    const std::string cwd_path = (cwd_len > 0u && cwd_len < std::size(cwd_buf))
        ? wide_to_utf8(std::wstring_view(cwd_buf, cwd_len))
        : std::string{};

    JsonValue app_obj = JsonValue::make_object();
    app_obj.set("version", kAppVersion);
    app_obj.set("upstream", kStockUpstreamVersion);
    app_obj.set("native", true);
    app_obj.set("executable", exe_path);
    app_obj.set("logsFolder", path_to_utf8(resolve_isolated_logs_dir(ctx.exe_dir, ctx.explicit_storage_dir)));
    app_obj.set("settingsPath", path_to_utf8(isolated_settings_path(ctx.exe_dir, ctx.explicit_storage_dir)));
    root.set("app", std::move(app_obj));

    JsonValue proc_obj = JsonValue::make_object();
    proc_obj.set("cwd", cwd_path);
    proc_obj.set("backendStatus", ctx.backend_status);
    proc_obj.set("catalogSource", ctx.catalog_source);
    proc_obj.set("catalogNodeCount", static_cast<int64_t>(ctx.catalog_node_count));
    proc_obj.set("graphNodes", static_cast<int64_t>(ctx.graph_node_count));
    proc_obj.set("graphEdges", static_cast<int64_t>(ctx.graph_edge_count));
    root.set("process", std::move(proc_obj));

    SYSTEM_INFO si{};
    ::GetNativeSystemInfo(&si);

    JsonValue os_obj = JsonValue::make_object();
    os_obj.set("platform", "win32");
    os_obj.set("version", query_windows_version_string());
    os_obj.set("arch", query_arch_string(si.wProcessorArchitecture));
    root.set("os", std::move(os_obj));

    JsonValue cpu_obj = JsonValue::make_object();
    const std::string brand = query_cpu_brand_string();
    if (!brand.empty()) {
        cpu_obj.set("brand", brand);
    }
    cpu_obj.set("logicalCores", static_cast<int64_t>(si.dwNumberOfProcessors));
    root.set("cpu", std::move(cpu_obj));

    MEMORYSTATUSEX mem{};
    mem.dwLength = sizeof(mem);
    if (::GlobalMemoryStatusEx(&mem) != FALSE) {
        JsonValue mem_obj = JsonValue::make_object();
        mem_obj.set("totalMiB", static_cast<int64_t>(mem.ullTotalPhys / (1024ull * 1024ull)));
        mem_obj.set("availableMiB", static_cast<int64_t>(mem.ullAvailPhys / (1024ull * 1024ull)));
        root.set("memory", std::move(mem_obj));
    }

    JsonValue gpus_arr = JsonValue::make_array();
    for (const std::string& adapter : query_display_adapters()) {
        JsonValue g = JsonValue::make_object();
        g.set("model", adapter);
        gpus_arr.as_array().push_back(std::move(g));
    }
    root.set("gpus", std::move(gpus_arr));

    JsonValue settings_obj = JsonValue::make_object();
    settings_obj.set(
        "packageSettings",
        ctx.isolated_package_settings.is_object()
            ? ctx.isolated_package_settings
            : JsonValue::make_object()
    );
    root.set("settings", std::move(settings_obj));

    std::string out;
    out.reserve(1024u);
    append_json_pretty(root, 0, out);
    return out;
}

void show_about_chainner_dialog(HWND owner, HINSTANCE hinstance, std::string& out_error) {
    out_error.clear();

    static const bool comctl_ready = []() noexcept {
        INITCOMMONCONTROLSEX icc{};
        icc.dwSize = sizeof(icc);
        icc.dwICC = ICC_STANDARD_CLASSES;
        return ::InitCommonControlsEx(&icc) != FALSE;
    }();
    (void)comctl_ready;

    const HWND parent = (owner && ::IsWindow(owner)) ? owner : nullptr;
    const HWND previous_focus = ::GetFocus();

    const std::wstring heading = L"chaiNNer v" + utf8_to_wide(kAppVersion);

    // Exact native Windows equivalent of stock src/main/gui/menu.ts showAboutDialog
    // (Electron dialog.showMessageBox on Windows -> ComCtl32 v6 TaskDialogIndirect):
    //   title:     "About chaiNNer"
    //   message:   "chaiNNer v<kAppVersion>"       -> pszMainInstruction
    //   detail:    stock GPLv3 / community / Ko-Fi text -> pszContent
    //   icon:      none (type omitted)
    //   buttons:   ["Open Ko-Fi", "Close"], defaultId: 0, cancelId: 1 (noLink omitted ->
    //              custom button as command link, "Close" as TDCBF_CLOSE_BUTTON)
    const TASKDIALOG_BUTTON buttons[] = {
        {kIdAboutKoFi, L"Open Ko-Fi"},
    };

    TASKDIALOGCONFIG config{};
    config.cbSize = sizeof(config);
    config.hwndParent = parent;
    config.hInstance = hinstance ? hinstance : ::GetModuleHandleW(nullptr);
    config.dwFlags = TDF_SIZE_TO_CONTENT | TDF_ALLOW_DIALOG_CANCELLATION | TDF_USE_COMMAND_LINKS;
    if (parent != nullptr) {
        config.dwFlags |= TDF_POSITION_RELATIVE_TO_WINDOW;
    }
    config.dwCommonButtons = TDCBF_CLOSE_BUTTON;
    config.pszWindowTitle = kAboutDialogTitleW;
    config.pszMainInstruction = heading.c_str();
    config.pszContent = kAboutDetailTextW;
    config.cButtons = static_cast<UINT>(std::size(buttons));
    config.pButtons = buttons;
    config.nDefaultButton = kIdAboutKoFi;

    bool open_kofi = false;
    int pressed = IDCANCEL;
    const HRESULT hr = ::TaskDialogIndirect(&config, &pressed, nullptr, nullptr);
    if (SUCCEEDED(hr)) {
        open_kofi = (pressed == kIdAboutKoFi);
    } else {
        // Defensive fallback if ComCtl32 v6 TaskDialogIndirect is unavailable.
        const std::wstring fallback_text =
            heading + L"\n\n" + kAboutDetailTextW + L"\n\nOpen Ko-Fi?";
        const int choice = ::MessageBoxW(
            parent,
            fallback_text.c_str(),
            kAboutDialogTitleW,
            MB_YESNO | MB_DEFBUTTON1
        );
        open_kofi = (choice == IDYES);
    }

    bool opened_url = false;
    if (open_kofi) {
        opened_url = open_external_url(parent, kStockUrlKoFi, out_error);
    }

    // Preserve prior focus inside the owner window on Close/Cancel (or failed URL launch)
    // without stealing foreground focus from a newly opened browser window.
    if (!opened_url && parent && ::IsWindow(parent) && ::GetActiveWindow() == parent
        && previous_focus && ::IsWindow(previous_focus)
        && (previous_focus == parent || ::IsChild(parent, previous_focus))
        && ::IsWindowEnabled(previous_focus) && ::IsWindowVisible(previous_focus)
        && ::GetFocus() != previous_focus) {
        ::SetFocus(previous_focus);
    }
}

ChakraAlertPage stock_update_check_failure_page(const I18nTranslator& translator, std::string_view detail) {
    // The manual check's rejection is a stock AlertType.WARN with the check's error as its body.
    return {
        utf8_to_wide(translator.translate("header.checkForUpdates", "Check for Updates")),
        utf8_to_wide(translator.translate_format("header.couldNotCheckForUpdates",
            "Could not check for updates: {{error}}", {{"error", detail}})),
    };
}

std::wstring make_default_viewport_export_filename(std::string_view source_path_utf8) {
    std::wstring stem = L"Untitled";
    if (!source_path_utf8.empty()) {
        const std::filesystem::path src = utf8_to_path(source_path_utf8);
        const std::wstring raw_stem = src.stem().native();
        if (!raw_stem.empty()) {
            stem.clear();
            stem.reserve(raw_stem.size());
            for (wchar_t ch : raw_stem) {
                const bool invalid = ch < 32
                    || ch == L'<' || ch == L'>' || ch == L':' || ch == L'"'
                    || ch == L'/' || ch == L'\\' || ch == L'|' || ch == L'?' || ch == L'*';
                stem.push_back(invalid ? L'_' : ch);
            }
            if (stem.empty()) {
                stem = L"Untitled";
            }
        }
    }

    SYSTEMTIME st{};
    ::GetLocalTime(&st);
    wchar_t stamp[64]{};
    std::swprintf(
        stamp,
        std::size(stamp),
        L"%u-%u-%u_%02u-%02u",
        static_cast<unsigned>(st.wYear),
        static_cast<unsigned>(st.wMonth),
        static_cast<unsigned>(st.wDay),
        static_cast<unsigned>(st.wHour),
        static_cast<unsigned>(st.wMinute)
    );

    return L"chaiNNer-" + stem + L"-" + std::wstring(stamp) + L".png";
}

bool write_png_and_dib_to_win32_clipboard(
    HWND owner,
    const std::vector<uint8_t>& png_bytes,
    const std::vector<uint8_t>& dib_bytes
) noexcept {
    if (png_bytes.empty() && dib_bytes.empty()) {
        return false;
    }

    const UINT png_fmt = ::RegisterClipboardFormatW(L"PNG");
    HGLOBAL h_png = nullptr;
    HGLOBAL h_dib = nullptr;

    auto alloc_copy = [](const std::vector<uint8_t>& bytes) noexcept -> HGLOBAL {
        if (bytes.empty()) return nullptr;
        HGLOBAL h = ::GlobalAlloc(GMEM_MOVEABLE, bytes.size());
        if (!h) return nullptr;
        void* p = ::GlobalLock(h);
        if (!p) {
            ::GlobalFree(h);
            return nullptr;
        }
        std::memcpy(p, bytes.data(), bytes.size());
        ::GlobalUnlock(h);
        return h;
    };

    if (png_fmt != 0 && !png_bytes.empty()) {
        h_png = alloc_copy(png_bytes);
        if (!h_png) {
            return false;
        }
    }
    if (!dib_bytes.empty()) {
        h_dib = alloc_copy(dib_bytes);
        if (!h_dib) {
            if (h_png) ::GlobalFree(h_png);
            return false;
        }
    }
    if (!h_png && !h_dib) {
        return false;
    }

    if (!::OpenClipboard(owner)) {
        if (h_png) ::GlobalFree(h_png);
        if (h_dib) ::GlobalFree(h_dib);
        return false;
    }
    if (!::EmptyClipboard()) {
        ::CloseClipboard();
        if (h_png) ::GlobalFree(h_png);
        if (h_dib) ::GlobalFree(h_dib);
        return false;
    }

    bool any_set = false;
    if (h_png) {
        if (::SetClipboardData(png_fmt, h_png)) {
            h_png = nullptr; // Clipboard owns memory now
            any_set = true;
        } else {
            ::GlobalFree(h_png);
            h_png = nullptr;
        }
    }
    if (h_dib) {
        if (::SetClipboardData(CF_DIB, h_dib)) {
            h_dib = nullptr; // Clipboard owns memory now
            any_set = true;
        } else {
            ::GlobalFree(h_dib);
            h_dib = nullptr;
        }
    }

    ::CloseClipboard();
    return any_set;
}

} // namespace cn::app
